#include "detail/torch_backend.h"

#include "detail/audio_io.h"
#include "detail/text_norm.h"
#include "detail/text_plan.h"

#include "support/text.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace tvlib::detail {
namespace {

using Clock = std::chrono::high_resolution_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count() / 1000.0;
}

std::string shape_of(const at::Tensor& t) {
    std::string s = "[";
    for (std::int64_t i = 0; i < t.dim(); ++i) {
        if (i > 0) s += ", ";
        s += std::to_string(t.size(i));
    }
    return s + "]";
}

// 排查用：张量形状 / 是否有限 / 极值 / RMS（VOC_DEBUG_PRED=1 时才打印）
std::string tensor_stats(const at::Tensor& t) {
    return std::format("{} finite={} min={:.4f} max={:.4f} rms={:.4e}", shape_of(t),
                       t.isfinite().all().item<bool>(), t.min().item<float>(), t.max().item<float>(),
                       t.pow(2).mean().sqrt().item<float>());
}

// APG：把 CFG 的差值投影到「平行 + 正交」两个分量，正交部分压半，减少过饱和
at::Tensor apg_update(const at::Tensor& xs, const at::Tensor& pred, const at::Tensor& null_pred,
                      float tv, float guidance, at::Tensor& running_average) {
    const auto ps = xs + (1.0f - tv) * pred;
    const auto ns = xs + (1.0f - tv) * null_pred;
    auto diff = ps - ns;
    if (!running_average.defined()) running_average = torch::zeros_like(diff);
    running_average = diff + (-0.3f) * running_average;
    diff = running_average;

    const auto v0 = diff.to(torch::kDouble);
    auto v1 = ps.to(torch::kDouble);
    v1 = v1 / torch::clamp_min(v1.pow(2).sum({1, 2}, true).sqrt(), 1e-12);
    const auto parallel = (v0 * v1).sum({1, 2}, true) * v1;
    const auto orthogonal = v0 - parallel;
    const auto guided = ps + guidance * (orthogonal + 0.5 * parallel).to(torch::kFloat);
    return (guided - xs) / (1.0f - tv);
}

} // namespace

torch::Tensor TorchBackend::sample_chunk(const std::string& chunk, const GenParams& params,
                                         const Events& events, std::stop_token stop) {
    torch::NoGradGuard nograd;
    auto t0 = Clock::now();

    // —— 文本 token（末尾追加 EOS=1）——
    auto ids = spiece_.EncodeAsIds(prompt_text_ + " " + chunk);
    ids.push_back(1);
    const auto token_len = std::min<std::int64_t>(static_cast<std::int64_t>(ids.size()), max_text_tokens_);

    auto text_ids = torch::zeros({1, max_text_tokens_}, torch::kLong);
    auto text_mask = torch::zeros({1, max_text_tokens_}, torch::kBool);
    auto* id_ptr = text_ids.data_ptr<std::int64_t>();
    auto* mask_ptr = text_mask.data_ptr<bool>();
    for (std::int64_t i = 0; i < token_len; ++i) {
        id_ptr[i] = ids[static_cast<std::size_t>(i)];
        mask_ptr[i] = true;
    }
    const auto length_tensor = torch::tensor({token_len}, torch::kLong);

    // —— 生成长度：与分段规划同一套 frames 计算（估价 × 参考音语速 + 尾部余量，上限内）——
    const auto max_frames = max_gen_frames();
    if (max_frames <= 0) throw std::runtime_error("参考音占满上下文，没有生成空间");
    const double max_gen_seconds = static_cast<double>(max_frames) * text::kFrameSeconds;
    const double spoken = text::approx_seconds(chunk, 1e9) * speech_ratio();
    const auto generate_frames = frames_for_text(chunk);
    // 规划保证不会触发；触发说明估价/分词器与规划假设不一致，至少让日志可见
    if (!text::fits_generation(spoken, max_frames))
        report(events, Level::Warning,
               std::format("  [warn] 本段预计 {:.1f}s（含余量）超过单段上限 {:.1f}s，尾部可能被截断（分段规划应已避免）",
                           spoken * text::kGenLengthSafety, max_gen_seconds));
    if (static_cast<std::int64_t>(ids.size()) > max_text_tokens_)
        report(events, Level::Warning,
               std::format("  [warn] 文本 token {} 超过 TL={}，尾部会被截断（分段规划应已避免）", ids.size(),
                           max_text_tokens_));
    report(events, Level::Info,
           std::format("  tokenize: TLEN={} GEN={} ({:.0f}ms)", token_len, generate_frames, ms_since(t0)));

    t0 = Clock::now();
    const auto embedding = text_encoder_.forward({text_ids, text_mask}).toTensor().contiguous();
    const auto null_embedding = torch::zeros_like(embedding);
    report(events, Level::Info, std::format("  text enc ({:.0f}ms)", ms_since(t0)));

    // —— latent 上下文：前 Tp 帧放参考音，后段留给生成 ——
    auto latent_context = torch::zeros({1, max_latent_frames_, kLatentDim});
    latent_context.slice(1, 0, prompt_frames_).copy_(prompt_latent_);
    const auto null_context = torch::zeros_like(latent_context);

    auto gen_mask = torch::zeros({1, max_latent_frames_}, torch::kBool);
    gen_mask.slice(1, 0, prompt_frames_ + generate_frames).fill_(true);

    const int steps = std::max(params.steps, 2);
    const int total_steps = steps - 1;
    const float dt = 1.0f / static_cast<float>(total_steps);

    report_stage(events, Stage::Sampling);
    report(events, Level::Stage, std::format("  ODE {} 步 ...", total_steps));

    auto x = torch::randn({1, max_latent_frames_, kLatentDim});
    torch::Tensor running_average;
    const auto gen_begin = prompt_frames_;
    const auto gen_end = prompt_frames_ + generate_frames;

    for (int i = 0; i < total_steps; ++i) {
        // 取消检查放在步与步之间：每个采样步约 7s，最多再等一步
        if (stop.stop_requested()) return {};
        t0 = Clock::now();
        const float tv = static_cast<float>(i) / static_cast<float>(total_steps);
        auto tt = torch::full({1}, tv);

        // 参考音段按时间插值：t=0 用纯噪声，t=1 用参考 latent
        x.slice(1, 0, prompt_frames_).copy_(prompt_noise_ * (1.0f - tv) + prompt_latent_ * tv);

        std::vector<at::Tensor> cond = {x,   embedding,      length_tensor, tt,
                                        gen_mask, text_mask, latent_context};
        std::vector<at::Tensor> uncond = {x,   null_embedding, length_tensor, tt,
                                          gen_mask, text_mask, null_context};
        if (dit_->use_8_args) {
            cond.insert(cond.begin() + 6, torch::empty({0}));
            uncond.insert(uncond.begin() + 6, torch::empty({0}));
        }

        auto pred = dit_->run(cond)[0];
        x.slice(1, 0, prompt_frames_).zero_();
        auto null_pred = dit_->run(uncond)[0];
        if (std::getenv("VOC_DEBUG_PRED") != nullptr && i == 0) {
            report(events, Level::Info, std::format("  [debug] pred      {}", tensor_stats(pred)));
            report(events, Level::Info, std::format("  [debug] null_pred {}", tensor_stats(null_pred)));
        }

        torch::Tensor velocity;
        if (params.use_apg) {
            const auto update = apg_update(x.slice(1, gen_begin, gen_end), pred.slice(1, gen_begin, gen_end),
                                           null_pred.slice(1, gen_begin, gen_end), tv, params.guidance,
                                           running_average);
            velocity = torch::zeros({1, max_latent_frames_, kLatentDim});
            velocity.slice(1, gen_begin, gen_end).copy_(update);
        } else {
            velocity = pred + (pred - null_pred) * params.guidance;
        }
        x = x + velocity * dt;

        if (events.step) events.step(i + 1, total_steps, ms_since(t0) / 1000.0);
        report(events, Level::Step, std::format("   第 {}/{} 步（{:.4f}s）", i + 1, total_steps, ms_since(t0) / 1000.0));
    }

    if (stop.stop_requested()) return {};

    // —— VAE 解码 ——
    report_stage(events, Stage::Decoding);
    t0 = Clock::now();
    const auto gen_latent = x.slice(1, gen_begin, gen_end).permute({0, 2, 1}).contiguous();
    if (std::getenv("VOC_DEBUG_PRED") != nullptr)
        report(events, Level::Info, std::format("  [debug] gen_latent {}", tensor_stats(gen_latent)));
    const auto wav = vae_decoder_.forward({gen_latent}).toTensor();
    const auto mono = wav[0][0].contiguous();
    const auto kept = audio::trim_tail(mono.data_ptr<float>(), mono.numel(), audio::kSampleRate);
    report(events, Level::Info,
           std::format("  vae dec wav{} 裁剪 {:.2f}s（{:.0f}ms）", shape_of(wav),
                       static_cast<double>(mono.numel() - kept) / audio::kSampleRate, ms_since(t0)));
    return kept > 0 ? mono.slice(0, 0, kept).contiguous() : torch::Tensor{};
}

std::vector<float> TorchBackend::generate(const std::string& chunk, const GenParams& params,
                                          const Events& events, std::stop_token stop) {
    if (stop.stop_requested()) return {};

    const auto wav = sample_chunk(chunk, params, events, stop);
    if (!wav.defined() || wav.numel() == 0) return {};

    const auto* data = wav.data_ptr<float>();
    return std::vector<float>(data, data + wav.numel());
}

} // namespace tvlib::detail
