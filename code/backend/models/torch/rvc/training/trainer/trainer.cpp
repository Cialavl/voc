module;

#include <ATen/Context.h>
#include <torch/cuda.h>
#include <c10/core/DeviceGuard.h>
#include <cctype>

#include <ATen/autocast_mode.h>
#include <ATen/ops/_amp_foreach_non_finite_check_and_unscale.h>
#include <torch/torch.h>
#include <torch/nn/utils/clip_grad.h>

#include <cmath>

#include "backend/inference/backends/torch/training/parallel.h"

module rvc.training.trainer;
import std;
import voc.compute.training;
import rvc.training.savee;
import rvc.core;
import rvc.io;
import rvc.train.api;
import rvc.training.api;
import rvc.training.amp_state;
import rvc.training.tensorboard_events;
import rvc.engine;
import voc.training.rvc.checkpoint_plan;

extern "C++" {
namespace rvc::train {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

TrainMelSpectrum spectrum_preview(const torch::Tensor& mel) {
    const auto image = mel.detach().to(torch::kCPU, torch::kFloat32).contiguous();
    const auto bins = image.size(0);
    const auto frames = image.size(1);
    TrainMelSpectrum result;
    result.bins = static_cast<int>(std::min<int64_t>(36, bins));
    result.frames = static_cast<int>(std::min<int64_t>(72, frames));
    if (result.bins == 0 || result.frames == 0) return result;
    result.values.reserve(static_cast<std::size_t>(result.bins) * result.frames);
    const auto* values = image.data_ptr<float>();
    for (int bin = 0; bin < result.bins; ++bin) {
        const auto bin_begin = bin * bins / result.bins;
        const auto bin_end = (bin + 1) * bins / result.bins;
        for (int frame = 0; frame < result.frames; ++frame) {
            const auto frame_begin = frame * frames / result.frames;
            const auto frame_end = (frame + 1) * frames / result.frames;
            double sum = 0.0;
            int64_t count = 0;
            for (auto b = bin_begin; b < bin_end; ++b) {
                for (auto t = frame_begin; t < frame_end; ++t) {
                    const auto value = values[b * frames + t];
                    if (!std::isfinite(value)) continue;
                    sum += value;
                    ++count;
                }
            }
            result.values.push_back(count == 0 ? std::numeric_limits<float>::quiet_NaN()
                                               : static_cast<float>(sum / count));
        }
    }
    return result;
}

int64_t metadata_int(const rvc::io::Checkpoint& checkpoint, const char* key, int64_t fallback) {
    const auto it = checkpoint.metadata.find(key);
    if (it == checkpoint.metadata.end()) return fallback;
    try {
        return it->second.as_int();
    } catch (...) {
        return fallback;
    }
}

std::string metadata_string(const rvc::io::Checkpoint& checkpoint, const char* key, const std::string& fallback) {
    const auto it = checkpoint.metadata.find(key);
    if (it == checkpoint.metadata.end()) return fallback;
    try {
        return it->second.as_string();
    } catch (...) {
        return fallback;
    }
}

// RVC train/mel_processing.py::spectrogram_torch：线性幅度谱 [B, n_fft/2+1, T]
torch::Tensor linear_spectrogram(const torch::Tensor& audio_bn, int64_t n_fft, int64_t hop_length,
                                 int64_t win_length) {
    const int64_t pad = (n_fft - hop_length) / 2;
    auto padded = torch::nn::functional::pad(
        audio_bn.unsqueeze(1),
        torch::nn::functional::PadFuncOptions({pad, pad}).mode(torch::kReflect));
    padded = padded.squeeze(1);
    auto window = torch::hann_window(win_length, /*periodic=*/true, audio_bn.options());
    auto spec = at::stft(padded, n_fft, hop_length, win_length, window, /*center=*/false,
                         "reflect", /*normalized=*/false, /*onesided=*/true,
                         /*return_complex=*/true);
    return torch::sqrt(torch::real(spec).pow(2) + torch::imag(spec).pow(2) + 2e-7);
}

// 每 epoch 用 (seed, epoch) 重置 torch / std::mt19937 RNG（见 trainer.hpp 说明）。
// 这样「中断后从 epoch e 续训」与「不中断训练到 epoch e」的随机序列一致（crops / shuffle /
// dec 的 SineGen source noise / 判别器随机初始化之后的更新全部可复现）。
uint64_t epoch_rng_seed(int64_t seed, int epoch) {
    uint64_t mixed = static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL +
                     static_cast<uint64_t>(epoch) * 0xD1B54A32D192ED03ULL;
    mixed ^= mixed >> 27;
    mixed *= 0x94D049BB133111EBULL;
    mixed ^= mixed >> 31;
    return mixed;
}

void seed_epoch_rng(int64_t seed, int epoch, std::mt19937& rng) {
    const uint64_t mixed = epoch_rng_seed(seed, epoch);
    torch::manual_seed(mixed);
    rng.seed(static_cast<uint32_t>(mixed ^ (mixed >> 32)));
}

// output_model 的目录（续训时缺省 checkpoint_dir 用它；相对文件名时用当前目录）。
std::filesystem::path output_directory(const std::string& output_model) {
    const auto parent = rvc::core::utf8_path(output_model).parent_path();
    return parent.empty() ? std::filesystem::path{"."} : parent;
}

std::string path_text(const std::filesystem::path& path) {
    const auto utf8 = path.u8string();
    return {utf8.begin(), utf8.end()};
}

/// 训练用 GAN 判别器：按底模版本选择 MPD V1（7 个子判别器）/ V2（9 个），
/// 官方 train/train.py:71-82,221（v1→MultiPeriodDiscriminator，v2→MultiPeriodDiscriminatorV2）。
/// 两个类的接口一致，这里用 variant 做统一转发，训练/检查点逻辑不分叉。
class GanDiscriminator {
 public:
    static std::unique_ptr<GanDiscriminator> create(torch::Device device, bool v1,
                                                    bool use_spectral_norm) {
        auto wrapper = std::unique_ptr<GanDiscriminator>(new GanDiscriminator());
        if (v1) {
            wrapper->impl_ = MultiPeriodDiscriminator::create(device, use_spectral_norm);
        } else {
            wrapper->impl_ = MultiPeriodDiscriminatorV2::create(device, use_spectral_norm);
        }
        return wrapper;
    }

    DiscriminatorOutput forward(const torch::Tensor& audio) {
        if (std::holds_alternative<std::unique_ptr<MultiPeriodDiscriminator>>(impl_)) {
            return std::get<std::unique_ptr<MultiPeriodDiscriminator>>(impl_)->forward(audio);
        }
        return std::get<std::unique_ptr<MultiPeriodDiscriminatorV2>>(impl_)->forward(audio);
    }

    std::vector<torch::Tensor> parameters() {
        if (std::holds_alternative<std::unique_ptr<MultiPeriodDiscriminator>>(impl_)) {
            return std::get<std::unique_ptr<MultiPeriodDiscriminator>>(impl_)->parameters();
        }
        return std::get<std::unique_ptr<MultiPeriodDiscriminatorV2>>(impl_)->parameters();
    }

    std::unordered_map<std::string, torch::Tensor> state_dict() {
        if (std::holds_alternative<std::unique_ptr<MultiPeriodDiscriminator>>(impl_)) {
            return std::get<std::unique_ptr<MultiPeriodDiscriminator>>(impl_)->state_dict();
        }
        return std::get<std::unique_ptr<MultiPeriodDiscriminatorV2>>(impl_)->state_dict();
    }

    void load_state_dict(const std::unordered_map<std::string, torch::Tensor>& state, bool strict) {
        if (std::holds_alternative<std::unique_ptr<MultiPeriodDiscriminator>>(impl_)) {
            std::get<std::unique_ptr<MultiPeriodDiscriminator>>(impl_)->load_state_dict(state, strict);
        } else {
            std::get<std::unique_ptr<MultiPeriodDiscriminatorV2>>(impl_)->load_state_dict(state, strict);
        }
    }

    int64_t num_discriminators() {
        if (std::holds_alternative<std::unique_ptr<MultiPeriodDiscriminator>>(impl_)) {
            return std::get<std::unique_ptr<MultiPeriodDiscriminator>>(impl_)->num_discriminators();
        }
        return std::get<std::unique_ptr<MultiPeriodDiscriminatorV2>>(impl_)->num_discriminators();
    }

    void train_mode(bool training) {
        if (std::holds_alternative<std::unique_ptr<MultiPeriodDiscriminator>>(impl_)) {
            std::get<std::unique_ptr<MultiPeriodDiscriminator>>(impl_)->train_mode(training);
        } else {
            std::get<std::unique_ptr<MultiPeriodDiscriminatorV2>>(impl_)->train_mode(training);
        }
    }

    bool v1() const { return std::holds_alternative<std::unique_ptr<MultiPeriodDiscriminator>>(impl_); }

    torch::Device device() {
        if (std::holds_alternative<std::unique_ptr<MultiPeriodDiscriminator>>(impl_)) {
            return std::get<std::unique_ptr<MultiPeriodDiscriminator>>(impl_)->device();
        }
        return std::get<std::unique_ptr<MultiPeriodDiscriminatorV2>>(impl_)->device();
    }

 private:
    GanDiscriminator() = default;
    std::variant<std::unique_ptr<MultiPeriodDiscriminator>,
                 std::unique_ptr<MultiPeriodDiscriminatorV2>>
        impl_;
};

/// 官方 commons.clip_grad_value_(params, None) 的等价：只统计梯度 L2 norm（不裁剪）。
double total_grad_norm(const std::vector<torch::Tensor>& parameters) {
    double total = 0.0;
    for (const auto& param : parameters) {
        if (!param.grad().defined()) {
            continue;
        }
        const double norm = param.grad().detach().norm(2.0).item<double>();
        total += norm * norm;
    }
    return std::sqrt(total);
}
// ============================================================================
// P1-8：AMP（CUDA fp16 autocast + 手写 GradScaler）
//
// LibTorch C++ 前端没有 torch::amp::GradScaler（Python 专属），但底层 autocast 可用：
//   at::autocast::set_autocast_enabled(at::kCUDA, true)（TLS dispatch key）
// 这里用 RAII guard 包住官方 train.py 的 with autocast(enabled=...) 区域，并按 Python
// GradScaler 的语义手写一个最小 scaler（init_scale=65536 / growth_interval=2000 /
// growth_factor=2 / backoff_factor=0.5）；与官方差异见 backend/models/torch/rvc/common/README。
// ============================================================================

/// RAII：进入/退出 autocast。enabled=false 时等价官方 with autocast(enabled=False)。
class AutocastGuard {
 public:
    explicit AutocastGuard(bool enabled)
        : previous_(at::autocast::is_autocast_enabled(at::kCUDA)) {
        if (enabled != previous_) {
            at::autocast::set_autocast_enabled(at::kCUDA, enabled);
        }
        at::autocast::increment_nesting();
    }
    ~AutocastGuard() {
        // Cached FP16 casts reference the parameters as they were in this
        // forward pass. An optimizer step may mutate them before the next pass.
        if (at::autocast::decrement_nesting()==0) at::autocast::clear_cache();
        at::autocast::set_autocast_enabled(at::kCUDA, previous_);
    }
    AutocastGuard(const AutocastGuard&) = delete;
    AutocastGuard& operator=(const AutocastGuard&) = delete;

 private:
    bool previous_ = false;
};

/// 手写 GradScaler（对齐 Python torch.cuda.amp.GradScaler 的关键语义）：
///   scaled_loss = loss * scale；backward；unscale grads（/scale，并检查非有限）；
///   若发现 inf/nan → 跳过该 optimizer.step，scale *= backoff（下界 1）；
///   否则每 growth_interval 次成功 step 后 scale *= growth。
/// 与官方差异：只检查梯度是否有限（不检查参数）、D/G 共用一个 scaler（官方同样共用）；
/// 官方 ckpt 不保存 scaler，本实现额外把状态写入 G 检查点 cpp_meta.amp_state 并在续训时
/// 恢复（D 检查点不写；AMP 关闭时不写不恢复；旧检查点无该字段则按构造时的 init_scale）。
class AmpGradScaler {
 public:
    explicit AmpGradScaler(bool enabled, double init_scale = 65536.0)
        : enabled_(enabled), scale_(init_scale) {}
    bool enabled() const { return enabled_; }
    double scale() const { return scale_; }
    int64_t skipped_steps() const { return skipped_steps_; }
    int64_t growth_interval() const { return growth_interval_; }

    /// 可持久化状态快照（写入 G 检查点 cpp_meta.amp_state）。
    TrainAmpScalerState state() const {
        return TrainAmpScalerState{scale_, growth_tracker_, growth_interval_, skipped_steps_};
    }

    torch::Tensor scale_loss(const torch::Tensor& loss) const {
        return enabled_ ? loss * scale_ : loss;
    }

    /// 反缩放所有梯度并做非有限检查；返回 true = 存在非有限梯度（本步应跳过 step）。
    /// 用 ATen 的 vectorized foreach 私有算子（同 Python GradScaler 内部实现）：
    /// 一次 CUDA kernel 完成「除 scale + 非有限归约」，避免逐参数 isfinite().item() 同步
    /// （实测 663 个参数逐项同步会让 4 步 AMP 训练从 ~30s 涨到 ~48s）。
    bool unscale_grads(const std::vector<torch::Tensor>& parameters) {
        if (!enabled_) {
            return false;
        }
        std::vector<torch::Tensor> grads;
        grads.reserve(parameters.size());
        for (auto& param : parameters) {
            if (param.grad().defined()) {
                grads.push_back(param.grad());
            }
        }
        if (grads.empty()) {
            return false;
        }
        const auto options =
            torch::TensorOptions().dtype(torch::kFloat32).device(grads.front().device());
        auto found_inf = torch::zeros({1}, options);
        auto inverse_scale = torch::full({}, 1.0 / scale_, options);
        at::_amp_foreach_non_finite_check_and_unscale_(grads, found_inf, inverse_scale);
        return found_inf.item<float>() != 0.0F;
    }

    void update(bool found_inf) {
        if (!enabled_) {
            return;
        }
        // 状态转移（backoff/growth 与 skipped_steps 饱和累加）由纯契约模块提供，
        // 与保存/恢复/单测共享同一套不变量，恢复 INT64_MAX 后也不会溢出。
        const TrainAmpScalerState next = rvc::train::advance_amp_scaler_state(state(), found_inf);
        scale_ = next.scale;
        growth_tracker_ = next.growth_tracker;
        skipped_steps_ = next.skipped_steps;
    }

    /// 从 G 检查点恢复状态（仅在模型/优化器恢复后、训练循环前调用一次）。
    /// 校验统一走 rvc::train::validate_amp_scaler_state(state, growth_interval_)：
    /// scale 有限且 >= 1；growth_interval 与当前实现一致；growth_tracker 在窗口内；
    /// skipped_steps 在 [0, kAmpMaxSkippedSteps]。与保存端调用同一函数。
    /// 失败时不修改任何成员；AMP 关闭时 scaler 是 no-op，不恢复（保持 skipped_steps=0）。
    std::expected<void, std::string> restore(const TrainAmpScalerState& state) {
        if (!enabled_) {
            return {};
        }
        auto valid = rvc::train::validate_amp_scaler_state(state, growth_interval_);
        if (!valid) {
            return std::unexpected(valid.error());
        }
        scale_ = state.scale;
        growth_tracker_ = state.growth_tracker;
        skipped_steps_ = state.skipped_steps;
        return {};
    }

 private:
    bool enabled_ = false;
    // 官方 GradScaler 默认 init_scale=65536（TrainOptions.amp_init_scale 可覆盖，默认不变）；
    // RVC fp16 训练首几步可能因梯度溢出被跳过（正常语义：跳过 step + scale 减半，恢复后继续）。
    double scale_ = 65536.0;
    int64_t growth_tracker_ = 0;
    int64_t growth_interval_ = 2000;
    int64_t skipped_steps_ = 0;
};

/// 字节 → MB（日志用）。
double bytes_to_mb(int64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

/// 估算一个 Sample 的 device 缓存字节数（hubert/spec/pitch/pitchf/f0/audio）。
int64_t sample_cache_bytes(const rvc::train::Sample& sample) {
    int64_t bytes = 0;
    for (const torch::Tensor* tensor : {&sample.hubert, &sample.spec, &sample.pitch,
                                        &sample.pitchf, &sample.f0, &sample.audio}) {
        if (!tensor->defined()) {
            continue;
        }
        bytes += static_cast<int64_t>(tensor->numel()) *
                 static_cast<int64_t>(tensor->element_size());
    }
    return bytes;
}

// mel 高频 bin 掩码 [1, n_mels, 1]：按 Slaney mel 滤波器的中心频率筛出 cutoff 以上的 bin。
torch::Tensor high_mel_mask(const MelParams& params, double cutoff_hz) {
    auto fb = mel_filterbank(params.sample_rate, params.n_fft, params.n_mels, params.fmin, params.fmax)
                  .to(torch::kFloat64);
    auto freqs = torch::linspace(0.0, static_cast<double>(params.sample_rate) / 2.0, fb.size(1))
                     .to(torch::kFloat64);
    auto centers = (fb * freqs).sum(1) / fb.sum(1).clamp_min(1e-12);
    return (centers > cutoff_hz).to(torch::kFloat32).view({1, -1, 1});
}

}  // namespace

static std::expected<TrainSummary, std::string> train_rank(const TrainOptions& options,
                                               const TrainProgressFn& on_progress,
                                               const TrainLog& on_log,
                                               std::stop_token stop, voc::torch_backend::ReplicaGroup* group, size_t rank) {
    const auto started = Clock::now();
    auto log = [&](int level, const std::string& text) {
        if (on_log) on_log(level, text);
    };
    try {
        if (options.manifest_path.empty() && options.filelist_path.empty()) {
            return std::unexpected("manifest_path / filelist_path 均为空（数据集来源二选一）");
        }
        if (options.base_model.empty()) return std::unexpected("base_model 为空");
        if (options.output_model.empty()) return std::unexpected("output_model 为空");
        if (options.epochs <= 0) return std::unexpected("epochs 必须 > 0");

        c10::OptionalDeviceGuard active_device;
        if (options.device.has_index() && options.device.is_cuda()) active_device.reset_device(options.device);
        if (group) group->begin_init(rank);
        torch::manual_seed(options.seed);

        // —— 加载底模（NetG 可训练版）——
        if (on_progress) {
            TrainProgress progress;
            progress.stage = "加载底模";
            on_progress(progress);
        }
        log(2, "读取底模：" + options.base_model);
        auto base = rvc::io::load_checkpoint(rvc::core::utf8_path(options.base_model));
        if (!base) return std::unexpected("读取底模失败：" + base.error());
        // P1-3：官方 download 布局（{"model": ...}，无 config、float16、含 enc_q）从权重推断
        // version/sr/f0/config；savee/webui 布局原样使用。归一化后 NetG/PosteriorEncoder 照常加载。
        auto base_info = rvc::train::normalize_training_base(*base, options.base_model);
        if (!base_info) return std::unexpected(base_info.error());
        if (base_info->download_layout) {
            log(2, "底模布局：" + base_info->layout_note);
        }
        auto netg_result = NetG::load(*base, options.device);
        if (!netg_result) return std::unexpected("NetG::load 失败：" + netg_result.error());
        auto netg = std::move(*netg_result);
        netg->train_mode(true);

        // —— 数据集来源 + 说话人声明（官方口径）——
        //   私有入口：manifest.json（build_dataset 产物）里的 speakers；
        //   官方入口：filelist.txt（webui.py:1169-1273 组装；train/utils.py:298-299 解析）里的
        //             speaker_name 字段（多说话人才有）。
        // 注意：这里只读声明，不读样本（样本在优化器创建前、按 max_segments 载入）。
        std::optional<OfficialFilelist> official_filelist;
        std::vector<SpeakerInfo> dataset_speakers;
        bool dataset_multispeaker = false;
        std::string dataset_source;
        if (!options.filelist_path.empty()) {
            auto parsed = read_official_filelist(options.filelist_path);
            if (!parsed) {
                return std::unexpected("读取官方 filelist 失败：" + parsed.error());
            }
            if (parsed->if_f0 != (netg->if_f0() != 0)) {
                return std::unexpected(std::format(
                    "官方 filelist 的 f0 字段数（if_f0={}）与底模 if_f0={} 不一致：{}",
                    parsed->if_f0 ? 1 : 0, netg->if_f0(), options.filelist_path));
            }
            dataset_multispeaker = parsed->multispeaker;
            dataset_speakers = parsed->speakers;
            dataset_source = "official_filelist";
            log(2, std::format("数据集来源：官方 filelist.txt（{} 条，{}）", parsed->entries.size(),
                               options.filelist_path));
            official_filelist = std::move(*parsed);
        } else {
            auto speakers = load_dataset_speakers(options.manifest_path);
            if (!speakers) {
                return std::unexpected("读取数据集说话人失败：" + speakers.error());
            }
            dataset_speakers = std::move(*speakers);
            dataset_multispeaker = !dataset_speakers.empty();
            dataset_source = "manifest";
        }
        // 调用方显式 speakers 优先（旧调用点语义）；否则用数据集声明（官方 filelist/manifest）。
        std::vector<SpeakerInfo> resolved_speakers;
        if (!options.speakers.empty()) {
            resolved_speakers.reserve(options.speakers.size());
            for (const auto& [id, name] : options.speakers) {
                resolved_speakers.push_back(SpeakerInfo{id, name});
            }
        } else {
            resolved_speakers = dataset_speakers;
        }
        std::sort(resolved_speakers.begin(), resolved_speakers.end(),
                  [](const SpeakerInfo& left, const SpeakerInfo& right) {
                      return left.id < right.id;
                  });
        const bool multispeaker =
            dataset_multispeaker || resolved_speakers.size() > 1 || options.n_spk > 1;
        // emb_g 行数（官方 webui.py:1291-1296：多说话人 config 恒写 spk_embed_dim=110；
        // 单说话人保持底模 emb_g 行数 = 旧行为，样本 sid 恒 0）。
        const int64_t requested_spk =
            options.n_spk > 0
                ? static_cast<int64_t>(options.n_spk)
                : (multispeaker ? static_cast<int64_t>(kOfficialSpkEmbedDim) : int64_t{1});
        log(3, std::format("[audit] emb_g 行数决策：multispeaker={} n_spk(请求)={} -> {} 行（官方口径 {}）",
                           multispeaker ? "true" : "false", options.n_spk, requested_spk,
                           kOfficialSpkEmbedDim));
        if (requested_spk > 1) {
            // speaker_info 允许只声明部分 id（官方 speaker_info 也是可选/稀疏的）；这里校验
            // id 范围/唯一性/名字非空，行数 n_spk 可以大于声明数量（未声明行走数字 ID 滑条）。
            std::vector<bool> declared(static_cast<size_t>(requested_spk), false);
            for (const auto& speaker : resolved_speakers) {
                if (speaker.id < 0 || speaker.id >= requested_spk) {
                    return std::unexpected(std::format(
                        "多说话人训练：speaker_info id={} 超出 n_spk={} 范围", speaker.id,
                        requested_spk));
                }
                if (declared[static_cast<size_t>(speaker.id)]) {
                    return std::unexpected(
                        std::format("多说话人训练：speaker_info id={} 重复", speaker.id));
                }
                if (speaker.name.empty()) {
                    return std::unexpected(
                        std::format("多说话人训练：speaker_info id={} 名称为空", speaker.id));
                }
                declared[static_cast<size_t>(speaker.id)] = true;
            }
        }
        if (requested_spk > 1) {
            auto resized = netg->resize_speaker_embedding(requested_spk);
            if (!resized) {
                return std::unexpected("调整 emb_g 失败：" + resized.error());
            }
            log(2, std::format("多说话人训练：emb_g {} 行 → {} 行（{}）", *resized,
                               requested_spk,
                               *resized == requested_spk
                                   ? "行数已是目标值"
                                   : (requested_spk > *resized ? "新行用原最后一行初始化"
                                                               : "截断多余行")));
            std::string speaker_list;
            for (const auto& speaker : resolved_speakers) {
                if (!speaker_list.empty()) speaker_list += "、";
                speaker_list += std::format("{}={}", speaker.id, speaker.name);
            }
            log(2, std::format("说话人（{} 个声明，emb_g {} 行）：{}", resolved_speakers.size(),
                               requested_spk, speaker_list));
        } else {
            log(2, "单说话人训练：保持底模 emb_g " + std::to_string(netg->speaker_count()) +
                       " 行（样本 sid 恒 0）");
        }
        int64_t speaker_rows = netg->speaker_count();

        const int64_t sample_rate = netg->sample_rate();
        const int64_t hop_length = netg->hop_length();
        const int64_t if_f0 = netg->if_f0();
        if (sample_rate <= 0 || hop_length <= 0) return std::unexpected("底模采样率无效");
        // 官方 configs 的训练段长（train.segment_size，按采样率/版本查表；P0-3 修正：原来固定
        // 17280/hop 只对 48k v2 正确，32k 会变成 54 帧、40k 43 帧）。
        const std::string model_version = base_info->version;
        int64_t segment_samples = 0;
        try {
            segment_samples = rvc::train::training_segment_size_samples(sample_rate, model_version);
        } catch (const std::exception& error) {
            return std::unexpected(std::string("不支持的训练采样率：") + error.what());
        }
        const int64_t segment_frames =
            options.segment_frames > 0 ? options.segment_frames : segment_samples / hop_length;
        if (segment_frames < 2) {
            return std::unexpected("训练段长非法：" + std::to_string(segment_frames) + " 帧");
        }
        log(2, "底模：" + std::to_string(sample_rate) + " Hz · if_f0=" + std::to_string(if_f0)
                  + " · version=" + model_version
                  + " · inter_channels=" + std::to_string(netg->inter_channels())
                  + " · 训练段长 " + std::to_string(segment_frames) + " 帧（"
                  + std::to_string(static_cast<double>(segment_frames * hop_length) / sample_rate) + " s"
                  + "，官方 segment_size=" + std::to_string(segment_samples) + " 样本）");

        // —— 断点续训（P0-1）：定位官方 G_*.pth 并恢复 net_g；D/优化器在对象创建后恢复 ——
        std::filesystem::path checkpoint_dir;
        bool enable_checkpoint = false;
        if (!options.checkpoint_dir.empty()) {
            checkpoint_dir = rvc::core::utf8_path(options.checkpoint_dir);
            enable_checkpoint = true;
        } else if (options.resume != TrainResumeMode::Off) {
            checkpoint_dir = output_directory(options.output_model);
            enable_checkpoint = true;
        }
        if (enable_checkpoint) {
            std::error_code dir_error;
            std::filesystem::create_directories(checkpoint_dir, dir_error);
            if (dir_error) {
                return std::unexpected("无法创建检查点目录 " + path_text(checkpoint_dir) + "：" +
                                       dir_error.message());
            }
        }

        std::optional<TrainCheckpoint> resume_checkpoint;
        std::optional<rvc::io::Checkpoint> resumed_base;   // 恢复后的权重，供 PosteriorEncoder::load
        std::optional<std::filesystem::path> resume_g_path;
        std::optional<std::filesystem::path> resume_d_path;   // R06：成对选择得到的 D 检查点
        bool resume_legacy_index_missing = false;  // R06：旧目录无 train_pairs.txt，走旧读取 + 元数据校验
        int64_t resume_epoch = 0;
        if (options.resume != TrainResumeMode::Off) {
            // R06：请求启用 GAN 时必须选“最后一组完整且元数据匹配的 G/D 对”；不要求 GAN 时只取最新
            // 可用 G。选择只读，不修改/删除任何检查点；更新的记录不完整时回退到上一组完整对。
            std::optional<std::filesystem::path> selected_g;
            const auto selection = rvc::train::select_train_checkpoint_pair(checkpoint_dir, options.use_gan);
            using PairStatus = rvc::train::TrainPairSelectionStatus;
            switch (selection.status) {
            case PairStatus::NoIndex: {
                resume_legacy_index_missing = true;
                auto latest = rvc::train::find_latest_train_checkpoint(checkpoint_dir, "G");
                if (!latest) {
                    return std::unexpected("查找训练检查点失败：" + latest.error());
                }
                if (*latest) {
                    selected_g = **latest;
                    log(2, "续训：旧检查点目录没有 train_pairs.txt 成对索引，读取最新 G 检查点 " +
                              path_text(**latest) + "；稍后校验 G/D 元数据是否匹配");
                } else if (options.resume == TrainResumeMode::On) {
                    return std::unexpected("resume=on 但检查点目录里没有 G_*.pth：" +
                                           path_text(checkpoint_dir));
                } else {
                    log(2, "未找到训练检查点（" + path_text(checkpoint_dir) + "），从头开始训练");
                }
                break;
            }
            case PairStatus::NoCheckpoint:
                if (options.resume == TrainResumeMode::On) {
                    return std::unexpected("resume=on 但检查点目录里没有可用的 G 检查点：" +
                                           path_text(checkpoint_dir) +
                                           (selection.note.empty() ? std::string{} : "（" + selection.note + "）"));
                }
                log(2, "未找到可用训练检查点（" + path_text(checkpoint_dir) + "），从头开始训练");
                break;
            case PairStatus::MissingDiscriminator:
                // R06：不得默默混用 G/D，也不能静默从头开始覆盖已有检查点。
                return std::unexpected(
                    "续训失败：检查点目录里启用 GAN 的 G 检查点没有完整且元数据匹配的 D 检查点（" +
                    (selection.note.empty() ? std::string("缺少匹配的 D") : selection.note) + "）：" +
                    path_text(checkpoint_dir) + "；请恢复完整检查点对或关闭续训");
            case PairStatus::MatchedPair:
            case PairStatus::FallbackPrevious:
                selected_g = selection.generator;
                if (options.use_gan) resume_d_path = selection.discriminator;
                if (!selection.note.empty()) {
                    log(1, "续训：最新检查点不完整或不匹配，已回退到上一组完整的检查点（" + selection.note +
                              "）；选中 save_id=" + selection.save_id + "（epoch=" +
                              std::to_string(selection.iteration) + "，global_step=" +
                              std::to_string(selection.global_step) + "）");
                } else {
                    log(2, "续训：选择完整且元数据匹配的 G/D 检查点对 save_id=" + selection.save_id +
                              "（epoch=" + std::to_string(selection.iteration) + "，global_step=" +
                              std::to_string(selection.global_step) + "）");
                }
                break;
            case PairStatus::LatestGenerator:
                selected_g = selection.generator;
                break;
            case PairStatus::LegacyNonGan:
                // 历史非 GAN → 启用 GAN：只恢复 G；判别器稍后从随机初始化/判别器底模开始。
                selected_g = selection.generator;
                log(1, "续训：" + selection.note);
                break;
            }
            if (selected_g) {
                auto loaded = rvc::train::load_train_checkpoint(*selected_g);
                if (!loaded) {
                    return std::unexpected("读取训练检查点失败：" + loaded.error());
                }
                resume_checkpoint = std::move(*loaded);
                resume_g_path = *selected_g;
                resume_epoch = resume_checkpoint->iteration;
                log(2, "续训：读取 " + path_text(*resume_g_path) + "（iteration/epoch=" +
                          std::to_string(resume_epoch) + "，global_step=" +
                          std::to_string(resume_checkpoint->global_step) + "）");
                rvc::io::Checkpoint training_base = *base;
                training_base.weight = resume_checkpoint->model;
                auto resumed_netg = NetG::load(training_base, options.device);
                if (!resumed_netg) {
                    return std::unexpected("从检查点恢复 NetG 失败：" + resumed_netg.error());
                }
                netg = std::move(*resumed_netg);
                netg->train_mode(true);
                if (requested_spk > 1) {
                    auto resumed_resized = netg->resize_speaker_embedding(requested_spk);
                    if (!resumed_resized) {
                        return std::unexpected("续训调整 emb_g 失败：" + resumed_resized.error());
                    }
                }
                speaker_rows = netg->speaker_count();
                resumed_base = std::move(training_base);
            }
        }

        const MelParams mel_params = training_mel_params_for_sample_rate(sample_rate);

        // —— AMP 三态（官方口径：train/train.py:45-46 get_training_dtype 自动选 dtype）——
        //   Auto（默认）= configs/config.py:21-66 的 GPU 规则：CUDA 且 SM>6.1、非 GTX 16 系、
        //     显存 >=4GiB 才 fp16，否则 fp32；无 CUDA 恒 fp32（= rvc::core::precision 同口径）。
        //   On/Off = 显式覆盖（官方没有开关，属于 C++ 保留的显式覆盖选项）。
        //   旧字段 use_amp=true 等价 On（向后兼容）。
        const rvc::core::PrecisionMode amp_precision_mode =
            options.use_amp ? rvc::core::PrecisionMode::On
                            : (options.amp_mode == TrainAmpMode::On
                                   ? rvc::core::PrecisionMode::On
                                   : (options.amp_mode == TrainAmpMode::Off
                                          ? rvc::core::PrecisionMode::Off
                                          : rvc::core::PrecisionMode::Auto));
        const auto amp_decision = rvc::core::resolve_precision(
            amp_precision_mode, options.device.is_cuda(), options.device.index());
        const bool use_amp = amp_decision.use_fp16 && options.device.is_cuda();
        const bool amp_requested_on = options.use_amp || options.amp_mode == TrainAmpMode::On;
        if (amp_requested_on && !options.device.is_cuda()) {
            // 显式要求 AMP 但设备不是 CUDA：与旧行为一致给出回退 warning（测试/日志依赖该文案）。
            log(1, "AMP 仅支持 CUDA（当前 device=" + options.device.str() + "），已回退 fp32");
        }
        // amp_init_scale：默认官方 65536；clamp 到 [1, 1e9] 防止非法值。
        const double amp_init_scale =
            std::clamp(static_cast<double>(options.amp_init_scale), 1.0, 1.0e9);
        log(2, std::format("[audit] 训练精度：{}（amp_mode={}，{}）",
                           use_amp ? "fp16 autocast + GradScaler" : "fp32",
                           options.use_amp ? "On(use_amp)" : (options.amp_mode == TrainAmpMode::On
                                                                  ? "On"
                                                                  : (options.amp_mode == TrainAmpMode::Off
                                                                         ? "Off"
                                                                         : "Auto")),
                           amp_decision.reason));
        if (use_amp) {
            log(2, "AMP：开启（CUDA fp16 autocast + 手写 GradScaler：init_scale=" +
                       std::to_string(amp_init_scale) +
                       "（TrainOptions.amp_init_scale，默认 65536），growth_interval=2000，backoff=0.5；"
                       "mel/KL/D 损失仍在 fp32 区计算）");
        }
        AmpGradScaler scaler(use_amp, amp_init_scale);

        // —— 高频保持：冻结底模 teacher，对同一输入的输出做高频 mel 蒸馏 ——
        std::unique_ptr<NetG> teacher;
        torch::Tensor hf_mel_mask;
        if (options.lambda_hf > 0.0F) {
            const double cutoff = options.hf_cutoff_hz > 0.0 ? options.hf_cutoff_hz
                                                             : (sample_rate >= 48000 ? 10000.0 : 8000.0);
            hf_mel_mask = high_mel_mask(mel_params, cutoff).to(options.device);
            auto loaded_teacher = NetG::load(*base, options.device);
            if (!loaded_teacher) {
                log(1, "高频保持关闭（teacher 加载失败）：" + loaded_teacher.error());
                hf_mel_mask = torch::Tensor();
            } else {
                teacher = std::move(*loaded_teacher);
                teacher->train_mode(false);
                if (requested_spk > 1) {
                    auto teacher_resized = teacher->resize_speaker_embedding(requested_spk);
                    if (!teacher_resized) {
                        log(1, "高频保持关闭（teacher 调整 emb_g 失败）：" + teacher_resized.error());
                        teacher.reset();
                        hf_mel_mask = torch::Tensor();
                    }
                }
            }
            if (teacher) {
                log(2, "高频保持已启用：冻结底模 teacher · 截止 " + std::to_string(cutoff)
                          + " Hz · λ_hf=" + std::to_string(options.lambda_hf));
                for (auto& p : teacher->parameters()) p.requires_grad_(false);
            }
        }

        // —— PosteriorEncoder（enc_q）与 KL：底模必须是带 enc_q 的训练底模 ——
        std::unique_ptr<PosteriorEncoder> posterior;
        bool use_kl = options.use_kl;
        if (use_kl) {
            // 续训时 enc_q 也要用检查点里训练后的权重（G 检查点 model 含 enc_q.*）。
            auto loaded_posterior = PosteriorEncoder::load(resumed_base ? *resumed_base : *base,
                                                           options.device);
            if (loaded_posterior) {
                posterior = std::move(*loaded_posterior);
                posterior->train_mode(true);
                log(2, "KL 已启用：enc_q 后验（in_channels=" + std::to_string(posterior->in_channels())
                          + " · out_channels=" + std::to_string(posterior->out_channels())
                          + " · layers=" + std::to_string(posterior->num_layers())
                          + "）· c_kl=" + std::to_string(options.lambda_kl));
            } else {
                log(1, "KL 关闭：" + loaded_posterior.error());
                use_kl = false;
            }
        }

        // —— 数据集（私有 manifest 或官方 filelist.txt 二选一，装载口径见 official_dataset.hpp）——
        const std::string& dataset_location =
            official_filelist ? options.filelist_path : options.manifest_path;
        OfficialFilelist training_mute;
        if (!official_filelist) {
            auto rows = load_training_mute_rows(options.manifest_path);
            if (!rows) return std::unexpected(rows.error());
            training_mute = std::move(*rows);
        }
        const size_t main_count = official_filelist ? official_filelist->entries.size()
                                                   : sample_count(options.manifest_path);
        const size_t total = main_count + training_mute.entries.size();
        if (total == 0) {
            return std::unexpected("数据集为空：" + dataset_location);
        }
        size_t wanted = total;
        if (options.max_segments > 0) wanted = std::min(wanted, static_cast<size_t>(options.max_segments));
        if (on_progress) {
            TrainProgress progress;
            progress.stage = "加载数据集";
            on_progress(progress);
        }
        log(2, "数据集：" + dataset_location + "（" + std::to_string(wanted) + " / " +
                  std::to_string(total) + " 段）");
        auto sample_options = make_official_sample_options(static_cast<int>(sample_rate));
        sample_options.hubert_dim = model_version == "v1" ? 256 : 768;
        if (official_filelist) {
            log(2, std::format("官方数据集口径：0_gt_wavs {} Hz + 3_feature{} + {}（官方 train.py:428-441）",
                               sample_rate, sample_options.hubert_dim,
                               official_filelist->if_f0 ? "2a_f0/2b-f0nsf" : "无 f0"));
        }

        std::vector<rvc::train::Sample> raw_samples;
        std::vector<int64_t> bucket_lengths;
        raw_samples.reserve(wanted);
        for (size_t i = 0; i < wanted; ++i) {
            if (stop.stop_requested()) return std::unexpected("已取消");
            const auto* list = official_filelist ? &*official_filelist :
                               i >= main_count ? &training_mute : nullptr;
            const auto row = i >= main_count ? i - main_count : i;
            auto item = list
                            ? rvc::train::load_official_sample(*list, row, sample_options)
                            : rvc::train::load_sample(options.manifest_path, i);
            if (!item) {
                if (list == &training_mute) return std::unexpected("读取训练静音样本失败：" + item.error());
                log(1, "跳过第 " + std::to_string(i) + " 段：" + item.error());
                continue;
            }
            if (item->speaker_id < 0 || item->speaker_id >= speaker_rows)
                return std::unexpected(std::format("样本 speaker_id={} 超出 emb_g 行数 {}",
                                                   item->speaker_id, speaker_rows));
            if (group) {
                // The upstream filelist sampler estimates length from bytes on disk, including the WAV header.
                const auto length = list
                    ? static_cast<int64_t>(std::filesystem::file_size(rvc::core::utf8_path(list->entries[row].wav))) /
                        (3 * sample_options.mel_params.hop_length)
                    : item->spec.size(1);
                bucket_lengths.push_back(length);
            }
            raw_samples.push_back(std::move(*item));
        }
        if (raw_samples.empty()) return std::unexpected("没有可用训练段");
        if (requested_spk > 1) {
            std::vector<int64_t> per_speaker(static_cast<size_t>(speaker_rows), 0);
            for (const auto& sample : raw_samples) {
                ++per_speaker[static_cast<size_t>(sample.speaker_id)];
            }
            std::string distribution;
            for (size_t id = 0; id < per_speaker.size(); ++id) {
                if (per_speaker[id] == 0) {
                    continue;
                }
                if (!distribution.empty()) distribution += "、";
                distribution += std::format("{}={} 段", id, per_speaker[id]);
            }
            log(2, "多说话人样本分布（emb_g " + std::to_string(speaker_rows) + " 行）：" +
                       distribution);
            // 只对「数据集声明过的说话人」提示空样本；官方 110 行里未使用的行是正常的
            // （推理侧按数字 ID 滑条可用，但训练没有样本）。
            std::vector<int64_t> empty_declared;
            for (const auto& speaker : resolved_speakers) {
                if (speaker.id >= 0 && speaker.id < speaker_rows &&
                    per_speaker[static_cast<size_t>(speaker.id)] == 0) {
                    empty_declared.push_back(speaker.id);
                }
            }
            if (!empty_declared.empty()) {
                std::string empty;
                for (const int64_t id : empty_declared) {
                    if (!empty.empty()) empty += ", ";
                    empty += std::to_string(id);
                }
                log(1, "注意：以下说话人没有任何样本（其 emb_g 行只保留初始化值）：" + empty);
            }
        }
        if (use_kl && !raw_samples.front().has_audio) {
            log(1, "数据集没有存 48k 波形（旧格式），KL 关闭；请用新版 dataset 重建数据集");
            use_kl = false;
        }
        log(2, "已载入 " + std::to_string(raw_samples.size()) + " 段");

        // —— P1-8：GPU 数据缓存（官方 if_cache_data_in_gpu）——
        // 把每段的 hubert/spec/pitch/pitchf/f0/audio 一次性搬到 device；每 epoch 只 shuffle 索引，
        // 每 batch 从 device 切片（D2D），避免每步 H2D。缓存字节超过预算时回退 CPU 并告警。
        bool cache_data = options.cache_data_on_device;
        int64_t cached_bytes = 0;
        if (cache_data && !options.device.is_cuda()) {
            log(1, "GPU 数据缓存仅支持 CUDA，已回退 CPU（每 batch 再搬 device）");
            cache_data = false;
        }
        if (cache_data) {
            for (const auto& sample : raw_samples) {
                cached_bytes += sample_cache_bytes(sample);
            }
            const int64_t budget =
                static_cast<int64_t>(options.cache_data_max_mb) * 1024 * 1024;
            if (budget > 0 && cached_bytes > budget) {
                log(1, "GPU 数据缓存关闭：需要 " + std::to_string(bytes_to_mb(cached_bytes)) +
                          " MB > 预算 " + std::to_string(options.cache_data_max_mb) +
                          " MB（可用 cache_data_max_mb 调整）");
                cache_data = false;
                cached_bytes = 0;
            }
        }
        if (cache_data) {
            const auto cache_started = Clock::now();
            const auto move_to_device = [&](torch::Tensor& tensor) {
                if (tensor.defined() && tensor.numel() > 0) {
                    tensor = tensor.to(options.device);
                }
            };
            for (auto& sample : raw_samples) {
                move_to_device(sample.hubert);
                move_to_device(sample.spec);
                move_to_device(sample.pitch);
                move_to_device(sample.pitchf);
                move_to_device(sample.f0);
                move_to_device(sample.audio);
            }
            log(2, "GPU 数据缓存：已把 " + std::to_string(raw_samples.size()) + " 段 / " +
                      std::to_string(bytes_to_mb(cached_bytes)) + " MB 搬到 device（用时 " +
                      std::to_string(seconds_since(cache_started)) + "s；每 epoch 只搬一次）");
        }

        // —— 优化器 ——
        auto params = netg->parameters();
        if (posterior) {
            const auto posterior_params = posterior->parameters();
            params.insert(params.end(), posterior_params.begin(), posterior_params.end());
        }
        if (params.empty()) return std::unexpected("模型没有可训练参数");
        for (auto& p : params) p.requires_grad_(true);
        torch::optim::AdamW optimizer(params, torch::optim::AdamWOptions(options.learning_rate)
                                                  .betas(std::make_tuple(0.8, 0.99))
                                                  .eps(1e-9)
                                                  .weight_decay(options.weight_decay));

        // —— GAN：官方 train/train.py:71-82,221 按底模版本选判别器 ——
        //    v1 底模 → MultiPeriodDiscriminator（1×S + 6×P，periods 2/3/5/7/11/17 = 7 个子判别器）；
        //    v2 底模 → MultiPeriodDiscriminatorV2（1×S + 8×P，periods 2/3/5/7/11/17/23/37 = 9 个）。
        //    use_spectral_norm=False ⇒ 全部 weight_norm；判别器权重只在训练期用（D_*.pth 才落盘）。
        const bool use_v1_discriminator = (model_version == "v1");
        std::unique_ptr<GanDiscriminator> mpd;
        std::unique_ptr<torch::optim::AdamW> optimizer_d;
        bool use_gan = options.use_gan;
        if (use_gan) {
            if (!raw_samples.empty() && !raw_samples.front().has_audio) {
                log(1, "数据集没有存 48k 波形（旧格式），GAN 自动关闭；请用新版 dataset 重建数据集");
                use_gan = false;
            }
        }
        if (use_gan) {
            mpd = GanDiscriminator::create(options.device, use_v1_discriminator,
                                           /*use_spectral_norm=*/false);
            // R06：判别器底模是否加载取决于“能否恢复成对的 D 检查点”，推迟到下面的恢复块判断，
            // 避免历史非 GAN→GAN 时既宣称从随机开始又悄悄装了底模或旧 D。
            mpd->train_mode(true);
            optimizer_d = std::make_unique<torch::optim::AdamW>(
                mpd->parameters(), torch::optim::AdamWOptions(options.disc_lr)
                                        .betas(std::make_tuple(0.8, 0.99))
                                        .eps(1e-9));
            log(2, "GAN 已启用：MPD " + std::string(use_v1_discriminator ? "V1" : "V2") + "（" +
                      std::to_string(mpd->num_discriminators()) + " 个子判别器，weight_norm）· adv=" + std::to_string(options.lambda_adv)
                      + " fm=" + std::to_string(options.lambda_fm)
                      + " rms=" + std::to_string(options.lambda_rms)
                      + " warmup=" + std::to_string(options.gan_warmup_epochs) + " epoch"
                      + (use_kl ? (" · KL c_kl=" + std::to_string(options.lambda_kl)) : " · KL 关闭"));
        } else {
            log(2, "GAN 关闭：仅 mel L1 微调");
        }

        // —— 恢复判别器 + 两个 AdamW 优化器状态（P0-1，在对象创建后、训练循环前）——
        // R06：D 只与选中的 G 成对恢复；不匹配/损坏/缺失时绝不混用：优先使用成对选择给出的
        // 上一组完整对，没有可用对时在进入训练前明确报错。只有历史非 GAN→GAN（保存时未启用
        // GAN，或旧格式未记录且没有 D）才允许从判别器底模/随机初始化开始，并写清日志。
        const auto apply_discriminator_checkpoint =
            [&](const rvc::train::TrainCheckpoint& loaded_d,
                const std::filesystem::path& d_file) -> std::expected<void, std::string> {
                try {
                    mpd->load_state_dict(loaded_d.model, /*strict=*/true);
                } catch (const std::exception& error) {
                    return std::unexpected(std::string("从 D 检查点恢复判别器失败：") + error.what());
                }
                auto restored_d = rvc::train::restore_optimizer_state(*optimizer_d, loaded_d.optimizer);
                if (!restored_d) {
                    return std::unexpected("恢复 D 优化器状态失败：" + restored_d.error());
                }
                const int64_t restored_d_states = rvc::train::optimizer_state_count(*optimizer_d);
                log(restored_d_states > 0 ? 2 : 1,
                    "判别器/优化器已恢复：" + path_text(d_file) + "（state=" +
                        std::to_string(restored_d_states) + "，max step=" +
                        std::to_string(rvc::train::optimizer_max_step(*optimizer_d)) +
                        (restored_d_states > 0
                             ? "）"
                             : "；上次 GAN warmup 未执行判别器 step，按新优化器继续）"));
                return {};
            };
        if (use_gan) {
            bool need_discriminator_base = false;
            if (resume_d_path.has_value()) {
                auto loaded_d = rvc::train::load_train_checkpoint(*resume_d_path);
                if (!loaded_d) {
                    return std::unexpected("读取 D 检查点失败：" + loaded_d.error());
                }
                // 防御性复核：成对选择已校验索引/摘要，这里再确认 G/D 元数据一致才装入判别器。
                if (resume_checkpoint &&
                    (loaded_d->global_step != resume_checkpoint->global_step ||
                     loaded_d->iteration != resume_checkpoint->iteration ||
                     (!loaded_d->save_id.empty() && !resume_checkpoint->save_id.empty() &&
                      loaded_d->save_id != resume_checkpoint->save_id))) {
                    return std::unexpected("D 检查点与 G 检查点元数据不一致，拒绝混用：" +
                                           path_text(*resume_d_path));
                }
                auto applied = apply_discriminator_checkpoint(*loaded_d, *resume_d_path);
                if (!applied) return std::unexpected(applied.error());
            } else if (resume_checkpoint && resume_legacy_index_missing) {
                // 旧目录（无 train_pairs.txt）：沿用旧口径读取最新 D，但必须通过元数据一致性判定；
                // 不一致/损坏/要求 GAN 却缺 D 时拒绝混用，不得静默随机初始化判别器。
                rvc::train::CheckpointPairMeta meta;
                meta.generator_loadable = true;
                meta.g_gan_enabled = resume_checkpoint->gan_enabled;
                meta.g_global_step = resume_checkpoint->global_step;
                meta.g_iteration = resume_checkpoint->iteration;
                meta.g_save_id = resume_checkpoint->save_id;
                std::optional<rvc::train::TrainCheckpoint> loaded_d;
                std::optional<std::filesystem::path> d_file;
                auto latest_d = rvc::train::find_latest_train_checkpoint(checkpoint_dir, "D");
                if (!latest_d) {
                    return std::unexpected("查找 D 检查点失败：" + latest_d.error());
                }
                if (*latest_d) {
                    meta.discriminator_present = true;
                    auto candidate = rvc::train::load_train_checkpoint(**latest_d);
                    if (candidate) {
                        meta.discriminator_loadable = true;
                        meta.d_global_step = candidate->global_step;
                        meta.d_iteration = candidate->iteration;
                        meta.d_save_id = candidate->save_id;
                    }
                    const auto verdict = rvc::train::judge_checkpoint_pair(meta);
                    if (verdict == rvc::train::LegacyPairVerdict::MatchedPair) {
                        loaded_d = std::move(*candidate);
                        d_file = **latest_d;
                    } else if (verdict == rvc::train::LegacyPairVerdict::DiscriminatorCorrupt) {
                        return std::unexpected("D 检查点损坏，拒绝与 G 检查点混用：" + path_text(**latest_d));
                    } else if (verdict == rvc::train::LegacyPairVerdict::MetadataMismatch) {
                        return std::unexpected(
                            "最新 G 与最新 D 检查点元数据不一致（可能为新 G 配旧 D），拒绝混用：" +
                            path_text(*resume_g_path) + " 与 " + path_text(**latest_d));
                    } else {
                        return std::unexpected("D 检查点不足以保证成对恢复（G 检查点记录保存时启用了 GAN 但缺少 D）：" +
                                               path_text(*resume_g_path));
                    }
                } else {
                    const auto verdict = rvc::train::judge_checkpoint_pair(meta);
                    if (verdict == rvc::train::LegacyPairVerdict::LegacyNonGan) {
                        need_discriminator_base = true;
                        log(1, "D 检查点缺失且该 G 未记录启用 GAN（历史非 GAN 转 GAN）：判别器将" +
                                   std::string(options.discriminator_base.empty() ? "从随机初始化开始"
                                                                                  : "从判别器底模开始") +
                                   "，不混用任何旧 D 检查点");
                    } else {
                        return std::unexpected("D 检查点缺失，但 G 检查点记录保存时启用了 GAN，拒绝从随机判别器继续：" +
                                               path_text(*resume_g_path));
                    }
                }
                if (loaded_d && d_file) {
                    auto applied = apply_discriminator_checkpoint(*loaded_d, *d_file);
                    if (!applied) return std::unexpected(applied.error());
                }
            } else if (resume_checkpoint) {
                // 成对选择明确给出 LegacyNonGan（新格式 gan_enabled=false）：只恢复 G；判别器从
                // 随机初始化/判别器底模开始，不混用任何旧 D 检查点。
                need_discriminator_base = true;
                log(1, "D 检查点未恢复：最新 G 检查点为未启用 GAN 的历史检查点（save_id=" +
                           resume_checkpoint->save_id + "）：判别器将" +
                           std::string(options.discriminator_base.empty() ? "从随机初始化开始"
                                                                          : "从判别器底模开始") +
                           "，不混用任何旧 D 检查点（历史非 GAN 转 GAN）");
            } else {
                need_discriminator_base = true;   // 从头训练
            }
            if (need_discriminator_base && !options.discriminator_base.empty()) {
                auto initial_d = rvc::train::load_pretrained_training_model(rvc::core::utf8_path(options.discriminator_base));
                if (!initial_d) return std::unexpected("读取判别器底模失败：" + initial_d.error());
                mpd->load_state_dict(*initial_d, /*strict=*/false);
                log(2, "已加载判别器底模：" + options.discriminator_base);
            }
        }
        if (resume_checkpoint) {
            auto restored_g =
                rvc::train::restore_optimizer_state(optimizer, resume_checkpoint->optimizer);
            if (!restored_g) {
                return std::unexpected("恢复 G 优化器状态失败：" + restored_g.error());
            }
            const int64_t restored_g_states = rvc::train::optimizer_state_count(optimizer);
            log(restored_g_states > 0 ? 2 : 1,
                "生成器优化器已恢复：state=" + std::to_string(restored_g_states) +
                    "，max step=" + std::to_string(rvc::train::optimizer_max_step(optimizer)) +
                    (restored_g_states > 0 ? "" : "；检查点无优化器状态，按新优化器继续"));
            // AMP GradScaler 状态来自 G 检查点 cpp_meta.amp_state（D/G 共用 scaler，只随 G
            // 持久化）；模型/优化器恢复完成后、训练循环前应用。旧检查点/上次未启用 AMP →
            // 没有该字段，保持本次构造时的 init_scale；本次未启用 AMP → 忽略已保存状态。
            auto amp_plan = rvc::train::resolve_amp_scaler_restore(
                resume_checkpoint->amp_state, use_amp, scaler.growth_interval());
            if (!amp_plan) {
                // 仅 AMP 开启且已保存状态非法时返回错误；不静默回退 init_scale。
                return std::unexpected("恢复 AMP GradScaler 状态失败：" + amp_plan.error());
            }
            if (*amp_plan) {
                auto restored_amp = scaler.restore(**amp_plan);
                if (!restored_amp) {
                    return std::unexpected("恢复 AMP GradScaler 状态失败：" + restored_amp.error());
                }
                log(2, "AMP GradScaler 已恢复：scale=" + std::to_string(scaler.scale()) +
                           "，growth_tracker=" + std::to_string(scaler.state().growth_tracker) +
                           "，skipped_steps=" + std::to_string(scaler.skipped_steps()));
            } else if (resume_checkpoint->amp_state) {
                log(2, "检查点含 AMP GradScaler 状态，但本次未启用 AMP，已忽略（按 fp32 继续）");
            } else if (use_amp) {
                log(2, "检查点不含 AMP GradScaler 状态（旧检查点或上次未启用 AMP），按初始 scale=" +
                           std::to_string(scaler.scale()) + " 继续");
            }
        }

        std::optional<detail::BucketSampler> sampler;
        int batch_size = std::max(1, options.batch_size);
        if (group) {
            if (group->size() > static_cast<size_t>(std::numeric_limits<int>::max()/batch_size))
                throw std::invalid_argument("DDP batch_size 超出范围");
            // BucketSampler takes the per-rank batch size and multiplies by
            // ranks internally for global padding/steps. Passing an already
            // multiplied value would amplify each rank again (B*N instead of B).
            sampler.emplace(bucket_lengths, group->size(), static_cast<size_t>(batch_size));
            group->finish_init();
            group->exchange(rank, params, false);
            if (mpd) group->exchange(rank, mpd->parameters(), false);
        }
        const int steps_per_epoch = sampler ? static_cast<int>(sampler->steps())
            : static_cast<int>((raw_samples.size()+batch_size-1)/batch_size);
        const int epochs = options.epochs;
        const int start_epoch = static_cast<int>(resume_epoch) + 1;
        const int64_t resumed_global_step =
            resume_epoch > 0 ? resume_epoch * static_cast<int64_t>(steps_per_epoch) : 0;
        if (resume_checkpoint && resume_checkpoint->global_step > 0 &&
            resume_checkpoint->global_step != resumed_global_step) {
            log(1, "注意：检查点 global_step=" + std::to_string(resume_checkpoint->global_step) +
                      "，按当前数据集换算应为 " + std::to_string(resumed_global_step) +
                      "（数据集大小变化？按当前 steps_per_epoch 继续）");
        }
        if (start_epoch > epochs) {
            // R07：本次没有执行任何训练步，也就没有新增有效参数更新；不能声称“训练完成并发布
            // 可交付权重”。out_path 留空，由外层给出明确的“无新增有效更新/未发布模型”结果。
            log(1, "检查点已到 epoch " + std::to_string(resume_epoch) + "，目标 epochs=" +
                      std::to_string(epochs) + "，本次未执行任何训练步（新增有效更新 0）：不发布可交付模型");
            TrainSummary summary;
            summary.out_path.clear();
            summary.epochs_done = start_epoch - 1;
            summary.steps_done = 0;
            summary.resumed_from_epoch = static_cast<int>(resume_epoch);
            summary.checkpoint_dir = enable_checkpoint ? path_text(checkpoint_dir) : std::string();
            summary.amp_enabled = use_amp;
            summary.amp_skipped_steps = scaler.skipped_steps();
            summary.generator_steps_applied = 0;
            summary.amp_reason = amp_decision.reason;
            summary.speaker_rows = static_cast<int>(speaker_rows);
            summary.multispeaker = multispeaker;
            summary.dataset_source = dataset_source;
            summary.seconds = seconds_since(started);
            return summary;
        }
        log(2, "开始训练：epoch " + std::to_string(start_epoch) + ".." + std::to_string(epochs)
                  + "（目标共 " + std::to_string(epochs) + " epochs）× "
                  + std::to_string(steps_per_epoch) + " steps，batch="
                  + std::to_string(batch_size) + "，lr=" + std::to_string(options.learning_rate));

        std::mt19937 rng(static_cast<uint32_t>(options.seed));
        TrainSummary summary;
        summary.out_path = options.output_model;
        summary.resumed_from_epoch = static_cast<int>(resume_epoch);
        summary.checkpoint_dir = enable_checkpoint ? path_text(checkpoint_dir) : std::string();
        summary.amp_enabled = use_amp;
        summary.amp_reason = amp_decision.reason;
        summary.speaker_rows = static_cast<int>(speaker_rows);
        summary.multispeaker = multispeaker;
        summary.dataset_source = dataset_source;
        summary.cached_data_mb =
            cache_data ? static_cast<int64_t>(bytes_to_mb(cached_bytes)) : 0;
        int64_t generator_steps_applied = 0;
        int64_t discriminator_steps_applied = 0;
        // R07：本次运行因非有限梯度被 GradScaler 跳过的 generator 更新次数（不含恢复自检查点的旧计数）。
        int64_t run_skipped_updates = 0;
        // 连续被 GradScaler 跳过的 generator step 数；>=5 且尚未成功 step 时警告一次
        // （极短训练可能全部被跳过；用 amp_init_scale 降低初始 scale 可缓解）。
        int64_t consecutive_amp_skips = 0;
        bool amp_short_training_warned = false;
        const auto note_amp_generator_step = [&](bool found_inf) {
            if (!use_amp) {
                return;
            }
            if (!found_inf) {
                consecutive_amp_skips = 0;
                return;
            }
            ++consecutive_amp_skips;
            ++run_skipped_updates;
            if (!amp_short_training_warned && consecutive_amp_skips >= 5 &&
                generator_steps_applied == 0) {
                log(1, "AMP：GradScaler 已连续跳过 " + std::to_string(consecutive_amp_skips) +
                           " 个 generator step（当前 scale=" + std::to_string(scaler.scale()) +
                           "）。极短训练可能全部被 GradScaler 跳过（<~8 step），建议 >=10-12 step，"
                           "或通过 TrainOptions.amp_init_scale 降低初始 scale（如 512）");
                amp_short_training_warned = true;
            }
        };

        // —— 保存工具（P0-1）：savee 推理模型 + 官方格式 G_/D_ 训练检查点 ——
        const int save_every = std::max(1, options.save_every);
        const int save_every_checkpoint =
            options.save_every_epoch > 0 ? options.save_every_epoch : save_every;

        int global_step = static_cast<int>(resumed_global_step);
        float epoch_loss_sum = 0.0F;
        float epoch_mel_sum = 0.0F;
        int epoch_loss_count = 0;
        int steps_done = 0;
        std::optional<TensorBoardEvents> tensorboard;
        if (rank == 0 && options.log_interval > 0) {
            auto directory = options.tensorboard_dir.empty() ? checkpoint_dir
                : rvc::core::utf8_path(options.tensorboard_dir);
            if (directory.empty()) {
                directory = rvc::core::utf8_path(options.output_model);
                directory.replace_extension(".tensorboard");
            }
            try {
                tensorboard.emplace(directory);
                log(2, "TensorBoard 事件目录：" + path_text(directory));
            } catch (const std::exception& error) {
                log(1, "无法创建 TensorBoard 事件文件：" + std::string(error.what()));
            }
        }

        // 训练态模型权重（net_g + 训练后的 enc_q）：savee 导出与 G 检查点共用。
        auto build_model_state = [&]() {
            std::unordered_map<std::string, torch::Tensor> weight = netg->state_dict();
            if (posterior) {
                // 用**训练后的** enc_q 覆盖底模里的原始 enc_q（深拷贝/在 CPU 上落盘由 writer 负责），
                // 这样产物既是推理模型，也可作为下一轮 KL 训练的底模。
                for (const auto& [name, tensor] : posterior->state_dict()) {
                    weight["enc_q." + name] = tensor;
                }
            }
            return weight;
        };

        const auto write_savee = [&](const std::filesystem::path& path, int epoch_done) {
            return export_savee(path, build_model_state(), *base, sample_rate, if_f0, model_version,
                                options.base_model, epoch_done, epochs, requested_spk, resolved_speakers);
        };

        static std::atomic<std::uint64_t> save_counter{0};
        // R06：同一次保存的 G/D 共用 save_id（epoch + 单调时钟 + 进程内序号），写入两侧 cpp_meta
        // 与 train_pairs.txt，恢复时据此确认两文件来自同一次保存。
        const auto make_save_id = [&](int epoch_done) {
            const auto ticks = static_cast<std::uint64_t>(Clock::now().time_since_epoch().count());
            return std::format("e{}-{:x}-{}", epoch_done, ticks, ++save_counter);
        };
        auto write_train_checkpoint = [&](const std::string& prefix,
                                          std::unordered_map<std::string, torch::Tensor> model,
                                          torch::optim::Optimizer& optimizer_ref,
                                          int epoch_done,
                                          const std::string& save_id)
            -> std::expected<std::filesystem::path, std::string> {
            TrainCheckpoint checkpoint;
            checkpoint.model = std::move(model);
            checkpoint.iteration = epoch_done;
            checkpoint.global_step = global_step;
            checkpoint.learning_rate = options.learning_rate;   // 官方字段：基础 lr
            checkpoint.optimizer = rvc::train::optimizer_state_value(optimizer_ref);
            // D/G 共用同一个 scaler，但只随 G 检查点持久化；AMP 关闭时不写该可选扩展。
            if (prefix == "G" && use_amp) {
                checkpoint.amp_state = scaler.state();
            }
            TrainCheckpointMeta meta;
            meta.kind = prefix;
            meta.global_step = global_step;
            meta.epochs = epochs;
            meta.save_every_epoch = save_every_checkpoint;
            meta.if_latest = options.if_latest;
            meta.save_id = save_id;
            meta.gan_enabled = use_gan;
            const auto path = rvc::train::train_checkpoint_path(checkpoint_dir, prefix, global_step,
                                                                options.if_latest);
            auto saved = rvc::train::save_train_checkpoint(path, checkpoint, meta);
            if (!saved) {
                return std::unexpected(saved.error());
            }
            log(2, "已保存检查点（epoch " + std::to_string(epoch_done) + "，global_step=" +
                      std::to_string(global_step) + "，save_id=" + save_id + "）：" + path_text(path));
            return path;
        };

        for (int epoch = start_epoch; epoch <= epochs; ++epoch) {
            if (stop.stop_requested()) return std::unexpected("已取消");
            // 每 epoch 按 (seed, epoch) 重置 RNG：续训与不中断训练的随机序列一致（见 trainer.hpp）。
            if (group) {
                auto seed = epoch_rng_seed(options.seed, epoch) + rank;
                auto generator = at::globalContext().defaultGenerator(options.device);
                std::lock_guard lock(generator.mutex());
                generator.set_current_seed(seed);
                rng.seed(static_cast<uint32_t>(seed ^ (seed >> 32)));
            } else seed_epoch_rng(options.seed, epoch, rng);
            // 官方 ExponentialLR：每 epoch 对 G/D 学习率乘以 lr_decay
            const double epoch_scale = voc::compute::decay_factor(options.lr_decay, epoch - 1);
            const double epoch_lr = options.learning_rate * epoch_scale;
            const double epoch_disc_lr = options.disc_lr * epoch_scale;
            for (auto& group : optimizer.param_groups()) group.options().set_lr(epoch_lr);
            if (optimizer_d) {
                for (auto& group : optimizer_d->param_groups()) group.options().set_lr(epoch_disc_lr);
            }
            const bool gan_this_epoch = use_gan && epoch > options.gan_warmup_epochs;
            log(3, "epoch " + std::to_string(epoch) + " lr=" + std::to_string(epoch_lr)
                      + " disc_lr=" + std::to_string(epoch_disc_lr));
            std::vector<size_t> order(raw_samples.size());
            if (sampler) order = sampler->order(rank, epoch);
            else {
                std::iota(order.begin(), order.end(), 0);
                std::shuffle(order.begin(), order.end(), rng);
            }
            epoch_loss_sum = 0.0F;
            epoch_mel_sum = 0.0F;
            epoch_loss_count = 0;

            const auto submit = [&](voc::compute::Batch request) -> voc::compute::Metrics {
                const int step = static_cast<int>(request.index + 1);
                const size_t begin = static_cast<size_t>((step - 1) * batch_size);
                const size_t end = std::min(order.size(), begin + static_cast<size_t>(batch_size));
                const int64_t batch = static_cast<int64_t>(end - begin);
                if (batch <= 0) return {.failed = true};

                // RVC 训练是按官方 train.segment_size 随机裁剪短窗（48k v2=17280 样本=36 帧，
                // 32k=12800=40 帧、40k=12800=32 帧、48k v1=11520=24 帧），不是整段 5~10s；
                // 否则 dec 的中间激活显存/耗时都不可接受。
                std::vector<std::pair<int64_t, int64_t>> crops(batch);   // (start100, len100)
                int64_t max_t50 = 0;
                int64_t max_t100 = 0;
                int64_t channels = 0;
                for (int64_t b = 0; b < batch; ++b) {
                    const auto& sample = raw_samples[order[begin + static_cast<size_t>(b)]];
                    const int64_t t100 = sample.spec.size(1);
                    int64_t len = std::min<int64_t>(segment_frames, t100);
                    if (len % 2 != 0) --len;
                    if (len < 2) len = 2;
                    const int64_t max_start = std::max<int64_t>(0, t100 - len);
                    std::uniform_int_distribution<int64_t> dist(0, max_start / 2);
                    const int64_t start = dist(rng) * 2;
                    crops[static_cast<size_t>(b)] = {start, len};
                    max_t50 = std::max(max_t50, len / 2);
                    max_t100 = std::max(max_t100, len);
                    channels = sample.hubert.size(1);
                }
                // GPU 数据缓存开启时，batch 张量直接在 device 上创建并从 device 样本切片拷贝；
                // 否则保持旧路径（CPU 组 batch → 一次性 .to(device)）。
                const auto batch_device = cache_data ? options.device : torch::kCPU;
                const auto float_batch =
                    torch::TensorOptions().dtype(torch::kFloat32).device(batch_device);
                const auto long_batch =
                    torch::TensorOptions().dtype(torch::kInt64).device(batch_device);
                auto phone = torch::zeros({batch, max_t50, channels}, float_batch);
                auto lengths = torch::zeros({batch}, long_batch);
                auto pitch = torch::zeros({batch, max_t100}, long_batch);
                auto pitchf = torch::zeros({batch, max_t100}, float_batch);
                auto spec = torch::zeros({batch, mel_params.n_mels, max_t100}, float_batch);
                auto valid_mask = torch::zeros({batch, 1, max_t100}, float_batch);
                auto real_audio = torch::zeros({batch, 1, max_t100 * hop_length}, float_batch);
                auto spec_lengths = torch::zeros({batch}, long_batch);
                for (int64_t b = 0; b < batch; ++b) {
                    const auto& sample = raw_samples[order[begin + static_cast<size_t>(b)]];
                    const auto [start, len] = crops[static_cast<size_t>(b)];
                    const int64_t h50 = len / 2;
                    phone[b].narrow(0, 0, h50).copy_(sample.hubert.narrow(0, start / 2, h50));
                    lengths[b] = h50;
                    valid_mask[b].narrow(1, 0, len).fill_(1.0F);
                    spec_lengths[b] = len;
                    if (if_f0 != 0 && sample.pitch.numel() > 0) {
                        pitch[b].narrow(0, 0, len).copy_(sample.pitch.narrow(0, start, len));
                        pitchf[b].narrow(0, 0, len).copy_(sample.pitchf.narrow(0, start, len));
                    }
                    spec[b].narrow(1, 0, len).copy_(sample.spec.narrow(1, start, len));
                    if ((use_gan || use_kl) && sample.has_audio) {
                        const int64_t audio_start = start * hop_length;
                        const int64_t audio_len = len * hop_length;
                        if (audio_start >= 0 && audio_start + audio_len <= sample.audio.numel()) {
                            real_audio[b][0].narrow(0, 0, audio_len).copy_(
                                sample.audio.narrow(0, audio_start, audio_len));
                        }
                    }
                }
                phone = phone.to(options.device);
                lengths = lengths.to(options.device);
                pitch = pitch.to(options.device);
                pitchf = pitchf.to(options.device);
                spec = spec.to(options.device);
                valid_mask = valid_mask.to(options.device);
                real_audio = real_audio.to(options.device);
                spec_lengths = spec_lengths.to(options.device);
                // 多说话人：按 batch 内样本的 speaker_id 构造 sid（单说话人全 0，与旧行为一致）。
                auto sid = torch::zeros({batch}, long_batch);
                for (int64_t b = 0; b < batch; ++b) {
                    sid[b] = raw_samples[order[begin + static_cast<size_t>(b)]].speaker_id;
                }
                sid = sid.to(options.device);

                float disc_value = 0.0F;
                float adv_value = 0.0F;
                float fm_value = 0.0F;
                float kl_value = 0.0F;
                float hf_value = 0.0F;
                torch::Tensor loss;
                float mel_loss = 0.0F;
                // 梯度 norm（官方 commons.clip_grad_value_(params, None) 只统计不裁剪；P1-4）
                double grad_norm_g = 0.0;
                double grad_norm_d = 0.0;
                const bool log_summary = tensorboard && global_step % options.log_interval == 0;
                DiscriminatorLoss discriminator_summary;
                std::vector<torch::Tensor> generator_summary;

                // —— 生成器前向：官方 RVC 训练流程（train/train.py）——
                //   z, m_q, logs_q, y_mask = enc_q(线性幅度谱)
                //   m_p, logs_p          = enc_p(phone, pitch)
                //   z_p                  = flow(z)            （正方向）
                //   o                    = dec(z, pitchf)     （dec 吃后验 z，非推理式 flow_reverse）
                //   KL                   = kl_loss(z_p, logs_q, m_p, logs_p, y_mask)
                // 底模没有 enc_q（或数据集没有 48k 波形）时退回推理式前向，仅 mel L1。
                torch::Tensor decoded;
                torch::Tensor decoded_mel;
                torch::Tensor kl_term = torch::zeros({}, options.device);
                // KL 的中间量：官方在 autocast 内的 net_g forward 里拿到这些张量，但 kl_loss 在
                // autocast(enabled=False) 区里算（train.py:513-521），这里同样延后到 fp32 区。
                torch::Tensor kl_z_p, kl_logs_q, kl_m_p, kl_logs_p, kl_y_mask;
                const bool official_forward = use_kl && posterior;
                {
                    // 官方 train.py:456-472：net_g 前向在 autocast(enabled=hps.train.fp16_run) 内。
                    AutocastGuard autocast(use_amp);
                    if (official_forward) {
                        const auto g = netg->speaker_embedding(sid);
                        // enc_q 的输入是线性幅度谱，n_fft/win 必须跟随底模（32k: spec_channels=513 → n_fft=1024；
                        // 48k: 1025 → 2048），不能写死 2048。
                        const int64_t kl_n_fft = 2 * (posterior->in_channels() - 1);
                        const auto linear = linear_spectrogram(real_audio.squeeze(1), kl_n_fft, hop_length, kl_n_fft);
                        auto prior = netg->prior(phone, lengths, pitch);
                        auto post = posterior->forward(linear, spec_lengths, g);
                        kl_z_p = netg->flow_forward(post.z, post.y_mask, g);
                        decoded = netg->dec(post.z, pitchf, g).squeeze(1);   // [B, T100*hop]
                        kl_logs_q = post.logs_q;
                        kl_m_p = prior.m_p;
                        kl_logs_p = prior.logs_p;
                        kl_y_mask = post.y_mask;
                    } else {
                        auto output = netg->forward(phone, lengths, pitch, pitchf, sid);
                        decoded = output.audio.squeeze(1);   // [B, T100*hop]
                    }
                }
                // 官方随后在 autocast(enabled=False) 区计算 KL / mel / 各类损失（全部 fp32）。
                const torch::Tensor decoded_float = decoded.to(torch::kFloat32);
                {
                    AutocastGuard no_autocast(false);
                    if (official_forward) {
                        kl_term =
                            kl_loss(kl_z_p, kl_logs_q, kl_m_p, kl_logs_p, kl_y_mask);
                        kl_value = kl_term.item<float>();
                    }
                    // 官方 train/train.py:485-494：y_hat_mel = mel_spectrogram_torch(y_hat.float(), ..., center=False)。
                    // y_hat 长度 = max_t100 × hop_length，官方 mel 帧数恰为 max_t100（无半帧偏移/+1 帧）；
                    // 帧数不符说明底模 upsample_rates 乘积 != hop_length（底模/采样率不匹配），直接报错。
                    decoded_mel =
                        log_mel_spectrogram(decoded_float, mel_params, /*center=*/false);
                }
                TORCH_CHECK(decoded_mel.size(2) == max_t100,
                            "y_hat_mel 帧数 ", decoded_mel.size(2), " != spec 帧数 ", max_t100,
                            "（底模 upsample_rates 乘积应等于 hop_length=", hop_length,
                            "，请检查底模与采样率是否匹配）");
                const auto valid_frames = valid_mask.sum().clamp_min(1.0);
                // 官方 train/train.py:517 的 loss_mel = F.l1_loss(y_mel, y_hat_mel)，即对
                // B × n_mels × T 全部元素取平均。mask [B,1,T] 会广播到 n_mels，分母必须乘
                // n_mels（P0-3 修正：原来只除以有效帧数，等于把 mel L1 放大了 n_mels 倍；
                // 32k/40k 的 n_mels 变成 80/125 后各采样率 loss 尺度还会不一致）。
                const auto valid_elements =
                    valid_frames * static_cast<double>(mel_params.n_mels);
                const auto mel_l1 = ((decoded_mel - spec).abs() * valid_mask).sum() / valid_elements;
                mel_loss = mel_l1.item<float>();
                auto gen_base_loss = mel_l1 * options.lambda_mel + kl_term * options.lambda_kl;
                // 高频蒸馏：student 的高频 mel 向冻结底模(teacher)对齐
                torch::Tensor hf_term = torch::zeros({}, options.device);
                if (teacher && hf_mel_mask.defined()) {
                    torch::NoGradGuard guard;
                    torch::Tensor t_audio;
                    {
                        AutocastGuard autocast(use_amp);
                        auto t_out = teacher->forward(phone, lengths, pitch, pitchf, sid);
                        t_audio = t_out.audio.squeeze(1).to(torch::kFloat32);
                    }
                    torch::Tensor t_mel;
                    {
                        AutocastGuard no_autocast(false);
                        t_mel = log_mel_spectrogram(t_audio, mel_params, /*center=*/false);
                    }
                    if (t_mel.size(2) > max_t100) t_mel = t_mel.narrow(2, 0, max_t100);
                    const int64_t hf_frames = std::min<int64_t>(t_mel.size(2), decoded_mel.size(2));
                    if (hf_frames > 0) {
                        auto diff = (decoded_mel.narrow(2, 0, hf_frames) - t_mel.narrow(2, 0, hf_frames)).abs();
                        hf_term = (diff * hf_mel_mask * valid_mask.narrow(2, 0, hf_frames)).sum()
                                  / (hf_mel_mask.sum() * valid_frames);
                        hf_value = hf_term.item<float>();
                    }
                }
                if (options.lambda_hf > 0.0F && hf_term.numel() > 0) {
                    gen_base_loss = gen_base_loss + hf_term * options.lambda_hf;
                }
                if (use_gan || use_kl) {
                    auto rms_target = torch::sqrt((real_audio * real_audio).mean());
                    auto rms_gen = torch::sqrt((decoded_float * decoded_float).mean());
                    auto rms_loss = torch::abs(rms_gen - rms_target);
                    gen_base_loss = gen_base_loss + rms_loss * options.lambda_rms;
                }

                if (request.update == voc::compute::Update::DiscriminatorThenGenerator) {
                    // —— 1) 判别器一步：real = 目标波形，fake = 生成波形（detach）——
                    // 官方 train.py:501-511：net_d 前向在 autocast 内，discriminator_loss 在
                    // autocast(enabled=False) 区算；backward 用 scaler.scale(loss)。
                    DiscriminatorOutput real_out;
                    DiscriminatorOutput fake_out_detached;
                    {
                        AutocastGuard autocast(use_amp);
                        real_out = mpd->forward(real_audio);
                        fake_out_detached = mpd->forward(decoded.detach().unsqueeze(1));
                    }
                    torch::Tensor d_loss;
                    {
                        AutocastGuard no_autocast(false);
                        auto result = discriminator_loss(real_out, fake_out_detached);
                        d_loss = result.loss;
                        if (log_summary) discriminator_summary = std::move(result);
                    }
                    optimizer_d->zero_grad();
                    scaler.scale_loss(d_loss).backward();
                    if (group) group->exchange(rank, mpd->parameters(), true);
                    const bool d_found_inf = scaler.unscale_grads(mpd->parameters());
                    grad_norm_d = total_grad_norm(mpd->parameters());
                    if (options.grad_clip > 0.0) {
                        torch::nn::utils::clip_grad_norm_(mpd->parameters(), options.grad_clip);
                    }
                    if (!d_found_inf) {
                        optimizer_d->step();
                        ++discriminator_steps_applied;
                    } else {
                        optimizer_d->zero_grad();
                    }
                    disc_value = d_loss.item<float>();

                    // —— 2) 生成器一步：mel L1+KL+RMS + 对抗 + 特征匹配 ——
                    // 官方 train.py:513-527：net_d 前向在 autocast 内，fm/gen loss 在 fp32 区；
                    // unscale 后统计 grad norm、step，最后 scaler.update()（D/G 共用一个 scaler）。
                    DiscriminatorOutput real_g;
                    DiscriminatorOutput fake_g;
                    {
                        AutocastGuard autocast(use_amp);
                        real_g = mpd->forward(real_audio);
                        fake_g = mpd->forward(decoded.unsqueeze(1));
                    }
                    torch::Tensor fm_loss;
                    torch::Tensor adv_loss;
                    {
                        AutocastGuard no_autocast(false);
                        fm_loss = feature_loss(real_g, fake_g);
                        auto result = generator_loss(fake_g);
                        adv_loss = result.loss;
                        if (log_summary) generator_summary = std::move(result.values);
                    }
                    fm_value = fm_loss.item<float>();
                    adv_value = adv_loss.item<float>();
                    loss = gen_base_loss + adv_loss * options.lambda_adv +
                           fm_loss * options.lambda_fm;
                    optimizer.zero_grad();
                    scaler.scale_loss(loss).backward();
                    if (group) group->exchange(rank, params, true);
                    const bool g_found_inf = scaler.unscale_grads(params);
                    grad_norm_g = total_grad_norm(params);
                    if (options.grad_clip > 0.0) {
                        torch::nn::utils::clip_grad_norm_(params, options.grad_clip);
                    }
                    note_amp_generator_step(g_found_inf);
                    if (!g_found_inf) {
                        optimizer.step();
                        ++generator_steps_applied;
                    } else {
                        optimizer.zero_grad();
                    }
                    scaler.update(d_found_inf || g_found_inf);
                } else {
                    loss = gen_base_loss;
                    optimizer.zero_grad();
                    scaler.scale_loss(loss).backward();
                    if (group) group->exchange(rank, params, true);
                    const bool g_found_inf = scaler.unscale_grads(params);
                    grad_norm_g = total_grad_norm(params);
                    if (options.grad_clip > 0.0) {
                        torch::nn::utils::clip_grad_norm_(params, options.grad_clip);
                    }
                    note_amp_generator_step(g_found_inf);
                    if (!g_found_inf) {
                        optimizer.step();
                        ++generator_steps_applied;
                    } else {
                        optimizer.zero_grad();
                    }
                    scaler.update(g_found_inf);
                }

                const float loss_value = loss.item<float>();
                epoch_loss_sum += loss_value;
                epoch_mel_sum += mel_loss;
                ++epoch_loss_count;
                ++global_step;
                ++steps_done;
                const bool preview_needed = on_progress && options.mel_preview_interval > 0 &&
                    (steps_done == 1 || global_step % options.mel_preview_interval == 0 ||
                    (epoch == epochs && step == steps_per_epoch));
                std::shared_ptr<TrainMelPreview> images;
                if (log_summary || preview_needed) {
                    images = std::make_shared<TrainMelPreview>();
                    images->step = global_step;
                    const auto valid_length = crops.front().second;
                    images->reference = spectrum_preview(spec[0].narrow(1, 0, valid_length));
                    images->generated = spectrum_preview(decoded_mel[0].narrow(1, 0, valid_length));
                    images->full_reference = spectrum_preview(raw_samples[order[begin]].spec);
                }
                if (log_summary) {
                    std::vector<TrainingScalar> scalars{
                        {"loss/g/total", loss_value}, {"loss/d/total", disc_value}, {"learning_rate", epoch_lr},
                        {"grad_norm_d", grad_norm_d}, {"grad_norm_g", grad_norm_g}, {"loss/g/fm", fm_value},
                        {"loss/g/mel", std::min(mel_loss * options.lambda_mel, 75.0F)},
                        {"loss/g/kl", std::min(kl_value * options.lambda_kl, 9.0F)}};
                    for (std::size_t i = 0; i < generator_summary.size(); ++i)
                        scalars.push_back({"loss/g/" + std::to_string(i), generator_summary[i].item<double>()});
                    for (std::size_t i = 0; i < discriminator_summary.real.size(); ++i) {
                        scalars.push_back({"loss/d_r/" + std::to_string(i), discriminator_summary.real[i]});
                        scalars.push_back({"loss/d_g/" + std::to_string(i), discriminator_summary.fake[i]});
                    }
                    try {
                        tensorboard->write(global_step - 1, scalars, *images);
                    } catch (const std::exception& error) {
                        log(1, "TensorBoard 写入失败：" + std::string(error.what()));
                        tensorboard.reset();
                    }
                }
                const float fraction = (static_cast<float>(step - 1) + (epoch - 1) * steps_per_epoch)
                                       / static_cast<float>(std::max(1, epochs * steps_per_epoch));
                if (on_progress) {
                    TrainProgress progress;
                    progress.epoch = epoch;
                    progress.epochs = epochs;
                    progress.step = step;
                    progress.steps = steps_per_epoch;
                    progress.loss = loss_value;
                    progress.mel_loss = mel_loss;
                    progress.global_step = global_step;
                    progress.epoch_loss = epoch_loss_sum / static_cast<float>(std::max(1, epoch_loss_count));
                    progress.fraction = fraction;
                    progress.stage = "训练";
                    if (preview_needed) progress.preview = std::move(images);
                    on_progress(progress);
                }
                if (step % 10 == 0 || step == steps_per_epoch) {
                    log(3, "epoch " + std::to_string(epoch) + "/" + std::to_string(epochs) + " step "
                              + std::to_string(step) + "/" + std::to_string(steps_per_epoch)
                              + " loss=" + std::to_string(loss_value) + " mel=" + std::to_string(mel_loss)
                              + " grad_norm_g=" + std::to_string(grad_norm_g)
                              + (use_gan ? (" grad_norm_d=" + std::to_string(grad_norm_d)) : "")
                              + (options.grad_clip > 0.0
                                     ? (" clip=" + std::to_string(options.grad_clip))
                                     : std::string(" clip=off(官方:只统计不裁剪)"))
                              + (use_gan ? (" d=" + std::to_string(disc_value) + " adv=" + std::to_string(adv_value)
                                           + " fm=" + std::to_string(fm_value))
                                         : "")
                              + (use_kl ? (" kl=" + std::to_string(kl_value)) : "")
                              + (options.lambda_hf > 0.0F ? (" hf=" + std::to_string(hf_value)) : "")
                              + (use_amp ? (" amp_scale=" + std::to_string(scaler.scale()) +
                                            " amp_skips=" + std::to_string(scaler.skipped_steps()))
                                         : "")
                              + (cache_data ? " data_cache=on" : ""));
                }
                return {.loss = loss_value};
            };
            const auto result = voc::compute::run_epoch(
                {.batches = static_cast<std::size_t>(steps_per_epoch), .adversarial = gan_this_epoch}, stop, submit);
            if (result == voc::compute::EpochEnd::Cancelled) return std::unexpected("已取消");
            if (result == voc::compute::EpochEnd::Failed) return std::unexpected("训练批次为空");

            summary.epochs_done = epoch;
            summary.steps_done = steps_done;
            summary.last_loss = epoch_loss_count > 0 ? epoch_loss_sum / static_cast<float>(epoch_loss_count) : 0.0F;
            summary.last_mel_loss =
                epoch_loss_count > 0 ? epoch_mel_sum / static_cast<float>(epoch_loss_count) : 0.0F;
            summary.seconds = seconds_since(started);
            const bool save_weights_now = voc::compute::save_epoch(epoch, save_every, epoch == epochs);
            const bool save_checkpoint_now =
                enable_checkpoint && voc::compute::save_epoch(epoch, save_every_checkpoint, epoch == epochs);
            // R07：只有本次运行已有有效参数更新（optimizer.step() 成功），才允许写出可交付推理
            // 模型/权重；AMP 全部跳过的轮次只保留诊断检查点，不发布“训练完成”的模型。
            const bool deliverable_update = generator_steps_applied > 0;
            if (rank != 0) continue;
            if ((save_weights_now && deliverable_update) || save_checkpoint_now) {
                if (on_progress) {
                    TrainProgress progress;
                    progress.epoch = epoch;
                    progress.epochs = epochs;
                    progress.fraction = static_cast<float>(epoch) / static_cast<float>(epochs);
                    progress.stage = deliverable_update ? "导出模型" : "保存诊断检查点";
                    on_progress(progress);
                }
            }
            if (save_weights_now) {
                if (deliverable_update) {
                    auto saved = write_savee(rvc::core::utf8_path(options.output_model), epoch);
                    if (!saved) return std::unexpected("保存模型失败：" + saved.error());
                    log(2, "已保存模型（epoch " + std::to_string(epoch) + "）：" + options.output_model);
                } else {
                    log(1, "本次训练尚无任何有效参数更新（generator step 0/" + std::to_string(steps_done) +
                               "，AMP 跳过 " + std::to_string(run_skipped_updates) + "）：不写出可交付模型 " +
                               options.output_model + "；已写出的检查点仅作诊断断点");
                }
            }
            if (options.save_every_weights && save_checkpoint_now && deliverable_update) {
                // 官方 save_every_weights=1：额外保存 epoch/step 命名的 savee 模型。
                auto extra_name = rvc::core::utf8_path(options.output_model).stem();
                extra_name += "_e" + std::to_string(epoch) + "_s" + std::to_string(global_step) +
                              ".pth";
                const auto extra_path = checkpoint_dir / extra_name;
                auto extra_saved = write_savee(extra_path, epoch);
                if (!extra_saved) {
                    return std::unexpected("保存 epoch 模型失败：" + extra_saved.error());
                }
                log(2, "已保存 epoch 模型（save_every_weights）：" + path_text(extra_path));
            }
            if (save_checkpoint_now) {
                const std::string save_id = make_save_id(epoch);
                auto g_saved = write_train_checkpoint("G", build_model_state(), optimizer, epoch, save_id);
                if (!g_saved) return std::unexpected("保存 G 检查点失败：" + g_saved.error());
                std::optional<std::filesystem::path> d_path;
                if (mpd && optimizer_d) {
                    auto d_saved =
                        write_train_checkpoint("D", mpd->state_dict(), *optimizer_d, epoch, save_id);
                    if (!d_saved) return std::unexpected("保存 D 检查点失败：" + d_saved.error());
                    d_path = *d_saved;
                }
                // R06：G/D 两个文件都已原子发布成功后才追加成对索引记录（共同 save_id、步数/epoch、
                // 是否启用 GAN、文件大小与 FNV-1a 64 摘要）；恢复时据此校验并选择最后一组完整对。
                const auto make_pair_record = [&](const std::string& kind, const std::filesystem::path& file)
                    -> std::optional<rvc::train::TrainPairRecord> {
                    const auto digest = rvc::train::digest_checkpoint_file(file);
                    if (!digest) return std::nullopt;
                    rvc::train::TrainPairRecord record;
                    record.save_id = save_id;
                    record.kind = kind;
                    record.global_step = static_cast<std::int64_t>(global_step);
                    record.iteration = static_cast<std::int64_t>(epoch);
                    record.gan_enabled = kind == "D" ? true : use_gan;
                    const auto name = file.filename().u8string();
                    record.filename.assign(name.begin(), name.end());
                    record.size = digest->size;
                    record.fnv1a64 = digest->fnv1a64;
                    return record;
                };
                std::vector<rvc::train::TrainPairRecord> records;
                bool record_ok = true;
                if (auto record = make_pair_record("G", *g_saved)) records.push_back(std::move(*record));
                else record_ok = false;
                if (d_path) {
                    if (auto record = make_pair_record("D", *d_path)) records.push_back(std::move(*record));
                    else record_ok = false;
                }
                if (record_ok && rvc::train::append_train_pair_records(checkpoint_dir, records)) {
                    log(2, "已写入训练检查点成对索引（save_id=" + save_id + "，" +
                               (d_path ? std::string("G+D") : std::string("仅 G（未启用 GAN）")) + "）");
                } else {
                    log(1, "训练检查点成对索引写入失败（save_id=" + save_id +
                               "）：后续续训将按旧目录规则校验 G/D 元数据");
                }
            }
        }

        summary.amp_skipped_steps = scaler.skipped_steps();
        summary.generator_steps_applied = generator_steps_applied;
        summary.seconds = seconds_since(started);
        (void)discriminator_steps_applied;
        // R07：零次有效参数更新不得以“训练完成并发布可交付模型”返回：out_path 留空（外层据此
        // 给出明确的非交付结果），已写出的 G/D 检查点只是诊断断点。
        if (generator_steps_applied == 0) {
            summary.out_path.clear();
            log(1, std::string(use_amp ? "AMP：本次训练 generator step 全部被 GradScaler 跳过"
                                       : "本次训练没有产生任何有效参数更新") +
                       "（0/" + std::to_string(steps_done) + "，跳过 " +
                       std::to_string(run_skipped_updates) + " 次）；不发布可交付推理模型（" +
                       options.output_model + " 未写出），已写出的检查点仅作诊断断点。" +
                       "请增加步数或降低 TrainOptions.amp_init_scale");
            log(1, "训练结束但无有效更新：" + std::to_string(epochs) + " epochs，" +
                       std::to_string(steps_done) + " steps，用时 " + std::to_string(summary.seconds) + "s");
            return summary;
        }
        log(2, "训练完成：" + std::to_string(epochs) + " epochs，" + std::to_string(steps_done)
                  + " steps，" + std::to_string(generator_steps_applied) + " 次有效更新，跳过 "
                  + std::to_string(run_skipped_updates) + " 次，用时 " + std::to_string(summary.seconds) + "s");
        return summary;
    } catch (const std::exception& error) {
        return std::unexpected(std::string("训练异常：") + error.what());
    } catch (...) {
        return std::unexpected("训练异常：未知错误");
    }
}

std::expected<TrainSummary, std::string> train(const TrainOptions& options, const TrainProgressFn& progress,
                                              const TrainLog& log, std::stop_token stop) {
    if (options.devices.empty()) return train_rank(options, progress, log, stop, nullptr, 0);
    try {
        TrainOptions local = options;
        local.devices.clear();
        std::vector<torch::Device> devices;
        bool all_amp = true;
        for (auto device : options.devices) {
            if (device.is_cuda() && !device.has_index()) device = torch::Device(torch::kCUDA, 0);
            if (!(device.is_cpu() || (device.is_cuda() && device.index() < torch::cuda::device_count())))
                throw std::invalid_argument("训练设备不可用：" + device.str());
            if (std::ranges::find(devices, device) != devices.end())
                throw std::invalid_argument("DDP 设备重复：" + device.str());
            devices.push_back(device);
            all_amp &= rvc::core::resolve_precision(rvc::core::PrecisionMode::Auto, device.is_cuda(), device.index()).use_fp16;
        }
        if (devices.size() == 1) {
            local.device = devices.front();
            return train_rank(local, progress, log, stop, nullptr, 0);
        }
        if (!local.use_amp && local.amp_mode == TrainAmpMode::Auto && !all_amp) local.amp_mode = TrainAmpMode::Off;
        if ((local.use_amp || local.amp_mode == TrainAmpMode::On) && std::ranges::any_of(devices, [](auto d) { return d.is_cpu(); }))
            throw std::invalid_argument("DDP FP16 需要所有 rank 均为 CUDA");
        voc::torch_backend::ReplicaGroup group(devices.size());
        std::vector<std::expected<TrainSummary,std::string>> results(devices.size());
        std::vector<std::jthread> workers;
        workers.reserve(devices.size());
        std::stop_callback cancelled(stop, [&] { group.cancel("已取消"); });
        try {
            for (size_t rank = 0; rank < devices.size(); ++rank) {
                if (log) log(2, "DDP rank " + std::to_string(rank) + " = " + devices[rank].str());
                workers.emplace_back([&,rank] {
                    try {
                        auto setting = local;
                        setting.device = devices[rank];
                        results[rank] = train_rank(setting, rank ? TrainProgressFn{} : progress,
                            rank ? TrainLog{} : log, stop, &group, rank);
                    } catch (const std::exception& error) {
                        results[rank] = std::unexpected(error.what());
                    }
                    if (!results[rank]) group.cancel(results[rank].error());
                });
            }
        } catch (...) {
            group.cancel("DDP 启动失败");
            throw;
        }
        for (auto& worker : workers) worker.join();
        for (auto& result : results) if (!result) return std::unexpected(result.error());
        return results.front();
    } catch (const std::exception& e) { return std::unexpected(e.what()); }
}

}  // namespace rvc::train
} // extern "C++"
