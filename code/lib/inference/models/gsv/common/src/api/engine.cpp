#include "gsv/engine.h"
#include <chrono>

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/audio_decode.hpp"
#include "core/log.hpp"
#include "core/time.hpp"
#include "core/utf8.hpp"
#include "core/wav.hpp"
#include "frontend/frontend.hpp"
#include "model/fp16_auto.hpp"
#include "model/model_set.hpp"
#include "model/script_module.hpp"
#include "model/torch_env.hpp"
#include <utility>
#include "pipeline/audio_resample.hpp"
#include "pipeline/batch_plan.hpp"
#include "pipeline/infer_support.hpp"
#include "pipeline/v5_pipeline.hpp"
#include "pipeline/v5_session.hpp"

namespace gsv {
namespace {

constexpr std::int64_t kVocoderSr = 48000;
constexpr std::int64_t kSovitsSr = 32000;  // TTS.py audio_postprocess 用 32k 计算 fragment_interval

// 48k float wav -> int16 PCM（峰值 >1 时归一化，与 TTS.py 一致）
std::vector<std::int16_t> to_pcm16(torch::Tensor wav) {
    torch::Tensor flat = wav.reshape({-1}).to(torch::kFloat32).cpu().contiguous();
    const double peak = flat.abs().max().item<double>();
    if (peak > 1.0) {
        flat = flat / peak;
    }
    const float* data = flat.data_ptr<float>();
    std::vector<std::int16_t> pcm(static_cast<std::size_t>(flat.numel()));
    for (std::size_t i = 0; i < pcm.size(); ++i) {
        pcm[i] = core::pcm16_sample(data[i], core::Pcm16Conversion::V5);
    }
    return pcm;
}

void emit(const Events& events, Level level, std::string message) {
    if (events.log) {
        events.log(level, message);
    }
    if (level == Level::Error) {
        gsv::log::error("{}", message);
    } else {
        gsv::log::info("{}", message);
    }
}

void emit_stage(const Events& events, Stage stage) {
    if (events.stage) {
        events.stage(stage);
    }
}

std::string resolve_data_dir(const std::string& models_dir, const std::string& data_dir) {
    if (!data_dir.empty()) {
        return data_dir;
    }
    const std::filesystem::path models = gsv::utf8::to_path(models_dir);
    return gsv::utf8::to_utf8(models.parent_path() / "frontend");
}

// 把 Request.fp16（Auto/On/Off）解析成会话实际开关；Auto 走官方 device_config 规则。
struct Fp16Resolved {
    bool on = false;
    std::string reason;
};

Fp16Resolved resolve_request_fp16(const Request& req) {
    switch (req.fp16) {
    case Fp16Mode::On:
        return {req.use_cuda, req.use_cuda ? "显式 Request.fp16=On" : "CPU FP32"};
    case Fp16Mode::Off:
        return {false, "显式 Request.fp16=Off"};
    case Fp16Mode::Auto:
    default: {
        const auto decision = gsv::model::resolve_fp16_auto(req.use_cuda, req.automatic_device ? -1 : req.device_index);
        return {decision.fp16, "Auto: " + decision.reason};
    }
    }
}

}  // namespace

struct Engine::Impl {
    std::optional<gsv::pipeline::V5Session> session;
    gsv::pipeline::V5SessionOptions session_options;
    gsv::model::ScriptModule bert;
    std::filesystem::path bert_source, hubert_source;
    std::unique_ptr<model::EncoderVocabulary> bert_vocab;
    std::optional<gsv::frontend::Frontend> frontend;
    bool frontend_ready = false;
    bool loaded = false;
    bool ref_ready = false;
    bool fresh_reference = false;
    bool cuda = false;
    bool fp16 = false;
    bool bert_on_gpu = false;
    bool bert_half = false;
    std::string models_dir;
    std::string data_dir;
    WeightSources weights;
    gsv::pipeline::ReferenceCache reference;
    std::string primary_path;
    std::vector<std::string> auxiliary_paths;
    bool auxiliary_mel = false;
    gsv::pipeline::TextFeature prompt_feature;

    void require_loaded(const char* who) const {
        if (!loaded || !session.has_value()) {
            throw std::runtime_error(std::string(who) + " 前需要先 load() 模型");
        }
    }
    void require_reference(const char* who) const {
        require_loaded(who);
        if (!ref_ready) {
            throw std::runtime_error(std::string(who) + " 前需要先 prepare_reference()");
        }
    }
};

Engine::Engine() : impl_(std::make_unique<Impl>()) {}
void Engine::set_encoder_sources(const std::string& bert, const std::string& hubert) {
    if (impl_->loaded) throw std::logic_error("加载前设置编码器目录");
    impl_->bert_source = utf8::to_path(bert);
    impl_->hubert_source = utf8::to_path(hubert);
}
Engine::~Engine() = default;
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

Status Engine::load(const Request& params, const Events& events, std::stop_token stop) {
    return load_with_gpt(params, {}, events, stop);
}

Status Engine::load_with_gpt(const Request& params, const std::string& gpt_models_dir,
                            const Events& events, std::stop_token stop) {
    return load_with_weights(params, gpt_models_dir, {}, events, stop);
}

Status Engine::load_with_weights(const Request& params, const std::string& gpt_models_dir,
                                const std::string& sovits_checkpoint, const Events& events, std::stop_token stop) {
    return load_with_sovits_base(params, gpt_models_dir, sovits_checkpoint, {}, events, stop);
}

Status Engine::load_with_sovits_base(const Request& params, const std::string& gpt_models_dir,
                                    const std::string& sovits_checkpoint, const std::string& sovits_base,
                                    const Events& events, std::stop_token stop) {
    Status status;
    try {
        if (stop.stop_requested()) {
            status.cancelled = true;
            return status;
        }
        if (params.models_dir.empty()) {
            throw std::runtime_error("load() 需要 models_dir");
        }
        emit_stage(events, Stage::Loading);
        if (stop.stop_requested()) {
            emit_stage(events, Stage::Cancelled);
            return {.cancelled = true};
        }
        emit(events, Level::Stage, "加载模型: " + params.models_dir);
        const auto files = gsv::model::ModelFiles::resolve(gsv::utf8::to_path(params.models_dir));

        const Fp16Resolved fp16 = resolve_request_fp16(params);
        if (fp16.on && !params.use_cuda) {
            emit(events, Level::Warning, "FP16: 请求 half 但未选择 CUDA 设备，已回退 fp32");
        }
        gsv::pipeline::V5SessionOptions options;
        options.models_dir = files.dir;
        options.hubert_source = impl_->hubert_source;
        if (!gpt_models_dir.empty()) options.gpt_models_dir = gsv::utf8::to_path(gpt_models_dir);
        if (!sovits_checkpoint.empty()) options.sovits_checkpoint = gsv::utf8::to_path(sovits_checkpoint);
        if (!sovits_base.empty()) options.sovits_base = gsv::utf8::to_path(sovits_base);
        options.device = params.use_cuda ? gsv::pipeline::ComputeDevice::Cuda : gsv::pipeline::ComputeDevice::Cpu;
        options.device_index = params.device_index;
        options.fp16 = fp16.on;
        impl_->session_options = options;
        impl_->session.emplace(std::move(options));
        impl_->session->warm_up();
        impl_->fp16 = fp16.on;
        emit(events, Level::Stage, std::string("FP16: ") + (fp16.on ? "on" : "off") + "（" + fp16.reason + "）");
        if (fp16.on) {
            emit(events, Level::Info, "FP16 模块表：ssl/vq/encp_s1/bridge/encp_s2/cfm/vocoder/t2s 有 half-safe 图时=half，"
                                      "否则对应模块保持 fp32；refprep=GPU-fp32（device-safe 图）；"
                                      "bert=GPU-fp32，half 自检通过时=CUDA-half；详见 docs/api.md §9");
        }
        // BERT：CUDA 会话 + bert_gpu.pt 时搬 GPU（fp32），fp16 会话再尝试 half（双跑自检
        // 确定性，失败/非确定则回退 fp32）；缺图回退 CPU fp32（load_bert_module 内已 warn）。
        gsv::pipeline::BertLoadOptions bert_options;
        bert_options.cpu_path = files.bert;
        bert_options.weights_source = impl_->bert_source;
        impl_->bert_vocab.reset();
        if (!impl_->bert_source.empty())
            impl_->bert_vocab = std::make_unique<model::EncoderVocabulary>(impl_->bert_source);
        bert_options.gpu_path = files.bert_gpu;
        bert_options.use_cuda = params.use_cuda;
        bert_options.try_half = fp16.on;
        bert_options.device_index = params.device_index;
        gsv::pipeline::BertLoadResult bert_load = gsv::pipeline::load_bert_module(bert_options);
        impl_->bert = std::move(bert_load.module);
        impl_->bert_on_gpu = bert_load.on_gpu;
        impl_->bert_half = bert_load.half;
        emit(events, Level::Info, std::string("BERT: ") + bert_load.note);
        if (params.use_cuda && !bert_load.on_gpu) {
            emit(events, Level::Warning, "BERT: 未使用 GPU（缺 bert_gpu.pt 或加载失败），保持 CPU fp32");
        }

        const std::string data_dir = resolve_data_dir(params.models_dir, params.data_dir);
        gsv::frontend::Options frontend_options;
        frontend_options.data_dir = gsv::utf8::to_path(data_dir);
        impl_->frontend.emplace();
        if (auto error = gsv::frontend::Frontend::create(std::move(frontend_options), &*impl_->frontend)) {
            impl_->frontend.reset();
            throw std::runtime_error("前端初始化失败: " + error->code + " (" + error->message + ")");
        }
        impl_->frontend_ready = true;
        if (stop.stop_requested()) {
            impl_->loaded = impl_->ref_ready = false;
            impl_->session.reset();
            emit_stage(events, Stage::Cancelled);
            return {.cancelled = true};
        }
        impl_->models_dir = params.models_dir;
        impl_->data_dir = data_dir;
        impl_->weights = {gpt_models_dir, sovits_checkpoint, sovits_base};
        impl_->cuda = params.use_cuda;
        impl_->primary_path.clear();
        impl_->auxiliary_paths.clear();
        impl_->auxiliary_mel = false;
        impl_->loaded = true;
        impl_->ref_ready = false;
        emit(events, Level::Success,
             std::string("模型加载完成（") + (params.use_cuda ? "cuda" : "cpu") + "）");
        emit_stage(events, Stage::Idle);
        status.ok = true;
    } catch (const std::exception& error) {
        impl_->loaded = false;
        impl_->ref_ready = false;
        impl_->session.reset();
        status.error = error.what();
        emit(events, Level::Error, std::string("加载失败: ") + error.what());
        emit_stage(events, Stage::Failed);
    }
    return status;
}

Status Engine::prepare_reference(const Request& params, const Events& events, std::stop_token stop) {
    Status status;
    try {
        impl_->require_loaded("prepare_reference()");
        if (stop.stop_requested()) {
            status.cancelled = true;
            return status;
        }
        if (params.ref_wav.empty() || params.ref_text.empty()) {
            throw std::runtime_error("prepare_reference() 需要 ref_wav 与 ref_text");
        }
        emit_stage(events, Stage::PreparingReference);
        if (stop.stop_requested()) {
            emit_stage(events, Stage::Cancelled);
            return {.cancelled = true};
        }
        emit(events, Level::Stage, "参考音编码: " + params.ref_wav);

        std::int64_t raw_sr = 0;
        torch::Tensor raw;
        const std::filesystem::path ref_path = gsv::utf8::to_path(params.ref_wav);
        if (gsv::core::is_wav_path(ref_path)) {
            // WAV 路径行为完全不变
            raw = gsv::pipeline::load_wav_1n(ref_path, &raw_sr, "参考音频");
        } else {
            // mp3/flac/m4a 等：Windows Media Foundation 动态解码（core::audio_decode）
            std::vector<float> mono = gsv::core::decode_audio_mono(ref_path, &raw_sr);
            raw = torch::from_blob(mono.data(), {1, static_cast<std::int64_t>(mono.size())},
                                   torch::TensorOptions().dtype(torch::kFloat32))
                      .clone();
            emit(events, Level::Info, "参考音频已用 Media Foundation 解码: " + params.ref_wav);
        }
        // 16k 走官方 match_librosa=True 口径（resampy kaiser_best）；32k 走 torchaudio 口径（官方 _get_ref_spec）
        torch::Tensor ref16k = gsv::pipeline::resample_reference_16k(raw, raw_sr);
        torch::Tensor ref32k = gsv::pipeline::resample_torchaudio(raw, raw_sr, 32000);

        const auto ref_lang = gsv::frontend::parse_supported_language(params.ref_lang);
        // 官方 TTS.py:1298-1302：参考文本末字符不是分句标点时补「。」（en 补「.」）
        const std::string prompt_text = gsv::pipeline::normalize_prompt_text(params.ref_text, ref_lang);
        if (prompt_text != params.ref_text) {
            emit(events, Level::Info, "参考文本已按官方补句末标点: " + prompt_text);
        }
        gsv::frontend::Chunk prompt_chunk;
        if (auto error = impl_->frontend->process(prompt_text, ref_lang, &prompt_chunk)) {
            throw std::runtime_error("参考文本前端处理失败: " + error->code + " (" + error->message + ")");
        }
        auto feature = gsv::pipeline::build_text_feature(prompt_chunk, impl_->bert, impl_->bert_vocab.get());
        auto reference = impl_->session->prepare_reference(ref16k, ref32k, feature.phones);
        if (stop.stop_requested()) {
            emit_stage(events, Stage::Cancelled);
            return {.cancelled = true};
        }
        impl_->prompt_feature = std::move(feature);
        if (impl_->auxiliary_mel && impl_->primary_path == params.ref_wav) {
            reference.mel2 = impl_->reference.mel2;
        } else {
            impl_->auxiliary_mel = false;
        }
        impl_->reference = std::move(reference);
        impl_->fresh_reference = impl_->fresh_reference || !impl_->ref_ready || impl_->primary_path != params.ref_wav;
        impl_->primary_path = params.ref_wav;
        impl_->ref_ready = true;
        emit(events, Level::Success, "参考音编码完成");
        emit_stage(events, Stage::Idle);
        status.ok = true;
    } catch (const std::exception& error) {
        impl_->ref_ready = false;
        status.error = error.what();
        emit(events, Level::Error, std::string("参考音编码失败: ") + error.what());
        emit_stage(events, Stage::Failed);
    }
    return status;
}

Status Engine::prepare_auxiliary_references(const std::vector<std::string>& paths) {
    Status status;
    try {
        impl_->require_reference("prepare_auxiliary_references()");
        const std::set<std::string> unique(paths.begin(), paths.end());
        const auto& previous = impl_->auxiliary_paths;
        if (unique.size() != paths.size() || previous.size() != paths.size() ||
            unique != std::set<std::string>(previous.begin(), previous.end())) {
            torch::Tensor last_mel;
            for (const auto& path : paths) {
                if (path.empty()) continue;
                const auto file = gsv::utf8::to_path(path);
                if (!std::filesystem::exists(file)) {
                    gsv::log::warn("辅助参考音不存在，跳过 {}", path);
                    continue;
                }
                std::int64_t rate = 0;
                auto mono = gsv::core::decode_audio_mono(file, &rate);
                if (mono.empty()) throw std::runtime_error("辅助参考音为空: " + path);
                auto wave = torch::from_blob(mono.data(), {1, static_cast<std::int64_t>(mono.size())}, torch::kFloat32);
                last_mel = impl_->session->prepare_vocoder_mel(gsv::pipeline::resample_torchaudio(wave, rate, 32000));
            }
            // TTS._get_ref_spec updates raw_audio only when it actually reads a file.
            if (last_mel.defined()) {
                impl_->reference.mel2 = std::move(last_mel);
                impl_->auxiliary_mel = true;
            }
            impl_->auxiliary_paths = paths;
        }
        status.ok = true;
    } catch (const std::exception& error) {
        status.error = error.what();
    }
    return status;
}

Result Engine::generate(const Request& req, const Events& events, std::stop_token stop) {
    return generate(req, events, stop, true);
}

Result Engine::generate(const Request& req, const Events& events, std::stop_token stop, bool parallel_infer) {
    return generate_impl(req, events, stop, Mode::Blocking, nullptr, parallel_infer);
}

Result Engine::generate_stream(const Request& req, const Events& events, std::stop_token stop) {
    return generate_impl(req, events, stop, Mode::Stream);
}

Result Engine::generate_semantic_stream(const Request& req, const SemanticStreamingOptions& options,
                                        const Events& events, std::stop_token stop) {
    return generate_impl(req, events, stop, Mode::Stream, &options);
}

Result Engine::generate_fragment(const Request& req, const Events& events, std::stop_token stop) {
    return generate_fragment(req, events, stop, true);
}

Result Engine::generate_fragment(const Request& req, const Events& events, std::stop_token stop,
                                 bool parallel_infer) {
    return generate_impl(req, events, stop, Mode::Fragment, nullptr, parallel_infer);
}

Result Engine::generate_impl(const Request& req, const Events& events, std::stop_token stop, Mode mode,
                             const SemanticStreamingOptions* semantic, bool parallel_infer) {
    const bool streaming = (mode == Mode::Stream);
    const bool fragment = (mode == Mode::Fragment);
    Result result;
    std::vector<float> all_samples;  // 归一化后的 48k 浮点样本（含片段间静音）
    double stream_seconds = 0.0;
    double fragment_seconds = 0.0;
    bool model_failed = false;
    bool delivering_audio = false;
    const auto forward = [&](auto&& op) -> decltype(auto) {
        try {
            return op();
        } catch (const std::invalid_argument&) {
            throw;
        } catch (...) {
            model_failed = !delivering_audio && !stop.stop_requested();
            throw;
        }
    };
    const auto cancel_stream = [&] {
        result.cancelled = true;
        if (events.audio) {
            const std::vector<std::int16_t> silence(kVocoderSr, 0);
            events.audio(silence.data(), silence.size(), kVocoderSr, true);
        }
        emit_stage(events, Stage::Cancelled);
    };
    try {
        impl_->require_reference("generate()");
        if (req.text.empty()) {
            throw std::runtime_error("generate() 需要 text");
        }
        if (stop.stop_requested()) {
            result.cancelled = true;
            emit_stage(events, Stage::Cancelled);
            return result;
        }
        if (mode == Mode::Blocking && req.out_wav.empty() && !events.audio) {
            throw std::runtime_error("非流式 generate() 需要 out_wav 或 audio 回调");
        }
        emit_stage(events, Stage::Synthesizing);
        if (stop.stop_requested()) {
            cancel_stream();
            return result;
        }

        const auto text_lang = gsv::frontend::parse_supported_language(req.text_lang);
        std::vector<gsv::frontend::Chunk> chunks;
        if (auto error = impl_->frontend->preprocess(req.text, text_lang, req.split_method, &chunks)) {
            throw std::runtime_error("目标文本前端处理失败: " + error->code + " (" + error->message + ")");
        }
        if (chunks.empty()) {
            if (mode != Mode::Blocking) throw std::runtime_error("目标文本切分后为空");
            constexpr int rate = 16000;
            if (events.audio) {
                const std::vector<std::int16_t> silence(rate, 0);
                events.audio(silence.data(), silence.size(), rate, true);
            }
            if (!req.out_wav.empty()) {
                core::WavSpec spec;
                spec.sample_rate = rate;
                spec.channels = 1;
                core::write_wav_pcm16(gsv::utf8::to_path(req.out_wav), std::vector<float>(rate), rate, spec);
                result.out_wav = req.out_wav;
                if (events.saved) events.saved(req.out_wav, 1.);
            }
            result.ok = true;
            result.seconds = 1.;
            emit_stage(events, Stage::Done);
            return result;
        }
        if (events.plan) {
            events.plan(static_cast<int>(chunks.size()), estimate_seconds(req.text));
        }

        // 官方 TTS.py:1194-1196 set_seed(seed)：-1 -> 随机 0..2^32-1；这里先解析成实际种子，
        // 再种 torch，并把它传给 pipeline（与官方「先 set_seed 再用同一 actual_seed」一致）。
        const std::int64_t actual_seed = gsv::model::resolve_seed(req.seed);
        if (req.seed == -1) {
            emit(events, Level::Info, "Set seed to " + std::to_string(actual_seed) + "（seed=-1 随机）");
        }
        impl_->session->seed(actual_seed, std::exchange(impl_->fresh_reference,false));
        const std::int64_t silence = req.fragment_interval > 0.0
                                         ? static_cast<std::int64_t>(kSovitsSr * req.fragment_interval)
                                         : 0;
        const bool write_file = !req.out_wav.empty();
        const auto fragment_batch_size = static_cast<std::size_t>(
            std::clamp<std::int64_t>(req.batch_size, 1, static_cast<std::int64_t>(chunks.size())));
        std::vector<float> fragment_samples;
        const auto append_fragment = [&](const torch::Tensor& flat) {
            const float* data = flat.data_ptr<float>();
            fragment_samples.insert(fragment_samples.end(), data, data + flat.numel());
            fragment_samples.insert(fragment_samples.end(), static_cast<std::size_t>(silence), 0.0F);
            fragment_seconds += static_cast<double>(flat.numel() + silence) / kVocoderSr;
        };
        const auto flush_fragment = [&] {
            if (events.audio && !fragment_samples.empty()) {
                const auto pcm = to_pcm16(torch::from_blob(fragment_samples.data(),
                    {static_cast<std::int64_t>(fragment_samples.size())}, torch::kFloat32));
                events.audio(pcm.data(), pcm.size(), static_cast<int>(kVocoderSr), false);
            }
            if (write_file) {
                all_samples.insert(all_samples.end(), fragment_samples.begin(), fragment_samples.end());
            }
            fragment_samples.clear();
        };
        int index = 0;
        const bool fragment_parallel = fragment && fragment_batch_size > 1 && parallel_infer;
        const bool batch_available = impl_->session->batch_t2s_available();
        if (fragment_parallel && !batch_available) {
            emit(events, Level::Info, "缺少批量 T2S 图，分段返回采用串行合成");
        }
        const bool batch_mode = (mode == Mode::Blocking || fragment) && req.batch_size > 1;
        if (batch_mode) {
            if (parallel_infer && !fragment && !batch_available) {
                throw std::runtime_error("Request.batch_size>1 需要模型目录里的 t2s_batch.pt"
                                         "（tools/py/export_v5.py --batch / --batch-only 导出），当前缺失: " +
                                         gsv::utf8::to_utf8(impl_->session->models_dir() / "t2s_batch.pt"));
            }
            std::vector<gsv::pipeline::TextFeature> target_features(chunks.size());
            std::vector<std::int64_t> norm_lengths(chunks.size());
            if (!fragment) {
                for (std::size_t i = 0; i < chunks.size(); ++i) {
                    target_features[i] = gsv::pipeline::build_text_feature(chunks[i], impl_->bert, impl_->bert_vocab.get());
                    norm_lengths[i] = static_cast<std::int64_t>(gsv::utf8::length(chunks[i].norm_text));
                }
            }
            gsv::pipeline::BatchPlanOptions plan_options;
            plan_options.batch_size = static_cast<int>(std::max<std::int64_t>(1, req.batch_size));
            plan_options.threshold = req.batch_threshold;
            plan_options.split_bucket = !fragment && req.split_bucket;
            const std::vector<gsv::pipeline::BatchGroup> groups =
                gsv::pipeline::plan_text_batches(norm_lengths, plan_options);
            emit(events, Level::Info,
                 "批量 T2S：chunks=" + std::to_string(chunks.size()) +
                     "，batch_size=" + std::to_string(req.batch_size) +
                     "，threshold=" + std::to_string(req.batch_threshold) +
                     "，split_bucket=" + (plan_options.split_bucket ? "on" : "off") +
                     "，分组=" + std::to_string(groups.size()) + " 组");
            std::vector<torch::Tensor> ordered_fragments(fragment ? 0 : chunks.size());
            double t2s_seconds = 0.0;
            for (std::size_t gi = 0; gi < groups.size(); ++gi) {
                if (stop.stop_requested()) {
                    cancel_stream();
                    return result;
                }
                const gsv::pipeline::BatchGroup& group = groups[gi];
                gsv::pipeline::BatchT2SRequest batch_req;
                batch_req.phones0 = impl_->prompt_feature.phones;
                batch_req.bert0 = impl_->prompt_feature.bert.t().contiguous();  // batch 图要 [1024,L]
                batch_req.top_k = req.top_k;
                batch_req.top_p = req.top_p;
                batch_req.temperature = req.temperature;
                batch_req.repetition_penalty = req.repetition_penalty;
                batch_req.use_flash_attention = req.use_flash_attention;
                batch_req.use_cuda_graph = req.use_cuda_graph;
                batch_req.items.reserve(group.indices.size());
                std::string group_desc;
                for (const std::size_t idx : group.indices) {
                    if (fragment) target_features[idx] = gsv::pipeline::build_text_feature(chunks[idx], impl_->bert, impl_->bert_vocab.get());
                    batch_req.items.push_back(gsv::pipeline::BatchT2SItem{
                        target_features[idx].phones, target_features[idx].bert.t().contiguous()});
                    if (!group_desc.empty()) group_desc += ',';
                    group_desc += std::to_string(idx);
                }
                gsv::pipeline::PipelineOptions options;
                options.reseed = false;
                options.keep_chunks = false;
                std::vector<gsv::pipeline::PipelineInputs> group_inputs;
                group_inputs.reserve(group.indices.size());
                for (const auto idx : group.indices) {
                    auto& inputs = group_inputs.emplace_back();
                    inputs.phones0 = impl_->prompt_feature.phones;
                    inputs.phones1 = target_features[idx].phones;
                    inputs.bert0 = impl_->prompt_feature.bert;
                    inputs.bert1 = target_features[idx].bert;
                    inputs.top_k = torch::full({1}, req.top_k, torch::kLong);
                    inputs.top_p = req.top_p;
                    inputs.temperature = req.temperature;
                    inputs.repetition_penalty = req.repetition_penalty;
                    inputs.use_flash_attention = req.use_flash_attention;
                    inputs.use_cuda_graph = req.use_cuda_graph;
                    inputs.speed = req.speed;
                    inputs.seed = actual_seed;
                    inputs.sample_steps = req.sample_steps;
                    inputs.cfg_rate = req.cfg_rate;
                    inputs.cache_dit = req.cache_dit;
                }
                gsv::pipeline::BatchT2SResult t2s;
                if (parallel_infer && batch_available) {
                    t2s = forward([&] { return impl_->session->run_batch_t2s(impl_->reference,batch_req); });
                } else {
                    const auto start = std::chrono::steady_clock::now();
                    for (const auto& inputs : group_inputs) {
                        if (stop.stop_requested()) { cancel_stream(); return result; }
                        t2s.pred_semantic.push_back(forward([&] {
                            return impl_->session->predict_semantic(impl_->reference,inputs,options);
                        }));
                    }
                    t2s.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
                }
                t2s_seconds += t2s.seconds;
                emit(events, Level::Info,
                     "[batch " + std::to_string(gi + 1) + "/" + std::to_string(groups.size()) +
                         "] chunks=[" + group_desc + "]（t2s " + std::to_string(t2s.seconds) + "s）");
                for (std::size_t j = 0; j < group.indices.size(); ++j) {
                    if (stop.stop_requested()) {
                        cancel_stream();
                        return result;
                    }
                    const std::size_t idx = group.indices[j];
                    const auto output = forward([&] {
                        return impl_->session->synthesize_from_semantic(impl_->reference,group_inputs[j],t2s.pred_semantic[j],options);
                    });
                    torch::Tensor flat = output.wav.reshape({-1}).to(torch::kFloat32).cpu().contiguous();
                    const double peak = flat.abs().max().item<double>();
                    if (peak > 1.0) {
                        flat = flat / peak;  // 与 TTS.py audio_postprocess 的防爆音一致
                    }
                    if (fragment) {
                        append_fragment(flat);
                        target_features[idx] = {};
                        ++index;
                        if (events.chunk) {
                            events.chunk(index, static_cast<int>(chunks.size()),
                                         static_cast<double>(flat.numel() + silence) / kVocoderSr);
                        }
                    } else {
                        ordered_fragments[idx] = flat;
                    }
                    emit(events, Level::Info,
                         "chunk " + std::to_string(idx + 1) + " 完成: " +
                             std::to_string(static_cast<double>(flat.numel()) / kVocoderSr) + " s 音频");
                }
                if (fragment) flush_fragment();
            }
            emit(events, Level::Info,
                 "批量 T2S 完成：" + std::to_string(groups.size()) + " 组 / " +
                     std::to_string(chunks.size()) + " chunk，T2S 合计 " + std::to_string(t2s_seconds) + "s");
            for (std::size_t i = 0; i < ordered_fragments.size(); ++i) {
                if (ordered_fragments[i].numel() == 0) {
                    throw std::runtime_error("批量路径缺少 chunk " + std::to_string(i) + " 的输出");
                }
                const float* data = ordered_fragments[i].data_ptr<float>();
                all_samples.insert(all_samples.end(), data, data + ordered_fragments[i].numel());
                if (silence > 0) {
                    all_samples.insert(all_samples.end(), static_cast<std::size_t>(silence), 0.0F);
                }
                ++index;
                if (events.chunk) {
                    const double chunk_seconds = static_cast<double>(ordered_fragments[i].numel() + silence) / kVocoderSr;
                    events.chunk(index, static_cast<int>(chunks.size()), chunk_seconds);
                }
            }
        } else {
        for (const gsv::frontend::Chunk& chunk : chunks) {
            if (stop.stop_requested()) {
                cancel_stream();
                return result;
            }
            const gsv::pipeline::TextFeature feature = gsv::pipeline::build_text_feature(chunk, impl_->bert, impl_->bert_vocab.get());
            gsv::pipeline::PipelineInputs inputs;
            inputs.phones0 = impl_->prompt_feature.phones;
            inputs.phones1 = feature.phones;
            inputs.bert0 = impl_->prompt_feature.bert;
            inputs.bert1 = feature.bert;
            inputs.top_k = torch::full({1}, req.top_k, torch::TensorOptions().dtype(torch::kLong));
            inputs.top_p = req.top_p;
            inputs.temperature = req.temperature;
            inputs.repetition_penalty = req.repetition_penalty;
            inputs.use_flash_attention = req.use_flash_attention;
            inputs.use_cuda_graph = req.use_cuda_graph;
            inputs.speed = req.speed;
            inputs.seed = actual_seed;
            inputs.sample_steps = req.sample_steps;  // CFM 变体：0/NaN = 模型默认（见 gsv/tts.h）
            inputs.cfg_rate = req.cfg_rate;
            inputs.cache_dit = req.cache_dit;

            gsv::pipeline::PipelineOptions options;
            options.reseed = false;  // 整次生成只种一次种子（与 Python TTS.run 一致）
            options.keep_chunks = false;
            if (streaming) {
                options.chunk_wav_callback = [&](std::int64_t, const torch::Tensor& wav) {
                    torch::Tensor flat = wav.reshape({-1}).to(torch::kFloat32).cpu().contiguous();
                    if (semantic) {
                        flat = flat.clamp(-1.0, 1.0);
                    } else {
                        const double peak = flat.abs().max().item<double>();
                        if (peak > 1.0) flat = flat / peak;
                    }
                    const float* data = flat.data_ptr<float>();
                    std::vector<float> samples(static_cast<std::size_t>(flat.numel()));
                    std::copy(data, data + flat.numel(), samples.begin());
                    if (silence > 0 && !semantic) {
                        samples.insert(samples.end(), static_cast<std::size_t>(silence), 0.0F);
                    }
                    if (events.audio) {
                        std::vector<std::int16_t> pcm(samples.size());
                        const auto conversion = semantic ? core::Pcm16Conversion::SemanticStream : core::Pcm16Conversion::V5;
                        for (std::size_t i = 0; i < samples.size(); ++i) {
                            pcm[i] = core::pcm16_sample(samples[i], conversion);
                        }
                        delivering_audio = true;
                        events.audio(pcm.data(), pcm.size(), static_cast<int>(kVocoderSr), false);
                        delivering_audio = false;
                    }
                    if (write_file) {
                        all_samples.insert(all_samples.end(), samples.begin(), samples.end());
                    }
                    stream_seconds += static_cast<double>(flat.numel()) / kVocoderSr;
                };
            }

            const std::size_t samples_before = all_samples.size();
            const double stream_before = stream_seconds;
            const double fragment_before = fragment_seconds;
            gsv::pipeline::PipelineOutput output;
            if (semantic) {
                if (index != 0 && silence > 0) {
                    const auto gap = static_cast<std::int64_t>(kVocoderSr * req.fragment_interval);
                    options.chunk_wav_callback(0, torch::zeros({gap}, torch::kFloat32));
                }
                forward([&] { impl_->session->synthesize_semantic_stream(impl_->reference,inputs,*semantic,options,stop); });
                if (stop.stop_requested()) {
                    cancel_stream();
                    return result;
                }
            } else {
                output = forward([&] { return impl_->session->synthesize(impl_->reference,inputs,options); });
            }
            ++index;
            if (fragment) {
                torch::Tensor flat = output.wav.reshape({-1}).to(torch::kFloat32).cpu().contiguous();
                const double peak = flat.abs().max().item<double>();
                if (peak > 1.0) {
                    flat = flat / peak;
                }
                append_fragment(flat);
                if (static_cast<std::size_t>(index) % fragment_batch_size == 0 ||
                    static_cast<std::size_t>(index) == chunks.size()) {
                    flush_fragment();
                }
            } else if (!streaming) {
                torch::Tensor flat = output.wav.reshape({-1}).to(torch::kFloat32).cpu().contiguous();
                const double peak = flat.abs().max().item<double>();
                if (peak > 1.0) {
                    flat = flat / peak;
                }
                const float* data = flat.data_ptr<float>();
                all_samples.insert(all_samples.end(), data, data + flat.numel());
                if (silence > 0) {
                    all_samples.insert(all_samples.end(), static_cast<std::size_t>(silence), 0.0F);
                }
            }
            const double chunk_seconds = streaming
                                             ? (stream_seconds - stream_before)
                                             : fragment ? (fragment_seconds - fragment_before)
                                             : static_cast<double>(all_samples.size() - samples_before) / kVocoderSr;
            if (events.chunk) {
                events.chunk(index, static_cast<int>(chunks.size()), chunk_seconds);
            }
        }
        }  // batch_mode
        if (stop.stop_requested()) {
            cancel_stream();
            return result;
        }
        if ((streaming || fragment) && events.audio) {
            events.audio(nullptr, 0, static_cast<int>(kVocoderSr), true);
        }
        if (mode == Mode::Blocking && events.audio && !all_samples.empty()) {
            const auto pcm = to_pcm16(torch::from_blob(
                all_samples.data(), {static_cast<int64_t>(all_samples.size())}, torch::kFloat32));
            events.audio(pcm.data(), pcm.size(), static_cast<int>(kVocoderSr), true);
        }
        if (write_file && !all_samples.empty()) {
            emit_stage(events, Stage::Saving);
            gsv::core::WavSpec spec;
            spec.sample_rate = static_cast<int>(kVocoderSr);
            spec.channels = 1;
            spec.conversion = semantic ? core::Pcm16Conversion::SemanticStream : core::Pcm16Conversion::V5;
            gsv::core::write_wav_pcm16(gsv::utf8::to_path(req.out_wav), all_samples, all_samples.size(), spec);
            result.out_wav = req.out_wav;
            result.seconds = static_cast<double>(all_samples.size()) / kVocoderSr;
            if (events.saved) {
                events.saved(req.out_wav, result.seconds);
            }
        } else {
            result.seconds = mode == Mode::Blocking
                                 ? static_cast<double>(all_samples.size()) / kVocoderSr
                                 : (streaming ? stream_seconds : fragment_seconds);
        }
        result.ok = true;
        emit(events, Level::Success,
             std::string("生成完成: ") + std::to_string(result.seconds) + " s");
        emit_stage(events, Stage::Done);
    } catch (const std::exception& error) {
        result.ok = false;
        result.error = error.what();
        emit(events, Level::Error, std::string("生成失败: ") + error.what());
        if (model_failed) {
            constexpr int recovery_rate = 16000;
            if (events.audio) {
                try {
                    const std::vector<std::int16_t> silence(recovery_rate, 0);
                    events.audio(silence.data(), silence.size(), recovery_rate, true);
                    result.recovery_audio = true;
                } catch (const std::exception& delivery_error) {
                    emit(events, Level::Error, delivery_error.what());
                }
            }
            if (!req.out_wav.empty()) {
                try {
                    core::WavSpec spec;
                    spec.sample_rate = recovery_rate;
                    core::write_wav_pcm16(gsv::utf8::to_path(req.out_wav),
                        std::vector<float>(recovery_rate), recovery_rate, spec);
                    result.out_wav = req.out_wav;
                    result.seconds = 1.;
                } catch (const std::exception& save_error) {
                    emit(events, Level::Error, save_error.what());
                }
            }
            // Release the failed graphs before allocating their replacements.
            impl_->session.reset();
            try {
                impl_->session.emplace(impl_->session_options);
                impl_->session->warm_up();
                emit(events, Level::Info, "推理异常后已重新加载 GPT 和 SoVITS 权重");
            } catch (const std::exception& reload_error) {
                impl_->session.reset();
                impl_->loaded = impl_->ref_ready = false;
                emit(events, Level::Error, std::string("恢复权重失败: ") + reload_error.what());
            }
        }
        emit_stage(events, Stage::Failed);
    }
    return result;
}

Result Engine::synthesize(const Request& req, const Events& events, std::stop_token stop) {
    const bool need_load = !impl_->loaded || impl_->models_dir != req.models_dir || impl_->cuda != req.use_cuda ||
                           impl_->session_options.device_index != req.device_index ||
                           impl_->fp16 != resolve_request_fp16(req).on;
    if (need_load) {
        const Status status = load(req, events, stop);
        if (!status.ok) {
            Result failed;
            failed.cancelled = status.cancelled;
            failed.error = status.error;
            return failed;
        }
    }
    const Status prepared = prepare_reference(req, events, stop);
    if (!prepared.ok) {
        Result failed;
        failed.cancelled = prepared.cancelled;
        failed.error = prepared.error;
        return failed;
    }
    return generate(req, events, stop);
}

Result Engine::synthesize_with_weights(const Request& req, const WeightSources& weights,
                                      const Events& events, std::stop_token stop) {
    const auto status = prepare_synthesis(req, weights, events, stop);
    if (!status.ok) return {.cancelled = status.cancelled, .error = status.error};
    return generate(req, events, stop);
}

Result Engine::synthesize_semantic_with_weights(const Request& req, const WeightSources& weights,
                                             const Events& events, std::stop_token stop) {
    const auto status = prepare_synthesis(req, weights, events, stop);
    if (!status.ok) return {.cancelled = status.cancelled, .error = status.error};
    return generate_semantic_stream(req, {}, events, stop);
}

Result Engine::synthesize_fragment_with_weights(const Request& req, const WeightSources& weights,
                                                const Events& events, std::stop_token stop) {
    const auto status = prepare_synthesis(req, weights, events, stop);
    if (!status.ok) return {.cancelled = status.cancelled, .error = status.error};
    return generate_fragment(req, events, stop);
}

Status Engine::prepare_synthesis(const Request& req, const WeightSources& weights,
                                 const Events& events, std::stop_token stop) {
    if (!impl_->loaded || impl_->models_dir != req.models_dir || impl_->cuda != req.use_cuda ||
        impl_->session_options.device_index != req.device_index ||
        impl_->fp16 != resolve_request_fp16(req).on || impl_->weights != weights) {
        Engine candidate;
        candidate.impl_->bert_source = impl_->bert_source;
        candidate.impl_->hubert_source = impl_->hubert_source;
        const auto status = candidate.load_with_sovits_base(
            req, weights.gpt, weights.sovits, weights.sovits_base, events, stop);
        if (!status.ok) return status;
        *this = std::move(candidate);
    }
    return prepare_reference(req, events, stop);
}

std::vector<Result> Engine::synthesize_batch(const Request& req, const std::vector<std::string>& texts,
                                             const Events& events, std::stop_token stop) {
    std::vector<Result> results;
    results.reserve(texts.size());
    const bool need_load = !impl_->loaded || impl_->models_dir != req.models_dir || impl_->cuda != req.use_cuda ||
                           impl_->session_options.device_index != req.device_index ||
                           impl_->fp16 != resolve_request_fp16(req).on;
    if (need_load) {
        const Status loaded = load(req, events, stop);
        if (!loaded.ok) {
            Result failed;
            failed.cancelled = loaded.cancelled;
            failed.error = loaded.error;
            results.assign(texts.size(), failed);
            return results;
        }
    }
    const Status prepared = prepare_reference(req, events, stop);
    if (!prepared.ok) {
        Result failed;
        failed.cancelled = prepared.cancelled;
        failed.error = prepared.error;
        results.assign(texts.size(), failed);
        return results;
    }
    const std::filesystem::path base = gsv::utf8::to_path(req.out_wav);
    for (std::size_t i = 0; i < texts.size(); ++i) {
        if (stop.stop_requested()) {
            Result cancelled;
            cancelled.cancelled = true;
            results.resize(texts.size(), cancelled);
            break;
        }
        Request item = req;
        item.text = texts[i];
        if (texts.size() > 1 && !base.empty()) {
            const std::string suffix = "_" + std::to_string(i);
            item.out_wav = gsv::utf8::to_utf8(base.parent_path() /
                                              (base.stem().string() + suffix + base.extension().string()));
        }
        results.push_back(generate(item, events, stop));
    }
    return results;
}

void Engine::unload() {
    impl_->session.reset();
    impl_->bert = gsv::model::ScriptModule{};
    impl_->bert_on_gpu = false;
    impl_->bert_half = false;
    impl_->loaded = false;
    impl_->ref_ready = false;
    impl_->frontend_ready = false;
    impl_->frontend.reset();
}

bool Engine::loaded() const { return impl_->loaded; }
bool Engine::reference_ready() const { return impl_->ref_ready; }
std::string Engine::models_dir() const { return impl_->models_dir; }
std::string Engine::data_dir() const { return impl_->data_dir; }
bool Engine::cuda() const { return impl_->cuda; }

}  // namespace gsv
