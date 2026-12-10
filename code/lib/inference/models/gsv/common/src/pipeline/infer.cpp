#include "pipeline/infer.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/audio_decode.hpp"
#include "core/log.hpp"
#include "core/time.hpp"
#include "core/utf8.hpp"
#include "core/wav.hpp"
#include "frontend/frontend.hpp"
#include "model/compare.hpp"
#include "model/fp16_auto.hpp"
#include "model/model_set.hpp"
#include "model/script_module.hpp"
#include "model/torch_env.hpp"
#include "pipeline/audio_resample.hpp"
#include "pipeline/batch_plan.hpp"
#include "pipeline/batch_t2s.hpp"
#include "pipeline/infer_support.hpp"
#include "pipeline/v5_pipeline.hpp"
#include "pipeline/v5_session.hpp"

namespace gsv::pipeline {
namespace {
using gsv::core::Stopwatch;

constexpr std::int64_t kV5MelBins = 100;
constexpr std::int64_t kVocoderSr = 48000;
constexpr std::int64_t kSovitsSr = 32000;  // TTS.py audio_postprocess 里 fragment_interval 用的是它

// 参考音加载：.wav/.wave 仍走原 load_wav_1n（WAV 路径行为完全不变）；
// 其它格式（mp3/flac/m4a/aac/wma/ogg 等）走 core::decode_audio（Windows Media Foundation）。
torch::Tensor load_reference_audio_1n(const std::filesystem::path& path, std::int64_t* sample_rate,
                                      const char* what) {
    if (gsv::core::is_wav_path(path)) {
        return load_wav_1n(path, sample_rate, what);
    }
    std::int64_t decoded_rate = 0;
    std::vector<float> mono = gsv::core::decode_audio_mono(path, &decoded_rate);
    auto tensor = torch::from_blob(mono.data(), {1, static_cast<std::int64_t>(mono.size())},
                                   torch::TensorOptions().dtype(torch::kFloat32)).clone();
    *sample_rate = decoded_rate;
    gsv::log::info("读取 {}: {}（{} Hz）", what, gsv::utf8::to_utf8(path), decoded_rate);
    return tensor;
}
}  // namespace

int run_infer(const InferOptions& options) {
    gsv::model::initialize();
    const gsv::model::ModelFiles files = gsv::model::ModelFiles::resolve(options.models_dir);
    if (options.ref_wav.empty()) {
        gsv::log::error("--infer 需要 --ref-audio");
        return 2;
    }
    if (options.text.empty()) {
        gsv::log::error("--infer 需要 --text 或 --text-file");
        return 2;
    }

    Stopwatch total;
    gsv::log::plain("== infer: v5turbo 文本 -> 48 kHz wav ==");
    gsv::log::info("模型目录 = {}", gsv::utf8::to_utf8(files.dir));
    gsv::log::info("前端数据 = {}", gsv::utf8::to_utf8(options.data_dir));
    // 官方 TTS.py:1194-1196：seed=-1 -> random 0..2^32-1，先解析成实际种子后整次 run 都用它
    const std::int64_t actual_seed = gsv::model::resolve_seed(options.seed);
    gsv::log::info("参考文本 = {} 待合成文本 = {}，分割={}，top_k={}，speed={}，seed={}（请求 {}），cfm_steps={}，cfg_rate={}",
                   options.ref_text.substr(0, 40), options.text.substr(0, 40), options.split_method, options.top_k, options.speed,
                   actual_seed, options.seed, options.sample_steps,
                   (options.cfg_rate == options.cfg_rate) ? std::format("{:.3f}", options.cfg_rate) : std::string("默认"));

    // ---------- 1) 前端：参考文本 / 待合成文本 -> phones + bert 元组 ----------
    frontend::Frontend text_frontend;
    frontend::Options frontend_options;
    frontend_options.data_dir = options.data_dir;
    if (auto error = frontend::Frontend::create(std::move(frontend_options), &text_frontend)) {
        gsv::log::error("前端初始化失败: {} ({})", error->code, error->message);
        return 2;
    }
    // 官方 TTS.py:1298-1302：参考文本末字符不是分句标点时补「。」（en 补「.」）
    const std::string prompt_text = normalize_prompt_text(options.ref_text, options.ref_lang);
    if (prompt_text != options.ref_text) {
        gsv::log::info("参考文本已按官方补句末标点: {}", prompt_text);
    }
    frontend::Chunk prompt_chunk;
    if (auto error = text_frontend.process(prompt_text, options.ref_lang, &prompt_chunk)) {
        gsv::log::error("参考文本前端处理失败: {} ({})", error->code, error->message);
        return 2;
    }

    std::vector<frontend::Chunk> target_chunks;
    if (auto error = text_frontend.preprocess(options.text, options.text_lang, options.split_method, &target_chunks)) {
        gsv::log::error("目标文本前端处理失败: {} ({})", error->code, error->message);
        return 2;
    }
    if (target_chunks.empty()) {
        gsv::log::error("目标文本切分后为空");
        return 2;
    }
    gsv::log::info("目标文本切分为 {} 个 chunk", target_chunks.size());

    // ---------- 2) 参考音频：16k（SSL）与 32k（refprep） ----------
    std::int64_t raw_sr = 0;
    // WAV 走原路径（行为不变）；mp3/flac/m4a 等走 Media Foundation 解码（core::decode_audio）
    torch::Tensor raw = load_reference_audio_1n(options.ref_wav, &raw_sr, "参考音频");
    torch::Tensor ref16k;
    torch::Tensor ref32k;
    if (!options.ref16k_wav.empty()) {
        std::int64_t sr16 = 0;
        ref16k = load_wav_1n(options.ref16k_wav, &sr16, "ref16k（外部提供）");
        if (sr16 != 16000) {
            ref16k = resample_reference_16k(ref16k, sr16);
        }
    } else {
        // 官方 TTS.py:913-918：16k 参考音用 load_audio_gpu(..., match_librosa=True)（resampy kaiser_best）
        ref16k = resample_reference_16k(raw, raw_sr);
    }
    if (!options.ref32k_wav.empty()) {
        std::int64_t sr32 = 0;
        ref32k = load_wav_1n(options.ref32k_wav, &sr32, "ref32k（外部提供）");
        if (sr32 != 32000) {
            ref32k = resample_torchaudio(ref32k, sr32, 32000);
        }
    } else {
        ref32k = resample_torchaudio(raw, raw_sr, 32000);
    }
    gsv::log::info("ref16k = {}  ref32k = {}", gsv::model::shape_string(ref16k), gsv::model::shape_string(ref32k));

    // ---------- 3) 常驻会话：参考音预处理只做一次，模块只加载一次 ----------
    bool want_fp16 = false;
    std::string fp16_reason;
    if (options.fp16_mode == 0) {
        want_fp16 = false;
        fp16_reason = "显式 --no-fp16";
    } else if (options.fp16_mode > 0) {
        want_fp16 = options.use_cuda;
        fp16_reason = options.use_cuda ? "显式 --fp16" : "显式 --fp16 但设备是 CPU（官方 CPU 强制 fp32）";
        if (!options.use_cuda) {
            gsv::log::warn("FP16: --fp16 需要 --device cuda；当前 CPU 设备回退 fp32");
        }
    } else {
        const auto decision = gsv::model::resolve_fp16_auto(options.use_cuda, options.device_index);
        want_fp16 = decision.fp16;
        fp16_reason = "Auto: " + decision.reason;
    }
    // BERT：放在 fp16 解析之后加载（CUDA + bert_gpu.pt 时搬 GPU fp32；fp16 会话尝试 half）。
    gsv::pipeline::BertLoadOptions bert_options;
    bert_options.cpu_path = files.bert;
    bert_options.gpu_path = files.bert_gpu;
    bert_options.use_cuda = options.use_cuda;
    bert_options.try_half = want_fp16;
    bert_options.device_index = options.device_index;
    gsv::pipeline::BertLoadResult bert_load = gsv::pipeline::load_bert_module(bert_options);
    gsv::model::ScriptModule bert = std::move(bert_load.module);
    gsv::log::info("BERT: {}", bert_load.note);
    const TextFeature prompt_feature = build_text_feature(prompt_chunk, bert);
    gsv::log::info("参考文本: norm={} phones={}", prompt_chunk.norm_text, prompt_feature.tokens);
    V5SessionOptions session_options;
    session_options.models_dir = files.dir;
    session_options.gpt_models_dir = options.gpt_weights;
    session_options.sovits_checkpoint = options.sovits_weights;
    session_options.sovits_base = options.sovits_base;
    session_options.device = options.use_cuda ? ComputeDevice::Cuda : ComputeDevice::Cpu;
    session_options.device_index = options.device_index;
    session_options.fp16 = want_fp16;
    gsv::log::info("FP16: {}（{}）", want_fp16 ? "on" : "off", fp16_reason);
    V5Session session(std::move(session_options));
    session.warm_up();
    if (want_fp16) {
        gsv::log::info("FP16 模块表: {}", session.fp16_summary());
    }
    gsv::log::info("常驻模块约 {:.0f} MB（设备={}，cfm={}）；参考音预处理开始", session.resident_megabytes(),
                   options.use_cuda ? "cuda" : "cpu", session.cfm_on_gpu() ? "gpu" : "cpu");
    ReferenceCache reference = session.prepare_reference(ref16k, ref32k, prompt_feature.phones);

    for (int run_index = 0; run_index < options.repeat; ++run_index) {
    session.seed(actual_seed, run_index == 0);
    if (options.repeat > 1) {
        gsv::log::plain("======== run {}/{} ========", run_index + 1, options.repeat);
    }
    const Stopwatch run_timer;
    // ---------- 4) 逐 chunk 合成 ----------
    const bool streaming = !options.stream_dir.empty();
    const bool return_fragment = options.return_fragment && !streaming;  // 官方 return_fragment 语义（逐文本段）
    std::vector<torch::Tensor> fragments;
    std::vector<double> stream_times;
    std::int64_t stream_chunk_offset = 0;  // 跨 frontend chunk 的全局序号（每次 synthesize 内部从 0 开始）
    if (streaming) {
        std::filesystem::create_directories(options.stream_dir);
        gsv::log::plain("流式模式（逐 CFM 块）：每个 chunk 生成后立刻写入 {}", gsv::utf8::to_utf8(options.stream_dir));
    }
    // 官方 return_fragment：按文本 chunk 逐段返回；每段写一个 wav（含官方 audio_postprocess 的
    // 峰值归一化 + int(32000*interval) 静音），另外仍写拼接后的整段 out_wav。
    std::filesystem::path fragment_dir;
    std::vector<double> fragment_seconds;
    if (return_fragment) {
        std::string dir_name = options.out_wav.stem().string() + "_fragments";
        if (options.repeat > 1) {
            dir_name += "_run" + std::to_string(run_index + 1);
        }
        fragment_dir = options.out_wav.parent_path() / dir_name;
        std::filesystem::create_directories(fragment_dir);
        gsv::log::plain("分段返回模式（官方 return_fragment）：每个文本段写 {}", gsv::utf8::to_utf8(fragment_dir));
    }
    const auto write_chunk_wav = [&](std::int64_t index, const torch::Tensor& wav) {
        torch::Tensor audio = wav.reshape({-1}).to(torch::kFloat32);
        const double peak = audio.abs().max().item<double>();
        if (peak > 1.0) {
            audio = audio / peak;
        }
        std::vector<float> samples(audio.data_ptr<float>(), audio.data_ptr<float>() + audio.numel());
        if (options.fragment_interval > 0.0) {
            const auto tail = static_cast<std::size_t>(static_cast<std::int64_t>(kSovitsSr * options.fragment_interval));
            samples.insert(samples.end(), tail, 0.0F);
        }
        const std::int64_t global_index = stream_chunk_offset++;
        char name[64];
        if (options.repeat > 1) {
            std::snprintf(name, sizeof(name), "run%d_chunk_%03lld.wav", run_index + 1,
                          static_cast<long long>(global_index));
        } else {
            std::snprintf(name, sizeof(name), "chunk_%03lld.wav", static_cast<long long>(global_index));
        }
        core::WavSpec spec;
        spec.sample_rate = static_cast<int>(kVocoderSr);
        spec.channels = 1;
        core::write_wav_pcm16(options.stream_dir / name, samples, samples.size() / 1, spec);
        stream_times.push_back(static_cast<double>(samples.size()) / kVocoderSr);
        gsv::log::plain("  [stream] chunk {} -> {}（{:.2f} s，含尾部静音）", index, name, stream_times.back());
    };
    // ---------- 4a) 批量 T2S 路径（--batch-size > 1；阶段 1，见 docs/batch_infer_design.md） ----------
    // 官方 v5：只有 T2S 批采样，VITS/CFM 逐条串行；流式/分段返回官方也不开 bucket，这里回退逐条。
    const bool batch_requested = options.batch_size > 1;
    const bool batch_mode = batch_requested && !streaming && !return_fragment;
    if (batch_requested && !batch_mode) {
        gsv::log::warn("--batch-size>1 与 --stream-dir/--return-fragment 互斥（官方这两种模式也不用 batch），回退逐条合成");
    }
    if (batch_mode && !session.batch_t2s_available()) {
        gsv::log::error("--batch-size>1 需要模型目录里的 t2s_batch.pt（tools/py/export_v5.py --batch 导出），当前缺失: {}",
                        gsv::utf8::to_utf8(session.models_dir() / "t2s_batch.pt"));
        return 2;
    }
    double total_synth_seconds = 0.0;
    if (batch_mode) {
        std::vector<TextFeature> target_features(target_chunks.size());
        std::vector<std::int64_t> norm_lengths(target_chunks.size());
        for (std::size_t i = 0; i < target_chunks.size(); ++i) {
            target_features[i] = build_text_feature(target_chunks[i], bert);
            norm_lengths[i] = static_cast<std::int64_t>(gsv::utf8::length(target_chunks[i].norm_text));
        }
        BatchPlanOptions plan_options;
        plan_options.batch_size = options.batch_size;
        plan_options.threshold = options.batch_threshold;
        plan_options.split_bucket = options.split_bucket;
        const std::vector<BatchGroup> groups = plan_text_batches(norm_lengths, plan_options);
        std::size_t max_group = 0;
        for (const BatchGroup& group : groups) max_group = std::max(max_group, group.indices.size());
        gsv::log::plain("批量 T2S 模式（阶段 1）：chunks={}，batch_size={}，threshold={:.2f}，split_bucket={}，"
                        "分组={} 组（最大 {} 条）",
                        target_chunks.size(), options.batch_size, options.batch_threshold,
                        plan_options.split_bucket ? "on" : "off", groups.size(), max_group);
        std::vector<torch::Tensor> ordered_fragments(target_chunks.size());
        double t2s_total = 0.0;
        for (std::size_t gi = 0; gi < groups.size(); ++gi) {
            const BatchGroup& group = groups[gi];
            BatchT2SRequest request;
            request.phones0 = prompt_feature.phones;
            // build_text_feature 的 bert 是 [T,1024]（v5 管线内部自己 .T）；batch 图要 [B,1024,L]
            request.bert0 = prompt_feature.bert.t().contiguous();
            request.top_k = options.top_k;
            request.top_p = options.top_p;
            request.temperature = options.temperature;
            request.repetition_penalty = options.repetition_penalty;
            request.items.reserve(group.indices.size());
            std::string group_desc;
            for (const std::size_t idx : group.indices) {
                request.items.push_back(BatchT2SItem{target_features[idx].phones,
                                                      target_features[idx].bert.t().contiguous()});
                if (!group_desc.empty()) group_desc += ",";
                group_desc += std::to_string(idx);
            }
            BatchT2SResult t2s = session.run_batch_t2s(reference, request);
            t2s_total += t2s.seconds;
            std::string counts_text;
            for (const std::int64_t count : t2s.token_counts) {
                if (!counts_text.empty()) counts_text += ",";
                counts_text += std::to_string(count);
            }
            gsv::log::plain("[batch {}/{}] chunks=[{}] token_counts=[{}]（t2s {:.2f}s）", gi + 1, groups.size(),
                            group_desc, counts_text, t2s.seconds);
            for (std::size_t j = 0; j < group.indices.size(); ++j) {
                const std::size_t idx = group.indices[j];
                const frontend::Chunk& chunk = target_chunks[idx];
                const TextFeature& feature = target_features[idx];
                gsv::log::plain("[infer] chunk {}/{}（batch {} 第 {} 条）: norm={} phones={}", idx + 1,
                                target_chunks.size(), gi + 1, j + 1, chunk.norm_text.substr(0, 60), feature.tokens);
                PipelineInputs inputs;
                inputs.ref16k = ref16k;
                inputs.ref32k = ref32k;
                inputs.phones0 = prompt_feature.phones;
                inputs.phones1 = feature.phones;
                inputs.bert0 = prompt_feature.bert;
                inputs.bert1 = feature.bert;
                inputs.top_k = torch::full({1}, options.top_k, torch::TensorOptions().dtype(torch::kLong));
                inputs.top_p = options.top_p;
                inputs.temperature = options.temperature;
                inputs.repetition_penalty = options.repetition_penalty;
                inputs.speed = options.speed;
                inputs.seed = actual_seed;
                inputs.sample_steps = options.sample_steps;
                inputs.cfg_rate = options.cfg_rate;
                inputs.cache_dit = options.cache_dit;
                PipelineOptions pipeline_options;
                pipeline_options.reseed = false;  // RNG 在整次 run_infer 开始处只种一次（与官方一致）
                pipeline_options.keep_chunks = false;
                const Stopwatch chunk_timer;
                PipelineOutput output =
                    session.synthesize_from_semantic(reference, inputs, t2s.pred_semantic[j], pipeline_options);
                total_synth_seconds += chunk_timer.elapsed();
                torch::Tensor audio = output.wav.reshape({-1}).to(torch::kFloat32);
                const double peak = audio.abs().max().item<double>();
                if (peak > 1.0) {
                    audio = audio / peak;  // 与 TTS.py audio_postprocess 的防爆音一致
                }
                ordered_fragments[idx] = audio;
                gsv::log::info("chunk {} 完成: {:.2f} s 音频，累计合成 {:.2f} s", idx + 1,
                               static_cast<double>(audio.numel()) / kVocoderSr, total_synth_seconds);
            }
        }
        // 恢复原始 chunk 顺序并拼接（与逐条路径相同的后处理：峰值归一化已在上面做，这里加段间静音）
        for (std::size_t i = 0; i < ordered_fragments.size(); ++i) {
            if (ordered_fragments[i].numel() == 0) {
                throw std::runtime_error("批量路径缺少 chunk " + std::to_string(i) + " 的输出");
            }
            fragments.push_back(ordered_fragments[i]);
            if (options.fragment_interval > 0.0) {
                const auto tail = static_cast<std::int64_t>(kSovitsSr * options.fragment_interval);
                fragments.push_back(torch::zeros({tail}, torch::TensorOptions().dtype(torch::kFloat32)));
            }
        }
        gsv::log::plain("== 批量 T2S 完成：{} 组 / {} chunk，T2S 合计 {:.2f}s，整段合成 {:.2f}s ==", groups.size(),
                        target_chunks.size(), t2s_total, total_synth_seconds);
    } else {
    for (std::size_t index = 0; index < target_chunks.size(); ++index) {
        const frontend::Chunk& chunk = target_chunks[index];
        TextFeature target_feature = build_text_feature(chunk, bert);
        gsv::log::plain("[infer] chunk {}/{}: norm={} phones={}", index + 1, target_chunks.size(),
                        chunk.norm_text.substr(0, 60), target_feature.tokens);
        PipelineInputs inputs;
        inputs.ref16k = ref16k;
        inputs.ref32k = ref32k;
        inputs.phones0 = prompt_feature.phones;
        inputs.phones1 = target_feature.phones;
        inputs.bert0 = prompt_feature.bert;
        inputs.bert1 = target_feature.bert;
        inputs.top_k = torch::full({1}, options.top_k, torch::TensorOptions().dtype(torch::kLong));
        inputs.top_p = options.top_p;
        inputs.temperature = options.temperature;
        inputs.repetition_penalty = options.repetition_penalty;
        inputs.speed = options.speed;
        inputs.seed = actual_seed;
        inputs.sample_steps = options.sample_steps;
        inputs.cfg_rate = options.cfg_rate;
        inputs.cache_dit = options.cache_dit;
        PipelineOptions pipeline_options;
        pipeline_options.reseed = false;  // RNG 在整次 run_infer 开始时只种一次（与 Python TTS.run 一致）
        pipeline_options.keep_chunks = false;
        if (streaming) {
            pipeline_options.chunk_wav_callback = write_chunk_wav;
        }
        Stopwatch chunk_timer;
        PipelineOutput output = session.synthesize(reference, inputs, pipeline_options);
        total_synth_seconds += chunk_timer.elapsed();
        if (!streaming) {
            torch::Tensor audio = output.wav.reshape({-1}).to(torch::kFloat32);
            const double peak = audio.abs().max().item<double>();
            if (peak > 1.0) {
                audio = audio / peak;  // 与 TTS.py audio_postprocess 的防爆音一致
            }
            if (return_fragment) {
                // 官方 return_fragment：把本段作为独立片段落盘（含追加静音），便于逐段 A/B；
                // 拼接后的整段 wav 仍在循环外统一写出。
                std::vector<float> samples(audio.data_ptr<float>(), audio.data_ptr<float>() + audio.numel());
                if (options.fragment_interval > 0.0) {
                    const auto tail = static_cast<std::size_t>(
                        static_cast<std::int64_t>(kSovitsSr * options.fragment_interval));
                    samples.insert(samples.end(), tail, 0.0F);
                }
                char name[64];
                std::snprintf(name, sizeof(name), "fragment_%03lld.wav", static_cast<long long>(index));
                core::WavSpec fragment_spec;
                fragment_spec.sample_rate = static_cast<int>(kVocoderSr);
                fragment_spec.channels = 1;
                core::write_wav_pcm16(fragment_dir / name, samples, samples.size(), fragment_spec);
                fragment_seconds.push_back(static_cast<double>(samples.size()) / kVocoderSr);
                gsv::log::plain("  [fragment] 段 {} -> {}（{:.2f} s，含尾部静音）", index + 1, name,
                                fragment_seconds.back());
            }
            fragments.push_back(audio);
            if (options.fragment_interval > 0.0) {
                const auto tail = static_cast<std::int64_t>(kSovitsSr * options.fragment_interval);
                fragments.push_back(torch::zeros({tail}, torch::TensorOptions().dtype(torch::kFloat32)));
            }
            gsv::log::info("chunk {} 完成: {:.2f} s 音频，累计合成 {:.2f} s", index + 1,
                           static_cast<double>(audio.numel()) / kVocoderSr, total_synth_seconds);
        }
    }
    }  // end batch_mode / 逐条路径

    if (return_fragment) {
        double fragment_total = 0.0;
        for (const double seconds : fragment_seconds) {
            fragment_total += seconds;
        }
        gsv::log::plain("== 分段返回完成（官方 return_fragment）：{} 段，共 {:.2f} s 音频（含段间静音），目录 {} ==",
                        fragment_seconds.size(), fragment_total, gsv::utf8::to_utf8(fragment_dir));
    }
    if (streaming) {
        double stream_seconds = 0.0;
        for (const double seconds : stream_times) {
            stream_seconds += seconds;
        }
        gsv::log::plain("== 流式输出完成：{} 块，共 {:.2f} s 音频（含片段间静音），目录 {}，合成总耗时 {:.2f} s ==",
                        stream_times.size(), stream_seconds, gsv::utf8::to_utf8(options.stream_dir),
                        total_synth_seconds);
    } else {
        torch::Tensor full = torch::cat(fragments, 0).contiguous();
        std::vector<float> samples(full.data_ptr<float>(), full.data_ptr<float>() + full.numel());
        const std::size_t frames = samples.size();
        if (frames == 0) {
            gsv::log::error("合成结果为空");
            return 1;
        }
        std::filesystem::path out_path = options.out_wav;
        if (options.repeat > 1) {
            const std::string suffix = "_run" + std::to_string(run_index + 1);
            out_path = out_path.parent_path() / (out_path.stem().string() + suffix + out_path.extension().string());
        }
        core::WavSpec spec;
        spec.sample_rate = static_cast<int>(kVocoderSr);
        spec.channels = 1;
        core::write_wav_pcm16(out_path, samples, frames, spec);
        gsv::log::plain("== 输出: {}（48 kHz / mono / PCM16，{:.2f} s）run {}/{} 耗时 {:.2f} s ==",
                        gsv::utf8::to_utf8(out_path), static_cast<double>(frames) / kVocoderSr, run_index + 1,
                        options.repeat, run_timer.elapsed());
    }
    }  // for (run_index)

    gsv::log::plain("== 全部 {} 次 run 完成，总耗时 {:.2f} s ==", options.repeat, total.elapsed());
    return 0;
}

}  // namespace gsv::pipeline
