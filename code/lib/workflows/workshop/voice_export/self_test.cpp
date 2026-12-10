#include "lib/workflows/workshop/voice_export/vocsp.h"

#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"

#include "lib/audio/codec/audio_source.h"
#include "lib/workflows/workshop/voice_export/emotion.h"
#include "lib/workflows/workshop/slicing/energy.h"
#include "lib/workflows/workshop/voice_export/profile.h"
#include "lib/workflows/workshop/slicing/segmenter.h"
#include "lib/foundation/text/similarity.h"
#include "lib/foundation/text/text_blocks.h"
#include "lib/audio/codec/wav_io.h"

#include <torch/torch.h>

#include <cmath>
#include <cstdint>
#include <format>
#include <string>
#include <string_view>
#include <vector>

import voc.inference.whisper;

namespace voc::vocsp {
namespace {

int failures = 0;

void report(const Events& events, bool ok, std::string_view name, std::string_view detail = {}) {
    if (!ok) ++failures;
    if (events.log)
        events.log(ok ? Level::Success : Level::Error,
                   detail.empty() ? std::format("[{}] {}", ok ? "OK" : "FAIL", name)
                                  : std::format("[{}] {} — {}", ok ? "OK" : "FAIL", name, detail));
}

std::string temp_dir() {
    return voc::path_join(voc::path_join(std::string("out"), "tmp"), "vocsp_selftest");
}

std::vector<float> synth_speech_like(int sample_rate) {
    // 4 秒：有声段 [0,1.0) [1.4,2.2) [2.6,4.0)，其余为静音；有声段用 220Hz + 谐波
    std::vector<float> signal(static_cast<std::size_t>(4 * sample_rate), 0.0f);
    auto fill = [&](double from, double to) {
        const auto begin = static_cast<std::size_t>(from * sample_rate);
        const auto end = std::min<std::size_t>(signal.size(), static_cast<std::size_t>(to * sample_rate));
        for (auto i = begin; i < end; ++i) {
            const double t = static_cast<double>(i) / sample_rate;
            signal[i] = static_cast<float>(0.3 * std::sin(2.0 * 3.14159265358979 * 220.0 * t) +
                                           0.1 * std::sin(2.0 * 3.14159265358979 * 440.0 * t));
        }
    };
    fill(0.0, 1.0);
    fill(1.4, 2.2);
    fill(2.6, 4.0);
    return signal;
}

bool has_valley_near(const EnergyTrace& trace, double t, double tolerance) {
    for (const double v : trace.valleys)
        if (std::abs(v - t) <= tolerance) return true;
    return false;
}

} // namespace

int self_test(const Events& events, std::string_view media_probe, std::string_view whisper_model) {
    failures = 0;
    if (events.log) events.log(Level::Stage, "=== vocsp 自检 ===");

    // 1) 运行时环境
    report(events, true, "libtorch", TORCH_VERSION);
    report(events, true, "CUDA 可用", torch::cuda::is_available() ? "是" : "否（能量分析将走 CPU）");

    const std::string tmp = temp_dir();
    voc::ensure_directory(voc::path_join("out", "tmp"));
    voc::ensure_directory(tmp);

    // 2) WAV 往返
    {
        const std::string path = voc::path_join(tmp, "roundtrip.wav");
        const auto signal = synth_speech_like(24000);
        write_wav(path, signal, 24000);
        const auto back = read_wav(path);
        report(events, back.sample_rate == 24000 && back.mono.size() == signal.size(), "WAV 往返",
               std::format("{} Hz / {} 采样", back.sample_rate, back.mono.size()));
    }

    // 3) 文本处理
    {
        const auto blocks = split_blocks("第一段。\n第二行\n\n  \n第三段。\n");
        report(events, blocks.size() == 2, "空行分段", std::format("{} 段", blocks.size()));
        report(events, normalize_text("  “你好”  世界  ") == "你好 世界", "文本规范化",
               normalize_text("  “你好”  世界  "));
        report(events, count_chars("你好，世界！") == 4, "有效字数",
               std::to_string(count_chars("你好，世界！")));
    }

    // 4) 能量谷分析（CPU / CUDA 一致性 + 位置正确性）
    {
        const auto signal = synth_speech_like(24000);
        EnergyParams cpu_params;
        cpu_params.sample_rate = 24000;
        cpu_params.prefer_cuda = false;
        const auto cpu = analyze_energy(signal, cpu_params);

        report(events, has_valley_near(cpu, 1.2, 0.3) && has_valley_near(cpu, 2.4, 0.3), "能量谷定位",
               std::format("{} 个候选", cpu.valleys.size()));

        if (torch::cuda::is_available()) {
            EnergyParams gpu_params = cpu_params;
            gpu_params.prefer_cuda = true;
            std::string diagnostics;
            const auto gpu = analyze_energy(signal, gpu_params, &diagnostics);
            double max_diff = 0.0;
            if (gpu.frames.size() == cpu.frames.size())
                for (std::size_t i = 0; i < cpu.frames.size(); ++i)
                    max_diff = std::max(max_diff, std::abs(static_cast<double>(gpu.frames[i]) - cpu.frames[i]));
            report(events, gpu.on_cuda && gpu.frames.size() == cpu.frames.size() && max_diff < 1e-5,
                   "CUDA 与 CPU 结果一致",
                   std::format("{} 帧，最大偏差 {:.2e}（{}）", gpu.frames.size(), max_diff, diagnostics));
        }
    }

    // 5) profile.pt 写入 / 读取
    {
        const std::string path = voc::path_join(tmp, "profile_module.pt");
        const std::vector<float> chunk(24000, 0.1f);   // 1 秒
        const auto info = write_profile(chunk, 2048, 3, path);
        std::string error;
        const bool ok = verify_profile(path, info.frames, error);
        report(events, ok, "profile.pt 往返",
               ok ? std::format("{} 帧，格式 {}{}", info.frames,
                                info.format == ProfileFormat::ScriptModule ? "TorchScript 模块"
                                                                           : "张量向量（回退）",
                                info.detail.empty() ? std::string() : "：" + info.detail)
                  : error);
    }

    // 6) 兼容读取旧格式（张量元组）
    {
        const std::string path = voc::path_join(tmp, "profile_tuple.pt");
        auto wav = torch::zeros({1, 1, 2048 * 2 + 2048 * 3}, torch::kFloat32);
        auto dur = torch::tensor({2}, torch::kLong);
        torch::save(std::vector<torch::Tensor>{wav, dur}, path);
        std::string error;
        report(events, verify_profile(path, 2, error), "张量向量格式兼容", error);
    }

    // 6.5) 文本相似度（difflib 口径）
    {
        const double same = sequence_ratio("你好世界", "你好世界");
        const double partial = sequence_ratio("你好世界", "你好朋友");
        report(events, std::abs(same - 1.0) < 1e-9 && std::abs(partial - 0.5) < 1e-9, "文本相似度",
               std::format("相同={:.2f} 部分={:.2f}", same, partial));
    }

    // 7) 真实媒体解码
    if (!media_probe.empty()) {
        try {
            const auto audio = decode_audio(std::string(media_probe), 24000);
            report(events, audio.sample_rate == 24000 && audio.seconds() > 1.0, "媒体解码",
                   std::format("{:.1f}s / {} 采样", audio.seconds(), audio.mono.size()));
        } catch (const std::exception& e) {
            report(events, false, "媒体解码", e.what());
        }
    }

    // 8) 端到端分割（合成音频 + 两段文本）
    {
        const auto signal = synth_speech_like(24000);
        EnergyParams params;
        params.sample_rate = 24000;
        const auto trace = analyze_energy(signal, params);
        const std::vector<std::string> blocks{"第一段测试。", "第二段测试。"};
        SegmentOptions options;
        options.sample_rate = 24000;
        const auto segments = segment_blocks(signal, blocks, trace, options);
        const bool ok = segments.size() == blocks.size() && segments[0].end > segments[0].start &&
                        segments[1].start == segments[0].end;
        report(events, ok, "顺序分割",
               std::format("{} 段，边界 {:.2f}s / {:.2f}s", segments.size(),
                           segments.empty() ? 0.0 : segments[0].end,
                           segments.size() > 1 ? segments[1].end : 0.0));
    }

    // 9) ASR 后端（需要模型文件）
    if (!whisper_model.empty()) {
        std::string error;
        auto asr = WhisperSession::open({.model_path = std::string(whisper_model)}, error);
        if (!asr) {
            report(events, false, "whisper 初始化", error);
        } else if (media_probe.empty()) {
            report(events, true, "whisper 初始化", asr->using_gpu() ? "GPU" : "CPU");
        } else {
            try {
                AudioBuffer audio = decode_audio(std::string(media_probe));
                resample_sinc(audio, 16000);
                const std::size_t head = std::min<std::size_t>(audio.mono.size(), 16000u * 20u);
                const std::vector<float> chunk(audio.mono.begin(), audio.mono.begin() + static_cast<std::ptrdiff_t>(head));
                AsrResult result;
                if (!asr->transcribe(chunk, "zh", result, error)) {
                    report(events, false, "whisper 转写", error);
                } else {
                    const auto preview = result.text.size() > 40 ? result.text.substr(0, 40) + "…" : result.text;
                    report(events, !result.tokens.empty(), "whisper 转写",
                           std::format("{} tokens / {:.1f}s / {}：{}", result.tokens.size(), result.seconds,
                                       asr->using_gpu() ? "GPU" : "CPU", preview));
                }
            } catch (const std::exception& e) {
                report(events, false, "whisper 转写", e.what());
            }
        }
    }

    if (events.log)
        events.log(failures == 0 ? Level::Success : Level::Error,
                   failures == 0 ? "自检全部通过" : std::format("自检失败 {} 项", failures));
    return failures;
}

} // namespace voc::vocsp
