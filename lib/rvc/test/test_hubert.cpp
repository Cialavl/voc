// rvc_test_hubert —— HuBERT（HF wav2vec2 前端）的数值对齐测试。
//
// 参考张量：rvc_cpp/out/ref（由 tools/ref/dump_reference.py 生成）
//   input_16k   float32 [51200]        16 kHz 合成语音
//   hubert_v1   float32 [1, 159, 256]  hidden_states[9] + final_proj
//   hubert_v2   float32 [1, 159, 768]  last_hidden_state
// 权重：assets/hubert_base/{pytorch_model.bin, config.json}
//
// 从仓库根目录运行（相对路径基于当前目录）：
//   .\rvc_cpp\out\bin\rvc_test_hubert.exe

#include "rvc/io/checkpoint.hpp"
#include "rvc/models/hubert.hpp"
#include "test_util.hpp"

#include <torch/torch.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kTolerance = 1e-4;
constexpr const char* kCheckpointPath = "assets/hubert_base/pytorch_model.bin";
constexpr const char* kConfigPath = "assets/hubert_base/config.json";

double elapsed_ms(std::chrono::steady_clock::time_point started) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
}

/// 期望调用抛异常（非法输入路径）。
template <typename Function>
bool expect_throw(const char* name, Function&& function) {
    try {
        std::forward<Function>(function)();
    } catch (const std::exception& error) {
        std::printf("[PASS] %-24s threw: %s\n", name, error.what());
        return true;
    }
    std::printf("[FAIL] %-24s did not throw\n", name);
    return false;
}

/// 期望 std::expected 返回错误（加载失败路径）。
template <typename Function>
bool expect_error(const char* name, Function&& function) {
    auto result = std::forward<Function>(function)();
    if (!result) {
        std::printf("[PASS] %-24s rejected: %s\n", name, result.error().c_str());
        return true;
    }
    std::printf("[FAIL] %-24s unexpectedly succeeded\n", name);
    return false;
}

}  // namespace

int main() {
    std::printf("=== rvc_test_hubert ===\n");

    auto refs = rvc::test::load_refs();
    const auto& audio = refs.at("input_16k");
    const auto& expected_v1 = refs.at("hubert_v1");
    const auto& expected_v2 = refs.at("hubert_v2");
    std::printf("[ref] input_16k %s / hubert_v1 %s / hubert_v2 %s\n",
                rvc::io::format_shape(audio).c_str(),
                rvc::io::format_shape(expected_v1).c_str(),
                rvc::io::format_shape(expected_v2).c_str());

    const auto load_started = std::chrono::steady_clock::now();
    auto checkpoint = rvc::io::load_checkpoint(kCheckpointPath);
    if (!checkpoint) {
        std::printf("[FATAL] %s\n", checkpoint.error().c_str());
        return 2;
    }
    auto model = rvc::models::HubertModel::load(*checkpoint, kConfigPath);
    if (!model) {
        std::printf("[FATAL] %s\n", model.error().c_str());
        return 2;
    }
    std::printf("[load] checkpoint + model %.0f ms（%zu 个顶层张量）\n", elapsed_ms(load_started),
                checkpoint->metadata.size());

    rvc::test::Report report;
    int extra_failures = 0;

    // ---- v2: last_hidden_state（2-D 输入 [1, N]）----
    const auto v2_started = std::chrono::steady_clock::now();
    const auto v2 = (*model)->extract(audio.view({1, -1}), /*v1=*/false);
    std::printf("[run] hubert_v2 %.0f ms -> %s\n", elapsed_ms(v2_started),
                rvc::io::format_shape(v2).c_str());
    report.check("hubert_v2", v2, expected_v2, kTolerance);

    // ---- v1: hidden_states[9] + final_proj（1-D 输入 [N]）----
    const auto v1_started = std::chrono::steady_clock::now();
    const auto v1 = (*model)->extract(audio, /*v1=*/true);
    std::printf("[run] hubert_v1 %.0f ms -> %s\n", elapsed_ms(v1_started),
                rvc::io::format_shape(v1).c_str());
    report.check("hubert_v1", v1, expected_v1, kTolerance);

    // ---- 确定性：同一输入重复推理必须逐位一致（eval、无随机性）----
    const auto v2_repeat = (*model)->extract(audio.view({1, -1}), /*v1=*/false);
    report.check("hubert_v2_repeat", v2_repeat, v2, 0.0);

    // ---- 动态长度：16000 采样 → 49 帧（7 层 conv 的帧数公式与不同 T 的推理路径）----
    {
        const auto short_audio = audio.slice(0, 0, 16000).contiguous();
        const auto short_v2 = (*model)->extract(short_audio, /*v1=*/false);
        const auto short_v1 = (*model)->extract(short_audio.view({1, -1}), /*v1=*/true);
        const bool shape_ok = short_v2.sizes().vec() == std::vector<int64_t>{1, 49, 768} &&
                              short_v1.sizes().vec() == std::vector<int64_t>{1, 49, 256};
        const bool finite_ok = torch::isfinite(short_v2).all().item<bool>() &&
                               torch::isfinite(short_v1).all().item<bool>();
        if (shape_ok && finite_ok) {
            std::printf("[PASS] %-24s v2=%s v1=%s\n", "extract_dynamic_length",
                        rvc::io::format_shape(short_v2).c_str(),
                        rvc::io::format_shape(short_v1).c_str());
        } else {
            ++extra_failures;
            std::printf("[FAIL] %-24s shape_ok=%d finite_ok=%d v2=%s v1=%s\n", "extract_dynamic_length",
                        static_cast<int>(shape_ok), static_cast<int>(finite_ok),
                        rvc::io::format_shape(short_v2).c_str(),
                        rvc::io::format_shape(short_v1).c_str());
        }
    }

    // ---- 最短可推理长度边界：400 采样 → 1 帧；399 采样 → 抛异常 ----
    {
        const auto boundary = (*model)->extract(torch::zeros({400}, torch::kFloat32), /*v1=*/false);
        const bool boundary_ok = boundary.sizes().vec() == std::vector<int64_t>{1, 1, 768};
        if (boundary_ok) {
            std::printf("[PASS] %-24s -> %s\n", "extract_min_length",
                        rvc::io::format_shape(boundary).c_str());
        } else {
            ++extra_failures;
            std::printf("[FAIL] %-24s unexpected shape %s\n", "extract_min_length",
                        rvc::io::format_shape(boundary).c_str());
        }
        if (!expect_throw("extract_below_min_length", [&model] {
                (void)(*model)->extract(torch::zeros({399}, torch::kFloat32), /*v1=*/false);
            })) {
            ++extra_failures;
        }
    }

    // ---- 加载错误路径 ----
    if (!expect_error("load_missing_config", [&checkpoint] {
            return rvc::models::HubertModel::load(*checkpoint,
                                                  "assets/hubert_base/not_exists_config.json");
        })) {
        ++extra_failures;
    }
    const rvc::io::Checkpoint empty_checkpoint;
    if (!expect_error("load_empty_checkpoint", [&empty_checkpoint] {
            return rvc::models::HubertModel::load(empty_checkpoint, kConfigPath);
        })) {
        ++extra_failures;
    }

    // ---- 推理输入错误路径 ----
    if (!expect_throw("extract_float64", [&model, &audio] {
            (void)(*model)->extract(audio.to(torch::kFloat64), /*v1=*/true);
        })) {
        ++extra_failures;
    }
    if (!expect_throw("extract_3d_input", [&model, &audio] {
            (void)(*model)->extract(audio.view({1, 1, -1}), /*v1=*/false);
        })) {
        ++extra_failures;
    }
    if (!expect_throw("extract_too_short", [&model] {
            (void)(*model)->extract(torch::zeros({100}, torch::kFloat32), /*v1=*/true);
        })) {
        ++extra_failures;
    }

    const int failures = report.failures() + extra_failures;
    if (failures != 0) {
        std::printf("[FAIL] rvc_test_hubert: %d 项失败\n", failures);
        return 1;
    }
    std::printf("[PASS] rvc_test_hubert: 全部通过\n");
    return 0;
}
