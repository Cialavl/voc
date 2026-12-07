// rvc_test_rmvpe —— RMVPE 音高提取逐阶段数值对齐测试。
//
// 输入：rvc_cpp/out/ref/input_16k（16 kHz 合成语音，51200 采样）
// 参考：rmvpe_mel (1,128,321)、rmvpe_hidden (1,321,360)、rmvpe_f0 (321)
// 容差：mel / hidden max_abs <= 1e-4，f0 max_abs <= 1e-3（解码含 argmax，放大 1 个 cents
//       约 0.06%，故按任务要求放宽到 1e-3）。
//
// 必须从仓库根目录运行（相对路径 assets/...、rvc_cpp/out/ref）。

#include "rvc/io/checkpoint.hpp"
#include "rvc/models/rmvpe.hpp"
#include "test_util.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr int64_t kAudioSamples = 51200;
constexpr int64_t kMelBins = 128;
constexpr int64_t kFrames = 321;
constexpr int64_t kNCents = 360;
constexpr int64_t kUnalignedFrames = 100;  // 非 32 的倍数，验证 mel2hidden 的补零/截断

std::vector<float> to_float_vector(const torch::Tensor& tensor) {
    const torch::Tensor flat = tensor.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
    const float* data = flat.data_ptr<float>();
    return std::vector<float>(data, data + flat.numel());
}

bool same_shape(const torch::Tensor& tensor, std::initializer_list<int64_t> expected) {
    if (tensor.dim() != static_cast<int64_t>(expected.size())) {
        return false;
    }
    int64_t axis = 0;
    for (const int64_t dim : expected) {
        if (tensor.size(axis) != dim) {
            return false;
        }
        ++axis;
    }
    return true;
}

double elapsed_ms(std::chrono::steady_clock::time_point started) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
}

/// 定位数值差异用：打印 |actual - expected| 最大的若干元素。
void print_top_diffs(const std::string& name, const torch::Tensor& actual, const torch::Tensor& expected,
                     int64_t limit = 5) {
    const torch::Tensor a = actual.detach().to(torch::kCPU).to(torch::kFloat64).contiguous();
    const torch::Tensor e = expected.detach().to(torch::kCPU).to(torch::kFloat64).contiguous();
    if (a.sizes() != e.sizes()) {
        std::printf("[diff] %s 形状不一致：%s vs %s\n", name.c_str(),
                    rvc::io::format_shape(a).c_str(), rvc::io::format_shape(e).c_str());
        return;
    }
    const torch::Tensor diff = (a - e).abs().flatten();
    const torch::Tensor flat_a = a.flatten();
    const torch::Tensor flat_e = e.flatten();
    const int64_t count = std::min<int64_t>(limit, diff.numel());
    const auto top = diff.topk(count);
    const torch::Tensor top_values = std::get<0>(top);
    const torch::Tensor top_indices = std::get<1>(top);
    std::printf("[diff] %s 最大 %lld 个差异：\n", name.c_str(), static_cast<long long>(count));
    for (int64_t i = 0; i < count; ++i) {
        const int64_t index = top_indices[i].item<int64_t>();
        std::printf("  idx=%-8lld actual=%.9g expected=%.9g diff=%.3e\n", static_cast<long long>(index),
                    flat_a[index].item<double>(), flat_e[index].item<double>(),
                    top_values[i].item<double>());
    }
}

}  // namespace

int run_test();

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        return run_test();
    } catch (const std::exception& error) {
        std::printf("[FATAL] 未捕获异常：%s\n", error.what());
        return 3;
    }
}

int run_test() {
    auto refs = rvc::test::load_refs();
    for (const char* name : {"input_16k", "rmvpe_mel", "rmvpe_hidden", "rmvpe_f0"}) {
        if (!refs.contains(name)) {
            std::printf("[FATAL] 参考张量缺少 %s（先跑 tools/ref/dump_reference.py）\n", name);
            return 2;
        }
    }

    const torch::Tensor& ref_input = refs.at("input_16k");
    std::printf("[input] input_16k %s\n", rvc::io::format_shape(ref_input).c_str());
    if (ref_input.dim() != 1 || ref_input.numel() != kAudioSamples) {
        std::printf("[FATAL] input_16k 期望 (51200) float32\n");
        return 2;
    }

    const auto checkpoint = rvc::io::load_checkpoint("assets/rmvpe/rmvpe.pt");
    if (!checkpoint) {
        std::printf("[FATAL] 读取 assets/rmvpe/rmvpe.pt 失败：%s\n", checkpoint.error().c_str());
        return 2;
    }
    size_t state_dict_tensors = checkpoint->weight.size();
    for (const auto& [name, value] : checkpoint->metadata) {
        (void)name;
        if (value.is_tensor()) {
            ++state_dict_tensors;
        }
    }
    std::printf("[checkpoint] rmvpe.pt：%zu 个 state_dict 张量（weight=%zu, metadata=%zu）\n",
                state_dict_tensors, checkpoint->weight.size(), checkpoint->metadata.size());

    const auto load_started = std::chrono::steady_clock::now();
    auto model = rvc::models::Rmvpe::load(*checkpoint);
    if (!model) {
        std::printf("[FATAL] Rmvpe::load 失败：%s\n", model.error().c_str());
        return 2;
    }
    std::printf("[load] 权重 + mel 基生成 %.1f ms\n", elapsed_ms(load_started));

    rvc::test::Report report;
    int extra_failures = 0;
    auto check_true = [&extra_failures](const std::string& name, bool ok, const std::string& detail) {
        std::printf("[%s] %-24s %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
        if (!ok) {
            ++extra_failures;
        }
    };

    // ---- 1) mel：audio [1, 51200] → [1, 128, 321] ----
    torch::Tensor audio = ref_input.unsqueeze(0);
    auto started = std::chrono::steady_clock::now();
    const torch::Tensor mel = (*model)->extract_mel(audio);
    const double mel_ms = elapsed_ms(started);
    check_true("mel_shape", same_shape(mel, {1, kMelBins, kFrames}),
               rvc::io::format_shape(mel) + "（" + std::to_string(mel_ms) + " ms）");
    report.check("rmvpe_mel", mel, refs.at("rmvpe_mel"), 1e-4);
    if (rvc::test::compare_tensors(mel, refs.at("rmvpe_mel")).max_abs > 1e-4) {
        print_top_diffs("rmvpe_mel", mel, refs.at("rmvpe_mel"));
    }

    // 1D 音频输入（Python 的 unsqueeze 分支）应与 [1, N] 完全一致。
    report.check("mel_1d_equals_2d", (*model)->extract_mel(ref_input), mel, 0.0);

    // ---- 2) hidden：mel [1, 128, 321] → salience [1, 321, 360] ----
    started = std::chrono::steady_clock::now();
    const torch::Tensor hidden = (*model)->hidden(mel);
    const double hidden_ms = elapsed_ms(started);
    check_true("hidden_shape", same_shape(hidden, {1, kFrames, kNCents}),
               rvc::io::format_shape(hidden) + "（" + std::to_string(hidden_ms) + " ms）");
    report.check("rmvpe_hidden", hidden, refs.at("rmvpe_hidden"), 1e-4);
    if (rvc::test::compare_tensors(hidden, refs.at("rmvpe_hidden")).max_abs > 1e-4) {
        print_top_diffs("rmvpe_hidden", hidden, refs.at("rmvpe_hidden"));
    }

    // ---- 3) decode：salience → f0 ----
    const std::vector<float> expected_f0 = to_float_vector(refs.at("rmvpe_f0"));
    started = std::chrono::steady_clock::now();
    const std::vector<float> f0 = (*model)->decode(hidden, 0.03F);
    check_true("f0_size", f0.size() == static_cast<size_t>(kFrames),
               std::to_string(f0.size()) + " 帧（" + std::to_string(elapsed_ms(started)) + " ms）");
    report.check_vector("rmvpe_f0", f0, expected_f0, 1e-3);

    // 用参考 hidden 单独验证 decode（排除 E2E 数值误差，只测解码逻辑）。
    const std::vector<float> f0_from_ref = (*model)->decode(refs.at("rmvpe_hidden"), 0.03F);
    report.check_vector("rmvpe_f0_decode_ref", f0_from_ref, expected_f0, 1e-3);

    // ---- 4) 一步到位接口 ----
    const std::vector<float> f0_infer = (*model)->infer_from_audio(audio, 0.03F);
    report.check_vector("rmvpe_f0_infer", f0_infer, expected_f0, 1e-3);

    // ---- 5) 边界行为 ----
    // 帧数不是 32 的倍数（100 帧）：内部补零到 128 后截回 100，形状/数值必须有效。
    const torch::Tensor hidden_unaligned = (*model)->hidden(mel.slice(/*dim=*/2, /*start=*/0, /*end=*/kUnalignedFrames));
    const bool unaligned_ok = same_shape(hidden_unaligned, {1, kUnalignedFrames, kNCents}) &&
                              torch::isfinite(hidden_unaligned).all().item<bool>();
    check_true("hidden_unaligned", unaligned_ok,
               rvc::io::format_shape(hidden_unaligned) + "，finite=" +
                   (torch::isfinite(hidden_unaligned).all().item<bool>() ? "true" : "false"));

    // 阈值 1.0：sigmoid 输出 <= 1，所有帧都应判为清音（f0 == 0）。
    const std::vector<float> f0_muted = (*model)->decode(hidden, 1.0F);
    report.check_vector("f0_threshold_1.0", f0_muted, std::vector<float>(f0_muted.size(), 0.0F), 0.0);

    const auto nonzero = static_cast<size_t>(
        std::count_if(f0.begin(), f0.end(), [](float value) { return value != 0.0F; }));
    const auto expected_nonzero = static_cast<size_t>(
        std::count_if(expected_f0.begin(), expected_f0.end(), [](float value) { return value != 0.0F; }));
    check_true("f0_voiced_frames", nonzero == expected_nonzero,
               std::to_string(nonzero) + " / " + std::to_string(expected_nonzero) + " 帧有声");

    const int total_failures = report.failures() + extra_failures;
    std::printf("\n[summary] 失败 %d 项（比较 %s）\n", total_failures, total_failures == 0 ? "全部通过" : "存在差异");
    return total_failures == 0 ? 0 : 1;
}
