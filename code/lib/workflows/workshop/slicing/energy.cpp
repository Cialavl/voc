#include "lib/workflows/workshop/slicing/energy.h"

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace voc::vocsp {
namespace {

constexpr int kWindowMs = 25;
constexpr int kHopMs = 10;
constexpr int kSmoothTaps = 5;
constexpr double kValleyMinGapSec = 0.3;

} // namespace

EnergyTrace analyze_energy(const std::vector<float>& mono, const EnergyParams& params,
                           std::string* diagnostics) {
    EnergyTrace trace;
    if (mono.empty() || params.sample_rate <= 0) return trace;

    const int64_t window = std::max<int64_t>(1, static_cast<int64_t>(params.sample_rate) * kWindowMs / 1000);
    const int64_t hop = std::max<int64_t>(1, static_cast<int64_t>(params.sample_rate) * kHopMs / 1000);
    if (static_cast<int64_t>(mono.size()) < window) {
        trace.frames.assign(1, 0.0f);
        trace.mean_abs = 0.0;
        return trace;
    }

    torch::Device device = torch::kCPU;
    if (params.prefer_cuda && torch::cuda::is_available()) device = torch::kCUDA;

    try {
        // 全段平均幅度（静音判定的基准）——一次归约
        auto signal = torch::from_blob(const_cast<float*>(mono.data()),
                                       {static_cast<int64_t>(mono.size())}, torch::kFloat32)
                          .to(device);
        trace.mean_abs = signal.abs().mean().item<double>();

        // 加窗 RMS
        auto energy = signal.unfold(0, window, hop).pow(2).mean(1).add(1e-12).sqrt();

        // 5 点滑动平均（等价的 np.convolve(..., 'same')）
        torch::Tensor kernel = torch::ones({1, 1, kSmoothTaps}, energy.options()) / static_cast<double>(kSmoothTaps);
        energy = torch::conv1d(energy.view({1, 1, -1}), kernel, {}, 1, kSmoothTaps / 2).view({-1});

        const int64_t n = energy.size(0);
        trace.frames.resize(static_cast<std::size_t>(n));
        {
            auto host = energy.to(torch::kCPU).contiguous();
            const float* data = host.data_ptr<float>();
            std::copy(data, data + n, trace.frames.begin());
        }

        // 局部极小：i ∈ [2, n-3]
        // 左侧严格小于、右侧允许相等 —— 数字静音会形成平台期，用严格比较会一个都检不到
        if (n >= 5) {
            auto c = energy.slice(0, 2, n - 2);
            auto mask = (c < energy.slice(0, 1, n - 3)) & (c < energy.slice(0, 0, n - 4)) &
                        (c <= energy.slice(0, 3, n - 1)) & (c <= energy.slice(0, 4, n));
            auto idx = mask.nonzero().squeeze(1).to(torch::kCPU).contiguous();
            const auto* ip = idx.data_ptr<int64_t>();

            // 0.3s 去重：保留能量更低的那个
            std::vector<std::pair<double, float>> filtered;
            for (int64_t k = 0; k < idx.size(0); ++k) {
                const int64_t i = ip[k] + 2;
                const double t = static_cast<double>(i * hop) / params.sample_rate;
                const float e = trace.frames[static_cast<std::size_t>(i)];
                if (filtered.empty() || t - filtered.back().first > kValleyMinGapSec) {
                    filtered.emplace_back(t, e);
                } else if (e < filtered.back().second) {
                    filtered.back() = {t, e};
                }
            }
            trace.valleys.reserve(filtered.size());
            for (const auto& [t, e] : filtered) trace.valleys.push_back(t);
        }
        trace.on_cuda = device.is_cuda();
        if (diagnostics) *diagnostics = trace.on_cuda ? "cuda" : "cpu";
    } catch (const std::exception& e) {
        if (device.is_cuda()) {
            // GPU 不可用（驱动/DLL 缺失/显存不足）时退回 CPU，不改变结果
            if (diagnostics) *diagnostics = std::string("cuda 失败: ") + e.what();
            EnergyParams cpu = params;
            cpu.prefer_cuda = false;
            return analyze_energy(mono, cpu);
        }
        throw;
    }
    return trace;
}

double mean_abs_between(const std::vector<float>& mono, double start, double end, int sample_rate) {
    if (mono.empty() || sample_rate <= 0) return 0.0;
    auto clamp_index = [&](double t) -> std::int64_t {
        const auto v = static_cast<std::int64_t>(t * sample_rate);
        return std::clamp<std::int64_t>(v, 0, static_cast<std::int64_t>(mono.size()));
    };
    const auto s = clamp_index(start);
    const auto e = clamp_index(end);
    if (e <= s) return 0.0;
    double sum = 0.0;
    for (auto i = s; i < e; ++i) sum += std::abs(static_cast<double>(mono[static_cast<std::size_t>(i)]));
    return sum / static_cast<double>(e - s);
}

} // namespace voc::vocsp
