// test_cuda.cpp —— CUDA 构建冒烟：设备可用性 + 模型会用到的关键算子。
//
// 只在 -DRVC_WITH_CUDA=ON 的构建里生成；CPU-only 构建不会编译。

#include <torch/torch.h>

#include <ATen/cuda/CUDAContext.h>

#include <cstdio>
#include <cstdlib>

import std;
import rvc.testing;

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("[cuda] torch cuda available: %d\n", static_cast<int>(torch::cuda::is_available()));
    if (!torch::cuda::is_available()) {
        std::printf("[cuda] FAILED: CUDA not available\n");
        return 1;
    }
    const int devices = static_cast<int>(torch::cuda::device_count());
    const auto* properties = at::cuda::getDeviceProperties(0);
    std::printf("[cuda] devices=%d name=%s\n", devices, properties != nullptr ? properties->name : "unknown");

    const auto device = torch::Device(torch::kCUDA, 0);
    const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    try {
        // 1) matmul + softmax
        auto x = torch::randn({256, 256}, options);
        auto y = x.matmul(x.t());
        const float sum = torch::softmax(y, 1).sum().item<float>();
        std::printf("[cuda] matmul+softmax sum=%.6f\n", sum);

        // 2) Conv1d / ConvTranspose1d（生成器主运算）
        auto conv = torch::nn::Conv1d(torch::nn::Conv1dOptions(64, 128, 7).padding(3));
        conv->to(device);
        auto conv_out = conv->forward(torch::randn({2, 64, 1000}, options));
        std::printf("[cuda] conv out: %lldx%lldx%lld\n", static_cast<long long>(conv_out.size(0)),
                    static_cast<long long>(conv_out.size(1)), static_cast<long long>(conv_out.size(2)));

        // 3) GRU（RMVPE 的 BiGRU）
        auto gru = torch::nn::GRU(torch::nn::GRUOptions(384, 256).num_layers(1).batch_first(true).bidirectional(true));
        gru->to(device);
        auto gru_out = gru->forward(torch::randn({2, 120, 384}, options));
        std::printf("[cuda] gru out: %lldx%lldx%lld\n", static_cast<long long>(std::get<0>(gru_out).size(0)),
                    static_cast<long long>(std::get<0>(gru_out).size(1)),
                    static_cast<long long>(std::get<0>(gru_out).size(2)));

        // 4) stft（RMVPE mel 前端，复数张量）
        auto audio = torch::randn({2, 4096}, options);
        auto window = torch::hann_window(1024, options);
        auto spec = torch::stft(audio, 1024, 160, 1024, window, /*center=*/true, "reflect",
                                /*normalized=*/false, /*onesided=*/true, /*return_complex=*/true);
        std::printf("[cuda] stft out: %lldx%lldx%lld (complex=%d)\n",
                    static_cast<long long>(spec.size(0)), static_cast<long long>(spec.size(1)),
                    static_cast<long long>(spec.size(2)), static_cast<int>(spec.is_complex()));

        // 5) fp16 基本可用（M2 fp16 推理）
        auto half_options = options.dtype(torch::kHalf);
        auto hx = torch::randn({128, 128}, half_options);
        auto hy = hx.matmul(hx);
        std::printf("[cuda] fp16 matmul out: %lldx%lld\n", static_cast<long long>(hy.size(0)),
                    static_cast<long long>(hy.size(1)));
    } catch (const std::exception& error) {
        std::printf("[cuda] FAILED with exception: %s\n", error.what());
        return 1;
    }
    std::printf("[cuda] OK\n");
    return 0;
}
