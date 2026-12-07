// test_cuda_graph.cpp —— CUDA Graph 捕获/重放正确性与性能验证（仅 CUDA 构建）。
//
// 用 net_g 的实时/离线推理路径做 capture：
//   - graph replay 输出与 eager 输出逐位一致（同一输入）；
//   - 修改输入后 graph 输出与 eager 输出仍一致（验证 static input copy）；
//   - 打印 eager vs graph 的单次耗时（含 device synchronize）。

#include "rvc/core/cuda_graph.hpp"
#include "rvc/io/checkpoint.hpp"
#include "rvc/models/synthesizer.hpp"
#include "test_util.hpp"

#include <torch/torch.h>

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (!torch::cuda::is_available()) {
        std::printf("[cudagraph] CUDA 不可用，跳过\n");
        return 0;
    }
    const auto cuda = torch::Device(torch::kCUDA, 0);
    rvc::test::Report report;

    auto checkpoint = rvc::io::load_checkpoint("assets/weights/f0G48k_infer.pth");
    if (!checkpoint) {
        std::printf("[FATAL] %s\n", checkpoint.error().c_str());
        return 2;
    }
    auto synthesizer = rvc::models::Synthesizer::load(*checkpoint);
    if (!synthesizer) {
        std::printf("[FATAL] %s\n", synthesizer.error().c_str());
        return 2;
    }
    (*synthesizer)->to(cuda);

    const int64_t frames = 32;
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(cuda);
    auto int_options = torch::TensorOptions().dtype(torch::kInt64).device(cuda);
    auto make_inputs = [&](float offset) {
        std::vector<torch::Tensor> inputs;
        inputs.push_back(torch::randn({1, frames, 768}, options) + offset);
        inputs.push_back(torch::tensor({frames}, int_options));
        inputs.push_back(torch::randint(1, 256, {1, frames}, int_options));
        inputs.push_back(torch::rand({1, frames}, options) * 200.0F + offset);
        inputs.push_back(torch::tensor({0}, int_options));
        inputs.push_back(torch::randn({1, 192, frames}, options) + offset);
        inputs.push_back(torch::randn({1, frames * 480, 1}, options) + offset);
        return inputs;
    };

    auto function = [&](const std::vector<torch::Tensor>& in) {
        rvc::models::Synthesizer::InferOptions infer_options;
        infer_options.noise = in[5];
        infer_options.source_noise = in[6];
        return (*synthesizer)->infer(in[0], in[1], in[2], in[3], in[4], infer_options);
    };

    auto inputs_a = make_inputs(0.0F);
    auto eager_a = function(inputs_a).reshape({-1});

    rvc::core::CudaGraphCache cache;
    auto graph_a = cache.run("netg", inputs_a, function).reshape({-1});
    report.check("graph_vs_eager_first", graph_a, eager_a, 1e-6);

    auto inputs_b = make_inputs(0.25F);
    auto eager_b = function(inputs_b).reshape({-1});
    auto graph_b = cache.run("netg", inputs_b, function).reshape({-1});
    report.check("graph_vs_eager_second", graph_b, eager_b, 1e-6);

    auto eager_c = function(inputs_a).reshape({-1});
    auto graph_c = cache.run("netg", inputs_a, function).reshape({-1});
    report.check("graph_vs_eager_restore", graph_c, eager_c, 1e-6);

    // 性能：eager vs graph（每轮 synchronize）
    auto time_it = [&](auto&& call, int iterations) {
        torch::cuda::synchronize();
        const auto started = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) {
            (void)call();
        }
        torch::cuda::synchronize();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
                   .count() /
               iterations;
    };
    const double eager_ms = time_it([&] { return function(inputs_a); }, 10);
    const double graph_ms = time_it([&] { return cache.run("netg", inputs_a, function); }, 10);
    std::printf("[cudagraph] eager %.2f ms / graph %.2f ms (per call)\n", eager_ms, graph_ms);

    std::printf("[cudagraph] %s\n", report.failures() == 0 ? "OK" : "FAILED");
    return report.exit_code();
}
