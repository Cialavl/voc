// ============================================================================
// gsv_cpp —— src/model/torch_diag.cpp
//
// 内容从 M0 的 src/main.cpp 原样迁移（--selftest / --jit-probe），
// 只把入口签名改成 gsv::model::run_selftest / run_jit_probe，行为与输出保持不变。
// ============================================================================
#include "model/torch_diag.hpp"

#include "core/log.hpp"
#include "core/utf8.hpp"
#include "model/script_module.hpp"
#include "model/torch_env.hpp"

#include <torch/script.h>
#include <torch/torch.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace gsv::model {
namespace {

constexpr int kMatrixSize = 32;
constexpr double kMatMulTolerance = 1e-4;

int g_failures = 0;

void check(bool ok, std::string_view what) {
    if (ok) {
        log::ok("{}", what);
    } else {
        log::fail("{}", what);
        ++g_failures;
    }
}

// 用朴素三重循环独立算一遍 C = A * B，用来核对 torch 的 CPU matmul。
std::vector<double> naive_matmul(const torch::Tensor& a, const torch::Tensor& b) {
    const int n = kMatrixSize;
    auto a_acc = a.accessor<float, 2>();
    auto b_acc = b.accessor<float, 2>();
    std::vector<double> c(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            const double aik = a_acc[i][k];
            for (int j = 0; j < n; ++j) {
                c[static_cast<std::size_t>(i) * n + j] += aik * b_acc[k][j];
            }
        }
    }
    return c;
}

}  // namespace

int run_selftest() {
    g_failures = 0;
    log::section("gsv_cpp selftest");
    log::plain("LibTorch {}.{}.{} (ABI tag {})", TORCH_VERSION_MAJOR, TORCH_VERSION_MINOR, TORCH_VERSION_PATCH,
               TORCH_VERSION_ABI_TAG);

    // 1) 基本张量 / 算子
    torch::manual_seed(20261121);
    auto a = torch::rand({kMatrixSize, kMatrixSize});
    auto b = torch::rand({kMatrixSize, kMatrixSize});
    auto c = torch::matmul(a, b);
    check(c.sizes() == torch::IntArrayRef({kMatrixSize, kMatrixSize}), "matmul 输出形状 [32,32]");

    const auto reference = naive_matmul(a, b);
    auto c_acc = c.accessor<float, 2>();
    double max_abs_diff = 0.0;
    for (int i = 0; i < kMatrixSize; ++i) {
        for (int j = 0; j < kMatrixSize; ++j) {
            max_abs_diff = std::max(max_abs_diff, std::abs(static_cast<double>(c_acc[i][j]) -
                                                            reference[static_cast<std::size_t>(i) * kMatrixSize + j]));
        }
    }
    log::info("matmul 与朴素实现最大绝对误差 = {:.3e}", max_abs_diff);
    check(max_abs_diff < kMatMulTolerance, "CPU matmul 结果正确");

    // 2) 常用算子抽查（后续推理链路会用到的类型）
    auto x = torch::arange(0, 12, torch::kFloat32).reshape({1, 3, 4});
    // PadFuncOptions 的填充对从最后一维往前排：{0,0, 1,2} = T 维不变、通道维左右各补 0/1/2
    auto y = torch::nn::functional::pad(x, torch::nn::functional::PadFuncOptions({0, 0, 1, 2}));
    check(y.size(0) == 1 && y.size(1) == 6 && y.size(2) == 4, "F.pad 在通道维补零（DiT/卷积链路需要）");
    check(torch::allclose(torch::softmax(torch::tensor({0.0f, 0.0f}), 0), torch::tensor({0.5f, 0.5f})), "softmax 正确");

    // 3) 后端探测
    log::info("torch::cuda::is_available() = {}", torch::cuda::is_available());
    log::info("torch::cuda::device_count() = {}", torch::cuda::device_count());
    log::info("MKLDNN 已编译 = {}", torch::hasMKLDNN());
    log::info("at::get_num_threads() = {}", at::get_num_threads());

    if (g_failures == 0) {
        log::plain("=== selftest 通过 ===");
        return EXIT_SUCCESS;
    }
    log::plain("=== selftest 失败：{} 项 ===", g_failures);
    return EXIT_FAILURE;
}

int run_jit_probe(const std::filesystem::path& module_path) {
    log::section("jit probe: " + utf8::to_utf8(module_path));
    ScriptModule module;
    try {
        module = ScriptModule::load(module_path);
    } catch (const std::exception& error) {
        log::error("TorchScript 加载失败: {}", error.what());
        return EXIT_FAILURE;
    }
    log::info("模块 method 数 = {}", module.module().get_methods().size());
    std::size_t parameter_count = 0;
    for (const auto& name_and_tensor : module.module().named_parameters()) {
        (void)name_and_tensor;
        ++parameter_count;
    }
    log::info("参数个数 = {}", parameter_count);

    auto x = torch::arange(4, torch::kFloat32).reshape({1, 4});
    auto out = module.forward({x});
    std::cout << "      out = " << out << std::endl;

    const std::vector<float> expected = {0.0f, 2.1036109924316406f, 1.0f, 1.5f};
    auto flat = out.flatten();
    auto acc = flat.accessor<float, 1>();
    double max_diff = 0.0;
    for (int i = 0; i < static_cast<int>(expected.size()); ++i) {
        max_diff = std::max(max_diff, std::abs(static_cast<double>(acc[i]) - expected[i]));
    }
    log::info("与导出端输出最大误差 = {:.3e}", max_diff);
    if (max_diff < 1e-5) {
        log::plain("=== jit probe 通过（torch 2.7.1 导出 -> LibTorch {} 加载兼容）===", version_string());
        return EXIT_SUCCESS;
    }
    log::plain("=== jit probe 失败：前向结果不一致 ===");
    return EXIT_FAILURE;
}

}  // namespace gsv::model
