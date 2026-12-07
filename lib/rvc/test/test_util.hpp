#pragma once

// 测试公共工具：参考张量比较 + 结果汇总。
//
// 每个 rvc_test_* 可执行文件独立运行，退出码 0 表示全部通过。

#include "rvc/io/reference_tensor.hpp"

#include <torch/torch.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace rvc::test {

struct CompareStats {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    int64_t elements = 0;
};

inline CompareStats compare_tensors(const torch::Tensor& actual, const torch::Tensor& expected) {
    auto a = actual.detach().to(torch::kCPU).to(torch::kFloat64).contiguous();
    auto e = expected.detach().to(torch::kCPU).to(torch::kFloat64).contiguous();
    if (a.sizes() != e.sizes()) {
        throw std::runtime_error("shape mismatch: actual " + std::to_string(a.numel()) + " vs expected " +
                                 std::to_string(e.numel()));
    }
    auto diff = (a - e).abs();
    CompareStats stats;
    stats.elements = diff.numel();
    stats.max_abs = diff.max().item<double>();
    stats.mean_abs = diff.mean().item<double>();
    return stats;
}

class Report {
 public:
    void check(const std::string& name,
               const torch::Tensor& actual,
               const torch::Tensor& expected,
               double tolerance) {
        CompareStats stats;
        try {
            stats = compare_tensors(actual, expected);
        } catch (const std::exception& error) {
            ++failures_;
            std::printf("[FAIL] %-24s %s\n", name.c_str(), error.what());
            return;
        }
        const bool ok = stats.max_abs <= tolerance;
        if (!ok) {
            ++failures_;
        }
        std::printf("[%s] %-24s max_abs=%.6e mean_abs=%.6e (tol=%.1e)\n", ok ? "PASS" : "FAIL",
                    name.c_str(), stats.max_abs, stats.mean_abs, tolerance);
    }

    void check_vector(const std::string& name,
                      const std::vector<float>& actual,
                      const std::vector<float>& expected,
                      double tolerance) {
        if (actual.size() != expected.size()) {
            ++failures_;
            std::printf("[FAIL] %-24s size %zu vs %zu\n", name.c_str(), actual.size(), expected.size());
            return;
        }
        auto a = torch::from_blob(const_cast<float*>(actual.data()),
                                  {static_cast<int64_t>(actual.size())}, torch::kFloat32);
        auto e = torch::from_blob(const_cast<float*>(expected.data()),
                                  {static_cast<int64_t>(expected.size())}, torch::kFloat32);
        check(name, a.clone(), e.clone(), tolerance);
    }

    /// 布尔断言（用于空张量等无法做数值比较的场景）。
    void check_condition(const std::string& name, bool condition) {
        if (!condition) {
            ++failures_;
        }
        std::printf("[%s] %s\n", condition ? "PASS" : "FAIL", name.c_str());
    }

    bool exit_code() const { return failures_ == 0 ? 0 : 1; }
    int failures() const { return failures_; }

 private:
    int failures_ = 0;
};

inline rvc::io::ReferenceSet load_refs(const char* dir = "rvc_cpp/out/ref") {
    auto refs = rvc::io::load_reference_set(dir);
    if (!refs) {
        std::printf("[FATAL] %s\n", refs.error().c_str());
        std::exit(2);
    }
    return std::move(*refs);
}

}  // namespace rvc::test
