// ============================================================================
// gsv_cpp —— src/model/torch_env.cpp
// ============================================================================
#include "model/torch_env.hpp"

#include "core/log.hpp"

#include <ATen/Context.h>
#include <ATen/Parallel.h>
#include <torch/csrc/jit/passes/tensorexpr_fuser.h>
#include <torch/torch.h>

#include <mutex>
#include <cstdlib>
#include <random>
#include <sstream>
#include <string_view>

namespace gsv::model {
namespace {
std::once_flag g_initialize;
}  // namespace

void initialize() {
    std::call_once(g_initialize, [] {
        if (const char* value = std::getenv("GSV_NO_TEXPR"); value != nullptr && std::string_view(value) == "1") {
            torch::jit::setTensorExprFuserEnabled(false);
            gsv::log::info("TensorExpr fuser 已关闭（GSV_NO_TEXPR=1）");
        }
        // 进程级调试开关，用于复现跨 LibTorch 版本的数值差异。
        if (const char* threads = std::getenv("GSV_TORCH_THREADS"); threads && *threads) {
            const int value = std::atoi(threads);
            if (value > 0) at::set_num_threads(value);
        }
        if (const char* mkldnn = std::getenv("GSV_DISABLE_MKLDNN"); mkldnn && *mkldnn) {
            at::globalContext().setUserEnabledMkldnn(false);
        }
        log::info("{}", backend_summary());
    });
}

std::string version_string() {
    std::ostringstream out;
    out << TORCH_VERSION_MAJOR << '.' << TORCH_VERSION_MINOR << '.' << TORCH_VERSION_PATCH;
    return out.str();
}

std::string backend_summary() {
    std::ostringstream out;
    out << "LibTorch " << version_string() << " | CPU-only | MKLDNN=" << (torch::hasMKLDNN() ? "on" : "off")
        << " | CUDA=" << (torch::cuda::is_available() ? "on" : "off") << " | threads=" << at::get_num_threads()
        << " | dtype=fp32";
    return out.str();
}

int cpu_thread_count() { return at::get_num_threads(); }

void set_cpu_thread_count(int threads) {
    if (threads > 0) {
        at::set_num_threads(threads);
    }
}

std::int64_t resolve_seed(std::int64_t seed) {
    if (seed != -1) {
        return seed;
    }
    // 官方：seed = seed if seed != -1 else random.randint(0, 2**32 - 1)
    // 用 random_device 播种的 thread_local 生成器，避免每次调用都重新打开熵源。
    thread_local std::mt19937_64 generator{std::random_device{}()};
    std::uniform_int_distribution<std::int64_t> distribution(0, 4294967295LL);
    return distribution(generator);
}

void set_seed(std::int64_t seed) {
    const std::int64_t actual = resolve_seed(seed);
    // 官方 set_seed 每次都会 print(f"Set seed to {seed}")（TTS.py:275）；这里同样总是打印，
    // seed=-1 时额外说明随机来源，便于 CLI/HTTP 日志核对（Engine 另有带事件的日志）。
    if (seed == -1) {
        log::info("Set seed to {}（seed=-1 -> 官方 TTS.py:272-292 随机 0..2^32-1）", actual);
    } else {
        log::info("Set seed to {}", actual);
    }
    torch::manual_seed(static_cast<std::uint64_t>(actual));
}

}  // namespace gsv::model
