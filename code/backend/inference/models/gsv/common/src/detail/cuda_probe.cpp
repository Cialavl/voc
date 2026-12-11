module;
// ============================================================================
// src/detail/cuda_probe.cpp —— GPU 可用性 / 性能探针（只在 -DGSV_WITH_CUDA=ON 时构建）
// 验证驱动+CUDA runtime+libtorch cu13+sm_120 可用性，并逐模块测试：
//   CPU 上 trace 出来的 TorchScript 图直接搬到 CUDA 能否运行（检查图内是否有写死 CPU 的常量）。
// ============================================================================
#include <torch/torch.h>
#include <torch/script.h>
#include <torch/csrc/jit/passes/tensorexpr_fuser.h>
#include <torch/csrc/jit/python/update_graph_executor_opt.h>

#include <ATen/cuda/CUDAContext.h>
#include <cudnn.h>

#include <cstdio>
#include <cstdlib>

module gsv.inference;
import std;

extern "C++" {
namespace {

using Clock = std::chrono::steady_clock;
using torch::Tensor;

double since(const Clock::time_point& start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

torch::jit::Module load_on(const std::string& path, const torch::Device& device) {
    torch::jit::Module module = torch::jit::load(path, torch::kCPU);
    module.eval();
    module.to(device);
    return module;
}

Tensor t(std::vector<int64_t> shape, const torch::Device& device) {
    return torch::randn(shape, torch::TensorOptions().dtype(torch::kFloat32).device(device));
}

Tensor ti(std::vector<int64_t> shape, const torch::Device& device, int64_t value) {
    return torch::full(shape, value, torch::TensorOptions().dtype(torch::kLong).device(device));
}

void run_case(const std::string& models, const torch::Device& device, const char* name,
              std::vector<torch::jit::IValue> inputs) {
    try {
        const auto start = Clock::now();
        torch::jit::Module module = load_on(models + "/" + name + ".pt", device);
        const double load_seconds = since(start);
        auto out = module.forward(inputs);
        cudaDeviceSynchronize();
        std::printf("  [%-8s] OK   load=%.2fs", name, load_seconds);
        if (out.isTensor()) {
            std::printf("  out=%s", out.toTensor().sizes().vec().empty() ? "[]" : "");
            const auto sizes = out.toTensor().sizes();
            std::printf(" [");
            for (size_t i = 0; i < sizes.size(); ++i) std::printf("%s%lld", i ? "," : "", static_cast<long long>(sizes[i]));
            std::printf("]\n");
        } else {
            std::printf("\n");
        }
    } catch (const std::exception& error) {
        std::string message = error.what();
        const auto pos = message.find('\n');
        if (pos != std::string::npos) message = message.substr(0, pos);
        std::printf("  [%-8s] FAIL %s\n", name, message.c_str());
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // 崩溃时也能看到最后一行
    std::printf("[main] start argc=%d\n", argc);
    bool disable_texpr = false;
    bool disable_opt = false;
    bool enable_texpr = false;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "notexpr") disable_texpr = true;
        if (flag == "noopt") disable_opt = true;
        if (flag == "texpr") enable_texpr = true;
    }
    torch::jit::setTensorExprFuserEnabled(enable_texpr && !disable_texpr);
    if (disable_opt) torch::jit::setGraphExecutorOptimize(false);
    std::printf("[main] texpr_fuser_enabled=%d graph_opt=%d\n", static_cast<int>(!disable_texpr || enable_texpr),
                static_cast<int>(!disable_opt));
    std::printf("LibTorch %s, CUDA_VERSION=%d, cudnn runtime=%zu\n", TORCH_VERSION,
                static_cast<int>(CUDA_VERSION), cudnnGetVersion());
    const bool available = torch::cuda::is_available();
    const int count = torch::cuda::device_count();
    std::printf("is_available=%s device_count=%d cudnn=%s\n", available ? "true" : "false", count,
                torch::cuda::cudnn_is_available() ? "true" : "false");
    if (!available || count <= 0) return 1;
    const auto* properties = at::cuda::getDeviceProperties(0);
    std::printf("GPU: %s sm_%d%d VRAM=%.0fMB\n", properties->name, properties->major, properties->minor,
                static_cast<double>(properties->totalGlobalMem) / (1024.0 * 1024.0));
    const torch::Device device(torch::kCUDA, 0);

    {
        auto a = t({4096, 4096}, device);
        auto b = t({4096, 4096}, device);
        for (int i = 0; i < 2; ++i) (void)a.matmul(b);
        const auto start = Clock::now();
        Tensor c;
        for (int i = 0; i < 5; ++i) c = a.matmul(b);
        c.cpu();
        const double s = since(start) / 5.0;
        std::printf("sgemm 4096^3: %.2f ms (%.1f TFLOPS)\n", s * 1000.0, 2.0 * 4096.0 * 4096.0 * 4096.0 / s / 1e12);
    }

    const std::string models = argc > 1 ? argv[1] : "out/models/v5turbo";

    if (argc > 2 && std::string(argv[2]) == "verify") {
        at::globalContext().setAllowTF32CuBLAS(true);
        at::globalContext().setAllowTF32CuDNN(true);
        torch::jit::Module cfm_m = load_on(models + "/cfm_cuda.pt", device);
        std::printf("=== verify 模式：逐次调用计时 ===\n");
        auto make = [&](int64_t frames) {
            return std::vector<torch::jit::IValue>{t({1, frames, 512}, device), ti({1}, device, frames),
                                                   t({1, 100, 500}, device), t({1, 100, frames}, device)};
        };
        auto timed = [&](const std::vector<torch::jit::IValue>& args) {
            const auto t0 = Clock::now();
            (void)cfm_m.forward(args);
            cudaDeviceSynchronize();
            return since(t0);
        };

        std::printf("[A] begin\n");
        try {
            auto args_a = make(816);
            for (int i = 0; i < 10; ++i) std::printf("    A#%d %.3f s\n", i + 1, timed(args_a));
            std::printf("[A] done\n");
        } catch (const std::exception& error) {
            std::printf("[A] EXC %s\n", error.what());
        } catch (...) {
            std::printf("[A] UNKNOWN EXC\n");
        }

        std::printf("[B] begin\n");
        try {
            for (int i = 0; i < 10; ++i) {
                auto args_b = make(816);
                std::printf("    B#%d %.3f s\n", i + 1, timed(args_b));
            }
            std::printf("[B] done\n");
        } catch (const std::exception& error) {
            std::printf("[B] EXC %s\n", error.what());
        } catch (...) {
            std::printf("[B] UNKNOWN EXC\n");
        }

        std::printf("[C] begin\n");
        try {
            c10::InferenceMode guard(true);
            auto args_c = make(816);
            for (int i = 0; i < 6; ++i) std::printf("    C#%d %.3f s\n", i + 1, timed(args_c));
            std::printf("[C] done\n");
        } catch (const std::exception& error) {
            std::printf("[C] EXC %s\n", error.what());
        } catch (...) {
            std::printf("[C] UNKNOWN EXC\n");
        }

        std::printf("[D] begin\n");
        try {
            torch::NoGradGuard guard;
            auto args_d = make(816);
            for (int i = 0; i < 6; ++i) std::printf("    D#%d %.3f s\n", i + 1, timed(args_d));
            std::printf("[D] done\n");
        } catch (const std::exception& error) {
            std::printf("[D] EXC %s\n", error.what());
        } catch (...) {
            std::printf("[D] UNKNOWN EXC\n");
        }

        std::printf("[E] begin\n");
        try {
            auto args_628 = make(628);
            auto args_816 = make(816);
            for (int i = 0; i < 6; ++i) {
                std::printf("    E#%d %.3f s\n", i + 1, timed(i % 2 == 0 ? args_628 : args_816));
            }
            std::printf("[E] done\n");
        } catch (const std::exception& error) {
            std::printf("[E] EXC %s\n", error.what());
        } catch (...) {
            std::printf("[E] UNKNOWN EXC\n");
        }
        std::printf("探针完成\n");
        return 0;
    }

    // 干净进程基准：只加载 cfm_cuda.pt，避免前面 run_case 的显存缓存干扰
    if (argc > 2 && std::string(argv[2]) == "cfm-only") {
        at::globalContext().setAllowTF32CuBLAS(true);
        at::globalContext().setAllowTF32CuDNN(true);
        const bool use_inference_mode = argc > 3 && std::string(argv[3]) == "infer";
        const bool enable_cudnn = !(argc > 4 && std::string(argv[4]) == "nocudnn");
        at::globalContext().setUserEnabledCuDNN(enable_cudnn);
        std::printf("InferenceMode=%d cuDNN=%d\n", static_cast<int>(use_inference_mode),
                    static_cast<int>(enable_cudnn));
        torch::jit::Module cfm_only = load_on(models + "/cfm_cuda.pt", device);
        std::printf("cfm-only: loaded, VRAM used = %.0f MB\n",
                    static_cast<double>(at::cuda::getDeviceProperties(0)->totalGlobalMem) / 0.0 * 0.0);
        for (const int64_t frames : {628, 816, 1000}) {
            auto mu = t({1, frames, 512}, device);
            auto x_lens = ti({1}, device, frames);
            auto prompt = t({1, 100, 500}, device);
            auto x0 = t({1, 100, frames}, device);
            const std::vector<torch::jit::IValue> args{mu, x_lens, prompt, x0};
            c10::InferenceMode guard(use_inference_mode);
            // 逐次打印：观察「新形状第一次调用」是否有一次性开销（cuDNN runtime engine JIT？）
            for (int i = 0; i < 4; ++i) {
                const auto tc = Clock::now();
                (void)cfm_only.forward(args);
                cudaDeviceSynchronize();
                std::printf("    frames=%lld call#%d: %.3f s\n", static_cast<long long>(frames), i + 1, since(tc));
            }
        }
        std::printf("探针完成\n");
        return 0;
    }
    // TF32 实验：Python 侧实测 816 帧从 0.62s -> 0.26s；C++ 默认 matmul.allow_tf32=false
    const bool use_tf32 = argc > 2 && std::string(argv[2]) == "tf32";
    if (use_tf32) {
        at::globalContext().setAllowTF32CuBLAS(true);
        at::globalContext().setAllowTF32CuDNN(true);
        std::printf("TF32: cublas=%d cudnn=%d\n", static_cast<int>(at::globalContext().allowTF32CuBLAS()),
                    static_cast<int>(at::globalContext().allowTF32CuDNN()));
    }
    const bool use_cudnn = !(argc > 2 && std::string(argv[2]) == "nocudnn");
    at::globalContext().setUserEnabledCuDNN(use_cudnn);
    std::printf("cuDNN enabled=%d\n", static_cast<int>(at::globalContext().userEnabledCuDNN()));
    std::printf("逐模块 GPU 可用性（%s）：\n", models.c_str());
    run_case(models, device, "ssl", {t({1, 122400}, device)});
    run_case(models, device, "vq", {t({1, 768, 382}, device)});
    run_case(models, device, "refprep", {t({1, 225600}, device)});
    run_case(models, device, "encp_s1", {ti({1, 1, 191}, device, 0), ti({1, 51}, device, 3), t({1, 512, 1}, device)});
    run_case(models, device, "encp_bridge", {t({1, 192, 382}, device)});
    run_case(models, device, "encp_s2",
             {t({1, 512, 382}, device), torch::ones({1, 1, 764}, torch::TensorOptions().dtype(torch::kFloat32).device(device)),
              t({1, 512, 1}, device)});
    run_case(models, device, "vocoder", {t({1, 100, 816}, device)});

    // t2s 需要 4 个张量 + 4 个标量
    try {
        const auto start = Clock::now();
        torch::jit::Module t2s = load_on(models + "/t2s.pt", device);
        std::printf("  [t2s     ] load=%.2fs ", since(start));
        const std::vector<torch::jit::IValue> args{
            ti({1, 191}, device, 0), ti({1, 51}, device, 3), ti({1, 33}, device, 3), t({51, 1024}, device),
            t({33, 1024}, device), static_cast<int64_t>(15), 1.0, 1.0, 1.35};
        auto out = t2s.forward(args).toTensor();
        cudaDeviceSynchronize();
        std::printf("OK out=[");
        for (int64_t i = 0; i < out.dim(); ++i) std::printf("%s%lld", i ? "," : "", static_cast<long long>(out.size(i)));
        std::printf("]\n");
    } catch (const std::exception& error) {
        std::string message = error.what();
        const auto pos = message.find('\n');
        if (pos != std::string::npos) message = message.substr(0, pos);
        std::printf("FAIL %s\n", message.c_str());
    }

    // cfm
    try {
        const auto start = Clock::now();
        torch::jit::Module cfm = load_on(models + "/cfm.pt", device);
        std::printf("  [cfm     ] load=%.2fs ", since(start));
        const int64_t frames = 816;
        const std::vector<torch::jit::IValue> args{t({1, frames, 512}, device), ti({1}, device, frames),
                                                   t({1, 100, 500}, device), t({1, 100, frames}, device)};
        (void)cfm.forward(args).toTensor();
        cudaDeviceSynchronize();
        const auto t0 = Clock::now();
        Tensor out;
        for (int i = 0; i < 3; ++i) out = cfm.forward(args).toTensor();
        cudaDeviceSynchronize();
        std::printf("OK 前向 %.3f s/次\n", since(t0) / 3.0);
    } catch (const std::exception& error) {
        std::string message = error.what();
        const auto pos = message.find('\n');
        if (pos != std::string::npos) message = message.substr(0, pos);
        std::printf("FAIL %s\n", message.c_str());
    }

    // CUDA 专用 cfm（cfm_cuda.pt）形状基准（TF32 开关通过 argv[2]==tf32 控制）：确认 C++ libtorch 下是否存在某形状的慢路径
    try {
        torch::jit::Module cfm_cuda = load_on(models + "/cfm_cuda.pt", device);
        for (const int64_t frames : {628, 816, 1000}) {
            auto mu = t({1, frames, 512}, device);
            auto x_lens = ti({1}, device, frames);
            auto prompt = t({1, 100, 500}, device);
            auto x0 = t({1, 100, frames}, device);
            const std::vector<torch::jit::IValue> args{mu, x_lens, prompt, x0};
            for (int i = 0; i < 2; ++i) (void)cfm_cuda.forward(args);
            cudaDeviceSynchronize();
            const auto t0 = Clock::now();
            for (int i = 0; i < 3; ++i) (void)cfm_cuda.forward(args);
            cudaDeviceSynchronize();
            std::printf("  [cfm_cuda] frames=%lld: %.3f s/次\n", static_cast<long long>(frames), since(t0) / 3.0);
        }
    } catch (const std::exception& error) {
        std::string message = error.what();
        const auto pos = message.find('\n');
        if (pos != std::string::npos) message = message.substr(0, pos);
        std::printf("  [cfm_cuda] FAIL %s\n", message.c_str());
    }


    // 序列测试：先跑 628 帧，再跑 816 帧 —— 复现「多 chunk 下第二个形状变慢」的现象
    try {
        torch::jit::Module cfm_cuda = load_on(models + "/cfm_cuda.pt", device);
        auto make_args = [&](int64_t frames) {
            return std::vector<torch::jit::IValue>{t({1, frames, 512}, device), ti({1}, device, frames),
                                                   t({1, 100, 500}, device), t({1, 100, frames}, device)};
        };
        auto timed = [&](int64_t frames) {
            const std::vector<torch::jit::IValue> args = make_args(frames);
            (void)cfm_cuda.forward(args);
            cudaDeviceSynchronize();
            const auto t0 = Clock::now();
            for (int i = 0; i < 3; ++i) (void)cfm_cuda.forward(args);
            cudaDeviceSynchronize();
            return since(t0) / 3.0;
        };
        std::printf("  [seq] 628 first: %.3f s\n", timed(628));
        std::printf("  [seq] 816 after 628: %.3f s\n", timed(816));
        std::printf("  [seq] 816 again: %.3f s\n", timed(816));
    } catch (const std::exception& error) {
        std::printf("  [seq] FAIL %s\n", error.what());
    }

    std::printf("探针完成\n");
    return 0;
}
} // extern "C++"
