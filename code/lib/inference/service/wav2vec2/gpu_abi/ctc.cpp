#include "gsv/ctc_abi.h"
#include "model/torch_env.hpp"

#include <torch/script.h>
#include <torch/torch.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

namespace {

struct GsvCtcState {
    torch::jit::Module module;
};

void ctc_copy_error(char* error, int error_size, const std::string& message) {
    if (error == nullptr || error_size <= 0) return;
    const int n = static_cast<int>(std::min<std::size_t>(message.size(), static_cast<std::size_t>(error_size - 1)));
    std::memcpy(error, message.data(), static_cast<std::size_t>(n));
    error[n] = '\0';
}

} // namespace

GSV_CTC_EXPORT int gsv_ctc_api_version() { return 1; }

GSV_CTC_EXPORT int gsv_ctc_available() {
    try {
        gsv::model::initialize();
        return torch::cuda::is_available() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

GSV_CTC_EXPORT void* gsv_ctc_create(const char* model_path, char* error, int error_size) {
    if (model_path == nullptr || *model_path == '\0') {
        ctc_copy_error(error, error_size, "CTC 模型路径为空");
        return nullptr;
    }
    try {
        auto state = std::make_unique<GsvCtcState>();
        state->module = torch::jit::load(model_path);
        state->module.to(torch::kCUDA);
        state->module.eval();
        if (gsv_ctc_available() == 0) {
            ctc_copy_error(error, error_size, "CUDA 不可用");
            return nullptr;
        }
        return state.release();
    } catch (const std::exception& e) {
        ctc_copy_error(error, error_size, e.what());
        return nullptr;
    } catch (...) {
        ctc_copy_error(error, error_size, "CTC GPU 模型加载失败");
        return nullptr;
    }
}

GSV_CTC_EXPORT void gsv_ctc_destroy(void* handle) { delete static_cast<GsvCtcState*>(handle); }

GSV_CTC_EXPORT int gsv_ctc_forward(void* handle, const float* samples, int count,
                                   float* out, int out_capacity,
                                   int* frames, int* vocab,
                                   char* error, int error_size) {
    auto* state = static_cast<GsvCtcState*>(handle);
    if (state == nullptr || samples == nullptr || count <= 0) {
        ctc_copy_error(error, error_size, "CTC 输入为空");
        return -2;
    }
    try {
        torch::NoGradGuard no_grad;
        auto input = torch::from_blob(const_cast<float*>(samples), {1, count}, torch::kFloat32).clone();
        input = input.to(torch::kCUDA);
        auto output = state->module.forward({input}).toTensor();
        output = output.to(torch::kCPU).contiguous();
        if (output.dim() != 3 || output.size(0) != 1) {
            ctc_copy_error(error, error_size, "CTC 模型输出不是 [1,T,V]");
            return -4;
        }
        const int t = static_cast<int>(output.size(1));
        const int v = static_cast<int>(output.size(2));
        if (frames != nullptr) *frames = t;
        if (vocab != nullptr) *vocab = v;
        const std::int64_t needed = static_cast<std::int64_t>(t) * v;
        if (out == nullptr || needed > out_capacity) return -3;
        std::memcpy(out, output.data_ptr<float>(), static_cast<std::size_t>(needed) * sizeof(float));
        return static_cast<int>(needed);
    } catch (const std::exception& e) {
        ctc_copy_error(error, error_size, e.what());
        return -5;
    } catch (...) {
        ctc_copy_error(error, error_size, "CTC GPU 前向失败");
        return -5;
    }
}
