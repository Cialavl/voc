#include <cstring>
#include <cstdint>
import std;
import voc.compute.runtime;
import voc.models.wav2vec2.ctc;
import gsv;
import gsv.torch_environment;

namespace {

void ctc_copy_error(char* error, int error_size, const std::string& message) {
    if (error == nullptr || error_size <= 0) return;
    const int n = static_cast<int>(std::min<std::size_t>(message.size(), static_cast<std::size_t>(error_size - 1)));
    std::memcpy(error, message.data(), static_cast<std::size_t>(n));
    error[n] = '\0';
}

} // namespace

extern "C" int gsv_ctc_api_version() { return 1; }

extern "C" int gsv_ctc_available() {
    try {
        gsv::model::initialize();
        return voc::compute::cuda_available() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

extern "C" void* gsv_ctc_create(const char* model_path, char* error, int error_size) {
    if (model_path == nullptr || *model_path == '\0') {
        ctc_copy_error(error, error_size, "CTC 模型路径为空");
        return nullptr;
    }
    try {
        auto state = std::make_unique<voc::ctc::Model>(model_path, true);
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

extern "C" void gsv_ctc_destroy(void* handle) { delete static_cast<voc::ctc::Model*>(handle); }

extern "C" int gsv_ctc_forward(void* handle, const float* samples, int count,
                                   float* out, int out_capacity,
                                   int* frames, int* vocab,
                                   char* error, int error_size) {
    auto* state = static_cast<voc::ctc::Model*>(handle);
    if (state == nullptr || samples == nullptr || count <= 0) {
        ctc_copy_error(error, error_size, "CTC 输入为空");
        return -2;
    }
    try {
        const auto output = state->forward({samples, static_cast<std::size_t>(count)});
        if (!output) {
            ctc_copy_error(error, error_size, "CTC 模型输出不是 [1,T,V]");
            return -4;
        }
        const int t = output.frames;
        const int v = output.vocab;
        if (frames != nullptr) *frames = t;
        if (vocab != nullptr) *vocab = v;
        const std::int64_t needed = static_cast<std::int64_t>(t) * v;
        if (out == nullptr || needed > out_capacity) return -3;
        std::memcpy(out, output.data.get(), static_cast<std::size_t>(needed) * sizeof(float));
        return static_cast<int>(needed);
    } catch (const std::exception& e) {
        ctc_copy_error(error, error_size, e.what());
        return -5;
    } catch (...) {
        ctc_copy_error(error, error_size, "CTC GPU 前向失败");
        return -5;
    }
}
