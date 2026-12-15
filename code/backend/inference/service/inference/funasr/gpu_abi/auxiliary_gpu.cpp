#include "backend/inference/service/runtime/gpu_abi/auxiliary_asr.h"
import std;
import voc.compute.runtime;
import voc.models.funasr.uniasr_yue.asr_uniasr;
import voc.models.silero_vad.vad;

namespace {
struct Session {
    std::unique_ptr<voc::vocsp::UniAsr> cantonese;
    std::unique_ptr<voc::vocsp::SileroVad> vad;
    std::stop_source stop;
};

void failure(char* dest, std::size_t size, const char* message) noexcept {
    if (!dest || !size) return;
    const auto n = std::min(size - 1, std::strlen(message));
    std::memcpy(dest, message, n);
    dest[n] = 0;
}

void* create(const wchar_t* path, bool cantonese, char* error, std::size_t capacity) {
    try {
        if (!voc::compute::cuda_available())
            throw std::runtime_error("未找到可用的 CUDA 设备");
        auto result = std::make_unique<Session>();
        if (cantonese) {
            result->cantonese = std::make_unique<voc::vocsp::UniAsr>(path, true);
        } else {
            const auto utf8 = std::filesystem::path(path).u8string();
            result->vad = std::make_unique<voc::vocsp::SileroVad>(std::string(utf8.begin(), utf8.end()), true);
        }
        return result.release();
    } catch (const std::exception& e) {
        failure(error, capacity, e.what());
    } catch (...) {
        failure(error, capacity, "创建 CUDA 语音会话失败");
    }
    return nullptr;
}

int run(void* handle, const float* audio, std::size_t samples, float* scores, std::size_t count,
        void* user, VocAuxAsrV1::Report report, char* error, std::size_t capacity) {
    try {
        if (!handle || !samples || !audio) throw std::invalid_argument("无效的语音输入");
        auto& session = *static_cast<Session*>(handle);
        const auto stop = session.stop.get_token();
        if (stop.stop_requested()) return 1;
        if (session.cantonese && report) {
            auto text = session.cantonese->transcribe({audio, samples}, stop);
            if (stop.stop_requested()) return 1;
            report(user, text.data(), text.size());
        } else if (session.vad && (scores || !count)) {
            std::vector<float> input(audio, audio + samples), out;
            if (!session.vad->probabilities(input, out, stop)) return 1;
            if (out.size() != count) throw std::invalid_argument("Silero VAD 输出长度不匹配");
            if (count) std::copy(out.begin(), out.end(), scores);
        } else {
            throw std::invalid_argument("语音会话类型不匹配");
        }
        return 0;
    } catch (const std::exception& e) {
        failure(error, capacity, e.what());
    } catch (...) {
        failure(error, capacity, "CUDA 语音推理失败");
    }
    return -1;
}
} // namespace

extern "C" __declspec(dllexport) const VocAuxAsrV1* voc_torch_asr_v1() {
    static const VocAuxAsrV1 api{create, [](void* p) { delete static_cast<Session*>(p); },
        [](void* p) { static_cast<Session*>(p)->stop.request_stop(); }, run};
    return &api;
}
