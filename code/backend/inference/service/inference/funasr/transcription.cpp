module voc.inference.service.funasr;
import std;
import voc.models.funasr.common.gguf_files;
import voc.inference.service.funasr.native_api;
import voc.inference.service.runtime;
import voc.foundation.paths;

namespace voc::vocsp {
namespace {
using Entry = decltype(&voc_funasr_transcribe);
using CudaAvailable = int (*)();

struct TranscribeEntryAbi {
    using Function = Entry;
    static constexpr auto backend = VOC_INFERENCE_FUNASR;
    static constexpr auto name = "voc_funasr_transcribe";
};

struct CudaAvailableAbi {
    using Function = CudaAvailable;
    static constexpr auto backend = VOC_INFERENCE_FUNASR;
    static constexpr auto name = "voc_gpu_cuda_available";
};

// The runtime opens the module once after a successful handshake and refreshes
// last_load_diagnostic() for every failed lookup on the calling thread. Keep
// the automatic CPU fallback unchanged, but carry the concrete reason (missing
// DLL, missing export, disabled module or unavailable CUDA device) into it.
Entry cuda_entry(std::string* failure = nullptr) {
    const auto entry = gpu::entry<TranscribeEntryAbi>();
    if (!entry) {
        if (failure) *failure = "FunASR CUDA 不可用：" + voc::inference::describe(gpu::last_load_diagnostic());
        return nullptr;
    }
    const auto available = gpu::entry<CudaAvailableAbi>();
    if (!available) {
        if (failure) *failure = "FunASR CUDA 不可用：" + voc::inference::describe(gpu::last_load_diagnostic());
        return nullptr;
    }
    if (available() != 0) {
        if (failure) *failure = "FunASR CUDA 不可用：显卡或 CUDA 运行库不可用（voc_gpu_cuda_available 返回非零）";
        return nullptr;
    }
    return entry;
}
}

FunAsrSession::FunAsrSession(std::string_view device) : automatic_(device == "auto") {
    if (!automatic_ && device != "cuda" && device != "cpu") throw std::invalid_argument("无效的 FunASR 设备");
    if (device != "cpu") {
        std::string failure;
        cuda_ = cuda_entry(&failure) != nullptr;
        if (!cuda_) {
            if (failure.empty()) reason_ = "FunASR CUDA 不可用，请检查 voc_ggml_gpu.dll、显卡及 CUDA 运行库";
            else reason_ = std::move(failure);
            if (!automatic_) throw std::runtime_error(reason_);
        }
    }
}

bool funasr_assets_available(const std::string& models, const std::string& variant) {
    const auto root = to_path(models);
    using namespace funasr_files;
    if (!std::filesystem::is_regular_file(root / kVad)) return false;
    if (variant == "nano") return std::filesystem::is_regular_file(root / kEncoder) &&
                                  std::filesystem::is_regular_file(root / kLlm);
    return variant == "paraformer" && std::filesystem::is_regular_file(root / kParaformer);
}

std::string FunAsrSession::transcribe(const std::string& models, const std::string& variant,
                              const std::vector<float>& mono, std::stop_token stop) {
    if (stop.stop_requested()) return {};
    if (!funasr_assets_available(models, variant)) throw std::invalid_argument("缺少 FunASR GGUF 权重或模型类型无效");
    const auto path = to_path(models);
    struct Call { std::stop_token stop; std::string text; std::exception_ptr error; };
    auto invoke = [&](decltype(&voc_funasr_transcribe) entry) {
        Call call{stop};
        if (!entry) throw std::runtime_error("FunASR CUDA 设备不可用");
        const int status = entry(path.c_str(), variant == "nano", mono.data(), mono.size(),
            &call, [](void* context) { return static_cast<Call*>(context)->stop.stop_requested(); },
            [](void* context, const char* text, std::size_t size) {
                auto& call = *static_cast<Call*>(context);
                try { call.text.assign(text, size); }
                catch (...) { call.error = std::current_exception(); }
            });
        if (call.error) std::rethrow_exception(call.error);
        if (status < 0) throw std::runtime_error(call.text);
        return status == 0 ? call.text : std::string{};
    };
    if (cuda_) {
        try {
            std::string failure;
            const auto entry = cuda_entry(&failure);
            if (!entry) {
                if (failure.empty()) failure = "FunASR CUDA 设备不可用";
                throw std::runtime_error(failure);
            }
            return invoke(entry);
        } catch (const std::runtime_error& error) {
            if (stop.stop_requested()) return {};
            if (!automatic_) throw;
            // Retry the whole file once, after CUDA state was released. Keep CPU for this batch.
            reason_ = error.what();
            cuda_ = false;
        }
    }
    if (stop.stop_requested()) return {};
    return invoke(&voc_funasr_transcribe);
}
}
