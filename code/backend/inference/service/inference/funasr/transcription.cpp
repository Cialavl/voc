module voc.inference.service.funasr;
import std;
import voc.models.funasr.common.gguf_files;
import voc.inference.service.funasr.native_api;
import voc.inference.service.runtime;
import voc.foundation.paths;

namespace voc::vocsp {
namespace {
auto cuda_entry() {
    using Entry = decltype(&voc_funasr_transcribe);
    if (gpu::disabled()) return Entry{};
    static const auto runtime = [] {
        auto library = gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_FUNASR);
        const auto entry = library.symbol<Entry>("voc_funasr_transcribe");
        const auto available = library.symbol<int (*)()>("voc_gpu_cuda_available");
        return std::tuple{std::move(library), entry, available};
    }();
    const auto& [library, entry, available] = runtime;
    return entry && available && available() == 0 ? entry : Entry{};
}
}

FunAsrSession::FunAsrSession(std::string_view device) : automatic_(device == "auto") {
    if (!automatic_ && device != "cuda" && device != "cpu") throw std::invalid_argument("无效的 FunASR 设备");
    if (device != "cpu") {
        cuda_ = cuda_entry() != nullptr;
        if (!cuda_) {
            reason_ = "FunASR CUDA 不可用，请检查 voc_ggml_gpu.dll、显卡及 CUDA 运行库";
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
            return invoke(cuda_entry());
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
