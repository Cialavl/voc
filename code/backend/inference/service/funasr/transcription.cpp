module voc.inference.service.funasr;
import std;
import voc.models.funasr.common.gguf_files;
import voc.inference.service.funasr.native_api;
import voc.foundation.paths;
import voc.foundation.text;

namespace voc::vocsp {
bool funasr_assets_available(const std::string& models, const std::string& variant) {
    const auto root = to_path(models);
    using namespace funasr_files;
    if (!std::filesystem::is_regular_file(root / kVad)) return false;
    if (variant == "nano") return std::filesystem::is_regular_file(root / kEncoder) &&
                                  std::filesystem::is_regular_file(root / kLlm);
    return variant == "paraformer" && std::filesystem::is_regular_file(root / kParaformer);
}

std::string transcribe_funasr(const std::string& models, const std::string& variant,
                              const std::vector<float>& mono, std::stop_token stop) {
    if (stop.stop_requested()) return {};
    if (!funasr_assets_available(models, variant)) throw std::invalid_argument("缺少 FunASR GGUF 权重或模型类型无效");
    struct Call { std::stop_token stop; std::string text; std::exception_ptr error; } call{stop};
    const int status = voc_funasr_transcribe(to_path(models).c_str(), variant == "nano", mono.data(), mono.size(),
        &call, [](void* context) { return static_cast<Call*>(context)->stop.stop_requested(); },
        [](void* context, const char* text, std::size_t size) {
            auto& call = *static_cast<Call*>(context);
            try { call.text.assign(text, size); }
            catch (...) { call.error = std::current_exception(); }
        });
    if (call.error) std::rethrow_exception(call.error);
    if (status < 0) throw std::runtime_error(call.text);
    return status == 0 ? call.text : std::string{};
}
}
