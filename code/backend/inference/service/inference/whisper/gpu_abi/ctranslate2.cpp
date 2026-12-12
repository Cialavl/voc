module;

#include <cstring>

module voc.inference.service.whisper.gpu_abi;
import std;
import voc.models.whisper.ctranslate2.native;

extern "C++" {
namespace {

namespace ct2 = voc::whisper::ct2;

void copy_text(std::string_view text, char* out, std::size_t capacity) {
    if (!out || !capacity) return;
    const auto length = std::min(text.size(), capacity - 1);
    if (length) std::memcpy(out, text.data(), length);
    out[length] = '\0';
}

bool decode(void* handle, const float* mel, const char* requested_language, char* language, std::size_t language_size,
            char* text, std::size_t text_size, char* error, std::size_t error_size, bool defer_chinese) {
    try {
        if (!handle || !mel || !requested_language) throw std::invalid_argument("CTranslate2 解码参数无效");
        const auto& decoder = *static_cast<const ct2::Decoder*>(handle);
        const auto length = static_cast<std::size_t>(decoder.mel_bins) * ct2::segment_frames;
        const auto output = decoder.forward({mel, length}, requested_language, defer_chinese);
        if (output.text.size() >= text_size) throw std::runtime_error("Whisper output exceeded the text buffer");
        copy_text(output.language, language, language_size);
        copy_text(output.text, text, text_size);
        return true;
    } catch (const std::exception& failure) {
        copy_text(failure.what(), error, error_size);
        return false;
    }
}

} // namespace

extern "C" __declspec(dllexport) void* voc_ct2_open_v1(const wchar_t* path, const char* device, const char* precision,
                                                       VocCt2ModelInfo* info, char* error, std::size_t error_size) {
    try {
        if (!path || !device || !precision || !info) throw std::invalid_argument("CTranslate2 加载参数无效");
        auto session = std::make_unique<ct2::Decoder>(ct2::open_native(path, device, precision));
        info->mel_bins = session->mel_bins;
        copy_text(session->device, info->device, sizeof(info->device));
        copy_text(session->precision, info->precision, sizeof(info->precision));
        return session.release();
    } catch (const std::exception& failure) {
        copy_text(failure.what(), error, error_size);
        return nullptr;
    }
}

extern "C" __declspec(dllexport) bool voc_ct2_decode_v1(void* handle, const float* mel, const char* requested_language,
                                                        char* language, std::size_t language_size, char* text, std::size_t text_size,
                                                        char* error, std::size_t error_size) {
    return decode(handle, mel, requested_language, language, language_size, text, text_size, error, error_size, false);
}

extern "C" __declspec(dllexport) bool voc_ct2_decode_for_routing_v1(
    void* handle, const float* mel, const char* requested_language, char* language, std::size_t language_size,
    char* text, std::size_t text_size, char* error, std::size_t error_size) {
    return decode(handle, mel, requested_language, language, language_size, text, text_size, error, error_size, true);
}

extern "C" __declspec(dllexport) bool voc_ct2_is_multilingual_v1(void* handle) {
    return handle && static_cast<const ct2::Decoder*>(handle)->multilingual;
}

extern "C" __declspec(dllexport) void voc_ct2_close_v1(void* handle) {
    delete static_cast<ct2::Decoder*>(handle);
}
} // extern "C++"
