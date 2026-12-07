#include "gpu/voc_ct2_api.h"

#include <ctranslate2/models/whisper.h>
#include <ctranslate2/models/model_reader.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string_view>

#include <mutex>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace {

namespace ct2 = ctranslate2;

class WideModelReader final : public ct2::models::ModelReader {
public:
    explicit WideModelReader(const wchar_t* folder) : folder_(folder) {}

    std::string get_model_id() const override {
        const auto utf8 = folder_.u8string();
        return {utf8.begin(), utf8.end()};
    }

    std::unique_ptr<std::istream> get_file(const std::string& name, bool binary) override {
        auto in = std::make_unique<std::ifstream>(folder_ / name,
            std::ios::in | (binary ? std::ios::binary : std::ios::openmode{}));
        if (!*in) return nullptr;
        return in;
    }

private:
    std::filesystem::path folder_;
};

void copy_text(std::string_view text, char* out, size_t capacity) {
    if (!capacity) return;
    const auto length = std::min(text.size(), capacity - 1);
    std::memcpy(out, text.data(), length);
    out[length] = '\0';
}

// GPT-2 byte-level BPE represents every byte as a printable Unicode code point.
// Build the inverse table in the original byte order, including 0x20 -> U+0120.
std::string decode_bytes(const std::vector<std::string>& tokens) {
    static const auto byte_decoder = [] {
        std::array<unsigned char, 324> bytes{};
        unsigned next = 256;
        for (unsigned i = 0; i < 256; ++i) {
            const bool visible = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174);
            bytes[visible ? i : next++] = static_cast<unsigned char>(i);
        }
        return bytes;
    }();
    std::string text;
    for (const auto& token : tokens) {
        if (token.starts_with("<|") && token.ends_with("|>")) continue;
        for (size_t i = 0; i < token.size();) {
            unsigned cp = static_cast<unsigned char>(token[i++]);
            if ((cp & 0xe0) == 0xc0 && i < token.size()) {
                cp = ((cp & 0x1f) << 6) | (static_cast<unsigned char>(token[i++]) & 0x3f);
            }
            if (cp >= byte_decoder.size()) throw std::runtime_error("Unexpected Whisper byte-level token");
            text.push_back(static_cast<char>(byte_decoder[cp]));
        }
    }
    return text;
}

struct Session {
    explicit Session(const std::vector<std::shared_ptr<const ct2::models::Model>>& models)
        : whisper(models, ct2::ReplicaPoolConfig{.num_threads_per_replica = 4}),
          weights(std::static_pointer_cast<const ct2::models::WhisperModel>(models.front())) {}

    ct2::models::Whisper whisper;
    std::shared_ptr<const ct2::models::WhisperModel> weights;
};

} // namespace

namespace {

// CTranslate2 only enables its MKL GEMM backend automatically on GenuineIntel
// CPUs.  The rest of voc uses the source-built Intel OpenMP/MKL stack, so keep
// the same matrix backend on AMD CPUs unless the caller explicitly overrides it.
void enable_mkl_backend() {
    static std::once_flag once;
    std::call_once(once, [] {
        if (GetEnvironmentVariableW(L"CT2_USE_MKL", nullptr, 0) == 0) {
            SetEnvironmentVariableW(L"CT2_USE_MKL", L"1");
        }
    });
}

} // namespace

extern "C" __declspec(dllexport) void* voc_ct2_open_v1(const wchar_t* path, const char* device, const char* precision,
                                                     VocCt2ModelInfo* info, char* error, size_t error_size) {
    enable_mkl_backend();
    try {
        ct2::models::ModelLoader loader(std::make_shared<WideModelReader>(path));
        loader.device = ct2::str_to_device(device);
        loader.compute_type = ct2::str_to_compute_type(precision);
        auto models = loader.load();
        auto model = std::make_unique<Session>(models);
        info->mel_bins = static_cast<int>(model->whisper.n_mels());
        copy_text(ct2::device_to_str(models.front()->device()), info->device, sizeof(info->device));
        copy_text(ct2::compute_type_to_str(models.front()->effective_compute_type()), info->precision, sizeof(info->precision));
        return model.release();
    } catch (const std::exception& failure) {
        copy_text(failure.what(), error, error_size);
        return nullptr;
    }
}

namespace {

bool decode(void* handle, const float* mel, const char* requested_language, char* language, size_t language_size,
            char* text, size_t text_size, char* error, size_t error_size, bool defer_funasr) {
    try {
        auto& session = *static_cast<Session*>(handle);
        auto& model = session.whisper;
        const auto& vocab = session.weights->get_vocabulary();
        const auto bins = static_cast<ct2::dim_t>(model.n_mels());
        const ct2::StorageView features({1, bins, 3000}, const_cast<float*>(mel));
        auto encoded = model.encode(features, false).get();
        std::string code = requested_language;
        std::vector<std::string> prompt{"<|startoftranscript|>"};
        if (model.is_multilingual()) {
            if (code == "auto") {
                const auto candidates = model.detect_language(encoded).front().get();
                if (candidates.empty()) throw std::runtime_error("Whisper language detection returned no candidates");
                const auto& token = candidates.front().first;
                code = token.substr(2, token.size() - 4);
                if (defer_funasr && (code == "zh" || code == "yue")) {
                    copy_text(code, language, language_size);
                    copy_text("", text, text_size);
                    return true;
                }
            }
            auto token = "<|" + code + "|>";
            if (!vocab.contains(token)) throw std::invalid_argument("Selected language is unsupported by this Whisper model");
            prompt.push_back(std::move(token));
            prompt.push_back("<|transcribe|>");
        } else {
            code = "en";
        }
        prompt.push_back("<|notimestamps|>");
        ct2::models::WhisperOptions options;
        options.beam_size = 5;
        auto result = model.generate(encoded, std::vector<std::vector<std::string>>{prompt}, options).front().get();
        const auto transcript = result.sequences.empty() ? std::string{} : decode_bytes(result.sequences.front());
        if (transcript.size() >= text_size) throw std::runtime_error("Whisper output exceeded the text buffer");
        copy_text(code, language, language_size);
        copy_text(transcript, text, text_size);
        return true;
    } catch (const std::exception& failure) {
        copy_text(failure.what(), error, error_size);
        return false;
    }
}

} // namespace

extern "C" __declspec(dllexport) bool voc_ct2_decode_v1(void* handle, const float* mel, const char* requested_language,
                                                      char* language, size_t language_size, char* text, size_t text_size,
                                                      char* error, size_t error_size) {
    return decode(handle, mel, requested_language, language, language_size, text, text_size, error, error_size, false);
}

extern "C" __declspec(dllexport) bool voc_ct2_decode_for_routing_v1(
    void* handle, const float* mel, const char* requested_language, char* language, size_t language_size,
    char* text, size_t text_size, char* error, size_t error_size) {
    return decode(handle, mel, requested_language, language, language_size, text, text_size, error, error_size, true);
}

extern "C" __declspec(dllexport) bool voc_ct2_is_multilingual_v1(void* handle) {
    return static_cast<Session*>(handle)->whisper.is_multilingual();
}

extern "C" __declspec(dllexport) void voc_ct2_close_v1(void* handle) {
    delete static_cast<Session*>(handle);
}
