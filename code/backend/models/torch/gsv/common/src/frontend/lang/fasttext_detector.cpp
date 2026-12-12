module;

#include <windows.h>

module gsv.frontend;
import std;
import voc.models.fasttext.lid_176;
import gsv.frontend.lang;
import gsv.frontend.utf8;

extern "C++" {
namespace gsv::frontend::lang {
namespace {

std::string prediction_input(std::u32string_view text) {
    std::string bytes;
    int upper = 0;
    int ascii_letters = 0;
    const auto input = text.substr(0, 80);
    for (auto cp : input) {
        if (cp >= U'A' && cp <= U'Z') ++upper;
        if ((cp >= U'A' && cp <= U'Z') || (cp >= U'a' && cp <= U'z')) ++ascii_letters;
        utf8::append_codepoint(bytes, cp == U'\n' ? U' ' : cp);
    }
    if (bytes.empty()) return "\n";

    const int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, bytes.data(),
                                          static_cast<int>(bytes.size()), nullptr, 0);
    if (!count) return bytes + '\n';
    std::wstring wide(count, L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, bytes.data(), static_cast<int>(bytes.size()), wide.data(), count);
    std::vector<WORD> types(count);
    if (!GetStringTypeW(CT_CTYPE1, wide.data(), count, types.data())) return bytes + '\n';
    const bool uppercase = std::none_of(types.begin(), types.end(), [](WORD type) { return type & C1_LOWER; }) &&
                           std::any_of(types.begin(), types.end(), [](WORD type) { return type & C1_UPPER; });
    if (uppercase || (input.size() > 5 && upper * 5 > ascii_letters * 4)) {
        const auto lower_count = LCMapStringEx(LOCALE_NAME_INVARIANT, LCMAP_LOWERCASE, wide.data(),
                                               count, nullptr, 0, nullptr, nullptr, 0);
        if (lower_count) {
            std::wstring lower(lower_count, L'\0');
            if (LCMapStringEx(LOCALE_NAME_INVARIANT, LCMAP_LOWERCASE, wide.data(), count,
                              lower.data(), lower_count, nullptr, nullptr, 0)) {
                const int byte_count = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, lower.data(),
                                                            lower_count, nullptr, 0, nullptr, nullptr);
                if (byte_count) {
                    bytes.resize(byte_count);
                    WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, lower.data(), lower_count,
                                        bytes.data(), byte_count, nullptr, nullptr);
                }
            }
        }
    }
    bytes.push_back('\n');
    return bytes;
}

class FastTextLangDetector final : public LangDetector {
public:
    explicit FastTextLangDetector(const std::filesystem::path& model_path) : model_(model_path) {}

    std::string detect(std::u32string_view text) const override {
        auto labels = predict(text, 1, 0.0f);
        return labels.empty() ? "zz" : std::move(labels.front());
    }

    std::vector<std::string> possible(std::u32string_view text) const override {
        std::u32string cleaned(text);
        std::erase(cleaned, U'\n');
        std::u32string_view trimmed(cleaned);
        while (!trimmed.empty() && chars::is_py_whitespace(trimmed.front())) trimmed.remove_prefix(1);
        while (!trimmed.empty() && chars::is_py_whitespace(trimmed.back())) trimmed.remove_suffix(1);
        return predict(trimmed, 5, 0.01f);
    }

private:
    std::vector<std::string> predict(std::u32string_view text, int count, float threshold) const {
        return model_.predict(prediction_input(text), count, threshold);
    }

    voc::models::fasttext::Lid176 model_;
};

}

std::unique_ptr<LangDetector> load_fasttext_detector(const std::filesystem::path& model_path) {
    return std::make_unique<FastTextLangDetector>(model_path);
}

}
} // extern "C++"
