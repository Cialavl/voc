#include "frontend/lang/lang_detector.hpp"

#include "frontend/lang/lang_chars.hpp"
#include "frontend/utf8.hpp"

#include <fasttext.h>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <windows.h>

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

class FastTextPredictor : public fasttext::FastText {
public:
    void load_file(const std::filesystem::path& model_path) {
        std::ifstream model(model_path, std::ios::binary | std::ios::ate);
        if (!model || model.tellg() < 8) throw std::runtime_error("Cannot open fastText language model");
        model.seekg(0);
        if (!checkModel(model)) throw std::runtime_error("Invalid fastText language model");
        loadModel(model);
        if (!model) throw std::runtime_error("Incomplete fastText language model");
    }
};

class FastTextLangDetector final : public LangDetector {
public:
    explicit FastTextLangDetector(const std::filesystem::path& model_path) {
        predictor_.load_file(model_path);
    }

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
        std::istringstream line(prediction_input(text));
        std::vector<std::pair<fasttext::real, std::string>> predictions;
        predictor_.predictLine(line, predictions, count, threshold);
        std::vector<std::string> labels;
        labels.reserve(predictions.size());
        for (auto& [score, label] : predictions) {
            if (label.starts_with("__label__")) label.erase(0, 9);
            labels.push_back(std::move(label));
        }
        return labels;
    }

    FastTextPredictor predictor_{};
};

}

std::unique_ptr<LangDetector> load_fasttext_detector(const std::filesystem::path& model_path) {
    return std::make_unique<FastTextLangDetector>(model_path);
}

}
