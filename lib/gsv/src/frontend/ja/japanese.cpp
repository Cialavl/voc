#include "frontend/ja/japanese.hpp"

#include "frontend/pre_seg.hpp"
#include "symbols.hpp"

#include <jpcommon.h>
#include <mecab.h>
#include <njd.h>
#include <mecab2njd.h>
#include <njd2jpcommon.h>
#include <njd_set_accent_phrase.h>
#include <njd_set_accent_type.h>
#include <njd_set_digit.h>
#include <njd_set_long_vowel.h>
#include <njd_set_pronunciation.h>
#include <njd_set_unvoiced_vowel.h>
#include <text2mecab.h>

#include <algorithm>
#include <mutex>
#include <regex>
#include <stdexcept>

namespace gsv::frontend {
namespace {

struct LabelState {
    NJD njd{};
    JPCommon common{};

    LabelState() {
        NJD_initialize(&njd);
        JPCommon_initialize(&common);
    }

    ~LabelState() {
        NJD_clear(&njd);
        JPCommon_clear(&common);
    }
};

class OpenJTalk {
public:
    explicit OpenJTalk(const std::filesystem::path& root) {
        auto dictionary = (root / "open_jtalk_dic_utf_8-1.11").string();
        const auto user_path = root / "user.dict";
        Mecab_initialize(&mecab_);
        if (std::filesystem::is_regular_file(user_path)) {
            auto user_dict = user_path.string();
            char program[] = "mecab";
            char directory_flag[] = "-d";
            char user_flag[] = "-u";
            char* args[]{program, directory_flag, dictionary.data(), user_flag, user_dict.data()};
            if (auto* model = MeCab::createModel(static_cast<int>(std::size(args)), args)) {
                mecab_.model = model;
                mecab_.tagger = model->createTagger();
                mecab_.lattice = model->createLattice();
                if (mecab_.tagger && mecab_.lattice) return;
            }
        } else if (Mecab_load(&mecab_, dictionary.c_str())) {
            return;
        }
        Mecab_clear(&mecab_);
        throw std::runtime_error("Unable to load Japanese pronunciation dictionary: " + dictionary);
    }

    ~OpenJTalk() { Mecab_clear(&mecab_); }
    OpenJTalk(const OpenJTalk&) = delete;
    OpenJTalk& operator=(const OpenJTalk&) = delete;

    std::vector<std::string> labels(const std::string& sentence) {
        LabelState state;
        std::vector<char> converted(sentence.size() * 4 + 1);
        text2mecab(converted.data(), sentence.c_str());
        if (!Mecab_analysis(&mecab_, converted.data())) {
            Mecab_refresh(&mecab_);
            throw std::runtime_error("Open JTalk could not analyze text");
        }
        mecab2njd(&state.njd, Mecab_get_feature(&mecab_), Mecab_get_size(&mecab_));
        Mecab_refresh(&mecab_);
        njd_set_pronunciation(&state.njd);
        njd_set_digit(&state.njd);
        njd_set_accent_phrase(&state.njd);
        njd_set_accent_type(&state.njd);
        njd_set_unvoiced_vowel(&state.njd);
        njd_set_long_vowel(&state.njd);
        njd2jpcommon(&state.common, &state.njd);
        JPCommon_make_label(&state.common);
        const auto count = JPCommon_get_label_size(&state.common);
        const auto labels = JPCommon_get_label_feature(&state.common);
        std::vector<std::string> result;
        for (int i = 0; i < count; ++i) result.emplace_back(labels[i]);
        return result;
    }

private:
    Mecab mecab_{};
};

uint32_t symbol_id(std::string_view phone) {
    const auto& symbols = generated::kSymbols2;
    const auto match = std::find(symbols.begin(), symbols.end(), phone);
    return match == symbols.end() ? generated::kSymbolId_UNK : static_cast<uint32_t>(match - symbols.begin());
}

int label_number(const std::string& label, const std::regex& pattern) {
    std::smatch match;
    return std::regex_search(label, match, pattern) ? std::stoi(match[1]) : -50;
}

void append_labels(const std::vector<std::string>& labels, std::vector<uint32_t>& phones) {
    static const std::regex accent_type(R"(/A:([0-9\-]+)\+)");
    static const std::regex mora_left(R"(\+(\d+)\+)");
    static const std::regex mora_right(R"(\+(\d+)/)");
    static const std::regex mora_total(R"(/F:(\d+)_)" );
    for (std::size_t i = 1; i + 1 < labels.size(); ++i) {
        const auto& label = labels[i];
        const auto start = label.find('-');
        const auto end = label.find('+', start + 1);
        if (start == std::string::npos || end == std::string::npos) throw std::runtime_error("Malformed Japanese context label");
        auto phone = label.substr(start + 1, end - start - 1);
        if (phone == "pau") {
            phones.push_back(symbol_id("_"));
            continue;
        }
        if (phone.size() == 1 && std::string_view("AEIOU").find(phone.front()) != std::string_view::npos) {
            phone.front() = static_cast<char>(phone.front() + ('a' - 'A'));
        }
        phones.push_back(symbol_id(phone));
        const auto a1 = label_number(label, accent_type);
        const auto a2 = label_number(label, mora_left);
        const auto a3 = label_number(label, mora_right);
        const auto following = label_number(labels[i + 1], mora_left);
        if (a3 == 1 && following == 1 && std::string_view("aeiouAEIOUNcl").find(phone) != std::string_view::npos) {
            phones.push_back(symbol_id("#"));
        } else if (a1 == 0 && following == a2 + 1 && a2 != label_number(label, mora_total)) {
            phones.push_back(symbol_id("]"));
        } else if (a2 == 1 && following == 2) {
            phones.push_back(symbol_id("["));
        }
    }
}

bool japanese_character(char32_t cp) {
    return (cp >= U'a' && cp <= U'z') || utf8::is_ascii_digit(cp) || cp == U'々' ||
           (cp >= 0x3040 && cp <= 0x30ff) || (cp >= 0x4e00 && cp <= 0x9fff) ||
           (cp >= 0xff10 && cp <= 0xff19) || (cp >= 0xff41 && cp <= 0xff5a) ||
           (cp >= 0xff66 && cp <= 0xff9d);
}

}

std::optional<Error> japanese_g2p(std::string_view text, const std::filesystem::path& frontend_dir,
                                 EnCleanResult* result) try {
    constexpr std::u32string_view marks = U"：；，。！？\n·、";
    constexpr std::u32string_view replacement = U",,,.!?.,,";
    static std::mutex mutex;
    static std::unique_ptr<OpenJTalk> engine;
    static std::filesystem::path loaded_directory;
    std::lock_guard lock(mutex);
    *result = {};
    result->norm_text = replace_consecutive_punctuation(text);
    std::string sentence;
    const auto flush = [&] {
        if (sentence.empty()) return;
        if (!engine || loaded_directory != frontend_dir) {
            engine = std::make_unique<OpenJTalk>(frontend_dir / "ja");
            loaded_directory = frontend_dir;
        }
        append_labels(engine->labels(sentence), result->phones);
        sentence.clear();
    };
    for (auto cp : utf8::to_codepoints(result->norm_text)) {
        if ((cp >= U'A' && cp <= U'Z') || (cp >= 0xff21 && cp <= 0xff3a)) cp += U'a' - U'A';
        if (cp == U'％') {
            sentence += "パーセント";
        } else if (japanese_character(cp)) {
            utf8::append_codepoint(sentence, cp);
        } else {
            flush();
            if (cp == U' ') continue;
            if (const auto mapped = marks.find(cp); mapped != std::u32string_view::npos) cp = replacement[mapped];
            result->phones.push_back(symbol_id(utf8::encode(cp)));
        }
    }
    flush();
    return std::nullopt;
} catch (const std::exception& error) {
    return Error{"japanese_g2p", error.what(), std::string(text)};
}

}
