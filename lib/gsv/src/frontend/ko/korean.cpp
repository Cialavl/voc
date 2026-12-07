#include "frontend/ko/korean.hpp"

#include "symbols.hpp"

#include <algorithm>
#include <memory>
#include <mutex>
#include <regex>
#include <sstream>
#include <stdexcept>

#include <mecab.h>
#include <windows.h>

namespace gsv::frontend {
namespace {

const unsigned char rule_table[] = {
#include "ko_table.csv.inc"
};
const unsigned char idioms_data[] = {
#include "ko_idioms.txt.inc"
};

std::wstring from_utf8(std::string_view text) {
    if (text.empty()) return {};
    const auto count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), nullptr, 0);
    if (!count) throw std::invalid_argument("Invalid UTF-8 in Korean text");
    std::wstring wide(count, L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), wide.data(), count);
    return wide;
}

std::string to_utf8(std::wstring_view text) {
    if (text.empty()) return {};
    const auto count = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), nullptr, 0, nullptr, nullptr);
    if (!count) throw std::invalid_argument("Invalid UTF-16 in Korean text");
    std::string bytes(count, '\0');
    WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), bytes.data(), count, nullptr, nullptr);
    return bytes;
}

struct WindowsModule {
    HMODULE handle = nullptr;
    ~WindowsModule() { if (handle) FreeLibrary(handle); }
};

class KoreanTokenizer {
public:
    explicit KoreanTokenizer(const std::filesystem::path& directory) {
        const auto library = std::filesystem::absolute(directory / "libmecab.dll");
        module_.handle = LoadLibraryExW(library.c_str(), nullptr,
                                        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!module_.handle) throw std::runtime_error("Korean MeCab DLL unavailable: " + library.string());
        const auto create = symbol<decltype(&mecab_new)>("mecab_new");
        parse_ = symbol<decltype(&mecab_sparse_tonode2)>("mecab_sparse_tonode2");
        destroy_ = symbol<decltype(&mecab_destroy)>("mecab_destroy");
        auto dict = std::filesystem::absolute(directory).string();
        auto rc = std::filesystem::absolute(directory / "dicrc").string();
        char name[] = "mecab";
        char config_flag[] = "-r";
        char dictionary_flag[] = "-d";
        char* argv[]{name, config_flag, rc.data(), dictionary_flag, dict.data()};
        tagger_ = create(static_cast<int>(std::size(argv)), argv);
        if (!tagger_) throw std::runtime_error("Cannot load MeCab-ko dictionary: " + dict);
    }

    ~KoreanTokenizer() { if (tagger_) destroy_(tagger_); }
    KoreanTokenizer(const KoreanTokenizer&) = delete;
    KoreanTokenizer& operator=(const KoreanTokenizer&) = delete;

    std::wstring annotate(const std::wstring& text) const {
        const auto bytes = to_utf8(text);
        std::wstring surfaces;
        std::vector<char> tags;
        for (auto* node = parse_(tagger_, bytes.data(), bytes.size()); node; node = node->next) {
            if (node->stat != MECAB_NOR_NODE && node->stat != MECAB_UNK_NODE) continue;
            const auto surface = from_utf8({node->surface, node->length});
            const std::string_view feature(node->feature ? node->feature : "");
            auto tag = feature.substr(0, feature.find(','));
            if (const auto nested = tag.rfind('+'); nested != std::string_view::npos) tag.remove_prefix(nested + 1);
            surfaces += surface;
            if (surface.empty()) continue;
            tags.insert(tags.end(), surface.size() - 1, '_');
            tags.push_back(tag == "NNBC" ? 'B' : (tag.empty() ? '_' : tag.front()));
        }
        auto unspaced = text;
        std::erase(unspaced, L' ');
        if (unspaced != surfaces) return text;

        std::wstring annotated;
        std::size_t i = 0;
        for (const wchar_t cp : text) {
            annotated += cp;
            if (cp == L' ') continue;
            const auto tag = tags[i++];
            wchar_t coda = cp;
            if (cp >= L'가' && cp <= L'힣') coda = static_cast<wchar_t>(0x11a7 + (cp - L'가') % 28);
            if (cp == L'의' && tag == 'J') annotated += L"/J";
            else if (tag == 'E' && coda == L'ᆯ') annotated += L"/E";
            else if (tag == 'V' && std::wstring_view(L"ᆫᆬᆷᆱᆰᆲᆴ").find(coda) != std::wstring_view::npos) annotated += L"/P";
            else if (tag == 'B') annotated += L"/B";
        }
        return annotated;
    }

private:
    template <class Function>
    Function symbol(const char* name) const {
        const auto address = GetProcAddress(module_.handle, name);
        if (!address) throw std::runtime_error(std::string("Missing Korean MeCab export: ") + name);
        return reinterpret_cast<Function>(address);
    }

    WindowsModule module_;
    decltype(&mecab_sparse_tonode2) parse_ = nullptr;
    decltype(&mecab_destroy) destroy_ = nullptr;
    mecab_t* tagger_ = nullptr;
};

struct Rule {
    std::wregex match;
    std::wstring replacement;
};

void apply_rules(std::wstring& text, const std::vector<Rule>& rules) {
    for (const auto& rule : rules) text = std::regex_replace(text, rule.match, rule.replacement);
}

template <std::size_t N>
std::wistringstream resource(const unsigned char (&data)[N]) {
    return std::wistringstream(from_utf8({reinterpret_cast<const char*>(data), N}));
}

std::vector<std::wstring> split_csv(std::wstring_view line) {
    std::vector<std::wstring> fields;
    for (;;) {
        const auto comma = line.find(L',');
        fields.emplace_back(line.substr(0, comma));
        if (comma == std::wstring_view::npos) return fields;
        line.remove_prefix(comma + 1);
    }
}

std::vector<Rule> load_table() {
    auto stream = resource(rule_table);
    std::wstring row;
    std::getline(stream, row);
    if (!row.empty() && row.back() == L'\r') row.pop_back();
    auto onsets = split_csv(row);
    // Match Python's Unicode word boundaries after Hangul has been decomposed.
    onsets.back() = LR"(([^0-9A-Za-z_ᄀ-ᇿㄱ-ㆎ가-힣]|$))";
    std::vector<Rule> rules;
    while (std::getline(stream, row)) {
        if (!row.empty() && row.back() == L'\r') row.pop_back();
        if (row.empty()) continue;
        const auto cells = split_csv(row);
        if (cells.size() != onsets.size()) throw std::runtime_error("Invalid Korean pronunciation rules");
        for (std::size_t i = 1; i < cells.size(); ++i) {
            if (cells[i].empty()) continue;
            auto replacement = cells[i].substr(0, cells[i].find(L'('));
            std::replace(replacement.begin(), replacement.end(), L'\\', L'$');
            rules.push_back({std::wregex(cells[0] + onsets[i]), std::move(replacement)});
        }
    }
    return rules;
}

std::vector<Rule> load_idioms() {
    auto stream = resource(idioms_data);
    std::vector<Rule> rules;
    for (std::wstring line; std::getline(stream, line);) {
        line = line.substr(0, line.find(L'#'));
        const auto end = line.find_last_not_of(L" \t\r");
        if (end == std::wstring::npos) continue;
        line.resize(end + 1);
        line.erase(0, line.find_first_not_of(L" \t"));
        const auto separator = line.find(L"===");
        if (separator != std::wstring::npos) {
            rules.push_back({std::wregex(line.substr(0, separator)), line.substr(separator + 3)});
        }
    }
    return rules;
}

std::wstring read_number(std::wstring number, bool sino) {
    constexpr std::wstring_view digits = L"영일이삼사오육칠팔구";
    constexpr std::wstring_view native_ones[]{L"", L"한", L"두", L"세", L"네", L"다섯", L"여섯", L"일곱", L"여덟", L"아홉"};
    constexpr std::wstring_view native_tens[]{L"", L"열", L"스물", L"서른", L"마흔", L"쉰", L"예순", L"일흔", L"여든", L"아흔"};
    constexpr std::wstring_view units[]{L"", L"십", L"백", L"천"};
    constexpr std::wstring_view groups[]{L"", L"만", L"억", L"조"};
    std::erase(number, L',');
    if (number == L"0") return L"영";
    if (!sino && number == L"20") return L"스무";
    if (number.size() > 16) {
        for (auto& cp : number) cp = digits[cp - L'0'];
        return number;
    }
    std::wstring out;
    bool group_nonzero = false;
    for (std::size_t i = 0; i < number.size(); ++i) {
        const auto pos = number.size() - i - 1;
        const auto digit = number[i] - L'0';
        if (digit) {
            if (!sino && pos == 0) out += native_ones[digit];
            else if (!sino && pos == 1) out += native_tens[digit];
            else {
                if (digit != 1 || pos == 0 || pos >= 8) out += digits[digit];
                out += units[pos % 4];
            }
            group_nonzero = true;
        }
        if (pos % 4 == 0) {
            if (group_nonzero) out += groups[pos / 4];
            group_nonzero = false;
        }
    }
    return out;
}

std::wstring convert_numbers(const std::wstring& text) {
    static const std::wregex bound(L"([0-9][0-9,]*)([ㄱ-힣]+)/B");
    constexpr std::wstring_view classifiers = L"군데 권 개 그루 닢 대 두 마리 모 모금 뭇 발 발짝 방 번 벌 보루 살 수 술 시 쌈 움큼 정 짝 채 척 첩 축 켤레 톨 통";
    constexpr std::wstring_view digits = L"영일이삼사오육칠팔구";
    std::wstring spoken;
    std::size_t end = 0;
    for (std::wsregex_iterator it(text.begin(), text.end(), bound), last; it != last; ++it) {
        const auto start = static_cast<std::size_t>(it->position());
        spoken.append(text, end, start - end);
        spoken += read_number((*it)[1].str(), classifiers.find((*it)[2].str()) == std::wstring_view::npos);
        spoken += (*it)[2].str() + L"/B";
        end = start + it->length();
    }
    spoken.append(text, end);
    for (auto& cp : spoken) if (cp >= L'0' && cp <= L'9') cp = digits[cp - L'0'];
    return spoken;
}

std::wstring decompose(const std::wstring& text) {
    std::wstring jamo;
    for (const auto cp : text) {
        if (cp < L'가' || cp > L'힣') {
            jamo += cp;
            continue;
        }
        const auto index = cp - L'가';
        jamo += static_cast<wchar_t>(0x1100 + index / 588);
        jamo += static_cast<wchar_t>(0x1161 + index % 588 / 28);
        if (index % 28) jamo += static_cast<wchar_t>(0x11a7 + index % 28);
    }
    return jamo;
}

std::wstring pronunciation(std::wstring text) {
    static const std::vector<Rule> special = [] {
        std::vector<Rule> rules;
        const auto add = [&](std::wstring_view match, std::wstring_view replacement) {
            rules.push_back({std::wregex(match.begin(), match.end()), std::wstring(replacement)});
        };
        add(L"([ᄌᄍᄎ])ᅧ", L"$1ᅥ");
        add(L"([ᄀᄁᄂᄃᄄᄅᄆᄇᄈᄉᄊᄌᄍᄎᄏᄐᄑᄒ])ᅴ", L"$1ᅵ");
        add(L"/J", L"");
        add(L"([그])ᆮᄋ", L"$1ᄉ");
        add(L"([으])[ᆽᆾᇀᇂ]ᄋ", L"$1ᄉ");
        add(L"([으])ᆿᄋ", L"$1ᄀ");
        add(L"([으])ᇁᄋ", L"$1ᄇ");
        add(L"ᆰ/P[ᄀᄁ]", L"ᆯᄁ");
        constexpr std::wstring_view plain = L"ᄀᄃᄉᄌ";
        constexpr std::wstring_view tense = L"ᄁᄄᄊᄍ";
        for (const auto initial : {L"([ᆲᆴ])", L"([ᆫᆷ])", L"ᆬ", L"ᆱ"}) {
            const std::wstring_view tail = initial[0] == L'ᆬ' ? L"ᆫ" : (initial[0] == L'ᆱ' ? L"ᆷ" : L"$1");
            for (std::size_t i = 0; i < plain.size(); ++i) {
                add(std::wstring(initial) + L"/P" + plain[i], std::wstring(tail) + tense[i]);
            }
        }
        add(L"(바)ᆲ($|[^ᄋᄒ])", L"$1ᆸ$2");
        add(L"(너)ᆲ([ᄌᄍ]ᅮ|[ᄃᄄ]ᅮ)", L"$1ᆸ$2");
        add(L"ᆮᄋ([ᅵᅧ])", L"ᄌ$1");
        add(L"ᇀᄋ([ᅵᅧ])", L"ᄎ$1");
        add(L"ᆴᄋ([ᅵᅧ])", L"ᆯᄎ$1");
        add(L"ᆮᄒ(ᅵ)", L"ᄎ$1");
        for (std::size_t i = 0; i < plain.size(); ++i) {
            add(std::wstring(L"ᆯ/E ") + plain[i], std::wstring(L"ᆯ ") + tense[i]);
        }
        add(L"ᆯ/E ᄇ", L"ᆯ ᄈ");
        add(L"ᆯ걸", L"ᆯ껄");
        add(L"ᆯ밖에", L"ᆯ빠께");
        add(L"ᆯ세라", L"ᆯ쎄라");
        add(L"ᆯ수록", L"ᆯ쑤록");
        add(L"ᆯ지라도", L"ᆯ찌라도");
        add(L"ᆯ지언정", L"ᆯ찌언정");
        add(L"ᆯ진대", L"ᆯ찐대");
        add(L"/[PJEB]", L"");
        return rules;
    }();
    static const auto table = load_table();
    static const std::vector<Rule> liaisons = [] {
        constexpr std::wstring_view codas = L"ᆨᆩᆫᆮᆯᆷᆸᆺᆻᆽᆾᆿᇀᇁᆪᆬᆰᆱᆲᆳᆴᆵᆹᇂᆭᆶ";
        const std::wstring_view onsets[]{L"ᄀ", L"ᄁ", L"ᄂ", L"ᄃ", L"ᄅ", L"ᄆ", L"ᄇ", L"ᄉ", L"ᄊ", L"ᄌ", L"ᄎ", L"ᄏ", L"ᄐ", L"ᄑ",
            L"ᆨᄊ", L"ᆫᄌ", L"ᆯᄀ", L"ᆯᄆ", L"ᆯᄇ", L"ᆯᄊ", L"ᆯᄐ", L"ᆯᄑ", L"ᆸᄊ", L"ᄋ", L"ᄂ", L"ᄅ"};
        std::vector<Rule> rules;
        for (std::size_t i = 0; i < codas.size(); ++i) {
            rules.push_back({std::wregex(std::wstring{codas[i], L'ᄋ'}), std::wstring(onsets[i])});
        }
        return rules;
    }();
    apply_rules(text, special);
    apply_rules(text, table);
    apply_rules(text, liaisons);
    static const std::wregex orphan_vowel(L"(^|[^ᄀ-ᄒ])([ᅡ-ᅵ])");
    return std::regex_replace(text, orphan_vowel, L"$1ᄋ$2");
}

std::wstring compatibility_jamo(const std::wstring& text) {
    constexpr std::wstring_view onsets = L"ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ";
    constexpr std::wstring_view codas = L"ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ";
    constexpr std::wstring_view compound = L"ㅘㅙㅚㅝㅞㅟㅢㅑㅒㅕㅖㅛㅠ";
    constexpr std::wstring_view divided[]{L"ㅗㅏ", L"ㅗㅐ", L"ㅗㅣ", L"ㅜㅓ", L"ㅜㅔ", L"ㅜㅣ", L"ㅡㅣ",
        L"ㅣㅏ", L"ㅣㅐ", L"ㅣㅓ", L"ㅣㅔ", L"ㅣㅗ", L"ㅣㅜ"};
    std::wstring result;
    for (auto cp : text) {
        if (cp >= L'ᄀ' && cp <= L'ᄒ') cp = onsets[cp - L'ᄀ'];
        else if (cp >= L'ᅡ' && cp <= L'ᅵ') cp = static_cast<wchar_t>(L'ㅏ' + cp - L'ᅡ');
        else if (cp >= L'ᆨ' && cp <= L'ᇂ') cp = codas[cp - L'ᆨ'];
        if (const auto i = compound.find(cp); i != std::wstring_view::npos) result += divided[i];
        else result += cp;
    }
    static const std::wregex fix(L"([ㅇㄹ]ㅡㄹ )ㄹ");
    result = std::regex_replace(result, fix, L"$1ㄴ");
    if (!result.empty() && result.back() >= L'ㄱ' && result.back() <= L'ㅣ') result += L'.';
    return result;
}

}

std::optional<Error> korean_g2p(std::string_view text, const std::filesystem::path& frontend_dir,
                               EnCleanResult* result) try {
    static const auto idioms = load_idioms();
    constexpr std::wstring_view latin[]{L"에이", L"비", L"시", L"디", L"이", L"에프", L"지", L"에이치",
        L"아이", L"제이", L"케이", L"엘", L"엠", L"엔", L"오", L"피", L"큐", L"아르", L"에스", L"티",
        L"유", L"브이", L"더블유", L"엑스", L"와이", L"제트"};
    std::wstring spoken;
    for (auto cp : from_utf8(text)) {
        if (cp >= L'A' && cp <= L'Z') cp += L'a' - L'A';
        if (cp >= L'a' && cp <= L'z') spoken += latin[cp - L'a'];
        else if (cp == 0x212a) spoken += latin[L'k' - L'a'];
        else if (cp == 0x017f) spoken += latin[L's' - L'a'];
        else if (cp == 0x0130 || cp == 0x0131) spoken += latin[L'i' - L'a'];
        else spoken += cp;
    }
    apply_rules(spoken, idioms);
    {
        static std::mutex mutex;
        static std::unique_ptr<KoreanTokenizer> tokenizer;
        static std::filesystem::path loaded_directory;
        std::lock_guard lock(mutex);
        if (!tokenizer || loaded_directory != frontend_dir) {
            tokenizer = std::make_unique<KoreanTokenizer>(frontend_dir / "ko");
            loaded_directory = frontend_dir;
        }
        spoken = tokenizer->annotate(spoken);
    }
    spoken = compatibility_jamo(pronunciation(decompose(convert_numbers(spoken))));
    *result = {};
    result->norm_text = text;
    constexpr std::u32string_view punctuation = U"：；，。！？\n·、 ";
    constexpr std::u32string_view replacements = U",,,.!?.,,空";
    const auto& symbols = generated::kSymbols2;
    const auto unknown = std::find(symbols.begin(), symbols.end(), "停");
    for (auto cp : utf8::to_codepoints(to_utf8(spoken))) {
        if (const auto i = punctuation.find(cp); i != std::u32string_view::npos) cp = replacements[i];
        const auto symbol = std::find(symbols.begin(), symbols.end(), utf8::encode(cp));
        result->phones.push_back(static_cast<uint32_t>((symbol == symbols.end() ? unknown : symbol) - symbols.begin()));
    }
    return std::nullopt;
} catch (const std::exception& error) {
    return Error{"korean_g2p", error.what(), std::string(text)};
}

}
