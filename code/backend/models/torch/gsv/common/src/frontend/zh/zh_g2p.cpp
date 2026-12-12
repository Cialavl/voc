module;
// ============================================================================
// src/frontend/zh/zh_g2p.cpp —— 中文段 g2p 粘合（chinese2._g2p 的 C++ 移植）
// ============================================================================

module gsv.frontend;
import std;
import gsv.frontend.utf8;
import gsv.frontend.zh;

extern "C++" {
namespace gsv::frontend {
namespace {

using zh::Erhua;
using zh::Jieba;
using zh::PolyphoneDict;
using zh::Pypinyin;
using zh::ToneSandhi;
using zh::WordPos;

// chinese2.g2p 的切句集合：text.symbols.punctuation = ["!","?","…",",",".","-"]
bool is_g2p_punctuation(char32_t cp) {
    return cp == U'!' || cp == U'?' || cp == 0x2026 || cp == U',' || cp == U'.' || cp == U'-';
}

bool is_v1_punctuation(std::string_view symbol) {
    const std::vector<char32_t> cps = utf8::to_codepoints(symbol);
    return cps.size() == 1 && is_g2p_punctuation(cps[0]);
}

// chinese2.g2p: re.split(r"(?<=[!?…,.\-])\s*", text) 后过滤 strip() != ""
std::vector<std::string> split_g2p(std::string_view text) {
    const std::vector<char32_t> cps = utf8::to_codepoints(text);
    const std::size_t n = cps.size();
    std::vector<std::pair<std::size_t, std::size_t>> pieces;
    std::size_t start = 0;
    std::size_t i = 0;
    while (i <= n) {
        bool matched = false;
        std::size_t match_end = i;
        if (i > 0 && i <= n && is_g2p_punctuation(cps[i - 1])) {
            std::size_t j = i;
            while (j < n && zh::is_py_space(cps[j])) {
                ++j;
            }
            matched = true;
            match_end = j;
        }
        if (matched) {
            pieces.emplace_back(start, i);
            start = match_end;
            i = (match_end > i) ? match_end : i + 1;
        } else {
            ++i;
        }
    }
    pieces.emplace_back(start, n);
    std::vector<std::string> out;
    for (const auto& [begin, end] : pieces) {
        const std::string piece = utf8::from_codepoints(
            std::vector<char32_t>(cps.begin() + static_cast<std::ptrdiff_t>(begin),
                                  cps.begin() + static_cast<std::ptrdiff_t>(end)));
        // i.strip() != ""
        const std::vector<char32_t> pcps = utf8::to_codepoints(piece);
        bool only_space = true;
        for (const char32_t cp : pcps) {
            if (!zh::is_py_space(cp)) {
                only_space = false;
                break;
            }
        }
        if (!only_space) {
            out.push_back(piece);
        }
    }
    return out;
}

// chinese2._g2p: re.sub("[a-zA-Z]+", "", seg)
std::string strip_ascii_letters(std::string_view text) {
    const std::vector<char32_t> cps = utf8::to_codepoints(text);
    std::vector<char32_t> out;
    out.reserve(cps.size());
    for (std::size_t i = 0; i < cps.size(); ++i) {
        if (zh::is_ascii_alpha(cps[i])) {
            while (i + 1 < cps.size() && zh::is_ascii_alpha(cps[i + 1])) {
                ++i;
            }
            continue;
        }
        out.push_back(cps[i]);
    }
    return utf8::from_codepoints(out);
}

struct OpenCpopEntry {
    std::string_view initial;
    std::string_view final;
};

}  // namespace

// ---------------------------------------------------------------------------
// Engine：加载全部 zh 数据并执行 g2p
// ---------------------------------------------------------------------------
class ZhG2pSession::Engine {
public:
    Engine() = default;

    static std::optional<Error> load(const std::filesystem::path& data_dir, std::unique_ptr<Engine>* out);

    std::optional<Error> g2p(std::string_view norm_text, ZhCleanResult* result) const;

private:
    std::optional<Error> build_phone(std::string_view c, std::string_view v,
                                     std::vector<std::string>* phone_symbols,
                                     std::vector<std::int32_t>* word2ph) const;
    std::optional<Error> map_symbols(const std::vector<std::string>& symbols, std::vector<std::uint32_t>* ids) const;

    Pypinyin pypinyin_;
    Jieba jieba_;
    Erhua erhua_;
    ToneSandhi tone_sandhi_;
    PolyphoneDict g2pw_;

    data::GsvfFile symbols_file_;
    std::unordered_map<std::string, std::uint32_t> symbol_ids_;
    std::uint32_t unk_id_ = 86;

    data::GsvfFile opencpop_file_;
    std::unordered_map<std::string, OpenCpopEntry> opencpop_;
};

std::optional<Error> ZhG2pSession::Engine::load(const std::filesystem::path& data_dir, std::unique_ptr<Engine>* out) {
    std::unique_ptr<Engine> engine(new Engine());
    if (auto err = Pypinyin::load(data_dir, &engine->pypinyin_)) {
        return err;
    }
    if (auto err = Jieba::load(data_dir, &engine->jieba_)) {
        return err;
    }
    if (auto err = Erhua::load(data_dir, &engine->erhua_)) {
        return err;
    }
    if (auto err = ToneSandhi::load(data_dir, engine->pypinyin_, engine->jieba_, &engine->tone_sandhi_)) {
        return err;
    }
    if (auto err = PolyphoneDict::load(data_dir, &engine->g2pw_)) {
        return err;
    }

    if (auto err = data::GsvfFile::open(data_dir / "symbols.bin", &engine->symbols_file_)) {
        return err;
    }
    if (engine->symbols_file_.kind() != 1) {
        return zh::make_error("zh_g2p_data", "symbols.bin kind != 1");
    }
    {
        const std::vector<std::string_view> symbols = engine->symbols_file_.string_pool("symbols");
        if (symbols.size() != 732) {
            return zh::make_error("zh_g2p_data", "symbols.bin symbols count != 732");
        }
        for (std::size_t i = 0; i < symbols.size(); ++i) {
            engine->symbol_ids_.emplace(std::string(symbols[i]), static_cast<std::uint32_t>(i));
        }
        const auto unk = engine->symbol_ids_.find("UNK");
        if (unk == engine->symbol_ids_.end()) {
            return zh::make_error("zh_g2p_data", "symbols.bin has no UNK");
        }
        engine->unk_id_ = unk->second;
    }

    if (auto err = data::GsvfFile::open(data_dir / "zh" / "opencpop.bin", &engine->opencpop_file_)) {
        return err;
    }
    if (engine->opencpop_file_.kind() != 4) {
        return zh::make_error("zh_g2p_data", "zh/opencpop.bin kind != 4");
    }
    {
        const std::vector<std::string_view> pinyin = engine->opencpop_file_.string_pool("pinyin");
        const std::vector<std::string_view> initial = engine->opencpop_file_.string_pool("initial");
        const std::vector<std::string_view> final = engine->opencpop_file_.string_pool("final");
        if (pinyin.empty() || pinyin.size() != initial.size() || pinyin.size() != final.size()) {
            return zh::make_error("zh_g2p_data", "zh/opencpop.bin pools mismatch");
        }
        for (std::size_t i = 0; i < pinyin.size(); ++i) {
            engine->opencpop_.emplace(std::string(pinyin[i]), OpenCpopEntry{initial[i], final[i]});
        }
    }

    *out = std::move(engine);
    return std::nullopt;
}

std::optional<Error> ZhG2pSession::Engine::map_symbols(const std::vector<std::string>& symbols,
                                         std::vector<std::uint32_t>* ids) const {
    ids->clear();
    ids->reserve(symbols.size());
    for (const std::string& symbol : symbols) {
        const auto it = symbol_ids_.find(symbol);
        ids->push_back(it == symbol_ids_.end() ? unk_id_ : it->second);
    }
    return std::nullopt;
}

std::optional<Error> ZhG2pSession::Engine::build_phone(std::string_view c, std::string_view v,
                                         std::vector<std::string>* phone_symbols,
                                         std::vector<std::int32_t>* word2ph) const {
    if (c == v) {
        // Python: assert c in punctuation；symbol 直接取 c（'…' 等）
        if (!is_v1_punctuation(c)) {
            return zh::make_error("zh_g2p_assert", "c == v but c not in punctuation",
                                  std::string(c) + "|" + std::string(v));
        }
        phone_symbols->emplace_back(c);
        word2ph->push_back(1);
        return std::nullopt;
    }
    if (v.empty()) {
        return zh::make_error("zh_g2p_assert", "empty finals", std::string(c));
    }
    const char tone = v.back();
    if (tone < '1' || tone > '5') {
        return zh::make_error("zh_g2p_assert", "tone not in 12345", std::string(c) + "|" + std::string(v));
    }
    const std::string_view v_without_tone = v.substr(0, v.size() - 1);
    std::string pinyin;
    if (!c.empty()) {
        static constexpr std::array<std::pair<std::string_view, std::string_view>, 3> kVRep = {{
            {"uei", "ui"}, {"iou", "iu"}, {"uen", "un"},
        }};
        pinyin.assign(c);
        bool replaced = false;
        for (const auto& [from, to] : kVRep) {
            if (v_without_tone == from) {
                pinyin.append(to);
                replaced = true;
                break;
            }
        }
        if (!replaced) {
            pinyin.append(v_without_tone);
        }
    } else {
        pinyin.assign(v_without_tone);
        static constexpr std::array<std::pair<std::string_view, std::string_view>, 4> kPinyinRep = {{
            {"ing", "ying"}, {"i", "yi"}, {"in", "yin"}, {"u", "wu"},
        }};
        bool replaced = false;
        for (const auto& [from, to] : kPinyinRep) {
            if (pinyin == from) {
                pinyin.assign(to);
                replaced = true;
                break;
            }
        }
        if (!replaced && !pinyin.empty()) {
            static constexpr std::array<std::pair<char, std::string_view>, 4> kSingleRep = {{
                {'v', "yu"}, {'e', "e"}, {'i', "y"}, {'u', "w"},
            }};
            for (const auto& [from, to] : kSingleRep) {
                if (pinyin[0] == from) {
                    pinyin.assign(to);
                    pinyin.append(v_without_tone.substr(1));
                    break;
                }
            }
        }
    }
    const auto it = opencpop_.find(pinyin);
    if (it == opencpop_.end()) {
        return zh::make_error("zh_g2p_opencpop", "pinyin not in opencpop map",
                              pinyin + "|" + std::string(c) + "|" + std::string(v));
    }
    std::string new_v(it->second.final);
    new_v.push_back(tone);
    phone_symbols->emplace_back(it->second.initial);
    phone_symbols->emplace_back(std::move(new_v));
    word2ph->push_back(2);
    return std::nullopt;
}

std::optional<Error> ZhG2pSession::Engine::g2p(std::string_view norm_text, ZhCleanResult* result) const {
    result->norm_text = std::string(norm_text);
    result->phones.clear();
    result->word2ph.clear();
    if (norm_text.empty()) {
        return std::nullopt;
    }

    // 1) 按标点切句 + 去 ASCII 字母（双保险）
    const std::vector<std::string> segments = split_g2p(norm_text);
    std::vector<std::string> processed;
    processed.reserve(segments.size());
    for (const std::string& seg : segments) {
        processed.push_back(strip_ascii_letters(seg));
    }

    // 2) G2PW（dict 模式）整批推理
    std::vector<std::string_view> batch_inputs;
    for (const std::string& seg : processed) {
        if (!seg.empty()) {
            batch_inputs.emplace_back(seg);
        }
    }
    std::vector<std::vector<std::string>> batch;
    if (!batch_inputs.empty()) {
        if (auto err = g2pw_.predict(batch_inputs, pypinyin_, &batch)) {
            return err;
        }
    }

    std::vector<std::string> phone_symbols;
    std::vector<std::int32_t> word2ph;
    std::size_t cursor = 0;
    for (const std::string& seg : processed) {
        std::vector<std::string> pinyins;
        std::vector<WordPos> seg_cut;
        if (auto err = jieba_.posseg_lcut(seg, &seg_cut)) {
            return err;
        }
        if (auto err = tone_sandhi_.pre_merge_for_modify(&seg_cut)) {
            return err;
        }
        if (!seg.empty()) {
            if (cursor >= batch.size()) {
                return zh::make_error("zh_g2p_index", "g2pw batch cursor out of range", seg);
            }
            pinyins = std::move(batch[cursor]);
            ++cursor;
        }
        std::size_t pre_word_length = 0;
        std::vector<std::string> initials;
        std::vector<std::string> finals;
        for (const WordPos& item : seg_cut) {
            const std::size_t now_word_length = pre_word_length + utf8::length(item.word);
            if (item.pos == "eng") {
                pre_word_length = now_word_length;
                continue;
            }
            if (now_word_length > pinyins.size()) {
                return zh::make_error("zh_g2p_index", "word pinyin slice out of range", item.word);
            }
            std::vector<std::string> word_pinyins(
                pinyins.begin() + static_cast<std::ptrdiff_t>(pre_word_length),
                pinyins.begin() + static_cast<std::ptrdiff_t>(now_word_length));
            if (auto err = g2pw_.correct_pronunciation(item.word, &word_pinyins)) {
                return err;
            }
            std::vector<std::string> sub_initials;
            std::vector<std::string> sub_finals;
            sub_initials.reserve(word_pinyins.size());
            sub_finals.reserve(word_pinyins.size());
            for (const std::string& pinyin : word_pinyins) {
                if (!pinyin.empty() && zh::is_ascii_alpha(utf8::at(pinyin, 0))) {
                    sub_initials.push_back(zh::to_initials_tone3(pinyin));
                    sub_finals.push_back(zh::to_finals_tone3(pinyin));
                } else {
                    sub_initials.push_back(pinyin);
                    sub_finals.push_back(pinyin);
                }
            }
            pre_word_length = now_word_length;
            if (auto err = tone_sandhi_.modified_tone(item.word, item.pos, &sub_finals)) {
                return err;
            }
            if (auto err = erhua_.merge_erhua(sub_initials, &sub_finals, item.word, item.pos)) {
                return err;
            }
            initials.insert(initials.end(), sub_initials.begin(), sub_initials.end());
            finals.insert(finals.end(), sub_finals.begin(), sub_finals.end());
        }
        if (initials.size() != finals.size()) {
            return zh::make_error("zh_g2p_assert", "initials/finals length mismatch", seg);
        }
        for (std::size_t i = 0; i < initials.size(); ++i) {
            if (auto err = build_phone(initials[i], finals[i], &phone_symbols, &word2ph)) {
                return err;
            }
        }
    }
    // 4) symbols2 映射 + cleaner 的两条断言（len(word2ph)==len(norm)、sum(word2ph)==len(phones)）
    if (word2ph.size() != utf8::length(norm_text)) {
        return zh::make_error("zh_g2p_assert", "len(word2ph) != len(norm_text)", result->norm_text);
    }
    std::int64_t total = 0;
    for (const std::int32_t value : word2ph) {
        total += value;
    }
    if (total != static_cast<std::int64_t>(phone_symbols.size())) {
        return zh::make_error("zh_g2p_assert", "sum(word2ph) != len(phones)", result->norm_text);
    }
    if (auto err = map_symbols(phone_symbols, &result->phones)) {
        return err;
    }
    result->word2ph = std::move(word2ph);
    return std::nullopt;
}

std::optional<Error> ZhG2pSession::clean(std::string_view norm_text, const data::FrontendData& data,
                                         ZhCleanResult* out) {
    if (out == nullptr) {
        return Error{"zh_g2p", "null output", {}};
    }
    // Frontends using the same data share a session. The last frontend releases
    // ONNX Runtime while its DLL and worker pools are still available.
    static std::mutex cache_mutex;
    static std::unordered_map<std::filesystem::path, std::weak_ptr<const Engine>> cache;
    std::shared_ptr<const Engine> engine;
    {
        std::lock_guard lock(cache_mutex);
        const auto it = cache.find(data.dir());
        if (it != cache.end()) engine = it->second.lock();
        if (!engine) {
            std::unique_ptr<Engine> loaded;
            if (auto err = Engine::load(data.dir(), &loaded)) {
                return err;
            }
            engine = std::shared_ptr<const Engine>(std::move(loaded));
            std::erase_if(cache, [](const auto& item) { return item.second.expired(); });
            cache.insert_or_assign(data.dir(), engine);
        }
        engine_ = engine;
    }
    return engine->g2p(norm_text, out);
}

std::optional<Error> zh_clean_text_g2p(std::string_view norm_text, const data::FrontendData& data,
                                       ZhCleanResult* out) {
    return ZhG2pSession{}.clean(norm_text, data, out);
}

}  // namespace gsv::frontend
} // extern "C++"
