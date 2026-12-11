module;

module gsv.frontend;
import std;
import gsv.frontend.yue.cantonese;
import gsv.frontend_data.symbols;

extern "C++" {
namespace gsv::frontend {
namespace {

// ToJyutping 3.2.0 trie data: C:\Cpp_Libs\mt\lib\Release\tojyutping\data\trie.txt（许可在其 licenses\LICENSE）。
const unsigned char dictionary[] = {
#include "jyutping_trie.inc"
};

struct TrieNode {
    std::unordered_map<char32_t, std::size_t> children;
    std::vector<int> first_reading;
};

struct TrieBranch {
    std::size_t node;
    std::size_t depth;
};

std::vector<TrieNode> load_dictionary() {
    const auto encoded = utf8::to_codepoints({reinterpret_cast<const char*>(dictionary), sizeof(dictionary)});
    if (encoded.empty() || encoded.front() != U'{') throw std::runtime_error("Invalid Jyutping dictionary header");
    std::vector<TrieNode> trie(1);
    std::vector<TrieBranch> branches{{0, 0}};
    std::size_t i = 1;
    while (!branches.empty()) {
        auto [node, depth] = branches.back();
        while (i < encoded.size() && encoded[i] >= 256) {
            auto [child, added] = trie[node].children.try_emplace(encoded[i++], trie.size());
            node = child->second;
            if (added) trie.emplace_back();
            ++depth;
        }
        bool first = true;
        while (i < encoded.size() && encoded[i] < U'{') {
            if (depth == 0) throw std::runtime_error("Invalid Jyutping dictionary root reading");
            for (std::size_t characters = 0; characters < depth;) {
                if (i + 2 >= encoded.size() || encoded[i] < U'!' || encoded[i] >= U'{' ||
                    encoded[i + 1] < U'!' || encoded[i + 1] >= U'{') {
                    throw std::runtime_error("Invalid Jyutping dictionary reading");
                }
                const auto id = static_cast<int>((encoded[i] - U'!') * 90 + encoded[i + 1] - U'!');
                if (first) trie[node].first_reading.push_back(id);
                i += 2;
                if (encoded[i] == U'~') ++i;
                else ++characters;
            }
            first = false;
        }
        if (i >= encoded.size()) throw std::runtime_error("Truncated Jyutping dictionary");
        if (encoded[i] == U'{') {
            branches.push_back({node, depth});
            ++i;
        } else if (encoded[i] == U'}') {
            branches.pop_back();
            ++i;
        } else if (encoded[i] < 256) {
            throw std::runtime_error("Invalid Jyutping dictionary branch");
        }
    }
    return trie;
}

std::string syllable(int id) {
    constexpr std::string_view onsets[]{"", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "ng", "gw", "kw", "w", "h", "z", "c", "s", "j"};
    constexpr std::string_view nuclei[]{"aa", "a", "e", "i", "o", "u"};
    constexpr std::string_view codas[]{"", "i", "u", "m", "n", "ng", "p", "t", "k"};
    constexpr std::string_view rhymes[]{"oe", "oen", "oeng", "oet", "oek", "eoi", "eon", "eot", "yu", "yun", "yut", "m", "ng"};
    const auto onset = static_cast<std::size_t>(id / 402);
    const int rhyme = (id % 402) / 6;
    if (onset >= std::size(onsets)) throw std::runtime_error("Invalid Jyutping onset");
    std::string text(onsets[onset]);
    if (rhyme >= 54) text += rhymes[rhyme - 54];
    else {
        text += nuclei[rhyme / 9];
        text += codas[rhyme % 9];
    }
    text += static_cast<char>('1' + id % 6);
    return text;
}

std::uint32_t phone_id(std::string_view phone) {
    const auto& symbols = generated::kSymbols2;
    const auto match = std::find(symbols.begin(), symbols.end(), phone);
    if (match == symbols.end()) return generated::kSymbolId_UNK;
    return static_cast<std::uint32_t>(match - symbols.begin());
}

void append_reading(const std::string& readings, ZhCleanResult& result) {
    constexpr std::string_view initials[]{
        "aa", "aai", "aak", "aap", "aat", "aau", "ai", "au", "ap", "at", "ak", "a", "p", "b",
        "e", "ts", "t", "dz", "d", "kw", "k", "gw", "g", "f", "h", "l", "m", "ng", "n", "s", "y",
        "w", "c", "z", "j", "ong", "on", "ou", "oi", "ok", "o", "uk", "ung", "sp", "spl", "spn", "sil"};
    const std::string_view stem(readings.data(), readings.size() - 1);
    const auto match = std::find_if(std::begin(initials), std::end(initials), [stem](std::string_view initial) {
        return stem.starts_with(initial);
    });
    if (match == std::end(initials)) throw std::runtime_error("Unsupported Jyutping initial: " + readings);
    const std::string_view initial = stem.starts_with("nga") ? stem.substr(0, 2) : *match;
    const auto final = stem.size() == initial.size() ? initial.substr(initial.size() - 1) : stem.substr(initial.size());
    result.phones.push_back(phone_id("Y" + std::string(initial)));
    result.phones.push_back(phone_id("Y" + std::string(final) + readings.back()));
    result.word2ph.push_back(2);
}

}

std::optional<Error> cantonese_g2p(std::string_view normalized, ZhCleanResult* result) try {
    static const auto trie = load_dictionary();
    const auto characters = utf8::to_codepoints(normalized);
    *result = {};
    result->norm_text = normalized;
    for (std::size_t i = 0; i < characters.size();) {
        const auto character = characters[i];
        if (std::u32string_view(U"!?…,.-").find(character) != std::u32string_view::npos) {
            result->phones.push_back(phone_id(utf8::encode(character)));
            result->word2ph.push_back(1);
            ++i;
            continue;
        }
        std::size_t end = i;
        const std::vector<int>* reading = nullptr;
        const TrieNode* node = &trie.front();
        for (std::size_t j = i; j < characters.size(); ++j) {
            const auto child = node->children.find(characters[j]);
            if (child == node->children.end()) break;
            node = &trie[child->second];
            if (!node->first_reading.empty()) {
                end = j + 1;
                reading = &node->first_reading;
            }
        }
        if (!reading) return Error{"cantonese_g2p", "No Jyutping reading for character",
                                   utf8::encode(character)};
        if (end == i + 1) {
            std::string combined;
            for (const int id : *reading) {
                if (!combined.empty()) combined += ' ';
                combined += syllable(id);
            }
            append_reading(combined, *result);
        } else {
            for (std::size_t j = i; j < end; ++j) append_reading(syllable((*reading)[j - i]), *result);
        }
        i = end;
    }
    return std::nullopt;
} catch (const std::exception& error) {
    return Error{"cantonese_g2p", error.what(), std::string(normalized)};
}

}
} // extern "C++"
