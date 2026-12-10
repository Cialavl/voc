#include "frontend/en/en_data.hpp"

#include <array>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

#include "frontend/en/en_common.hpp"
#include "symbols.hpp"

namespace gsv::frontend::en {

std::optional<Error> PronDict::load(const data::GsvfFile& file) {
    const std::vector<std::string_view> words = file.string_pool("word");
    phone_pool_ = file.string_pool("phone");
    off_ = file.u32_span(file.section("off"));
    ids_ = file.u32_span(file.section("ids"));
    const std::span<const std::uint32_t> meta = file.u32_span(file.section("meta"));
    if (meta.size() < 3 || words.size() + 1 != off_.size() || meta[0] != words.size() ||
        meta[1] != phone_pool_.size() || meta[2] != ids_.size()) {
        return make_error("en_data", "pron dict layout mismatch");
    }
    index_.reserve(words.size());
    for (std::size_t i = 0; i < words.size(); ++i) {
        index_.emplace(words[i], static_cast<std::uint32_t>(i));
    }
    return std::nullopt;
}

bool PronDict::contains(std::string_view word) const { return index_.find(word) != index_.end(); }

bool PronDict::first_pron(std::string_view word, std::vector<std::string_view>* out) const {
    const auto it = index_.find(word);
    if (it == index_.end()) {
        return false;
    }
    const std::uint32_t begin = off_[it->second];
    const std::uint32_t end = off_[it->second + 1];
    for (std::uint32_t k = begin; k < end; ++k) {
        out->push_back(phone_pool_[ids_[k]]);
    }
    return true;
}

namespace {

std::vector<std::string> split_spaces(std::string_view s) {
    std::vector<std::string> out;
    std::size_t pos = 0;
    while (pos < s.size()) {
        const std::size_t at = s.find(' ', pos);
        if (at == std::string_view::npos) {
            out.emplace_back(s.substr(pos));
            break;
        }
        out.emplace_back(s.substr(pos, at - pos));
        pos = at + 1;
    }
    return out;
}

}  // namespace

std::optional<Error> HomographTable::load(const data::GsvfFile& file) {
    const std::vector<std::string_view> words = file.string_pool("word");
    const std::vector<std::string_view> pron1 = file.string_pool("pron1");
    const std::vector<std::string_view> pron2 = file.string_pool("pron2");
    const std::vector<std::string_view> pos1 = file.string_pool("pos1");
    if (words.size() != pron1.size() || words.size() != pron2.size() || words.size() != pos1.size()) {
        return make_error("en_data", "homographs.bin layout mismatch");
    }
    entries_.reserve(words.size());
    for (std::size_t i = 0; i < words.size(); ++i) {
        HomoEntry entry;
        entry.pron1 = split_spaces(pron1[i]);
        entry.pron2 = split_spaces(pron2[i]);
        entry.pos1 = std::string(pos1[i]);
        entries_.emplace(words[i], std::move(entry));
    }
    return std::nullopt;
}

const HomoEntry* HomographTable::find(std::string_view word) const {
    const auto it = entries_.find(word);
    return it == entries_.end() ? nullptr : &it->second;
}

SymbolTable::SymbolTable() {
    ids_.reserve(generated::kSymbols2.size());
    for (std::size_t i = 0; i < generated::kSymbols2.size(); ++i) {
        ids_.emplace(generated::kSymbols2[i], static_cast<std::int32_t>(i));
    }
}

const SymbolTable& SymbolTable::instance() {
    static const SymbolTable table;
    return table;
}

bool SymbolTable::contains(std::string_view symbol) const { return ids_.find(symbol) != ids_.end(); }

std::int32_t SymbolTable::id(std::string_view symbol) const {
    const auto it = ids_.find(symbol);
    return it == ids_.end() ? -1 : it->second;
}

std::optional<Error> EnModels::load(const data::FrontendData& data) {
    // FrontendData::file 是按需加载缓存（非 const 方法）；这里只做逻辑只读的加载，
    // 是 EnModels 侧唯一的 const_cast 点（缓存节点指针在 rehash 下稳定）。
    auto& mutable_data = const_cast<data::FrontendData&>(data);
    const auto require = [&](const char* relative) -> const data::GsvfFile* {
        return mutable_data.file(relative);
    };
    if (const data::GsvfFile* file = require("en/cmudict.bin"); file != nullptr) {
        if (auto err = cmu.load(*file); err.has_value()) {
            return err;
        }
    } else {
        return make_error("en_data", std::string("missing en/cmudict.bin in ") + data.dir().string());
    }
    if (const data::GsvfFile* file = require("en/namedict.bin"); file != nullptr) {
        if (auto err = namedict.load(*file); err.has_value()) {
            return err;
        }
    } else {
        return make_error("en_data", std::string("missing en/namedict.bin in ") + data.dir().string());
    }
    if (const data::GsvfFile* file = require("en/homographs.bin"); file != nullptr) {
        if (auto err = homographs.load(*file); err.has_value()) {
            return err;
        }
    } else {
        return make_error("en_data", std::string("missing en/homographs.bin in ") + data.dir().string());
    }
    if (const data::GsvfFile* file = require("en/pos_tagger.bin"); file != nullptr) {
        if (auto err = pos.load(*file); err.has_value()) {
            return err;
        }
    } else {
        return make_error("en_data", std::string("missing en/pos_tagger.bin in ") + data.dir().string());
    }
    if (const data::GsvfFile* file = require("en/wordsegment.bin"); file != nullptr) {
        if (auto err = wordsegment.load(*file); err.has_value()) {
            return err;
        }
    } else {
        return make_error("en_data", std::string("missing en/wordsegment.bin in ") + data.dir().string());
    }
    if (const data::GsvfFile* file = require("en/neural_g2p.bin"); file != nullptr) {
        if (auto err = neural.load(*file); err.has_value()) {
            return err;
        }
    } else {
        return make_error("en_data", std::string("missing en/neural_g2p.bin in ") + data.dir().string());
    }
    if (auto err = g2p.load(*this); err.has_value()) {
        return err;
    }
    return std::nullopt;
}

namespace {

constexpr std::array<const char*, 6> kEnDataFiles = {"en/cmudict.bin",   "en/namedict.bin",
                                                     "en/homographs.bin", "en/pos_tagger.bin",
                                                     "en/wordsegment.bin", "en/neural_g2p.bin"};

using FileSignature = std::array<const void*, kEnDataFiles.size()>;

FileSignature file_signature(data::FrontendData& data) {
    FileSignature signature{};
    for (std::size_t i = 0; i < kEnDataFiles.size(); ++i) {
        const data::GsvfFile* file = data.file(kEnDataFiles[i]);
        signature[i] = file == nullptr ? nullptr : static_cast<const void*>(file->data());
    }
    return signature;
}

struct CachedModels {
    std::unique_ptr<EnModels> models;
    FileSignature signature{};
};

}  // namespace

EnModels* cached_en_models(const data::FrontendData& data, std::optional<Error>* err) {
    static std::mutex mutex;
    static std::unordered_map<std::string, CachedModels> cache;
    auto& mutable_data = const_cast<data::FrontendData&>(data);
    const std::u8string u8 = data.dir().u8string();
    // key 带上 FrontendData 对象地址：EnModels 内的 string_view 指向该对象持有的文件字节。
    const std::string key = std::string(reinterpret_cast<const char*>(u8.data()), u8.size()) + "#" +
                            std::to_string(reinterpret_cast<std::uintptr_t>(&data));
    std::lock_guard<std::mutex> lock(mutex);
    const FileSignature signature = file_signature(mutable_data);
    const auto it = cache.find(key);
    if (it != cache.end()) {
        // 同一路径的 FrontendData 若被重建过，文件字节地址会变；此时丢弃旧模型重新加载，
        // 避免 string_view 指向已释放内存。
        if (it->second.signature == signature) {
            if (err != nullptr) {
                err->reset();
            }
            return it->second.models.get();
        }
        cache.erase(it);
    }
    auto models = std::make_unique<EnModels>();
    if (auto load_err = models->load(data); load_err.has_value()) {
        if (err != nullptr) {
            *err = std::move(load_err);
        }
        return nullptr;
    }
    EnModels* raw = models.get();
    CachedModels entry;
    entry.models = std::move(models);
    entry.signature = file_signature(mutable_data);
    cache.emplace(key, std::move(entry));
    if (err != nullptr) {
        err->reset();
    }
    return raw;
}

}  // namespace gsv::frontend::en
