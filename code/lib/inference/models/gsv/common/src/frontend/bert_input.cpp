#include "frontend/bert_input.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "frontend/data/gsvf.hpp"
#include "frontend/utf8.hpp"

namespace gsv::frontend {
namespace {

Error make_error(std::string code, std::string message) {
    return Error{std::move(code), std::move(message), "bert_chars.bin"};
}

// bert_chars.bin（kind=15）的内存视图；spans 指向 file 内部字节（随 file 生命周期有效）。
struct BertChars {
    data::GsvfFile file;
    std::uint32_t cjk_first = 0x4E00;
    std::uint32_t cjk_last = 0x9FA5;
    std::uint32_t cls = 101;
    std::uint32_t sep = 102;
    std::uint32_t unk = 100;
    std::uint32_t pad = 0;
    std::uint32_t mask = 103;
    std::uint32_t max_len = 512;
    std::span<const std::uint32_t> cjk_ids;
    std::span<const std::uint32_t> punct_cp;
    std::span<const std::uint32_t> punct_ids;
    std::span<const std::uint32_t> extra_cp;
    std::span<const std::uint32_t> extra_ids;
    std::span<const std::uint32_t> fold_cp;
    std::span<const std::uint32_t> fold_ids;
    std::span<const std::uint32_t> ascii_ids;

    static bool sorted_contains(std::span<const std::uint32_t> cps, std::uint32_t cp) noexcept {
        return std::binary_search(cps.begin(), cps.end(), cp);
    }
    static std::size_t sorted_index(std::span<const std::uint32_t> cps, std::uint32_t cp) noexcept {
        const auto it = std::lower_bound(cps.begin(), cps.end(), cp);
        return static_cast<std::size_t>(it - cps.begin());
    }

    std::uint32_t lookup(char32_t cp) const noexcept {
        const std::uint32_t code = static_cast<std::uint32_t>(cp);
        if (code >= cjk_first && code <= cjk_last) {
            const std::size_t index = static_cast<std::size_t>(code - cjk_first);
            return index < cjk_ids.size() ? cjk_ids[index] : unk;
        }
        for (std::size_t i = 0; i < punct_cp.size() && i < punct_ids.size(); ++i) {
            if (punct_cp[i] == code) {
                return punct_ids[i];
            }
        }
        if (sorted_contains(extra_cp, code)) {
            return extra_ids[sorted_index(extra_cp, code)];
        }
        if (sorted_contains(fold_cp, code)) {
            return fold_ids[sorted_index(fold_cp, code)];
        }
        if (code >= 0x20 && code <= 0x7E) {
            const std::size_t index = static_cast<std::size_t>(code - 0x20);
            if (index < ascii_ids.size() && ascii_ids[index] != 0xFFFFFFFFu) {
                return ascii_ids[index];
            }
        }
        return unk;
    }
};

std::optional<Error> load_bert_chars(const std::filesystem::path& data_dir, std::shared_ptr<const BertChars>* out) {
    auto table = std::make_shared<BertChars>();
    if (auto err = data::GsvfFile::open(data_dir / "bert_chars.bin", &table->file)) {
        return err;
    }
    const data::GsvfFile& file = table->file;
    const auto meta = file.u32_span(file.section("meta"));
    const auto meta2 = file.u32_span(file.section("meta2"));
    if (meta.size() < 4 || meta2.size() < 4) {
        return make_error("frontend_data", "bert_chars.bin meta/meta2 malformed");
    }
    table->cjk_first = meta[0];
    table->cjk_last = meta[1];
    table->cls = meta[2];
    table->sep = meta[3];
    table->unk = meta2[0];
    table->pad = meta2[1];
    table->mask = meta2[2];
    table->max_len = meta2[3];

    table->cjk_ids = file.u32_span(file.section("cjk_ids"));
    table->punct_cp = file.u32_span(file.section("punct_cp"));
    table->punct_ids = file.u32_span(file.section("punct_ids"));
    table->extra_cp = file.u32_span(file.section("extra_cp"));
    table->extra_ids = file.u32_span(file.section("extra_ids"));
    table->fold_cp = file.u32_span(file.section("fold_cp"));
    table->fold_ids = file.u32_span(file.section("fold_ids"));
    table->ascii_ids = file.u32_span(file.section("ascii_ids"));

    if (table->cjk_last < table->cjk_first) {
        return make_error("frontend_data", "bert_chars.bin cjk range invalid");
    }
    const std::size_t cjk_count = static_cast<std::size_t>(table->cjk_last - table->cjk_first) + 1;
    if (table->cjk_ids.size() != cjk_count) {
        return make_error("frontend_data", "bert_chars.bin cjk_ids size mismatch");
    }
    if (table->punct_cp.size() != table->punct_ids.size()) {
        return make_error("frontend_data", "bert_chars.bin punct tables size mismatch");
    }
    if (table->extra_cp.size() != table->extra_ids.size()) {
        return make_error("frontend_data", "bert_chars.bin extra tables size mismatch");
    }
    if (table->fold_cp.size() != table->fold_ids.size()) {
        return make_error("frontend_data", "bert_chars.bin fold tables size mismatch");
    }
    if (table->ascii_ids.size() != 95) {
        return make_error("frontend_data", "bert_chars.bin ascii_ids must have 95 entries");
    }
    if (!std::is_sorted(table->extra_cp.begin(), table->extra_cp.end()) ||
        !std::is_sorted(table->fold_cp.begin(), table->fold_cp.end())) {
        return make_error("frontend_data", "bert_chars.bin extra/fold codepoints must be sorted");
    }
    *out = std::move(table);
    return std::nullopt;
}

std::string cache_key(const data::FrontendData& frontend_data) {
    // 纯字符串规范化（不触碰文件系统）：缓存键只用于同一 data_dir 的重复调用。
    const std::u8string u8 = frontend_data.dir().lexically_normal().u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

struct TableCache {
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<const BertChars>> tables;
};

TableCache& table_cache() {
    static TableCache cache;
    return cache;
}

std::optional<Error> get_table(const data::FrontendData& frontend_data, std::shared_ptr<const BertChars>* out) {
    const std::string key = cache_key(frontend_data);
    {
        std::lock_guard<std::mutex> lock(table_cache().mutex);
        const auto it = table_cache().tables.find(key);
        if (it != table_cache().tables.end()) {
            *out = it->second;
            return std::nullopt;
        }
    }
    std::shared_ptr<const BertChars> table;
    if (auto err = load_bert_chars(frontend_data.dir(), &table)) {
        return err;
    }
    {
        std::lock_guard<std::mutex> lock(table_cache().mutex);
        table_cache().tables.emplace(key, table);
    }
    *out = std::move(table);
    return std::nullopt;
}

}  // namespace

std::optional<Error> bert_encode_chars(std::string_view norm_text, const data::FrontendData& data,
                                       std::vector<std::int32_t>* input_ids,
                                       std::vector<std::int32_t>* attention_mask,
                                       std::vector<std::int32_t>* token_type_ids) {
    if (input_ids == nullptr || attention_mask == nullptr || token_type_ids == nullptr) {
        return Error{"bert_input", "null output pointer", ""};
    }
    input_ids->clear();
    attention_mask->clear();
    token_type_ids->clear();

    std::shared_ptr<const BertChars> table;
    if (auto err = get_table(data, &table)) {
        return err;
    }

    const std::vector<char32_t> codepoints = utf8::to_codepoints(norm_text);
    const std::size_t ids_size = codepoints.size() + 2;
    input_ids->reserve(ids_size);
    input_ids->push_back(static_cast<std::int32_t>(table->cls));
    for (const char32_t cp : codepoints) {
        input_ids->push_back(static_cast<std::int32_t>(table->lookup(cp)));
    }
    input_ids->push_back(static_cast<std::int32_t>(table->sep));
    attention_mask->assign(ids_size, 1);
    token_type_ids->assign(ids_size, 0);

    // 断言：每个字符恰好 1 token（Python get_bert_feature 的 len(hidden)==len(word2ph) 前提）。
    if (input_ids->size() != codepoints.size() + 2) {
        return Error{"bert_len_mismatch",
                     "input_ids size " + std::to_string(input_ids->size()) + " != norm_text chars + 2 (" +
                         std::to_string(codepoints.size()) + " + 2)",
                     std::string(norm_text)};
    }
    return std::nullopt;
}

}  // namespace gsv::frontend
