#include "frontend/en/en_clean_text.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "frontend/en/en_common.hpp"
#include "frontend/en/en_data.hpp"
#include "frontend/en/en_normalize.hpp"

namespace gsv::frontend::en {

std::optional<Error> en_clean_text(std::string_view text, const data::FrontendData& data, EnCleanResult* out) {
    if (out == nullptr) {
        return make_error("en_clean_text", "null output");
    }
    std::optional<Error> cache_error;
    EnModels* models = cached_en_models(data, &cache_error);
    if (models == nullptr) {
        return cache_error.has_value() ? cache_error : make_error("en_data", "failed to load en models");
    }
    EnCleanResult result;
    if (auto err = text_normalize(text, &result.norm_text); err.has_value()) {
        return err;
    }
    std::vector<std::string> symbols;
    if (auto err = models->g2p.g2p(result.norm_text, &symbols); err.has_value()) {
        return err;
    }
    // cleaner.clean_text: if len(phones) < 4: phones = [","] + phones
    if (symbols.size() < 4) {
        symbols.insert(symbols.begin(), ",");
    }
    const SymbolTable& table = SymbolTable::instance();
    const std::int32_t unk_id = table.id("UNK");
    result.phones.reserve(symbols.size());
    for (const std::string& symbol : symbols) {
        std::int32_t id = table.id(symbol);
        if (id < 0) {
            id = unk_id;  // cleaner: ["UNK" if ph not in symbols else ph]
        }
        result.phones.push_back(static_cast<std::uint32_t>(id));
    }
    *out = std::move(result);
    return std::nullopt;
}

}  // namespace gsv::frontend::en
