module;

#include <cmath>

module gsv.frontend;
import std;
import gsv.frontend.lang;
import gsv.frontend.utf8;

extern "C++" {
namespace gsv::frontend::lang {
namespace {

Error data_error(std::string message) {
    return Error{"frontend_data", std::move(message), "lang.bin/budoux"};
}

std::int32_t read_i32(const data::GsvfFile& file, std::span<const std::uint8_t> s, std::size_t index) {
    return file.i32(s, index);
}

}  // namespace

std::optional<Error> BudouxModel::load(const data::GsvfFile& file, std::string_view prefix, BudouxModel* out) {
    if (out == nullptr) {
        return data_error("BudouxModel::load: out == nullptr");
    }
    const std::string feat_key = std::string(prefix) + "_feat";
    const std::string off_key = std::string(prefix) + "_off";
    const std::string key_key = std::string(prefix) + "_key";
    const std::string score_key = std::string(prefix) + "_score";

    const std::vector<std::string_view> features = file.string_pool(feat_key);
    const std::vector<std::string_view> keys = file.string_pool(key_key);
    const auto off_bytes = file.section(off_key);
    const auto score_bytes = file.section(score_key);
    if (features.empty() || keys.empty() || off_bytes.empty() || score_bytes.empty()) {
        return data_error("lang.bin missing budoux sections for prefix '" + std::string(prefix) + "'");
    }
    const auto offsets = file.u32_span(off_bytes);
    if (offsets.size() != features.size() + 1) {
        return data_error("lang.bin budoux offsets size mismatch for prefix '" + std::string(prefix) + "'");
    }
    const std::size_t score_count = score_bytes.size() / sizeof(std::int32_t);
    if (keys.size() != score_count) {
        return data_error("lang.bin budoux key/score size mismatch for prefix '" + std::string(prefix) + "'");
    }
    if (offsets.back() != keys.size()) {
        return data_error("lang.bin budoux offsets tail mismatch for prefix '" + std::string(prefix) + "'");
    }

    BudouxModel model;
    model.feature_count_ = features.size();
    double total = 0.0;
    for (std::size_t fi = 0; fi < features.size(); ++fi) {
        const std::size_t begin = offsets[fi];
        const std::size_t end = offsets[fi + 1];
        if (begin > end || end > keys.size()) {
            return data_error("lang.bin budoux offsets not monotonic for prefix '" + std::string(prefix) + "'");
        }
        // 特征名未知时仍计入 base_score（与 Python sum(所有特征) 一致），但解析时不使用。
        std::size_t id = kFeatureCount;
        for (std::size_t k = 0; k < kFeatureNames.size(); ++k) {
            if (kFeatureNames[k] == features[fi]) {
                id = k;
                break;
            }
        }
        for (std::size_t ki = begin; ki < end; ++ki) {
            const std::int32_t score = read_i32(file, score_bytes, ki);
            total += static_cast<double>(score);
            if (id < kFeatureCount) {
                model.scores_[id].emplace(std::string(keys[ki]), score);
            }
        }
    }
    model.base_score_ = -total * 0.5;
    *out = std::move(model);
    return std::nullopt;
}

std::int32_t BudouxModel::lookup(FeatureId id, std::u32string_view s, std::size_t begin, std::size_t end) const {
    if (begin >= end || end > s.size()) {
        return 0;
    }
    std::string key;
    key.reserve((end - begin) * 3);
    for (std::size_t i = begin; i < end; ++i) {
        utf8::append_codepoint(key, s[i]);
    }
    const auto& map = scores_[id];
    const auto it = map.find(key);
    return it == map.end() ? 0 : it->second;
}

std::vector<std::u32string> BudouxModel::parse(std::u32string_view sentence) const {
    std::vector<std::u32string> chunks;
    if (sentence.empty()) {
        return chunks;
    }
    chunks.emplace_back(1, sentence[0]);
    const std::size_t n = sentence.size();
    for (std::size_t i = 1; i < n; ++i) {
        double score = base_score_;
        if (i > 2) {
            score += static_cast<double>(lookup(kUw1, sentence, i - 3, i - 2));
        }
        if (i > 1) {
            score += static_cast<double>(lookup(kUw2, sentence, i - 2, i - 1));
        }
        score += static_cast<double>(lookup(kUw3, sentence, i - 1, i));
        score += static_cast<double>(lookup(kUw4, sentence, i, i + 1));
        if (i + 1 < n) {
            score += static_cast<double>(lookup(kUw5, sentence, i + 1, i + 2));
        }
        if (i + 2 < n) {
            score += static_cast<double>(lookup(kUw6, sentence, i + 2, i + 3));
        }
        if (i > 1) {
            score += static_cast<double>(lookup(kBw1, sentence, i - 2, i));
        }
        score += static_cast<double>(lookup(kBw2, sentence, i - 1, i + 1));
        if (i + 1 < n) {
            score += static_cast<double>(lookup(kBw3, sentence, i, i + 2));
        }
        if (i > 2) {
            score += static_cast<double>(lookup(kTw1, sentence, i - 3, i));
        }
        if (i > 1) {
            score += static_cast<double>(lookup(kTw2, sentence, i - 2, i + 1));
        }
        if (i + 1 < n) {
            score += static_cast<double>(lookup(kTw3, sentence, i - 1, i + 2));
        }
        if (i + 2 < n) {
            score += static_cast<double>(lookup(kTw4, sentence, i, i + 3));
        }
        if (score > 0.0) {
            chunks.emplace_back(1, sentence[i]);
        } else {
            chunks.back().push_back(sentence[i]);
        }
    }
    return chunks;
}

std::int32_t BudouxModel::feature_score(std::string_view feature_name, std::string_view key) const {
    for (std::size_t k = 0; k < kFeatureNames.size(); ++k) {
        if (kFeatureNames[k] == feature_name) {
            const auto it = scores_[k].find(std::string(key));
            return it == scores_[k].end() ? 0 : it->second;
        }
    }
    return 0;
}

}  // namespace gsv::frontend::lang
} // extern "C++"
