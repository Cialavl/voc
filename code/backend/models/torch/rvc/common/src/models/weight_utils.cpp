module;
#include <torch/types.h>

module rvc.models.weight_utils;
import std;

extern "C++" {
namespace rvc::models {
namespace {

constexpr std::string_view kWeightG = "weight_g";
constexpr std::string_view kWeightV = "weight_v";

std::string replace_suffix(const std::string& key, std::string_view suffix, std::string_view replacement) {
    if (key.size() < suffix.size() || key.compare(key.size() - suffix.size(), suffix.size(), suffix) != 0) {
        return key;
    }
    return key.substr(0, key.size() - suffix.size()) + std::string{replacement};
}

bool ends_with(const std::string& text, std::string_view suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

}  // namespace

bool has_weight_norm(const std::unordered_map<std::string, torch::Tensor>& weights) {
    for (const auto& [name, tensor] : weights) {
        (void)tensor;
        if (ends_with(name, kWeightG)) {
            return true;
        }
    }
    return false;
}

std::size_t fold_weight_norm(std::unordered_map<std::string, torch::Tensor>& weights, int64_t dim) {
    std::size_t folded = 0;
    for (auto it = weights.begin(); it != weights.end();) {
        const std::string& key = it->first;
        if (!ends_with(key, kWeightG)) {
            ++it;
            continue;
        }
        const std::string base = replace_suffix(key, kWeightG, "");
        const std::string v_key = base + std::string{kWeightV};
        const auto v_it = weights.find(v_key);
        if (v_it == weights.end()) {
            ++it;
            continue;
        }
        const auto g = it->second;
        const auto v = v_it->second;
        const int64_t rank = v.dim();
        const int64_t norm_dim = dim < 0 ? dim + rank : dim;
        std::vector<int64_t> dims;
        for (int64_t d = 0; d < rank; ++d) {
            if (d != norm_dim) {
                dims.push_back(d);
            }
        }
        auto norm = v.norm(2.0, dims, /*keepdim=*/true);
        // 标准 weight_g 与 v 同 rank、norm_dim 维为 1；兼容旧的 1 维 g。
        torch::Tensor g_broadcast = g;
        if (g.dim() != rank) {
            std::vector<int64_t> shape(static_cast<size_t>(rank), 1);
            shape[static_cast<size_t>(norm_dim)] = g.numel();
            g_broadcast = g.reshape(shape);
        }
        auto weight = v * (g_broadcast / norm);
        weights.emplace(base + "weight", weight.contiguous());
        weights.erase(v_it);
        it = weights.erase(it);
        ++folded;
    }
    return folded;
}

std::size_t fold_weight_norm_prefix(std::unordered_map<std::string, torch::Tensor>& weights,
                                    std::string_view prefix,
                                    int64_t dim) {
    std::unordered_map<std::string, torch::Tensor> selected;
    for (auto it = weights.begin(); it != weights.end();) {
        if (it->first.rfind(prefix, 0) == 0) {
            selected.emplace(it->first, std::move(it->second));
            it = weights.erase(it);
        } else {
            ++it;
        }
    }
    const auto folded = fold_weight_norm(selected, dim);
    for (auto& entry : selected) {
        weights.emplace(std::move(entry.first), std::move(entry.second));
    }
    return folded;
}

}  // namespace rvc::models
} // extern "C++"
