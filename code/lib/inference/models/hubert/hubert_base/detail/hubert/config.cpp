#include "lib/inference/models/hubert/hubert_base/detail/hubert/config.hpp"

#include <boost/json.hpp>

#include <cmath>
#include <cstdint>
#include <format>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace rvc::models::detail::hubert {
namespace {

using boost::json::object;
using boost::json::value;

const value& require_member(const object& obj, std::string_view key) {
    const value* found = obj.if_contains(key);
    if (found == nullptr) {
        throw std::runtime_error(std::format("missing field '{}'", key));
    }
    return *found;
}

bool is_integer(const value& v) {
    return v.is_int64() || v.is_uint64();
}

int64_t read_int(const object& obj, std::string_view key) {
    const value& v = require_member(obj, key);
    if (!is_integer(v)) {
        throw std::runtime_error(std::format("field '{}' is not an integer", key));
    }
    return v.to_number<int64_t>();
}

int64_t read_int_or(const object& obj, std::string_view key, int64_t fallback) {
    const value* v = obj.if_contains(key);
    if (v == nullptr) {
        return fallback;
    }
    if (!is_integer(*v)) {
        throw std::runtime_error(std::format("field '{}' is not an integer", key));
    }
    return v->to_number<int64_t>();
}

bool read_bool_or(const object& obj, std::string_view key, bool fallback) {
    const value* v = obj.if_contains(key);
    if (v == nullptr) {
        return fallback;
    }
    if (!v->is_bool()) {
        throw std::runtime_error(std::format("field '{}' is not a bool", key));
    }
    return v->as_bool();
}

double read_double_or(const object& obj, std::string_view key, double fallback) {
    const value* v = obj.if_contains(key);
    if (v == nullptr) {
        return fallback;
    }
    if (v->is_double()) {
        return v->to_number<double>();
    }
    if (is_integer(*v)) {
        return static_cast<double>(v->to_number<int64_t>());
    }
    throw std::runtime_error(std::format("field '{}' is not a number", key));
}

std::string read_string_or(const object& obj, std::string_view key, std::string fallback) {
    const value* v = obj.if_contains(key);
    if (v == nullptr) {
        return fallback;
    }
    if (!v->is_string()) {
        throw std::runtime_error(std::format("field '{}' is not a string", key));
    }
    return std::string{v->as_string().c_str()};
}

std::vector<int64_t> read_int_array(const object& obj, std::string_view key) {
    const value& v = require_member(obj, key);
    if (!v.is_array()) {
        throw std::runtime_error(std::format("field '{}' is not an array", key));
    }
    std::vector<int64_t> out;
    for (const value& item : v.as_array()) {
        if (!is_integer(item)) {
            throw std::runtime_error(std::format("field '{}' contains a non-integer", key));
        }
        out.push_back(item.to_number<int64_t>());
    }
    return out;
}

/// 解析后的结构一致性校验；返回空字符串表示通过。
std::string validate(HubertConfig& config) {
    const auto layers = static_cast<int64_t>(config.conv_dim.size());
    if (layers == 0) {
        return "conv_dim is empty";
    }
    if (static_cast<int64_t>(config.conv_kernel.size()) != layers ||
        static_cast<int64_t>(config.conv_stride.size()) != layers) {
        return std::format("conv_dim/conv_kernel/conv_stride size mismatch: {} vs {} vs {}",
                           layers, config.conv_kernel.size(), config.conv_stride.size());
    }
    if (config.num_feat_extract_layers != layers) {
        return std::format("num_feat_extract_layers={} but conv_dim has {} entries",
                           config.num_feat_extract_layers, layers);
    }
    for (int64_t i = 0; i < layers; ++i) {
        if (config.conv_dim[static_cast<size_t>(i)] <= 0 || config.conv_kernel[static_cast<size_t>(i)] <= 0 ||
            config.conv_stride[static_cast<size_t>(i)] <= 0) {
            return std::format("conv layer {} has non-positive dim/kernel/stride", i);
        }
    }
    if (config.feat_extract_norm != "group" && config.feat_extract_norm != "layer") {
        return "unsupported feat_extract_norm: " + config.feat_extract_norm + "（只支持 group/layer）";
    }
    if (config.feat_extract_activation != "gelu") {
        return "unsupported feat_extract_activation: " + config.feat_extract_activation + "（只支持 gelu）";
    }
    if (config.hidden_size <= 0) {
        return "hidden_size must be positive";
    }
    // 注意：feature_projection 把 conv_dim[-1] 维投影到 hidden_size（hubert-base 是 512→768），
    // 两者不相等。这里只要求二者互为正数，具体形状一致性由 weight 加载时校验。
    if (config.num_attention_heads <= 0) {
        return "num_attention_heads must be positive";
    }
    if (config.hidden_size % config.num_attention_heads != 0) {
        return std::format("hidden_size={} is not divisible by num_attention_heads={}",
                           config.hidden_size, config.num_attention_heads);
    }
    if (config.intermediate_size <= 0) {
        return "intermediate_size must be positive";
    }
    if (config.hidden_act != "gelu") {
        return "unsupported hidden_act: " + config.hidden_act + "（只支持 gelu）";
    }
    if (!(config.layer_norm_eps > 0.0)) {
        return "layer_norm_eps must be positive";
    }
    if (config.do_stable_layer_norm) {
        return "do_stable_layer_norm=true is not supported（只实现了 post-norm HubertEncoder）";
    }
    if (config.conv_pos_batch_norm) {
        return "conv_pos_batch_norm=true is not supported（只实现了 weight_norm 版本的 positional conv）";
    }
    if (config.num_conv_pos_embeddings <= 0) {
        return "num_conv_pos_embeddings must be positive";
    }
    if (config.num_conv_pos_embedding_groups <= 0 ||
        config.hidden_size % config.num_conv_pos_embedding_groups != 0) {
        return std::format("num_conv_pos_embedding_groups={} does not divide hidden_size={}",
                           config.num_conv_pos_embedding_groups, config.hidden_size);
    }
    if (config.num_hidden_layers <= 0) {
        return "num_hidden_layers must be positive";
    }
    if (config.classifier_proj_size <= 0) {
        return "classifier_proj_size must be positive";
    }
    config.attention_scale = 1.0 / std::sqrt(static_cast<double>(config.head_dim()));
    return {};
}

}  // namespace

std::expected<HubertConfig, std::string> parse_hubert_config(const std::filesystem::path& path) {
    try {
        std::ifstream stream(path, std::ios::binary);
        if (!stream) {
            return std::unexpected("cannot open hubert config: " + path.string());
        }
        const std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
        const value root = boost::json::parse(text);
        if (!root.is_object()) {
            return std::unexpected("hubert config root is not a JSON object: " + path.string());
        }
        const object& obj = root.as_object();

        HubertConfig config;
        config.conv_dim = read_int_array(obj, "conv_dim");
        config.conv_kernel = read_int_array(obj, "conv_kernel");
        config.conv_stride = read_int_array(obj, "conv_stride");
        config.num_feat_extract_layers =
            read_int_or(obj, "num_feat_extract_layers", static_cast<int64_t>(config.conv_dim.size()));
        config.feat_extract_norm = read_string_or(obj, "feat_extract_norm", "group");
        config.feat_extract_activation = read_string_or(obj, "feat_extract_activation", "gelu");
        config.conv_bias = read_bool_or(obj, "conv_bias", false);
        config.feat_proj_layer_norm = read_bool_or(obj, "feat_proj_layer_norm", true);
        config.hidden_size = read_int(obj, "hidden_size");
        config.num_conv_pos_embeddings = read_int(obj, "num_conv_pos_embeddings");
        config.num_conv_pos_embedding_groups = read_int(obj, "num_conv_pos_embedding_groups");
        config.conv_pos_batch_norm = read_bool_or(obj, "conv_pos_batch_norm", false);
        config.num_hidden_layers = read_int(obj, "num_hidden_layers");
        config.num_attention_heads = read_int(obj, "num_attention_heads");
        config.intermediate_size = read_int(obj, "intermediate_size");
        config.hidden_act = read_string_or(obj, "hidden_act", "gelu");
        config.layer_norm_eps = read_double_or(obj, "layer_norm_eps", 1e-5);
        config.do_stable_layer_norm = read_bool_or(obj, "do_stable_layer_norm", false);
        config.classifier_proj_size = read_int(obj, "classifier_proj_size");

        if (auto error = validate(config); !error.empty()) {
            return std::unexpected("invalid hubert config " + path.string() + ": " + error);
        }
        return config;
    } catch (const std::exception& error) {
        return std::unexpected("failed to parse hubert config " + path.string() + ": " + error.what());
    }
}

}  // namespace rvc::models::detail::hubert
