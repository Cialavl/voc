module;
#include <torch/torch.h>

#include <cmath>

module rvc.models.synthesizer_config;
import std;

extern "C++" {
namespace rvc::models {
namespace {

int64_t read_int(const io::Value& value, const char* what) {
    if (!value.is_int()) {
        throw std::runtime_error(std::string{"config entry is not an int: "} + what);
    }
    return value.as_int();
}

std::vector<int64_t> read_int_list(const io::Value& value, const char* what) {
    if (!value.is_sequence()) {
        throw std::runtime_error(std::string{"config entry is not a list: "} + what);
    }
    std::vector<int64_t> out;
    for (const auto& item : value.as_sequence()) {
        out.push_back(item.as_int());
    }
    return out;
}

std::vector<std::vector<int64_t>> read_int_matrix(const io::Value& value, const char* what) {
    if (!value.is_sequence()) {
        throw std::runtime_error(std::string{"config entry is not a list: "} + what);
    }
    std::vector<std::vector<int64_t>> out;
    for (const auto& row : value.as_sequence()) {
        out.push_back(read_int_list(row, what));
    }
    return out;
}

}  // namespace

std::expected<SynthesizerConfig, std::string> parse_synthesizer_config(const io::Checkpoint& checkpoint) {
    try {
        if (checkpoint.config.size() != 18) {
            return std::unexpected(
                std::format("unexpected config size {} (expected 18)", checkpoint.config.size()));
        }
        const auto& c = checkpoint.config;
        SynthesizerConfig out;
        out.spec_channels = read_int(c[0], "spec_channels");
        out.segment_size = read_int(c[1], "segment_size");
        out.inter_channels = read_int(c[2], "inter_channels");
        out.hidden_channels = read_int(c[3], "hidden_channels");
        out.filter_channels = read_int(c[4], "filter_channels");
        out.n_heads = read_int(c[5], "n_heads");
        out.n_layers = read_int(c[6], "n_layers");
        out.kernel_size = read_int(c[7], "kernel_size");
        out.p_dropout = c[8].as_double();
        if (!c[9].is_string()) {
            return std::unexpected("config[9] (resblock) is not a string");
        }
        out.resblock = c[9].as_string();
        out.resblock_kernel_sizes = read_int_list(c[10], "resblock_kernel_sizes");
        out.resblock_dilation_sizes = read_int_matrix(c[11], "resblock_dilation_sizes");
        out.upsample_rates = read_int_list(c[12], "upsample_rates");
        out.upsample_initial_channel = read_int(c[13], "upsample_initial_channel");
        out.upsample_kernel_sizes = read_int_list(c[14], "upsample_kernel_sizes");
        out.spk_embed_dim = read_int(c[15], "spk_embed_dim");
        out.gin_channels = read_int(c[16], "gin_channels");
        out.sr = read_int(c[17], "sr");

        if (const auto* version = checkpoint.metadata.contains("version")
                                      ? &checkpoint.metadata.at("version")
                                      : nullptr) {
            if (!version->is_string()) {
                return std::unexpected("metadata 'version' is not a string");
            }
            out.version = version->as_string();
        }
        if (checkpoint.metadata.contains("f0")) {
            out.if_f0 = checkpoint.metadata.at("f0").as_int();
        }
        // 与原版一致：n_spk 以 emb_g 为准
        if (const auto it = checkpoint.weight.find("emb_g.weight"); it != checkpoint.weight.end()) {
            out.spk_embed_dim = it->second.size(0);
        }
        if (out.version != "v1" && out.version != "v2") {
            return std::unexpected("unsupported RVC version: " + out.version);
        }
        if (out.inter_channels % 2 != 0) {
            return std::unexpected("inter_channels must be even");
        }
        return out;
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"failed to parse synthesizer config: "} + error.what());
    }
}

}  // namespace rvc::models
} // extern "C++"
