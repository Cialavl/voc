#include "model/sovits_checkpoint.hpp"
#include "gsv/checkpoint_version.h"

#include "core/utf8.hpp"
#include "rvc/io/checkpoint.hpp"

#include <windows.h>
#include <bcrypt.h>

#include <array>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

#pragma comment(lib, "bcrypt.lib")

namespace gsv::model {
namespace {

using Weights = std::unordered_map<std::string, torch::Tensor>;

std::string checkpoint_marker(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    std::array<char, 2> header{};
    if (!file.read(header.data(), header.size())) {
        throw std::runtime_error("Cannot read SoVITS checkpoint: " + gsv::utf8::to_utf8(path));
    }
    return {header.data(), header.size()};
}

} // namespace

std::string_view identify_v5_checkpoint(const std::filesystem::path& path) {
    // GPT-SoVITS process_ckpt hashes the first 8192 bytes to identify the two original V5 bases.
    constexpr std::array<unsigned char, 16> dev{
        0xc4, 0xce, 0x1f, 0x83, 0x9a, 0x0d, 0x27, 0x1e, 0x41, 0x96, 0x3f, 0x9f, 0xb1, 0x6a, 0xde, 0x76};
    constexpr std::array<unsigned char, 16> turbo{
        0x6b, 0xc5, 0xcb, 0x2a, 0x19, 0x5c, 0xc8, 0xec, 0x22, 0xb2, 0xe7, 0x23, 0xcd, 0x4d, 0x6f, 0x47};
    std::array<unsigned char, 8192> prefix{};
    std::ifstream file(path, std::ios::binary);
    file.read(reinterpret_cast<char*>(prefix.data()), prefix.size());
    if (file.gcount() >= 2 && prefix[0] == '0') {
        if (prefix[1] == '7') return "v5dev";
        if (prefix[1] == '8') return "v5turbo";
    }
    if (file.gcount() != static_cast<std::streamsize>(prefix.size())) return {};
    std::array<unsigned char, dev.size()> digest{};
    const auto status = BCryptHash(BCRYPT_MD5_ALG_HANDLE, nullptr, 0,
                                   prefix.data(), static_cast<ULONG>(prefix.size()),
                                   digest.data(), static_cast<ULONG>(digest.size()));
    if (status < 0) throw std::runtime_error("Could not identify the original SoVITS checkpoint version");
    if (digest == dev) return "v5dev";
    if (digest == turbo) return "v5turbo";
    return {};
}

namespace {
void check_original_version(const std::filesystem::path& path, std::string_view required) {
    if (required.empty()) return;
    const auto identified = identify_v5_checkpoint(path);
    if (!identified.empty() && identified != required) {
        throw std::runtime_error("SoVITS requires " + std::string(required) + " weights but the checkpoint is " +
                                 std::string(identified) + ": " + gsv::utf8::to_utf8(path));
    }
}

rvc::io::Value read_checkpoint(const std::filesystem::path& path, std::string_view marker) {
    auto loaded = marker == "PK" ? rvc::io::load_checkpoint_value(path)
                                  : rvc::io::load_checkpoint_value_with_zip_prefix(path, marker);
    if (!loaded) throw std::runtime_error(loaded.error() + ": " + gsv::utf8::to_utf8(path));
    return std::move(*loaded);
}

Weights read_weights(const rvc::io::Value& checkpoint) {
    const auto* weights = checkpoint.find("weight");
    if (!weights || !weights->is_dict()) throw std::runtime_error("SoVITS checkpoint is missing weight");
    Weights output;
    for (const auto& [key, value] : weights->as_dict()) {
        output.emplace(key.as_string(), value.as_tensor());
    }
    return output;
}

bool lora_target(std::string_view name) {
    return name.starts_with("cfm.") && (name.ends_with(".to_q.weight") ||
           name.ends_with(".to_k.weight") || name.ends_with(".to_v.weight") ||
           name.ends_with(".to_out.0.weight"));
}

void merge_lora(Weights& base, const Weights& adapter, int64_t rank) {
    torch::NoGradGuard guard;
    constexpr std::string_view wrapper = "cfm.base_model.model.";
    constexpr std::string_view suffix_a = ".lora_A.default.weight";
    constexpr std::string_view suffix_b = ".lora_B.default.weight";
    std::size_t merged_count = 0;
    for (auto& [name, weight] : base) {
        if (!lora_target(name)) continue;
        const std::string stem = std::string(wrapper) + name.substr(4, name.size() - 4 - 7);
        const auto a = adapter.find(stem + std::string(suffix_a));
        const auto b = adapter.find(stem + std::string(suffix_b));
        if (a == adapter.end() || b == adapter.end()) {
            throw std::runtime_error("SoVITS LoRA is missing a projection pair: " + name);
        }
        const auto& left = a->second;
        const auto& right = b->second;
        if (weight.dim() != 2 || !weight.is_floating_point() || !left.is_floating_point() ||
            !right.is_floating_point() || !left.sizes().equals({rank, weight.size(1)}) ||
            !right.sizes().equals({weight.size(0), rank})) {
            throw std::runtime_error("SoVITS LoRA projection shape or dtype is incompatible: " + name);
        }
        // Official PEFT uses alpha = rank and merges into the CPU float32 base before casting.
        weight = weight.to(torch::kFloat32) + torch::mm(right.to(torch::kFloat32), left.to(torch::kFloat32));
        ++merged_count;
    }
    std::size_t adapter_projections = 0;
    for (const auto& [name, weight] : adapter) {
        if (name.starts_with(wrapper) && (name.ends_with(suffix_a) || name.ends_with(suffix_b))) {
            ++adapter_projections;
            continue;
        }
        const auto key = name.starts_with(wrapper) ? "cfm." + name.substr(wrapper.size()) : name;
        const auto existing = base.find(key);
        if (existing == base.end() || !weight.sizes().equals(existing->second.sizes()) ||
            weight.is_floating_point() != existing->second.is_floating_point() || lora_target(key)) {
            throw std::runtime_error("Unexpected tensor in SoVITS LoRA checkpoint: " + name);
        }
        existing->second = weight;
    }
    if (merged_count == 0 || adapter_projections != 2 * merged_count) {
        throw std::runtime_error("SoVITS LoRA projection set does not match the V5 base");
    }
}

} // namespace

struct SovitsCheckpoint::Impl {
    Weights weights;
    rvc::io::Value config;
};

SovitsCheckpoint::SovitsCheckpoint(const std::filesystem::path& path,
                                   const std::filesystem::path& base, std::string_view version) {
    const auto marker = checkpoint_marker(path);
    auto result = std::make_shared<Impl>();
    if (marker == "PK") {
        if (!base.empty()) throw std::runtime_error("A SoVITS base is only used with a V5 LoRA adapter");
        check_original_version(path, version);
        const auto checkpoint = read_checkpoint(path, marker);
        result->weights = read_weights(checkpoint);
        if (const auto* config = checkpoint.find("config")) result->config = *config;
    } else {
        if (marker != "07" && marker != "08") {
            throw std::runtime_error("SoVITS requires a full V5 ZIP checkpoint or a V5 LoRA adapter");
        }
        if (version != (marker == "07" ? "v5dev" : "v5turbo")) {
            throw std::runtime_error("SoVITS LoRA version does not match the V5 graph metadata");
        }
        if (base.empty() || checkpoint_marker(base) != "PK") {
            throw std::runtime_error("V5 LoRA requires a matching full SoVITS base checkpoint");
        }
        check_original_version(base, version);
        const auto adapter = read_checkpoint(path, marker);
        const auto* rank = adapter.find("lora_rank");
        if (!rank || !rank->is_int() || rank->as_int() <= 0) {
            throw std::runtime_error("SoVITS LoRA checkpoint has an invalid rank");
        }
        result->weights = read_weights(read_checkpoint(base, "PK"));
        merge_lora(result->weights, read_weights(adapter), rank->as_int());
    }
    impl_ = std::move(result);
}

const rvc::io::Value& SovitsCheckpoint::config() const {
    return impl_->config;
}

void SovitsCheckpoint::apply(torch::jit::Module& graph) const {
    torch::NoGradGuard guard;
    const auto copy = [&](const auto& target, bool buffer) {
        const auto item = impl_->weights.find(target.name);
        if (item == impl_->weights.end()) {
            // The export computes these windows and rotary-position tables from graph settings.
            if (buffer && (target.name == "hann_spec" || target.name == "hann_mel" ||
                           target.name == "mel_basis" || target.name == "cfm.estimator.text_embed.freqs_cis" ||
                           target.name == "cfm.estimator.time_embed.time_embed.inv_freq")) return;
            throw std::runtime_error("SoVITS checkpoint does not contain graph tensor: " + target.name);
        }
        if (!target.value.sizes().equals(item->second.sizes()) ||
            target.value.is_floating_point() != item->second.is_floating_point()) {
            throw std::runtime_error("SoVITS checkpoint tensor does not match the V5 graph: " + target.name);
        }
        target.value.copy_(item->second);
    };
    for (const auto& parameter : graph.named_parameters()) copy(parameter, false);
    for (const auto& buffer : graph.named_buffers()) copy(buffer, true);
}

}
