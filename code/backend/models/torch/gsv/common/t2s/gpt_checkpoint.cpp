module;
#include <torch/script.h>

#include <cstdint>

module gsv.t2s.checkpoint;
import std;
import gsv.model.api;
import gsv.core;
import rvc.io;
import gsv.utf8.paths;

extern "C++" {
namespace gsv::model {
namespace {

using rvc::io::Value;

const Value& required(const Value& record, std::string_view key) {
    const auto* value = record.find(key);
    if (!value) throw std::runtime_error("GPT checkpoint is missing " + std::string(key));
    return *value;
}

using Object = c10::intrusive_ptr<c10::ivalue::Object>;

void copy_weight(const Value& weights, const Object& object, const std::string& attribute,
                 const std::string& key) {
    const auto& source = required(weights, key).as_tensor();
    const auto destination = object->getAttr(attribute).toTensor();
    if (!source.is_floating_point() || !destination.sizes().equals(source.sizes())) {
        throw std::runtime_error("GPT checkpoint tensor does not match the V5 graph: " + key);
    }
    destination.copy_(source);
}

void apply_block(const Value& weights, const Object& block, std::int64_t index) {
    constexpr std::array pairs{
        std::pair{"qkv_w", "self_attn.in_proj_weight"},
        std::pair{"qkv_b", "self_attn.in_proj_bias"},
        std::pair{"out_w", "self_attn.out_proj.weight"},
        std::pair{"out_b", "self_attn.out_proj.bias"},
        std::pair{"norm_w1", "norm1.weight"},
        std::pair{"norm_b1", "norm1.bias"},
        std::pair{"norm_w2", "norm2.weight"},
        std::pair{"norm_b2", "norm2.bias"},
    };
    constexpr std::array mlp_pairs{
        std::pair{"w1", "linear1.weight"}, std::pair{"b1", "linear1.bias"},
        std::pair{"w2", "linear2.weight"}, std::pair{"b2", "linear2.bias"},
    };
    const std::string prefix = "model.h.layers." + std::to_string(index) + ".";
    for (const auto& [attribute, name] : pairs) copy_weight(weights, block, attribute, prefix + name);
    const auto mlp = block->getAttr("mlp").toObject();
    for (const auto& [attribute, name] : mlp_pairs) copy_weight(weights, mlp, attribute, prefix + name);
}

}

struct GptCheckpoint::Impl {
    Value record;
    std::filesystem::path path;
};

GptCheckpoint::GptCheckpoint(const std::filesystem::path& path) {
    auto loaded = rvc::io::load_checkpoint_value(path);
    if (!loaded) throw std::runtime_error(loaded.error() + ": " + gsv::utf8::to_utf8(path));
    impl_ = std::make_shared<const Impl>(Impl{std::move(*loaded), path});
}

void GptCheckpoint::apply_training_weights(ScriptModule& script) const {
    auto& graph = script.module();
    const auto& weights = required(impl_->record, "weight");
    const auto depth = graph.attr("model").toModule().attr("num_layers").toInt();
    if (weights.find("model.h.layers." + std::to_string(depth) + ".self_attn.in_proj_weight"))
        throw std::runtime_error("S1 pretrained checkpoint n_layer does not match the training configuration");
    torch::NoGradGuard guard;
    for (const auto& named : graph.named_parameters()) {
        const auto& source = required(weights,named.name).as_tensor();
        if (!source.is_floating_point() || !named.value.sizes().equals(source.sizes()))
            throw std::runtime_error("S1 training checkpoint tensor mismatch: " + named.name);
        named.value.copy_(source);
    }
    gsv::log::info("已加载 S1 预训练权重：{}",gsv::utf8::to_utf8(impl_->path));
}

void GptCheckpoint::apply(ScriptModule& script) const {
    auto& graph = script.module();
    const auto& config = required(impl_->record, "config");
    const auto& model = required(config, "model");
    const auto& weights = required(impl_->record, "weight");
    constexpr std::array properties{
        std::pair{"vocab_size", "vocab_size"},
        std::pair{"phoneme_vocab_size", "phoneme_vocab_size"},
        std::pair{"embedding_dim", "embedding_dim"},
        std::pair{"hidden_dim", "model_dim"},
        std::pair{"head", "num_head"},
        std::pair{"n_layer", "num_layers"},
        std::pair{"EOS", "EOS"},
    };
    for (const auto& [key, attribute] : properties) {
        if (required(model, key).as_int() != graph.attr(attribute).toInt()) {
            throw std::runtime_error("GPT checkpoint architecture does not match the V5 graph: " + std::string(key));
        }
    }
    const auto seconds = required(required(config, "data"), "max_sec").as_int();
    if (seconds <= 0 || seconds > 3600) throw std::runtime_error("Invalid GPT checkpoint max_sec");

    torch::NoGradGuard guard;
    for (const auto& parameter : graph.named_parameters()) {
        const auto key = "model." + parameter.name;
        const auto& source = required(weights, key).as_tensor();
        if (!source.is_floating_point() || !parameter.value.sizes().equals(source.sizes())) {
            throw std::runtime_error("GPT checkpoint tensor does not match the V5 graph: " + key);
        }
        parameter.value.copy_(source);
    }
    const auto blocks = graph.attr("t2s_transformer").toObject()->getAttr("blocks");
    const auto layers = graph.attr("num_layers").toInt();
    for (std::int64_t i = 0; i < layers; ++i) {
        const auto block = blocks.isList() ? blocks.toList().get(i).toObject()
                                           : blocks.toObject()->getAttr(std::to_string(i)).toObject();
        apply_block(weights, block, i);
    }
    graph.setattr("max_sec", seconds);
    const auto limit = graph.attr("hz").toInt() * seconds;
    const auto early_stop = graph.attr("early_stop_num");
    if (early_stop.isTensor()) early_stop.toTensor().fill_(limit);
    else graph.setattr("early_stop_num", limit);
    gsv::log::info("GPT 原版 S1 权重已载入：{}", gsv::utf8::to_utf8(impl_->path));
}

}
} // extern "C++"
