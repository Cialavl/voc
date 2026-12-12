module;
#include <torch/script.h>
#include <torch/torch.h>
#include <cmath>

module gsv.training.gpt.optimizer;
import std;
import gsv.training.api_types;

extern "C++" {
namespace gsv::train {
namespace {
using torch::jit::Module;

Module child(const Module& parent, const char* name) { return parent.attr(name).toModule(); }

void linear(Module target, int64_t input, int64_t output, bool bias = true) {
    torch::nn::Linear initialized(torch::nn::LinearOptions(input, output).bias(bias));
    target.setattr("weight", initialized->weight);
    if (bias) target.setattr("bias", initialized->bias);
}

void positions(Module target, int64_t dimension) {
    const auto position = torch::arange(4000, torch::kFloat).unsqueeze(1);
    const auto divisor = torch::exp(torch::arange(0, dimension, 2, torch::kFloat) * -(std::log(10000.) / dimension));
    const auto angles = position * divisor;
    target.setattr("pe", torch::stack({angles.sin(), angles.cos()}, -1).reshape({1, 4000, dimension}));
    target.setattr("alpha", torch::ones({1}).set_requires_grad(true));
}

void initialize_layer(Module layer, int64_t dim, int64_t heads) {
    auto attention = child(layer, "self_attn");
    auto projection = child(attention, "out_proj");
    linear(projection, dim, dim);
    auto qkv = torch::empty({3 * dim, dim});
    torch::nn::init::xavier_uniform_(qkv);
    attention.setattr("in_proj_weight", qkv.set_requires_grad(true));
    attention.setattr("in_proj_bias", torch::zeros({3 * dim}).set_requires_grad(true));
    projection.attr("bias").toTensor().zero_();
    attention.setattr("num_heads", heads);
    attention.setattr("head_dim", dim / heads);
    linear(child(layer, "linear1"), dim, 4 * dim);
    linear(child(layer, "linear2"), 4 * dim, dim);
    for (const char* name : {"norm1", "norm2"}) {
        auto norm = child(layer, name);
        norm.setattr("dim", dim);
        norm.setattr("weight", torch::ones({dim}).set_requires_grad(true));
        norm.setattr("bias", torch::zeros({dim}).set_requires_grad(true));
    }
}

void configure_encoder(Module encoder, int64_t depth, int64_t dim, int64_t heads) {
    auto layers = child(encoder, "layers");
    auto prototype = layers.attr("0").toModule();
    initialize_layer(prototype, dim, heads);
    const auto original = static_cast<int64_t>(layers.children().size());
    // This training graph is private to this load. The old scripted forward
    // explicitly calls each numbered child, so update its calls and child slots together.
    auto graph = encoder.get_method("forward").graph();
    graph->return_node()->removeAllInputs();
    while (graph->return_node()->prev() != graph->param_node()) graph->return_node()->prev()->destroy();
    for (int64_t i = original; i > depth; --i) {
        const auto name = std::to_string(i - 1);
        const auto slot = layers.type()->getAttributeSlot(name);
        layers._ivalue()->unsafeRemoveSlot(slot);
        layers.type()->unsafeRemoveAttribute(name);
    }
    for (int64_t i = 1; i < depth; ++i) {
        const auto name = std::to_string(i);
        auto layer = prototype.deepcopy();
        if (i < original) layers.setattr(name, layer._ivalue());
        else layers.register_module(name, layer);
    }
    encoder.setattr("num_layers", depth);
    auto* list = graph->insertGetAttr(graph->inputs()[0], "layers");
    auto* x = graph->inputs()[1];
    for (int64_t i = 0; i < depth; ++i) {
        auto* layer = graph->insertGetAttr(list, std::to_string(i));
        auto* call = graph->insertNode(graph->create(torch::jit::prim::CallMethod, {layer, x, graph->inputs()[2]}));
        call->s_(torch::jit::attr::name, "forward");
        x = call->output()->setType(c10::TensorType::get());
    }
    graph->registerOutput(x);
    graph->lint();
    if (auto method = layers.find_method("__len__")) {
        auto length = method->graph();
        length->return_node()->replaceInput(0, length->insertConstant(depth));
    }
}
} // namespace

void initialize_s1_architecture(Module& training, const S1YamlConfig& config) {
    torch::NoGradGuard guard;
    auto core = child(training, "model");
    const int64_t dim = config.hidden_dim.value_or(core.attr("model_dim").toInt());
    const int64_t embedding = config.embedding_dim.value_or(dim);
    const int64_t heads = config.heads.value_or(core.attr("num_head").toInt());
    const int64_t depth = config.layers.value_or(core.attr("num_layers").toInt());
    const int64_t phones = config.phone_vocab.value_or(core.attr("phoneme_vocab_size").toInt());
    const int64_t vocab = config.vocab.value_or(core.attr("vocab_size").toInt());
    const int64_t eos = config.eos.value_or(vocab - 1);
    if (dim < 2 || dim != embedding || dim % 2 || heads <= 0 || dim % heads ||
        depth < 1 || phones < 1 || vocab < 3 || eos != vocab - 1)
        throw std::invalid_argument("Invalid S1 dimensions, attention heads, n_layer, vocabulary or EOS");
    core.setattr("model_dim", dim);
    core.setattr("num_head", heads);
    core.setattr("num_layers", depth);
    core.setattr("phoneme_vocab_size", phones);
    core.setattr("vocab_size", vocab);
    core.setattr("EOS", eos);
    linear(child(core, "bert_proj"), 1024, dim);
    child(child(core, "ar_text_embedding"), "word_embeddings").setattr("weight", torch::nn::Embedding(phones, dim)->weight);
    positions(child(core, "ar_text_position"), dim);
    child(child(core, "ar_audio_embedding"), "word_embeddings").setattr("weight", torch::nn::Embedding(vocab, dim)->weight);
    positions(child(core, "ar_audio_position"), dim);
    configure_encoder(child(core, "h"), depth, dim, heads);
    linear(child(core, "ar_predict_layer"), dim, vocab, false);
}
} // namespace gsv::train
} // extern "C++"
