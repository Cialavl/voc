#include "pipeline/semantic_decoder.hpp"
#include "pipeline/t2s_attention.hpp"
#include "pipeline/t2s_cuda_graph.hpp"

#include <algorithm>
#include <stdexcept>

namespace gsv::pipeline {
namespace {

void decode_semantic(torch::jit::Module& t2s, const torch::Tensor& prompt,
                             T2SCudaGraphCache& graph_cache,
                             const PipelineInputs& inputs, const torch::Device& device,
                             bool final_only, std::int64_t interval, std::stop_token stop,
                             const std::function<void(const torch::Tensor&, bool)>& consume) {
    torch::NoGradGuard guard;
    const T2SAttentionScope attention(inputs.use_flash_attention);
    auto transformer = t2s.attr("t2s_transformer").toModule();
    const auto prefill = transformer.get_method("process_prompt");
    const auto decode_next = transformer.get_method("decode_next_token");
    const auto sample_next = t2s.get_method("_sample_next");
    auto text_embedding = t2s.attr("ar_text_embedding").toModule();
    auto text_position = t2s.attr("ar_text_position").toModule();
    auto audio_embedding = t2s.attr("ar_audio_embedding").toModule();
    auto audio_position = t2s.attr("ar_audio_position").toModule();
    auto projector = t2s.attr("bert_proj").toModule();
    auto predictor = t2s.attr("ar_predict_layer").toModule();
    const auto heads = t2s.attr("num_head").toInt();
    const auto eos = t2s.attr("EOS").toInt();
    const auto cap = t2s.attr("early_stop_num");
    const auto stop_at = cap.isInt() ? cap.toInt() : cap.toTensor().item<std::int64_t>();
    const bool needs_decode_mask = decode_next.function().getSchema().arguments().size() == 5;
    const auto top_k = inputs.top_k.reshape({-1})[0].item<std::int64_t>();

    const auto phones = torch::cat({inputs.phones0, inputs.phones1}, 1).to(device, torch::kLong);
    const auto bert = torch::cat({inputs.bert0, inputs.bert1}, 0).unsqueeze(0)
        .to(device, projector.attr("weight").toTensor().scalar_type());
    auto x = text_embedding.forward({phones}).toTensor() + projector.forward({bert}).toTensor();
    x = text_position.forward({x}).toTensor();
    auto y = prompt.reshape({1, -1}).to(device, torch::kLong);
    const auto text_size = x.size(1);
    const auto prompt_size = y.size(1);
    const auto length = text_size + prompt_size;
    auto y_pos = audio_position.forward({audio_embedding.forward({y}).toTensor()}).toTensor();
    auto pos = torch::cat({x, y_pos}, 1);

    auto mask = torch::zeros({length, length}, torch::TensorOptions().device(device).dtype(torch::kBool));
    mask.narrow(0, 0, text_size).narrow(1, text_size, prompt_size).fill_(true);
    mask.narrow(0, text_size, prompt_size).narrow(1, text_size, prompt_size)
        .copy_(torch::ones({prompt_size, prompt_size}, mask.options()).triu(1));
    mask = mask.reshape({1, 1, length, length}).expand({1, heads, length, length});
    std::vector<torch::jit::IValue> prefill_args{pos, mask};
    if (prefill.function().getSchema().arguments().size() == 4) prefill_args.emplace_back();
    auto state = prefill(std::move(prefill_args)).toTuple();
    const auto positions = audio_position.attr("pe").toTensor();
    const auto alpha = audio_position.attr("alpha").toTensor();
    const double scale = audio_position.attr("x_scale").toDouble();
    const auto capacity = std::min<std::int64_t>(1500, positions.size(1) - prompt_size);
    const auto limit = final_only || stop_at <= 0 ? capacity : std::min(capacity, stop_at);
    if (limit <= 0) throw std::invalid_argument("GPT reference exceeds semantic context");
    auto hidden = state->elements()[0].toTensor();
    auto keys = state->elements()[1].toTensorList();
    auto values = state->elements()[2].toTensorList();
    auto* graph = graph_cache.acquire(transformer, pos, keys, values, {}, limit - 1,
                                      inputs.use_flash_attention, inputs.use_cuda_graph);
    for (std::int64_t step = 0; step < limit && !stop.stop_requested(); ++step) {
        const auto last = hidden.select(1, -1);
        auto logits = graph ? graph->predict(predictor,last) : predictor.forward({last}).toTensor();
        if (step < 11) logits = logits.slice(1, 0, -1);
        const auto next = sample_next({logits, y, top_k, inputs.top_p, inputs.temperature,
                                       inputs.repetition_penalty}).toTensor();
        const bool eos_reached = step >= 11 &&
            (next.item<std::int64_t>() == eos || logits.argmax(-1).item<std::int64_t>() == eos);
        if (!eos_reached) y = torch::cat({y, next}, 1);
        const bool at_eager_cap = final_only && stop_at >= 0 && step + 1 > stop_at;
        const bool finished = eos_reached || step + 1 == limit || at_eager_cap;
        if (final_only && finished) {
            // infer_panel_naive removes the sampled token on EOS. TTS then takes y[:, -idx:].
            // At the length cap the terminal sample remains in y for this serial path.
            consume(y.slice(1, step == 0 ? 0 : y.size(1) - step).unsqueeze(0), true);
            return;
        }
        if (finished || (step + 1) % interval == 0) {
            consume(y.slice(1, prompt_size).unsqueeze(0), finished);
        }
        if (finished || stop.stop_requested()) return;
        const auto embedding = audio_embedding.forward({next}).toTensor();
        pos = embedding * scale + alpha * positions.select(1, prompt_size + step)
            .to(embedding.device(), embedding.scalar_type());
        if (graph && graph->full()) {
            graph->export_cache(keys, values);
            graph = nullptr;
        }
        if (graph) {
            hidden = graph->step(pos);
        } else {
            std::vector<torch::jit::IValue> args{pos, keys, values};
            if (needs_decode_mask)
                args.emplace_back(torch::zeros({1, 1, 1, keys.get(0).size(1)+1}, pos.options().dtype(torch::kBool)));
            state = decode_next(std::move(args)).toTuple();
            hidden = state->elements()[0].toTensor();
            keys = state->elements()[1].toTensorList();
            values = state->elements()[2].toTensorList();
        }
    }
}
}

void decode_semantic_prefixes(torch::jit::Module& t2s, const torch::Tensor& prompt,
                             T2SCudaGraphCache& graph_cache,
                             const PipelineInputs& inputs, const torch::Device& device,
                             std::int64_t interval, std::stop_token stop,
                             const std::function<void(const torch::Tensor&, bool)>& consume) {
    decode_semantic(t2s, prompt, graph_cache, inputs, device, false, interval, stop, consume);
}

torch::Tensor decode_semantic_eager(torch::jit::Module& t2s, const torch::Tensor& prompt,
                                   T2SCudaGraphCache& graph_cache,
                                   const PipelineInputs& inputs, const torch::Device& device) {
    if (!t2s.hasattr("t2s_transformer") ||
        !t2s.find_method("_sample_next")) return {};
    auto transformer = t2s.attr("t2s_transformer").toModule();
    if (!transformer.find_method("process_prompt") ||
        !transformer.find_method("decode_next_token")) return {};
    torch::Tensor result;
    decode_semantic(t2s, prompt, graph_cache, inputs, device, true, 1500, {},
                    [&](const torch::Tensor& tokens, bool) { result = tokens; });
    return result;
}

}
