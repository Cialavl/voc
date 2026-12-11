module;
#include <torch/torch.h>
#include <c10/core/Stream.h>
#include <torch/script.h>

module gsv.t2s;
import std;
import gsv.t2s.plan;

extern "C++" {
namespace gsv::pipeline {
BatchT2SResult decode_pruned(torch::jit::Module& module, const BatchT2SRequest& request,
                            T2SCudaGraphCache& graph_cache,
                            const torch::Tensor& phones, const std::vector<std::int64_t>& lengths,
                            const torch::Tensor& bert, const torch::Tensor& prompt) {
    const auto batch = phones.size(0);
    const auto text_length = phones.size(1);
    const auto prefix = prompt.size(1);
    const auto src_length = text_length + prefix;
    const auto heads = module.attr("num_head").toInt();
    const auto eos = module.attr("EOS").toInt();
    const auto cap = module.attr("early_stop_num").toInt();
    constexpr int64_t last_step = 1499;
    const auto boolean = phones.options().dtype(torch::kBool);

    auto text_embedding = module.attr("ar_text_embedding").toModule();
    auto text_position = module.attr("ar_text_position").toModule();
    auto bert_projection = module.attr("bert_proj").toModule();
    const auto bert_dtype = bert_projection.attr("weight").toTensor().scalar_type();
    std::vector<torch::Tensor> embedded;
    embedded.reserve(lengths.size());
    for (std::int64_t row = 0; row < batch; ++row) {
        const auto length = lengths[row];
        const auto offset = text_length - length;
        const auto text = text_embedding.forward({phones[row].narrow(0, offset, length).unsqueeze(0)}).toTensor();
        auto features = bert[row].narrow(1, offset, length).to(bert_dtype).unsqueeze(0).transpose(1, 2);
        auto positioned = text_position.forward({text + bert_projection.forward({features}).toTensor()})
                              .toTensor().squeeze(0);
        if (offset > 0) positioned = torch::constant_pad_nd(positioned, {0, 0, offset, 0}, 0);
        embedded.push_back(std::move(positioned));
    }
    auto audio_embedding = module.attr("ar_audio_embedding").toModule();
    auto audio_position = module.attr("ar_audio_position").toModule();
    auto position = torch::cat({torch::stack(embedded),
                                audio_position.forward({audio_embedding.forward({prompt})}).toTensor()}, 1);

    const auto lens = torch::tensor(lengths, torch::kLong).to(phones.device());
    const auto text_padding = torch::arange(text_length, phones.options()).unsqueeze(0) <
                              (text_length - lens).unsqueeze(1);
    const auto padding = torch::cat({text_padding, torch::zeros({batch, prefix}, boolean)}, 1);
    const auto text_mask = torch::constant_pad_nd(torch::zeros({text_length, text_length}, boolean), {0, prefix}, true);
    const auto audio_mask = torch::constant_pad_nd(torch::ones({prefix, prefix}, boolean).triu(1), {text_length, 0}, false);
    const auto causal = torch::cat({text_mask, audio_mask}, 0);
    auto mask = torch::logical_or(causal.unsqueeze(0), padding.unsqueeze(1)).unsqueeze(1)
                    .expand({batch, heads, src_length, src_length});

    auto transformer = module.attr("t2s_transformer").toModule();
    auto prefill = transformer.get_method("process_prompt");
    auto decode = transformer.get_method("decode_next_token");
    auto sample = module.get_method("_sample_next");
    auto audio_step = module.get_method("_audio_step_pos");
    auto predictor = module.attr("ar_predict_layer").toModule();
    auto y = prompt;
    auto state = prefill({position, mask}).toTuple();
    auto keys = state->elements()[1].toTensorList();
    auto values = state->elements()[2].toTensorList();
    mask = mask.select(2, src_length - 1).unsqueeze(2);
    auto hidden = state->elements()[0].toTensor();
    auto* graph = graph_cache.acquire(transformer, position, keys, values, mask,
        cap >= 0 ? std::min(last_step, cap) : last_step, request.use_flash_attention, request.use_cuda_graph);

    BatchT2SResult result;
    result.pred_semantic.resize(lengths.size());
    result.token_counts.resize(lengths.size());
    std::vector<std::int64_t> active(lengths.size());
    std::iota(active.begin(), active.end(), 0);
    std::vector<std::int64_t> keep;
    std::vector<std::int64_t> remaining;
    keep.reserve(lengths.size());
    remaining.reserve(lengths.size());
    for (std::int64_t step = 0; step <= last_step; ++step) {
        result.decode_rows += static_cast<std::int64_t>(active.size());
        result.unpruned_decode_rows += batch;
        if (step > 0) {
            if (graph && graph->full()) {
                graph->export_cache(keys, values);
                graph = nullptr;
            }
            if (graph) {
                hidden = graph->step(position);
            } else {
                state = decode({position, keys, values, mask}).toTuple();
                hidden = state->elements()[0].toTensor();
                keys = state->elements()[1].toTensorList();
                values = state->elements()[2].toTensorList();
            }
        }
        const auto last = hidden.select(1, hidden.size(1) - 1);
        auto logits = predictor.forward({last}).toTensor();
        if (step < 11) logits = logits.slice(1, 0, eos);
        auto samples = sample({logits, y, request.top_k, request.top_p, request.temperature,
                               request.repetition_penalty}).toTensor();
        y = torch::cat({y, samples}, 1);

        {
            const bool at_limit = step == last_step || (cap >= 0 && y.size(1) - prefix > cap);
            // EOS is excluded from the first eleven sampling steps.
            if (at_limit || step >= 11) {
                auto finished = at_limit ? torch::Tensor{} :
                    ((samples.select(1, 0) == eos) | (logits.argmax(1) == eos)).to(torch::kCPU);
                keep.clear();
                remaining.clear();
                for (std::int64_t row = 0; row < static_cast<std::int64_t>(active.size()); ++row) {
                    const auto original = active[row];
                    if (at_limit || finished.data_ptr<bool>()[row]) {
                        // The source batch decoder discards the terminal sample before TTS crops by idx.
                        const auto count = step == 0 ? prefix : step;
                        auto tokens = y[row].narrow(0, prefix + step - count, count).to(torch::kCPU).clone();
                        result.pred_semantic[original] = tokens.reshape({1, 1, count});
                        result.token_counts[original] = count;
                        result.max_len = std::max(result.max_len, count);
                    } else {
                        keep.push_back(row);
                        remaining.push_back(original);
                    }
                }
                if (keep.empty()) break;
                if (keep.size() != active.size()) {
                    if (graph) {
                        graph->export_cache(keys, values);
                        graph = nullptr;
                    }
                    const auto indices = torch::tensor(keep, torch::kLong).to(phones.device());
                    y = y.index_select(0, indices);
                    mask = mask.index_select(0, indices);
                    for (std::size_t layer = 0; layer < keys.size(); ++layer) {
                        keys.set(layer, keys.get(layer).index_select(0, indices));
                        values.set(layer, values.get(layer).index_select(0, indices));
                    }
                    active.swap(remaining);
                }
            }
        }
        mask = torch::constant_pad_nd(mask, {0, 1}, false);
        position = audio_step({y, prefix + step}).toTensor();
    }
    return result;
}
}
} // extern "C++"
