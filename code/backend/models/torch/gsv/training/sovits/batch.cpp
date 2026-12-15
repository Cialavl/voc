// S2 batch collation used by the S2 training loop and its data-loader workers.
#include <torch/torch.h>

#include "batch.h"

import std;

extern "C++" {
namespace gsv::train {

S2Batch collate_s2_samples(const std::vector<S2Sample>& samples, const std::vector<std::size_t>& indices,
                           const torch::Device& device) {
    if (indices.empty()) throw std::invalid_argument("S2 训练批次为空");
    std::vector<std::int64_t> spec_lengths;
    std::int64_t max_ssl = 0;
    std::int64_t max_text = 0;
    for (const auto index : indices) {
        const auto& sample = samples.at(index);
        spec_lengths.push_back(sample.y.size(2));
        max_ssl = std::max(max_ssl, sample.ssl.size(2));
        max_text = std::max(max_text, sample.text.numel());
    }
    // Use the upstream CPU torch sort, including its ordering of tied lengths.
    const auto order = torch::argsort(torch::tensor(spec_lengths), 0, true).contiguous();
    const auto* rows = order.data_ptr<std::int64_t>();
    const auto max_spec = 2 * (spec_lengths[rows[0]] / 2 + 1);
    max_ssl = 2 * (max_ssl / 2 + 1);
    const auto max_mel = 2 * max_spec;
    const std::int64_t b = static_cast<std::int64_t>(indices.size());
    S2Batch out;
    out.ssl = torch::zeros({b, 768, max_ssl}, torch::dtype(torch::kFloat32).device(device));
    out.y = torch::zeros({b, 1025, max_spec}, torch::dtype(torch::kFloat32).device(device));
    out.mel = torch::zeros({b, 100, max_mel}, torch::dtype(torch::kFloat32).device(device));
    out.text = torch::zeros({b, max_text}, torch::dtype(torch::kLong).device(device));
    out.ssl_lengths = torch::zeros({b}, torch::dtype(torch::kLong).device(device));
    out.y_lengths = torch::zeros({b}, torch::dtype(torch::kLong).device(device));
    out.text_lengths = torch::zeros({b}, torch::dtype(torch::kLong).device(device));
    out.mel_lengths = torch::zeros({b}, torch::dtype(torch::kLong).device(device));
    for (std::int64_t r = 0; r < b; ++r) {
        const S2Sample& s = samples[indices[static_cast<std::size_t>(rows[r])]];
        const std::int64_t t = s.ssl.size(2);
        const auto spec_len = s.y.size(2);
        const std::int64_t tm = s.mel.size(2);
        const std::int64_t tl = s.text.numel();
        out.ssl.select(0, r).slice(1, 0, t).copy_(s.ssl.select(0, 0));
        out.y.select(0, r).slice(1, 0, spec_len).copy_(s.y.select(0, 0));
        out.mel.select(0, r).slice(1, 0, tm).copy_(s.mel.select(0, 0));
        out.text.select(0, r).slice(0, 0, tl).copy_(s.text);
        out.ssl_lengths[r] = t;
        out.y_lengths[r] = spec_len;
        out.text_lengths[r] = tl;
        out.mel_lengths[r] = tm;
    }
    return out;
}

}  // namespace gsv::train
}  // extern "C++"
