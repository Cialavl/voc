#pragma once

#include "rvc/io/value.hpp"
#include "lib/inference/models/demucs/htdemucs/htdemucs.hpp"
#include <stop_token>
#include <unordered_map>

namespace rvc::models {

// Time-domain demucs.model.Demucs (the original encoder/BLSTM/decoder).
class WaveDemucs {
public:
    using Weights = std::unordered_map<std::string, torch::Tensor>;
    WaveDemucs(const Weights& weights, const io::Value* kwargs, bool packaged, bool unit_model);
    int64_t valid_length(int64_t frames) const;
    torch::Tensor forward(const torch::Tensor& stereo, std::stop_token stop) const;
    std::vector<std::string> stems;

private:
    struct Conv { torch::Tensor weight, bias; };
    struct Stage { Conv down, up, encode_rewrite, decode_rewrite; };
    std::vector<Stage> stages_;
    std::vector<torch::Tensor> recurrent_;
    Conv projection_;
    int64_t stride_, kernel_, context_;
    bool resample_, normalize_, glu_;
};

class V3Demucs : private DemucsLayers {
public:
    V3Demucs(const Weights& weights, const io::Value& config);
    int64_t valid_length(int64_t length) const;
    Tensor forward(const Tensor& stereo, std::stop_token stop) const;
private:
    int64_t depth_, kernel_, stride_, groups_;
    bool resample_, normalize_, gelu_, glu_;
};

} // namespace rvc::models
