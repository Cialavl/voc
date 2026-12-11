module;
#include <torch/types.h>

export module voc.models.demucs.common.wave_demucs;
import std;
export import rvc.io;
export import voc.models.demucs.htdemucs.htdemucs;

export extern "C++" {

namespace rvc::models {

// Time-domain demucs.model.Demucs (the original encoder/BLSTM/decoder).
class WaveDemucs {
public:
    using Weights = std::unordered_map<std::string, torch::Tensor>;
    WaveDemucs(const Weights& weights, const io::Value* kwargs, bool packaged, bool unit_model);
    std::int64_t valid_length(std::int64_t frames) const;
    torch::Tensor forward(const torch::Tensor& stereo, std::stop_token stop) const;
    std::vector<std::string> stems;

private:
    struct Conv { torch::Tensor weight, bias; };
    struct Stage { Conv down, up, encode_rewrite, decode_rewrite; };
    std::vector<Stage> stages_;
    std::vector<torch::Tensor> recurrent_;
    Conv projection_;
    std::int64_t stride_, kernel_, context_;
    bool resample_, normalize_, glu_;
};

class V3Demucs : private DemucsLayers {
public:
    V3Demucs(const Weights& weights, const io::Value& config);
    std::int64_t valid_length(std::int64_t length) const;
    Tensor forward(const Tensor& stereo, std::stop_token stop) const;
private:
    std::int64_t depth_, kernel_, stride_, groups_;
    bool resample_, normalize_, gelu_, glu_;
};

} // namespace rvc::models

}
