// Feature extraction uses the same frontend as the upstream FunASR FSMN-VAD.
module;
#include <funasr_vad.h>

module voc.models.funasr.common.features;
import std;
import voc.inference.backends.ggml.execution;

namespace voc::funasr {
void add_position_encoding(std::vector<float> &x, int T, int depth) {
    double inc = log(10000.0) / (depth / 2.0 - 1.0);
    for (int t = 0; t < T; t++) {
        double pos = t + 1;
        for (int i = 0; i < depth / 2; i++) {
            double its = exp(i * -inc), st = pos * its;
            x[(size_t)t * depth + i] += (float)sin(st);
            x[(size_t)t * depth + depth / 2 + i] += (float)cos(st);
        }
    }
}

std::vector<float> compute_features(std::span<const float> audio, int stack, int step, int &frames,
                                    ggml::Stop stop) {
    std::vector<std::vector<float>> features;
    constexpr int window = 400, hop = 160, block = 256;
    for (std::size_t offset = 0; offset + window <= audio.size();) {
        stop.check();
        const auto count = std::min<std::size_t>(block, 1 + (audio.size() - offset - window) / hop);
        const auto samples = audio.subspan(offset, window + (count - 1) * hop);
        auto next = funasr_vad_impl::fbank80({samples.begin(), samples.end()});
        features.insert(features.end(), std::make_move_iterator(next.begin()),
                        std::make_move_iterator(next.end()));
        offset += count * hop;
    }
    return funasr_vad_impl::lfr(features, stack, step, frames);
}
} // namespace voc::funasr
