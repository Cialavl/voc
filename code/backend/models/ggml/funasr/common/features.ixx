export module voc.models.funasr.common.features;
import std;
import voc.inference.backends.ggml.execution;

export namespace voc::funasr {
void add_position_encoding(std::vector<float> &features, int frames, int depth);
std::vector<float> compute_features(std::span<const float> audio, int stack, int step, int &frames,
                                    ggml::Stop stop);
}
