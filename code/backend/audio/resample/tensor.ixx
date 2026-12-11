module;
#include <torch/types.h>

export module voc.audio.resample.tensor;
import std;

export namespace voc::audio {
torch::Tensor mix_decoded_channels(std::span<float> samples, int channels, unsigned channel_mask, bool stereo);
torch::Tensor resample_decoder_mono(const torch::Tensor& samples, int rate, int target_rate);
torch::Tensor resample_torchaudio(const torch::Tensor& mono, std::int64_t source_rate, std::int64_t target_rate);
}
