#include "lib/audio/resample/soxr_resampler.h"

#ifdef VOC_AUDIO_WITH_SOXR
#include <soxr.h>

#include <algorithm>
#include <memory>
#include <vector>
#endif

namespace voc::audio {

#ifdef VOC_AUDIO_WITH_SOXR
bool soxr_resampling_available() noexcept { return true; }

std::optional<std::size_t> resample_mono_soxr(
    std::span<const float> input, int input_rate, int output_rate, std::span<float> output) {
    if (input.empty() || output.empty() || input_rate <= 0 || output_rate <= 0)
        return std::nullopt;

    const char* error = nullptr;
    std::unique_ptr<struct soxr, decltype(&soxr_delete)> state(
        soxr_create(input_rate, output_rate, 1, &error, nullptr, nullptr, nullptr), soxr_delete);
    if (!state || error) return std::nullopt;

    constexpr std::size_t chunk_frames = 96000;
    std::size_t consumed = 0;
    std::size_t produced = 0;
    while (consumed < input.size()) {
        if (produced == output.size()) return std::nullopt;
        std::size_t read = 0;
        std::size_t written = 0;
        error = soxr_process(state.get(), input.data() + consumed,
                             std::min(input.size() - consumed, chunk_frames), &read,
                             output.data() + produced, output.size() - produced, &written);
        if (error || read == 0) return std::nullopt;
        consumed += read;
        produced += written;
    }

    std::size_t tail = 0;
    error = soxr_process(state.get(), nullptr, 0, nullptr,
                         output.data() + produced, output.size() - produced, &tail);
    if (error) return std::nullopt;
    produced += tail;
    if (produced == output.size()) {
        // A full buffer can still leave samples in the resampler.
        float extra = 0.f;
        std::size_t remaining = 0;
        error = soxr_process(state.get(), nullptr, 0, nullptr, &extra, 1, &remaining);
        if (error || remaining != 0) return std::nullopt;
    }
    return produced;
}

std::optional<std::size_t> resample_to_mono_soxr(
    std::span<const float> interleaved, int channels, int input_rate, int output_rate, std::span<float> output) {
    if (channels <= 0 || interleaved.size() % channels != 0) return std::nullopt;

    const auto channel_count = static_cast<std::size_t>(channels);
    std::vector<float> mono(interleaved.size() / channel_count);
    for (std::size_t frame = 0; frame < mono.size(); ++frame) {
        float sum = 0.f;
        for (std::size_t channel = 0; channel < channel_count; ++channel)
            sum += interleaved[frame * channel_count + channel];
        mono[frame] = sum / static_cast<float>(channel_count);
    }
    return resample_mono_soxr(mono, input_rate, output_rate, output);
}
#else
bool soxr_resampling_available() noexcept { return false; }

std::optional<std::size_t> resample_mono_soxr(
    std::span<const float>, int, int, std::span<float>) {
    return std::nullopt;
}

std::optional<std::size_t> resample_to_mono_soxr(
    std::span<const float>, int, int, int, std::span<float>) {
    return std::nullopt;
}
#endif

} // namespace voc::audio
