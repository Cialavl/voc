#pragma once

#include <cstddef>
#include <optional>
#include <span>

namespace voc::audio {

[[nodiscard]] bool soxr_resampling_available() noexcept;

// Both operations preserve float32 headroom and return the number of frames
// written. An empty result indicates invalid input, insufficient space or a
// resampling failure.
[[nodiscard]] std::optional<std::size_t> resample_mono_soxr(
    std::span<const float> input, int input_rate, int output_rate, std::span<float> output);
[[nodiscard]] std::optional<std::size_t> resample_to_mono_soxr(
    std::span<const float> interleaved, int channels, int input_rate, int output_rate, std::span<float> output);

} // namespace voc::audio
