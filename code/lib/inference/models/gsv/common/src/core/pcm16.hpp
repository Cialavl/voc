#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace gsv::core {

enum class Pcm16Conversion { Saturate, V5, SemanticStream };

inline std::int16_t pcm16_sample(float sample, Pcm16Conversion conversion) {
    if (!std::isfinite(sample)) return 0;
    const float bounded = std::clamp(sample, -1.0F, 1.0F);
    if (conversion == Pcm16Conversion::SemanticStream)
        return static_cast<std::int16_t>(bounded * 32767.0F);
    const auto value = static_cast<std::int32_t>(bounded * 32768.0F);
    // TTS.audio_postprocess casts +32768 to numpy.int16 after fragment normalization.
    if (conversion == Pcm16Conversion::V5 && value == 32768) return -32768;
    return static_cast<std::int16_t>(std::min(value, 32767));
}

}  // namespace gsv::core
