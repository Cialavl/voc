#pragma once

#include <functional>
#include <span>
#include <string>

namespace voc::whisper::ct2 {

inline constexpr int segment_frames = 3000;
inline constexpr std::size_t decode_text_capacity = 65536;

struct Decoded {
    std::string text;
    std::string language;
};

struct Decoder {
    int mel_bins = 0;
    std::string device;
    std::string precision;
    bool multilingual = true;
    bool can_defer = false;
    std::function<Decoded(std::span<const float>, const std::string&, bool)> forward;
};

} // namespace voc::whisper::ct2
