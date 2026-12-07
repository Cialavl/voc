#pragma once
#include <charconv>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

namespace rvc::models {
struct VrInferenceOptions {
    int window = 512;
    int aggression = 5;
    bool postprocess = false;
    float threshold = 0.2f;
    bool high_end = false;
    bool amp = true;
    bool fuse_conv_bn = false;
    bool channels_last = false;
    bool operator==(const VrInferenceOptions&) const = default;

    bool set(std::string_view key, std::string_view value, bool& tta) {
        const auto invalid = [&] { return std::invalid_argument("Invalid VR parameter " + std::string(key)); };
        const auto number = [&](auto& result) {
            auto [p, ec] = std::from_chars(value.data(), value.data() + value.size(), result);
            if (ec != std::errc{} || p != value.data() + value.size()) throw invalid();
        };
        if (key == "window_size") number(window);
        else if (key == "aggression") number(aggression);
        else if (key == "post_process_threshold") {
            number(threshold);
            if (!std::isfinite(threshold)) throw invalid();
        } else {
            bool* option = nullptr;
            if (key == "enable_tta") option = &tta;
            else if (key == "use_amp") option = &amp;
            else if (key == "high_end_process") option = &high_end;
            else if (key == "enable_post_process") option = &postprocess;
            else if (key == "fuse_conv_bn") option = &fuse_conv_bn;
            else if (key == "use_channels_last") option = &channels_last;
            else return false;
            if (value != "true" && value != "false") throw invalid();
            *option = value == "true";
        }
        return true;
    }
};
}
