#pragma once
#include <charconv>
#include <stdexcept>
#include <string_view>

namespace rvc::models {
struct LegacyDemixOptions {
    int shifts = 0;
    bool split = true;
    double overlap = 0.25;
    bool operator==(const LegacyDemixOptions&) const = default;
};

inline double parse_demix_overlap(std::string_view text) {
    double value{};
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || !(value >= 0 && value < 1))
        throw std::invalid_argument("overlap 需要 [0, 1) 内的数值");
    return value;
}
}
