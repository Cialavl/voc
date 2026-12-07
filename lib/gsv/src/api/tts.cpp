#include "gsv/tts.h"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace gsv {
namespace {

// UTF-8 码点数（粗略即可：只用于时长估算）
std::size_t utf8_length(std::string_view text) {
    std::size_t count = 0;
    for (unsigned char c : text) {
        if ((c & 0xC0) != 0x80) {
            ++count;
        }
    }
    return count;
}

std::size_t ascii_count(std::string_view text) {
    std::size_t count = 0;
    for (unsigned char c : text) {
        if (c < 0x80) {
            ++count;
        }
    }
    return count;
}

}  // namespace

double estimate_seconds(std::string_view text, double max_seconds) {
    if (text.empty()) {
        return 0.0;
    }
    const std::size_t total = utf8_length(text);
    const std::size_t ascii = std::min(ascii_count(text), total);
    const std::size_t cjk = total - ascii;
    const double seconds = static_cast<double>(cjk) * 0.21 + static_cast<double>(ascii) * 0.082;
    return std::min(seconds, max_seconds);
}

}  // namespace gsv
