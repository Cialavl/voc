#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace gsv::http_audio {

std::string encode(std::string_view format, std::span<const std::int16_t> pcm, int rate);

}
