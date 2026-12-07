#pragma once
#include <cstdint>

namespace gsv::model::hubert_wire {
inline constexpr std::int64_t version = 2;
struct Request {
    std::int64_t samples;
    std::int64_t promote_half;
    std::int64_t want_codes;
};
// Zero channels acknowledges startup. Negative channels precede an error string.
struct Response {
    std::int64_t channels;
    std::int64_t frames;
};
static_assert(sizeof(Request) == 24 && sizeof(Response) == 16);
}
