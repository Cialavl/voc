#pragma once
#include <cstdint>

namespace gsv::pipeline::ar_wire {
inline constexpr std::int64_t version = 1;
enum class Command : std::int64_t { decode, replace_model };
struct Request {
    Command command;
    std::int64_t bytes;
};
static_assert(sizeof(Request) == 16);
} // namespace gsv::pipeline::ar_wire
