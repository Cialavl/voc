#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace gsv {

struct CacheDitOptions {
    std::string mode = "off";
    std::optional<std::int64_t> front_blocks;
    double threshold = 0.02;
    std::int64_t warmup = 8;
    std::int64_t downsample = 4;
    std::int64_t warmup_interval = 1;
    std::int64_t max_cached = -1;
    std::int64_t max_continuous = -1;
    double max_accumulated = 0.0;
    bool ignore_prompt = false;
    bool force = false;
    bool trace = false;
    // Unset uses the V5 runtime environment. The desktop inference page
    // follows the upstream WebUI override.
    std::optional<bool> static_conditioning;
};

} // namespace gsv
