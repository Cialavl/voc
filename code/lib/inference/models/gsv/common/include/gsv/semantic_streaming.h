#pragma once

#include <cstdint>

namespace gsv {

struct SemanticStreamingOptions {
    double chunk_seconds = 2.0;
    double lookahead_seconds = 0.12;
    double overlap_seconds = 0.04;
    double gpt_lookahead_seconds = 0.5;
    std::int64_t token_interval = 16;
    bool hybrid = false;
};

}
