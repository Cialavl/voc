#pragma once
#include <ATen/autocast_mode.h>
#include <c10/util/ScopeExit.h>

namespace rvc::models {

inline auto scoped_cuda_autocast(bool manage, bool enable) {
    const bool previous=manage && at::autocast::is_autocast_enabled(at::kCUDA);
    const auto dtype=manage ? at::autocast::get_autocast_dtype(at::kCUDA) : at::kHalf;
    if (manage) {
        at::autocast::set_autocast_dtype(at::kCUDA, at::kHalf);
        at::autocast::set_autocast_enabled(at::kCUDA, enable);
        at::autocast::increment_nesting();
    }
    return c10::make_scope_exit([manage, previous, dtype] {
        if (!manage) return;
        if (at::autocast::decrement_nesting()==0) at::autocast::clear_cache();
        at::autocast::set_autocast_enabled(at::kCUDA, previous);
        at::autocast::set_autocast_dtype(at::kCUDA, dtype);
    });
}
}
