module;
#include <ATen/autocast_mode.h>
#include <c10/util/ScopeExit.h>
#include <torch/types.h>

export module rvc.models.detail;
import std;
export import rvc.models.roformer;

export extern "C++" {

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

template <class Infer>
std::vector<RoformerStem>
infer_stem_batches(std::size_t total, int batch_size, std::stop_token stop,
                   const std::function<void(float)> &progress, Infer infer) {
  if (stop.stop_requested())
    return {};
  if (batch_size <= 0 || static_cast<std::size_t>(batch_size) >= total)
    return infer(0, total, progress);
  std::vector<RoformerStem> result;
  result.reserve(total);
  for (std::size_t first = 0; first < total; first += batch_size) {
    const std::size_t count = std::min<std::size_t>(batch_size, total - first);
    auto group = infer(first, count, [&](float fraction) {
      if (progress)
        progress(static_cast<float>(
            (first + count * static_cast<double>(fraction)) / total));
    });
    if (stop.stop_requested() || group.empty())
      return {};
    for (auto &stem : group)
      result.push_back(std::move(stem));
  }
  return result;
}

} // namespace rvc::models

}
