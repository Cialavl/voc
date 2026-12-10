#pragma once

#include "rvc/models/roformer.hpp"
#include <algorithm>

namespace rvc::models {

template <class Infer>
std::vector<RoformerStem>
infer_stem_batches(size_t total, int batch_size, std::stop_token stop,
                   const std::function<void(float)> &progress, Infer infer) {
  if (stop.stop_requested())
    return {};
  if (batch_size <= 0 || static_cast<size_t>(batch_size) >= total)
    return infer(0, total, progress);
  std::vector<RoformerStem> result;
  result.reserve(total);
  for (size_t first = 0; first < total; first += batch_size) {
    const size_t count = std::min<size_t>(batch_size, total - first);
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
