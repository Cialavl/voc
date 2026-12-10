#pragma once

#include "lib/workflows/settings/config.h"

#include <string>
#include <vector>

namespace voc::assets {

struct WeightCandidate {
    std::string path;
    std::string label;
};

std::string pretrained_s2_path(const AppConfig& config, int version);
std::vector<WeightCandidate> collect_weight_candidates(const AppConfig& config, int type);

} // namespace voc::assets
