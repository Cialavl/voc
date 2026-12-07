#pragma once

#include "train/s1_finetune.hpp"
#include <torch/script.h>

namespace gsv::train {

// Reuse the V5 training operators and create newly initialized parameters for a YAML architecture.
void initialize_s1_architecture(torch::jit::Module& training, const S1YamlConfig& config);

} // namespace gsv::train
