#pragma once

#include <cstddef>

namespace torch::jit { struct Module; }

namespace gsv::train {

// Replace the exported DiT block calls with native, RNG-preserving autograd checkpoints.
std::size_t enable_s2_checkpointing(torch::jit::Module& model);
void disable_s2_checkpointing(torch::jit::Module& model);

}
