#pragma once

#include "rvc/models/roformer.hpp"
#include <string_view>

namespace rvc::models {
// Configures the model kernels on the requested device and returns the host DSP device.
torch::Device roformer_device(const std::string& name, RoformerOptions& options);
}
