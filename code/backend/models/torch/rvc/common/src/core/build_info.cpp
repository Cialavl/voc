module;

#include <torch/torch.h>
#include <torch/version.h>

#ifndef RVC_VERSION_STRING
#define RVC_VERSION_STRING "0.0.0-dev"
#endif

module rvc.core;
import std;

extern "C++" {
namespace rvc {

std::string_view version() noexcept {
    return RVC_VERSION_STRING;
}

std::string build_summary() {
    return std::string{"rvc_cpp "} + std::string{version()} + " | libtorch " + TORCH_VERSION;
}

}  // namespace rvc
} // extern "C++"
