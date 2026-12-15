#pragma once
#include <torch/script.h>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

// TorchScript backend-private adapter API. This header is intentionally not a
// module interface: torch::jit/c10/IValue types stay inside backend/model TUs
// instead of leaking through a public C++20 module interface unit.
namespace voc::torch_backend {

torch::jit::Module load_script(const std::filesystem::path& path, const c10::Device& device,
                               std::optional<std::string> native_path = {});
c10::IValue run_script(torch::jit::Module&, const char* method, std::vector<c10::IValue> args);

} // namespace voc::torch_backend