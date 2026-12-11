module;
#include <ATen/core/ivalue.h>

export module voc.inference.backends.torch.script;
import std;

export namespace voc::torch_backend {
torch::jit::Module load_script(const std::filesystem::path& path, const c10::Device& device,
                               std::optional<std::string> native_path = {});
c10::IValue run_script(torch::jit::Module&, const char* method,
                               std::vector<c10::IValue> args);
}
