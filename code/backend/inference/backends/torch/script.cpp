module;
#include <torch/script.h>

module voc.inference.backends.torch.script;
import std;

namespace voc::torch_backend {
torch::jit::Module load_script(const std::filesystem::path& path, const c10::Device& device,
                               std::optional<std::string> native_path) {
    std::string narrow_error;
    if (native_path && !native_path->empty()) {
        try {
            auto model = torch::jit::load(*native_path, device, false);
            model.eval();
            return model;
        } catch (const std::exception& error) {
            narrow_error = std::string("\n  窄路径：") + error.what();
        }
    }
    try {
        std::ifstream input(path, std::ios::binary);
        if (!input) throw std::runtime_error("无法打开权重文件");
        auto model = torch::jit::load(input, device);
        model.eval();
        return model;
    } catch (const std::exception& error) {
        const auto utf8 = path.u8string();
        throw std::runtime_error(std::format("加载 TorchScript 失败 {}：{}{}",
            std::string(utf8.begin(), utf8.end()), error.what(), narrow_error));
    }
}

c10::IValue run_script(torch::jit::Module& model, const char* method,
                               std::vector<c10::IValue> args) {
    return model.get_method(method)(std::move(args));
}
}
