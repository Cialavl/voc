// ============================================================================
// gsv_cpp —— src/model/script_module.cpp
// ============================================================================
#include "model/script_module.hpp"

#include "core/utf8.hpp"
#include "model/torch_env.hpp"

#include <fstream>
#include <stdexcept>
#include <string>

namespace gsv::model {
namespace {

torch::jit::Module load_module_file(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        throw std::runtime_error("找不到 TorchScript 模块: " + utf8::to_utf8(path));
    }

    std::string first_error;
    // 1) 窄路径 API：libtorch 内部 lazy 读取（内存峰值低）
    try {
        return torch::jit::load(utf8::to_ansi(path), std::optional<torch::Device>(torch::kCPU),
                                /*load_debug_files=*/false);
    } catch (const std::exception& error) {
        first_error = error.what();
    }
    // 2) 宽路径回退：自己用 fs::path 打开 ifstream（标准 C++17 filesystem 重载）
    try {
        std::ifstream stream;
        stream.open(path, std::ios::binary);
        if (!stream) {
            throw std::runtime_error("无法打开文件");
        }
        return torch::jit::load(stream, std::optional<torch::Device>(torch::kCPU));
    } catch (const std::exception& error) {
        throw std::runtime_error("加载 TorchScript 模块失败 " + utf8::to_utf8(path) +
                                 "\n  窄路径错误: " + first_error + "\n  宽路径错误: " + error.what());
    }
}

std::vector<torch::jit::IValue> to_ivalues(const std::vector<torch::Tensor>& args) {
    std::vector<torch::jit::IValue> inputs;
    inputs.reserve(args.size());
    for (const torch::Tensor& tensor : args) {
        inputs.emplace_back(tensor);
    }
    return inputs;
}

}  // namespace

ScriptModule ScriptModule::load(const std::filesystem::path& path) {
    ScriptModule result;
    result.module_ = load_module_file(path);
    result.module_.eval();
    result.loaded_ = true;
    return result;
}

void ScriptModule::to_device(const torch::Device& device) {
    if (!loaded_) {
        throw std::runtime_error("ScriptModule::to_device: 模块未加载");
    }
    module_.to(device);
}

ScriptModule& ScriptModule::to_half() {
    if (!loaded_) {
        throw std::runtime_error("ScriptModule::to_half: 模块未加载");
    }
    module_.to(torch::kHalf);
    return *this;
}

ScriptModule& ScriptModule::to_dtype(torch::ScalarType dtype) {
    if (!loaded_) {
        throw std::runtime_error("ScriptModule::to_dtype: 模块未加载");
    }
    module_.to(dtype);
    return *this;
}

torch::Device ScriptModule::device() const {
    if (loaded_) {
        for (const auto& parameter : module_.parameters()) {
            return parameter.device();
        }
        for (const auto& buffer : module_.buffers()) {
            if (buffer.is_floating_point()) {
                return buffer.device();
            }
        }
    }
    return torch::Device(torch::kCPU);
}

torch::ScalarType ScriptModule::dtype() const {
    if (!loaded_) {
        return torch::kFloat32;
    }
    for (const auto& parameter : module_.parameters()) {
        return parameter.scalar_type();
    }
    for (const auto& buffer : module_.buffers()) {
        if (buffer.is_floating_point()) {
            return buffer.scalar_type();
        }
    }
    return torch::kFloat32;
}

torch::Tensor ScriptModule::forward(const std::vector<torch::Tensor>& args) {
    const c10::InferenceMode guard;
    torch::jit::IValue output = module_.forward(to_ivalues(args));
    if (!output.isTensor()) {
        throw std::runtime_error("模块 forward 返回的不是单个张量（应使用 forward_multi）");
    }
    return output.toTensor();
}

torch::Tensor ScriptModule::forward_ivalues(const std::vector<torch::jit::IValue>& args) {
    const c10::InferenceMode guard;
    torch::jit::IValue output = module_.forward(args);
    if (!output.isTensor()) {
        throw std::runtime_error("模块 forward 返回的不是单个张量（forward_ivalues 只支持单 Tensor 输出）");
    }
    return output.toTensor();
}

std::vector<torch::Tensor> ScriptModule::forward_multi(const std::vector<torch::Tensor>& args) {
    const c10::InferenceMode guard;
    torch::jit::IValue output = module_.forward(to_ivalues(args));
    std::vector<torch::Tensor> tensors;
    if (output.isTensor()) {
        tensors.push_back(output.toTensor());
        return tensors;
    }
    if (output.isTuple()) {
        const c10::intrusive_ptr<c10::ivalue::Tuple>& tuple = output.toTuple();
        tensors.reserve(tuple->elements().size());
        for (const torch::jit::IValue& element : tuple->elements()) {
            if (!element.isTensor()) {
                throw std::runtime_error("模块 forward 的 tuple 输出里含非张量元素");
            }
            tensors.push_back(element.toTensor());
        }
        return tensors;
    }
    if (output.isTensorList()) {
        const c10::List<torch::Tensor>& list = output.toTensorList();
        tensors.assign(list.begin(), list.end());
        return tensors;
    }
    throw std::runtime_error("模块 forward 返回类型不支持（既非 Tensor / tuple / Tensor[]）");
}

}  // namespace gsv::model
