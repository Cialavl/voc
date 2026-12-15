// ============================================================================
// gsv_cpp —— src/model/script_module.cpp
// ============================================================================
#include <torch/script.h>
#include "../../../../../../inference/backends/torch/script.h"
#include <torch/torch.h>
import std;
import gsv.model.api;
import gsv.utf8.paths;
import gsv.torch_environment;

namespace gsv::model {
namespace {

std::vector<torch::jit::IValue> to_ivalues(const std::vector<torch::Tensor>& args) {
    std::vector<torch::jit::IValue> inputs;
    inputs.reserve(args.size());
    for (const torch::Tensor& tensor : args) {
        inputs.emplace_back(tensor);
    }
    return inputs;
}

}  // namespace

ScriptModule::ScriptModule() : module_(std::make_shared<torch::jit::Module>()) {}

ScriptModule ScriptModule::load(const std::filesystem::path& path) {
    ScriptModule result;
    std::optional<std::string> native_path;
    try {
        native_path = utf8::to_ansi(path);
    } catch (const std::system_error&) {
        // The stream loader accepts the original wide path.
    }
    *result.module_ = voc::torch_backend::load_script(path, torch::kCPU, std::move(native_path));
    result.loaded_ = true;
    return result;
}

void ScriptModule::to_device(const torch::Device& device) {
    if (!loaded_) {
        throw std::runtime_error("ScriptModule::to_device: 模块未加载");
    }
    module_->to(device);
}

ScriptModule& ScriptModule::to_half() {
    if (!loaded_) {
        throw std::runtime_error("ScriptModule::to_half: 模块未加载");
    }
    module_->to(torch::kHalf);
    return *this;
}

ScriptModule& ScriptModule::to_dtype(torch::ScalarType dtype) {
    if (!loaded_) {
        throw std::runtime_error("ScriptModule::to_dtype: 模块未加载");
    }
    module_->to(dtype);
    return *this;
}

torch::Device ScriptModule::device() const {
    if (loaded_) {
        for (const auto& parameter : module_->parameters()) {
            return parameter.device();
        }
        for (const auto& buffer : module_->buffers()) {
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
    for (const auto& parameter : module_->parameters()) {
        return parameter.scalar_type();
    }
    for (const auto& buffer : module_->buffers()) {
        if (buffer.is_floating_point()) {
            return buffer.scalar_type();
        }
    }
    return torch::kFloat32;
}

torch::Tensor ScriptModule::forward(const std::vector<torch::Tensor>& args) {
    const c10::InferenceMode guard;
    torch::jit::IValue output = voc::torch_backend::run_script(*module_, "forward", to_ivalues(args));
    if (!output.isTensor()) {
        throw std::runtime_error("模块 forward 返回的不是单个张量（应使用 forward_multi）");
    }
    return output.toTensor();
}

torch::Tensor ScriptModule::forward_ivalues(const std::vector<torch::jit::IValue>& args) {
    const c10::InferenceMode guard;
    torch::jit::IValue output = voc::torch_backend::run_script(*module_, "forward", args);
    if (!output.isTensor()) {
        throw std::runtime_error("模块 forward 返回的不是单个张量（forward_ivalues 只支持单 Tensor 输出）");
    }
    return output.toTensor();
}

std::vector<torch::Tensor> ScriptModule::forward_multi(const std::vector<torch::Tensor>& args) {
    const c10::InferenceMode guard;
    torch::jit::IValue output = voc::torch_backend::run_script(*module_, "forward", to_ivalues(args));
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
