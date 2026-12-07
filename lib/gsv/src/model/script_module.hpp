// ============================================================================
// gsv_cpp —— src/model/script_module.hpp
//
// TorchScript 模块加载 + 前向封装（torch 只出现在 model / pipeline 层）。
// 加载路径支持中文：优先用窄路径 API（libtorch 内部 std::ifstream(std::string)，MSVC 按 ANSI
// 解释），失败时回退到标准 std::ifstream(fs::path) + torch::jit::load(std::istream&)。
// ============================================================================
#pragma once

#include <torch/script.h>
#include <torch/torch.h>

#include <filesystem>
#include <vector>

namespace gsv::model {

class ScriptModule {
public:
    ScriptModule() = default;

    static ScriptModule load(const std::filesystem::path& path);

    [[nodiscard]] bool loaded() const { return loaded_; }
    torch::jit::Module& module() { return module_; }

    // 设备/精度迁移（加载后调用；未加载时抛 std::runtime_error，避免对空 Module 调 to()）
    void to_device(const torch::Device& device);
    // 转半精度（torch::kHalf）。仅 CUDA 上使用；CPU 上 conv 等算子不支持 half，
    // 由调用方（V5Session）按模块白名单决定是否调用。
    ScriptModule& to_half();
    // 转任意浮点 dtype（用于 half 尝试失败后回退 fp32）
    ScriptModule& to_dtype(torch::ScalarType dtype);
    // 参数 dtype（当前全部参数应同 dtype；无参数时返回 kFloat32）。日志/探针用。
    [[nodiscard]] torch::ScalarType dtype() const;
    // 参数/浮点 buffer 所在 device（无参数时 CPU）。文本特征构建按它搬输入。
    [[nodiscard]] torch::Device device() const;

    // 单输出前向（TorchScript 的 forward(*args)）
    torch::Tensor forward(const std::vector<torch::Tensor>& args);

    // 多输出前向（Python 侧 forward 返回 tuple，如 refprep: (ge, mel2)）
    std::vector<torch::Tensor> forward_multi(const std::vector<torch::Tensor>& args);

    // 混合标量入参的前向（如 t2s 的 top_k:int / top_p:float / temperature:float / repetition_penalty:float）
    torch::Tensor forward_ivalues(const std::vector<torch::jit::IValue>& args);

private:
    torch::jit::Module module_;
    bool loaded_ = false;
};

}  // namespace gsv::model
