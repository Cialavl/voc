module;
// FCPE 音高提取，支持原生 TorchScript 和 ONNX Runtime DirectML。
//
// 图接口：wav [1,N] -> f0 [1,T,1]（Hz）。torchfcpe 的 wav2mel（STFT + librosa mel + log）
// 与 local_argmax 解码都已 trace 进图，C++ 侧只做形状/设备边界处理。

#include <torch/torch.h>

#include <torch/script.h>
#include <torch/csrc/jit/passes/subgraph_rewrite.h>
#include <torch/types.h>

#include <cstdint>

module rvc.models.fcpe;
import std;
import rvc.models.dml;

extern "C++" {
namespace rvc::models {

struct Fcpe::Impl {
    torch::jit::Module module;
    torch::Device device{torch::kCPU};
    std::function<torch::Tensor(const torch::Tensor&)> directml;
};

namespace {
std::string utf8_path(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.c_str()), text.size());
}

// The FCPE trace fixes both waveform conversion and local_argmax indices to CPU.
// Remap device literals only in the loaded copy, before its first invocation.
void fcpe_device_literals(torch::jit::Block* block, const torch::Device& device) {
    for (auto* node : block->nodes()) {
        if (node->kind() == c10::prim::Constant && node->outputs().size() == 1 &&
            node->output()->type()->kind() == c10::TypeKind::DeviceObjType &&
            node->hasAttribute(c10::attr::value)) {
            node->s_(c10::attr::value, device.str());
        }
        for (auto* nested : node->blocks()) fcpe_device_literals(nested, device);
    }
}

// The bundled x86 LibTorch vectorized GroupNorm kernel diverges from the source
// for [N,512,T] FCPE inputs. Compute its four group statistics explicitly, so
// unrelated models and operators keep the process-wide CPU dispatch settings.
void align_input_group_norm(torch::jit::Module& module) {
    torch::jit::SubgraphRewriter rewrite;
    rewrite.RegisterRewritePattern(R"IR(graph(%x, %groups, %weight, %bias, %eps, %cudnn):
        %out = aten::group_norm(%x, %groups, %weight, %bias, %eps, %cudnn)
        return (%out))IR", R"IR(graph(%x, %groups, %weight, %bias, %eps, %cudnn):
        %zero : int = prim::Constant[value=0]()
        %one : int = prim::Constant[value=1]()
        %two : int = prim::Constant[value=2]()
        %minus_one : int = prim::Constant[value=-1]()
        %keep : bool = prim::Constant[value=1]()
        %none : NoneType = prim::Constant()
        %batch : int = aten::size(%x, %zero)
        %groups_shape : int[] = prim::ListConstruct(%batch, %groups, %minus_one)
        %g = aten::reshape(%x, %groups_shape)
        %dims : int[] = prim::ListConstruct(%two)
        %mean = aten::mean(%g, %dims, %keep, %none)
        %centered = aten::sub(%g, %mean, %one)
        %squared = aten::mul(%centered, %centered)
        %variance = aten::mean(%squared, %dims, %keep, %none)
        %v = aten::add(%variance, %eps, %one)
        %inv = aten::rsqrt(%v)
        %normalized = aten::mul(%centered, %inv)
        %restored = aten::reshape_as(%normalized, %x)
        %affine : int[] = prim::ListConstruct(%one, %minus_one, %one)
        %w = aten::reshape(%weight, %affine)
        %b = aten::reshape(%bias, %affine)
        %scaled = aten::mul(%restored, %w)
        %out = aten::add(%scaled, %b, %one)
        return (%out))IR");
    for (const auto& child : module.named_modules()) {
        if (child.name != "inner.model.input_stack.1") continue;
        if (auto method = child.value.find_method("forward")) {
            auto graph = method->graph();
            rewrite.runOnGraph(graph);
        }
    }
}
}  // namespace

std::expected<std::unique_ptr<Fcpe>, std::string> Fcpe::load(const std::filesystem::path& path,
                                                            std::shared_ptr<dml::DmlBackend> directml, torch::Device device) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        return std::unexpected("FCPE 模型文件不存在：" + utf8_path(path));
    }
    if (path.extension() == ".onnx" && !directml) {
        return std::unexpected("FCPE ONNX 模型需要 DirectML 设备：" + utf8_path(path));
    }
    try {
        std::unique_ptr<Impl> impl{new Impl()};
        if (directml) {
            const auto& root = directml->info().onnx_root;
            const auto standard = root.parent_path() / "fcpe/fcpe.pt";
            const auto graph = path.extension() == ".onnx" ? path : root / "fcpe.onnx";
            if (path.extension() == ".onnx" || (std::filesystem::is_regular_file(graph) &&
                std::filesystem::equivalent(path, standard, ec))) {
                impl->directml = directml->open_fcpe(graph);
                return std::unique_ptr<Fcpe>{new Fcpe(std::move(impl))};
            }
        }
        std::ifstream stream(path, std::ios::binary);
        if (!stream) {
            return std::unexpected("无法打开 FCPE 模型：" + utf8_path(path));
        }
        impl->device = device;
        impl->module = torch::jit::load(stream, device);
        impl->module.eval();
        if (device.is_cuda()) {
            for (const auto& child : impl->module.modules())
                for (const auto& method : child.get_methods())
                    fcpe_device_literals(method.graph()->block(), device);
        } else {
            align_input_group_norm(impl->module);
        }
        return std::unique_ptr<Fcpe>{new Fcpe(std::move(impl))};
    } catch (const std::exception& error) {
        return std::unexpected(std::string("加载 FCPE 模型失败：") + error.what());
    }
}

std::vector<float> Fcpe::infer_from_audio(const torch::Tensor& audio) const {
    torch::NoGradGuard no_grad;
    torch::Tensor input = audio.detach().to(impl_->device, torch::kFloat32).contiguous();
    if (input.dim() == 1) {
        input = input.unsqueeze(0);
    }
    if (!(input.dim() == 2 && input.size(0) == 1)) {
        throw std::runtime_error("Fcpe::infer_from_audio 需要 [N] 或 [1,N] 的 16k 音频，实际维度 " +
                                 std::to_string(input.dim()));
    }
    const int64_t samples = input.size(1);
    const int64_t expected = frame_count(samples);
    torch::Tensor output;
    try {
        output = impl_->directml ? impl_->directml(input) : impl_->module.forward({input}).toTensor();
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string("FCPE 图前向失败：") + error.what());
    }
    // 期望 [1,T,1]；保险起见兼容 [1,T] / [T]。
    torch::Tensor flat = output.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
    if (flat.dim() == 3) {
        flat = flat.squeeze(0).squeeze(-1);
    } else if (flat.dim() == 2) {
        flat = flat.squeeze(0);
    }
    if (flat.dim() != 1) {
        throw std::runtime_error("FCPE 图输出形状异常（期望 [1,T,1]）");
    }
    if (flat.size(0) != expected) {
        throw std::runtime_error("FCPE 图输出帧数异常：期望 " + std::to_string(expected) + "，实际 " +
                                 std::to_string(flat.size(0)));
    }
    const float* data = flat.data_ptr<float>();
    return std::vector<float>(data, data + flat.size(0));
}

Fcpe::Fcpe(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Fcpe::~Fcpe() = default;
bool Fcpe::uses_cuda() const { return impl_->device.is_cuda(); }
bool Fcpe::uses_directml() const { return bool(impl_->directml); }
Fcpe::Fcpe(Fcpe&&) noexcept = default;
Fcpe& Fcpe::operator=(Fcpe&&) noexcept = default;

}  // namespace rvc::models
} // extern "C++"
