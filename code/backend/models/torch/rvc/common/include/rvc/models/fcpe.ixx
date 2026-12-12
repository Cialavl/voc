module;
#include <torch/types.h>

export module rvc.models.fcpe;
import std;

export extern "C++" {

// FCPE 音高提取（官方 RVC infer/fcpe.py 的 C++ 等价；torchfcpe 0.0.4 内置权重导出图）。
//
// 图由 code/backend/models/torch/rvc/common/tools/ref/export_fcpe.py 导出（TorchScript）：
//   wav16k [1,N] float32  ->  f0 [1,T,1] float32（Hz；清音帧 0；T = N/160+1，100 fps）
// 与官方 FCPEInfer.infer(..., decoder_mode="local_argmax", threshold=0.006) 的 CPU/CUDA
// 非 DirectML 路径数值一致（导出时自检 max|Δ|=0）。
//
// CPU 和 CUDA 使用 assets/fcpe/fcpe.pt。DirectML 可使用 assets/onnx/fcpe.onnx 或显式 ONNX 文件。
// 两种图均使用 float32，返回相同帧率的 Hz 序列。

namespace rvc::models {
namespace dml { class DmlBackend; }

class Fcpe {
 public:
    /// 加载 FCPE 图，可复用已选 DirectML 适配器。
    static std::expected<std::unique_ptr<Fcpe>, std::string> load(const std::filesystem::path& path,
        std::shared_ptr<dml::DmlBackend> directml = {}, torch::Device device = torch::kCPU);
    bool uses_directml() const;
    bool uses_cuda() const;

    /// audio: [N] 或 [1, N] float32 @16 kHz → f0（Hz，0 表示清音），100 fps。
    /// 输入可以来自任意设备，内部统一转换为 float32。
    std::vector<float> infer_from_audio(const torch::Tensor& audio) const;

    /// 帧数公式：N/160 + 1（与 torchfcpe 一致；无 pad）。
    [[nodiscard]] static std::int64_t frame_count(std::int64_t samples) { return samples / 160 + 1; }

    ~Fcpe();
    Fcpe(Fcpe&&) noexcept;
    Fcpe& operator=(Fcpe&&) noexcept;
    Fcpe(const Fcpe&) = delete;
    Fcpe& operator=(const Fcpe&) = delete;

 private:
    struct Impl;
    explicit Fcpe(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace rvc::models

}
