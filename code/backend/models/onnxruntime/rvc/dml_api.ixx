module;
#include <torch/types.h>

export module rvc.models.dml;
import std;
export import rvc.models.dml.dml_assets;
export import rvc.models.roformer;

export extern "C++" {

namespace rvc::models::dml {
// Inputs are the cropped, formant-resampled latent, speaker conditioning and
// harmonic source. The last two tensors may be undefined for models without them.
using Decoder = std::function<torch::Tensor(const torch::Tensor&, const torch::Tensor&,
                                            const torch::Tensor&)>;
class DmlBackend;
using Network = std::function<torch::Tensor(const std::vector<torch::Tensor>&)>;
struct SynthNetworks {
    Network encoder;
    Network flow;
    Decoder decoder;
};
}

// RVC 推理的 DirectML 第三后端（ONNX Runtime DML EP，纯动态加载，不新增启动依赖）。
//
// 分工（与官方 RVC 的 torch_directml 路径、wave1_dml-proto.md §8.1 一致）：
//   走 ORT（DML EP）          留 CPU（LibTorch/纯 C++）
//   ------------------------  -----------------------------------------------------------
//   HuBERT 前向（hubert.onnx） 音频解码/峰值归一化/48Hz 高通/重采样/索引检索/特征混合/
//   RMVPE 网络（rmvpe.onnx）    f0 后处理（uv 插值/移调/255 桶）/mel 前端（复用 Rmvpe 的
//   net_g 前向（<stem>/net_g.onnx） C++ mel 实现）/RMVPE decode/RMS 混合/切段拼接/输出编码
//
// 数据面：所有输入/输出张量都在 CPU（float32/int64 连续内存），与 OfflinePipeline 的
// 现有 host 张量布局一致；DML EP 内部自行做设备搬运（ORT 语义）。
//
// 会话创建策略：
//   1. 资产缺失 / 版本/签名不匹配 → DmlBackend::load 返回可读错误（CLI 可 --on-fallback cpu）；
//   2. DML EP 符号缺失或追加失败 → 该会话集回退 CPU EP 并记录 warning（数值仍正确，只是不加速）；
//   3. 三个会话都建好后再返回，任何一个 CPU 会话都建不起来才算失败。
//
// 线程：DmlBackend 的 forward 方法内部会调用 Ort::Session::Run（非 const）；同一实例不可被
// 多个线程同时调用（与现有 models::Synthesizer 等一致，调用方按单线程推理使用）。

namespace rvc::models {
struct SynthesizerConfig;
class Synthesizer;
}

namespace rvc::models::dml {

/// DXGI adapter description for the index used by ONNX Runtime DirectML.
std::string adapter_name(int index);

/// DML 后端加载参数。
struct DmlOptions {
    /// 显式 ONNX 资产根（--onnx-dir；空 = <rvc_root>/assets/onnx）。
    std::filesystem::path onnx_dir;
    /// 由 --hubert-dir 推导的 RVC 包根（可为空：为空时资产目录退化到模型目录旁 onnx/）。
    std::filesystem::path rvc_root;
    /// 目标模型 .pth（决定 <stem>/net_g.onnx）。
    std::filesystem::path model_path;
    /// 显式 onnxruntime.dll（--dml-ort-dll；空 = RVC_DML_ORT_DLL 环境变量 → 自动搜索）。
    std::filesystem::path ort_dll;
    /// DML adapter 序号（多显卡机器；默认 0）。
    int adapter_index = 0;
    /// 是否允许资产缺失时回退（由调用方决定语义；DmlBackend 自己只在 EP 层回退 CPU EP）。
    bool verbose = false;
};

/// DML 会话集运行期信息（日志/报告用）。
struct DmlRuntimeInfo {
    std::string ort_version;
    std::string ort_dll_path;
    std::string execution_provider;  ///< "dml" 或 "cpu"（DML 不可用/失败时回退）
    std::filesystem::path onnx_root;
    std::filesystem::path model_dir;
    NetGSignature signature;
    std::vector<std::string> warnings;
    bool generated_net_g = false;
};

/// 三个 ONNX 图的 ORT 会话（一个实例对应一个模型，可跨多次 convert 复用）。
class DmlBackend : public std::enable_shared_from_this<DmlBackend> {
 public:
    static std::expected<std::shared_ptr<DmlBackend>, std::string> load(
        const DmlOptions& options, std::shared_ptr<const Synthesizer> model);
    /// 解析资产 → 校验 net_g 签名（与 .pth config 对拍）→ 动态加载 ORT → 建三个会话。
    /// 失败返回可读错误（缺资产时含导出脚本提示）；EP 层回退只产生 warning，不失败。
    static std::expected<std::shared_ptr<DmlBackend>, std::string> load(
        const DmlOptions& options, const ExpectedSignature& expected);
    static std::expected<std::shared_ptr<DmlBackend>, std::string> load(
        const DmlOptions& options, const SynthesizerConfig& config);
    static std::expected<std::shared_ptr<DmlBackend>, std::string> load_features(
        const DmlOptions& options, bool hubert, bool rmvpe);

    static std::expected<std::shared_ptr<DmlBackend>, std::string> load_compute(const DmlOptions& options);

    ~DmlBackend();
    DmlBackend(const DmlBackend&) = delete;
    DmlBackend& operator=(const DmlBackend&) = delete;

    /// audio：CPU float32 [N]（16 kHz，已做 48 Hz 高通/峰值归一化）→ [1, T, C]（C=256 v1 / 768 v2）。
    torch::Tensor hubert_features(const torch::Tensor& audio_16k, bool v1);

    /// mel：CPU float32 [1, 128, T]（Rmvpe::extract_mel 的输出）→ salience [1, T, 360] float32。
    /// 内部按官方 DML 分支把帧数补齐到 32 的倍数、跑网络、再裁回 T（decode 仍在 CPU）。
    torch::Tensor rmvpe_salience(const torch::Tensor& mel);
    /// 用同一个 DXGI 适配器加载独立 FCPE 图。返回的推理函数持有会话和运行库。
    std::function<torch::Tensor(const torch::Tensor&)> open_fcpe(const std::filesystem::path& graph);
    Network open_network(const std::string& graph, const std::string& label);

    /// net_g 前向（全部 CPU 张量）：
    ///   phone [1,T,C]，lengths [1] int64，pitch [1,T] int64，pitchf [1,T] float32，sid [1] int64，
    ///   z_noise [1,inter,T]，src_noise [1,T*upp,1] → audio [1, 1, T*upp] float32。
    /// if_f0 == 0 的模型：pitch/pitchf 传空张量即可（图里也没有这两个输入）。
    torch::Tensor synthesize(const torch::Tensor& phone, const torch::Tensor& phone_lengths,
                             const torch::Tensor& pitch, const torch::Tensor& pitchf,
                             const torch::Tensor& sid, const torch::Tensor& z_noise,
                             const torch::Tensor& src_noise);

    [[nodiscard]] const DmlRuntimeInfo& info() const;
    /// net_g 图上采样乘积（= prod(config.upsample_rates)，48k 通常 480）；src_noise 长度用。
    [[nodiscard]] std::int64_t upsample_rate_product() const;

 private:
    using CheckpointForward = std::function<torch::Tensor(
        const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
        const torch::Tensor&, const torch::Tensor&, const torch::Tensor&)>;
    void set_checkpoint_forward(CheckpointForward forward);
    static std::expected<std::shared_ptr<DmlBackend>, std::string> load_graphs(
        const DmlOptions& options, const DmlAssetPaths& paths, const NetGSignature& signature);
    struct Impl;
    explicit DmlBackend(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace rvc::models::dml

namespace rvc::models {
// Configures the model kernels on the requested device and returns the host DSP device.
torch::Device roformer_device(const std::string& name, RoformerOptions& options);
}

}
