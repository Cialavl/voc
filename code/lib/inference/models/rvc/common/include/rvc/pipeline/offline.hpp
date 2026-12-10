#pragma once
#include "rvc/core/cuda_graph.hpp"

#include "rvc/core/audio.hpp"
#include "rvc/index/index.hpp"
#include "rvc/models/fcpe.hpp"
#include "rvc/models/hubert.hpp"
#include "rvc/models/rmvpe.hpp"
#include "rvc/models/synthesizer.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace rvc::models::dml {
class DmlBackend;
}  // namespace rvc::models::dml

namespace rvc::pipeline {

/// 离线转换参数（对应 WebUI 的 vc_single 参数 + 显存档位决定的切段参数）。
struct OfflineOptions {
    int64_t f0_up_key = 0;
    /// 索引检索占比，官方 WebUI 单次推理 / infer/cli.py 默认 0.75（webui.py:1916-1922、cli.py:65）。
    /// 0 = 不使用索引（官方传 --index-rate 0）；索引由调用方加载后挂在 index 成员上。
    float index_rate = 0.75F;
    float protect = 0.33F;
    float rms_mix_rate = 1.0F;
    int resample_sr = 0;
    std::string f0_method = "rmvpe";
    int64_t sid = 0;

    // 切段参数：WebUI 按显存选档；CPU(fp32) 默认 1/6/38/41，fp16 默认 3/10/60/65。
    int64_t x_pad = 1;
    int64_t x_query = 6;
    int64_t x_center = 38;
    int64_t x_max = 41;

    // 测试用：按顺序注入 net_g 的 z 噪声 / 谐波源噪声（Python 参考里捕获的 randn_like）。
    std::vector<torch::Tensor> z_noises;
    std::vector<torch::Tensor> source_noises;

    /// 可选 faiss 索引（index_rate != 0 时必须提供）；对应 WebUI 的 added_*.index。
    std::shared_ptr<const index::FaissIndex> index;

    /// 推理设备；模型需先调用 to(device, dtype) 迁移（OfflinePipeline 不修改传入的模型）。
    torch::Device device = torch::kCPU;

    /// 推理精度：torch::kFloat32（默认）或 torch::kFloat16。
    /// fp16 只支持 CUDA（CPU 上 half 的卷积/矩阵乘内核不可用，模型类会直接拒绝）；
    /// 调用方须先把三个模型都 to(device, dtype)，否则构造函数会报 device/dtype 不一致。
    torch::ScalarType dtype = torch::kFloat32;

    /// 计算后端：Torch = 现有 CPU/CUDA 路径（默认，逐字节不变）；
    /// Dml = 三个网络前向走 ONNX Runtime DirectML（其余 DSP/索引/后处理仍是 torch CPU，
    /// 且 device 必须是 CPU、dtype 必须是 float32）。Dml 时 dml 成员必须非空。
    enum class Backend { Torch, Dml };
    Backend backend = Backend::Torch;

    /// DML 第三后端会话集（非空 = 启用 DML；由 models::dml::DmlBackend::load 构建）。
    std::shared_ptr<models::dml::DmlBackend> dml;

    /// DML 资产目录 / onnxruntime.dll（仅记录用途：实际加载已完成在 DmlBackend 内；
    /// 保留在 OfflineOptions 便于调用方/日志展示，CPU/CUDA 路径忽略）。
    std::filesystem::path onnx_dir;
    std::filesystem::path ort_dll;
};

/// fp16 显存分档（对齐官方 configs/config.py::device_config）：
/// dtype == kHalf 且切段参数仍是 fp32 默认值（1/6/38/41）时改为 3/10/60/65；
/// 其它情况（显式设置过、或 dtype == kFloat32）一律不改，尊重调用方的显式配置。
inline void apply_half_precision_profile(OfflineOptions& options) {
    if (options.dtype != torch::kHalf) {
        return;
    }
    if (options.x_pad == 1 && options.x_query == 6 && options.x_center == 38 &&
        options.x_max == 41) {
        options.x_pad = 3;
        options.x_query = 10;
        options.x_center = 60;
        options.x_max = 65;
    }
}

struct OfflineChunkProfile {
    int64_t pad;
    int64_t query;
    int64_t center;
    int64_t max;
};

/// 源项目的精度/总显存分档。内存参数表示选中 CUDA 设备的总显存，单位为字节。
OfflineChunkProfile select_offline_chunk_profile(torch::ScalarType dtype,
                                                  std::optional<std::uint64_t> cuda_memory_bytes);

/// 为尚未应用显式切段参数的选项写入设备分档。
void apply_device_chunk_profile(OfflineOptions& options);

/// RVC 离线变声（infer/vc/pipeline.py 的 C++ 版）。
class OfflinePipeline {
 public:
    /// fcpe：可选；f0_method=="fcpe" 时必须提供（与 rmvpe 一样由调用方加载/持有）。
    OfflinePipeline(const models::HubertModel& hubert,
                    const models::Synthesizer& synthesizer,
                    const models::Rmvpe& rmvpe,
                    OfflineOptions options,
                    const models::Fcpe* fcpe = nullptr);

    /// RMVPE can be omitted for a non-F0 model or a different pitch extractor.
    OfflinePipeline(const models::HubertModel& hubert,
                    const models::Synthesizer& synthesizer,
                    const models::Rmvpe* rmvpe,
                    OfflineOptions options,
                    const models::Fcpe* fcpe = nullptr);

    /// DML 第三后端：HuBERT/RMVPE 网络/net_g 前向走 ONNX Runtime DML EP，其余阶段仍用现有
    /// torch CPU 实现。config 来自 .pth（调用方已用 io::load_checkpoint 解出），rmvpe 仍需
    /// 传入（mel 前端与 decode 留在 C++ Rmvpe），fcpe 可选（f0_method=="fcpe" 时仍是 TorchScript CPU）。
    ///
    /// options.backend 必须为 Backend::Dml、options.dml 非空、device==CPU、dtype==float32。
    OfflinePipeline(std::shared_ptr<models::dml::DmlBackend> dml,
                    models::SynthesizerConfig config,
                    OfflineOptions options,
                    const models::Rmvpe* rmvpe,
                    const models::Fcpe* fcpe = nullptr);

    /// audio: [N] float32 @16 kHz → 目标采样率 float32 波形。
    std::expected<torch::Tensor, std::string> process(const torch::Tensor& audio_16k) const;

    int target_sample_rate() const;

 private:
    torch::Tensor vc(const torch::Tensor& audio0,
                     const std::optional<torch::Tensor>& pitch,
                     const std::optional<torch::Tensor>& pitchf,
                     size_t chunk_index) const;
    torch::Tensor change_rms(const torch::Tensor& input_16k,
                             const torch::Tensor& output,
                             int target_sample_rate) const;

    const models::HubertModel* hubert_ = nullptr;
    const models::Synthesizer* synthesizer_ = nullptr;
    const models::Rmvpe* rmvpe_ = nullptr;
    const models::Fcpe* fcpe_ = nullptr;
    std::shared_ptr<models::dml::DmlBackend> dml_;
    models::SynthesizerConfig config_;
    OfflineOptions options_;
    mutable std::unique_ptr<core::CudaGraphCache> graph_cache_;
    bool if_f0_ = true;
    int64_t nsf_upsample_ = 0;  ///< prod(config.upsample_rates)；DML 生成 src_noise 用
    mutable torch::Tensor index_vectors_;  // reconstruct_n 结果缓存（[ntotal, d]）
};

}  // namespace rvc::pipeline
