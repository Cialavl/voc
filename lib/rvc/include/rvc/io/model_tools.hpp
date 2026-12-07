#pragma once
// RVC 模型工具：官方 train/process_ckpt.py 的 C++ 等价实现。
//
//   - merge_models        ：两个 savee 检查点按 alpha 线性插值（官方 webui「模型融合」）
//   - extract_small_model ：从训练检查点 / savee 提取推理权重（去 enc_q、half、官方 config 表）
//
// 工具复用 torch.save 兼容的检查点读写，
// 不依赖 Python / TorchScript。
#include "rvc/io/checkpoint.hpp"
#include "rvc/io/value.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace rvc::io {

/// 权重表：名字 → 张量（CPU，保留原 dtype；可能含训练态 weight_g/weight_v）。
using WeightMap = std::unordered_map<std::string, torch::Tensor>;

/// 读取任意 RVC .pth 的权重与元数据。
///
/// 支持两种官方布局：
///   - savee/webui：{"weight": {...}, "config": [...], "info", "sr", "f0", "version"}
///   - 训练检查点  ：{"model": {...}, "iteration", "optimizer", "learning_rate"}（无 config/metadata）
struct ModelWeights {
    WeightMap weight;
    std::vector<Value> config;
    std::optional<int64_t> sr;
    std::optional<int64_t> f0;
    std::optional<std::string> version;
    std::optional<std::string> info;
    std::optional<Value> speaker_info;   // 原始 Value（savee 顶层 speaker_info）
    bool from_training_checkpoint = false;
};

std::expected<ModelWeights, std::string> load_model_weights(const std::filesystem::path& path);

/// 官方 show_info 的四个展示字段，保留源检查点写入的采样率和版本格式。
std::expected<std::string, std::string> show_model_info(const std::filesystem::path& path);

/// 修改顶层 info 后写出完整检查点，保留模型权重和其他字段。
std::expected<void, std::string> change_model_info(const std::filesystem::path& path,
                                                  const std::filesystem::path& output,
                                                  std::string info, bool force = false);

/// 从权重推断生成器结构（训练检查点无 config 时用）：
///   版本：enc_p.emb_phone 输入通道 256=v1 / 768=v2；
///   采样率：prod(dec.ups.N 的 kernel 乘积) = sr/100（320→32k、400→40k、480→48k）；
///   f0：是否存在 dec.m_source.l_linear.weight（NSF）。
struct InferredModelInfo {
    std::string version;
    int64_t sample_rate = 48000;
    int64_t f0 = 1;
};
std::expected<InferredModelInfo, std::string> infer_model_info(const WeightMap& weight);

/// 官方 process_ckpt.extract_small_model 的硬编码 config（18 项，savee 顺序）。
/// sr 只接受 32000/40000/48000；40k 与官方一致、不区分 v1/v2。
std::expected<std::vector<Value>, std::string> official_inference_config(int64_t sample_rate,
                                                                          std::string_view version);

/// 官方 normalize_speaker_info：id∈[0,109]、名字非空、去重、按 id 升序；
/// 字段缺失/类型不符的项静默跳过（与官方一致）。返回 list 形式的 Value（可能为空 list）。
Value normalize_speaker_info(const Value& speaker_info);

struct MergeOptions {
    double alpha = 0.5;                  // 官方 webui：alpha × A + (1-alpha) × B
    std::optional<std::string> version;  // 校验/覆盖（默认取 A 的 metadata 或结构推断）
    std::optional<int64_t> sr;
    std::optional<int64_t> f0;
    std::string info;                    // 官方 merge 的 info 原样写入（可为空）
    bool force = false;                  // out 已存在时是否覆盖
};

std::expected<void, std::string> merge_models(const std::filesystem::path& model_a,
                                              const std::filesystem::path& model_b,
                                              const std::filesystem::path& out_path,
                                              const MergeOptions& options);

struct ExtractOptions {
    std::optional<std::string> version;  // 默认从权重推断/输入 metadata
    std::optional<int64_t> sr;
    std::optional<int64_t> f0;
    /// 官方默认（中文 i18n 文案，见 process_ckpt.extract_small_model）。
    std::string info = "从训练检查点提取的模型";
    bool half = true;                    // 官方固定 half；false 仅调试用（fp32 权重）
    bool force = false;
};

std::expected<void, std::string> extract_small_model(const std::filesystem::path& model_path,
                                                     const std::filesystem::path& out_path,
                                                     const ExtractOptions& options);

}  // namespace rvc::io
