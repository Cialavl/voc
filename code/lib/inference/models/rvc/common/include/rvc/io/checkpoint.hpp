#pragma once

#include "rvc/io/value.hpp"

#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace rvc::io {

/// RVC 的 .pth 检查点（Python torch.save 的 dict）。
///
/// 结构（见 train/process_ckpt.py::savee 与 infer/vc/modules.py）：
///   weight    : OrderedDict[str, Tensor]  生成器 state_dict（可能含 weight_g/weight_v）
///   config    : list                      [spec_channels, segment_size, inter_channels, ...]
///   f0        : int                       是否使用音高
///   version   : str                       "v1" / "v2"
///   sr        : int                       采样率
///   info      : str                       训练信息
struct Checkpoint {
    std::unordered_map<std::string, torch::Tensor> weight;
    std::vector<Value> config;
    std::unordered_map<std::string, Value> metadata;
    std::vector<std::string> top_level_keys;
    std::filesystem::path path;
};

/// 读取 .pth（zip + pickle，自实现，不依赖 Python，也不需要 TorchScript 格式）。
std::expected<Checkpoint, std::string> load_checkpoint(const std::filesystem::path& path);

/// 读取任意 torch.save dict 为通用 Value 树（不做 savee 字段解释）。
///
/// 用于官方训练检查点（train/utils.py::save_checkpoint）这类嵌套结构：
///   {model: {name: Tensor}, iteration: int, optimizer: {state, param_groups}, learning_rate: float}
/// 以及任意 dict/list/tuple/标量/Tensor 嵌套。张量统一读成 CPU（保留 dtype）。
std::expected<Value, std::string> load_checkpoint_value(const std::filesystem::path& path);
/// Read a torch ZIP whose first two signature bytes were replaced by a verified format marker.
std::expected<Value, std::string> load_checkpoint_value_with_zip_prefix(
    const std::filesystem::path& path, std::string_view marker);

/// 张量形状的短字符串，如 "(1, 768, 120)"。
std::string format_shape(const torch::Tensor& tensor);

// ============================================================================
// speaker_info（多说话人模型）
//
// 官方 train/process_ckpt.py::savee 在 .pth 里写 "speaker_info"：
//   speaker_info = [{"id": int, "name": str}, ...]     # normalize_speaker_info 过滤后
// 推理侧 infer/vc/modules.py::normalized_speaker_info / infer/cli.py::load_model_metadata
// 用它把说话人 ID 映射成名字；没有该字段时回退到 0..n_spk-1 的滑条。
// ============================================================================
struct SpeakerEntry {
    int64_t id = 0;
    std::string name;
};

/// 生成器说话人数：weight["emb_g.weight"] 的行数；缺失时退回 config[15]（spk_embed_dim）。
/// 都没有时返回 0。
int64_t speaker_count(const Checkpoint& checkpoint);

/// 解析并规范化 metadata["speaker_info"]（官方语义）：
///   - 逐项要求能取出 {"id": <int-like>, "name": <str-like>}；
///   - 过滤 id < 0 / id >= min(speaker_count, 110) / 空名字 / 重复 id；
///   - 按 id 升序返回。
/// 字段缺失或类型不符时返回空列表（官方同样静默跳过，不报错）。
std::vector<SpeakerEntry> parse_speaker_info(const Checkpoint& checkpoint, int64_t speaker_count);

}  // namespace rvc::io
