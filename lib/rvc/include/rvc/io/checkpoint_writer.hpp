#pragma once

#include "rvc/io/checkpoint.hpp"

#include <filesystem>
#include <expected>
#include <iosfwd>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace rvc::io {

/// 可直接写出的 RVC 检查点（savee 格式，Python torch.save 兼容）。
struct WritableCheckpoint {
    std::unordered_map<std::string, torch::Tensor> weight;
    std::vector<Value> config;
    std::string info;
    std::string version = "v2";
    int64_t sr = 48000;
    int64_t f0 = 1;
    /// 可选 sr 覆盖值：官方 merge/extract_small_model 把 UI 的 "48k"/"40k"/"32k" 字符串
    /// 原样写进 sr 字段（官方 savee/trainer 写 int）；需要逐字段对齐官方模型工具时设置。
    /// nullopt = 写整数 sr（savee 规范）。
    std::optional<Value> sr_override;
    /// 可选 speaker_info（官方 savee 顶层字段：list[dict{"id": int, "name": str}]）。
    /// nullopt = 不写该键（单说话人/旧行为）；有值时写在 version 之后（官方字段顺序）。
    std::optional<Value> speaker_info;
};

/// 写 zip + pickle（torch.save 格式）：
///   <stem>/data.pkl、<stem>/byteorder、<stem>/data/<key>
/// 与 io::load_checkpoint 读取的格式一致；Python torch.load 也能直接读。
/// 张量以 CPU contiguous 存储；写失败返回错误字符串。
std::expected<void, std::string> save_checkpoint(const std::filesystem::path& path,
                                                 const WritableCheckpoint& checkpoint);

/// 写任意 torch.save 兼容的嵌套结构（dict/list/tuple/标量/Tensor，Tensor 可出现在任意层级）。
///
/// 用于官方训练检查点格式（{model, iteration, optimizer, learning_rate}，Python torch.load 可读、
/// Python AdamW.load_state_dict 可用）。Tensor 统一 detach 到 CPU contiguous 后写入
/// data/<key>；dict 插入顺序即 pickle 输出顺序（Python 读取后仍是 dict）。
std::expected<void, std::string> save_value_checkpoint(const std::filesystem::path& path,
                                                       const Value& root);
void write_value_checkpoint(std::ostream& stream, const Value& root);

}  // namespace rvc::io
