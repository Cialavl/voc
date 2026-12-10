// ============================================================================
// gsv_cpp —— src/model/pt_archive.hpp
//
// 读取 Python 侧 torch.save(dict) 落盘的「张量字典」.pt（probe/*.pt、bundle_ref.pt）。
//
// 重要（实测结论，与直觉不同）：
//   * torch::serialize::InputArchive::load_from(path) 内部就是 torch::jit::load(path)，
//     它只认「TorchScript 模块归档」（要求 zip 内有 model.json / constants.pkl），
//     读 torch.save(dict) 会报 "PytorchStreamReader failed locating file constants.pkl"。
//   * 正确入口是 torch::jit::pickle_load(bytes)：它内部用 PyTorchStreamReader 读
//     zip 里的 data.pkl + data/N（张量存储），格式与 Python torch.save 完全一致，
//     反序列化出来的顶层对象是 GenericDict，键为字符串、值为 Tensor / int。
//
// 因此这里：整文件读入内存 -> torch::jit::pickle_load -> 按 key 取 IValue。
// 只用在小文件（probe 1~3 MB、bundle 十几 MB），模型 .pt 仍走 jit::load。
// ============================================================================
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace gsv::model {

class PtArchive {
public:
    // 打开并反序列化整个字典
    static PtArchive open(const std::filesystem::path& path);

    PtArchive() = default;

    [[nodiscard]] const std::vector<std::string>& keys() const { return keys_; }
    [[nodiscard]] bool has(std::string_view key) const;

    // 必存在：缺失时抛 std::runtime_error（信息里带 key 名与文件路径）
    torch::Tensor read_tensor(std::string_view key);
    std::optional<torch::Tensor> try_read_tensor(std::string_view key);

    // 整数：兼容「int64 标量张量」与「Python int」两种 pickle 形态
    std::int64_t read_int(std::string_view key);
    std::optional<std::int64_t> try_read_int(std::string_view key);

private:
    const c10::IValue* find_value(std::string_view key) const;

    // 注意：Dict<IValue,IValue> 不能用默认构造（会触发 static_assert），
    // 必须用 AnyType 显式构造出 GenericDict，与 Python dict 反序列化后的形态一致。
    c10::Dict<c10::IValue, c10::IValue> dict_{c10::AnyType::get(), c10::AnyType::get()};
    std::vector<std::string> keys_;
    std::filesystem::path path_;
};

}  // namespace gsv::model
