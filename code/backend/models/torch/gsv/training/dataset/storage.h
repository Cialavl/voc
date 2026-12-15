#pragma once
// Backend-private torch archive helpers for GSV feature TUs.
// Kept as a plain header (not a module interface): torch types stay inside the
// Torch training backend implementation. Callers needing the manifest API import
// voc.compute.gsv.manifest directly.
#include <torch/types.h>

#include <filesystem>
#include <optional>
#include <vector>

namespace gsv::train {
// ---- UTF-8 路径安全的 torch 存档（C++ torch::save 的 Python 兼容格式）----
torch::Tensor load_tensor_utf8(const std::filesystem::path& path);
std::optional<torch::Tensor> try_load_tensor_utf8(const std::filesystem::path& path);
void save_tensor_utf8(const torch::Tensor& tensor, const std::filesystem::path& path);
void save_tensor_list_utf8(const std::vector<torch::Tensor>& tensors, const std::filesystem::path& path);
std::vector<torch::Tensor> load_tensor_list_utf8(const std::filesystem::path& path);

// ---- 跨语言验证：C++ torch::save 的张量列表 -> Python 可读 raw 格式 ----
// 背景：libtorch 的 OutputArchive 在 zip 里固定写 constants.pkl + code/__torch__.py，
// Python torch.load 会把它误判成 TorchScript 存档，无法直接读。为了和官方 Python
// 实现逐元素对拍，这里把张量列表落成 <out>/tensors.bin（小端 raw）+ <out>/tensors.json
// （每项 name/shape/dtype/offset/bytes）。纯验证用途，不改训练产物 features.pt 的格式。
struct RawExportOptions {
    std::filesystem::path features;  // C++ torch::save 的张量列表 .pt
    std::filesystem::path out_dir;   // tensors.bin + tensors.json
};
int export_tensor_list_raw(const RawExportOptions& options);

}  // namespace gsv::train
