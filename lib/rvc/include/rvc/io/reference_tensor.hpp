#pragma once

#include <torch/torch.h>

#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>

namespace rvc::io {

/// Python 参考导出的张量集合（rvc_cpp/out/ref）。
///
/// 目录里是 manifest.json + 每个张量一个裸 little-endian .bin，
/// 由 tools/ref/dump_reference.py 生成。
struct ReferenceSet {
    std::filesystem::path dir;
    std::unordered_map<std::string, torch::Tensor> tensors;

    bool contains(std::string_view name) const;
    /// 找不到时报错（返回空张量会让测试静默通过，必须显式失败）。
    const torch::Tensor& at(std::string_view name) const;
};

std::expected<ReferenceSet, std::string> load_reference_set(const std::filesystem::path& dir);

}  // namespace rvc::io
