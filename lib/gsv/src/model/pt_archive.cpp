// ============================================================================
// gsv_cpp —— src/model/pt_archive.cpp
// ============================================================================
#include "model/pt_archive.hpp"

#include "core/utf8.hpp"
#include "rvc/io/checkpoint.hpp"

#include <ATen/core/ivalue.h>
#include <torch/csrc/jit/serialization/pickle.h>

#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gsv::model {
namespace {

// 整文件读入内存（只用于 probe / bundle 这种十几 MB 的数据归档）
std::vector<char> read_all_bytes(const std::filesystem::path& path) {
    std::ifstream stream;
    stream.open(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("无法打开文件: " + utf8::to_utf8(path));
    }
    const std::streamoff size = stream.tellg();
    if (size < 0) {
        throw std::runtime_error("无法获取文件大小: " + utf8::to_utf8(path));
    }
    stream.seekg(0, std::ios::beg);
    std::vector<char> bytes(static_cast<std::size_t>(size));
    if (!bytes.empty()) {
        stream.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (!stream) {
            throw std::runtime_error("读取文件失败: " + utf8::to_utf8(path));
        }
    }
    return bytes;
}

}  // namespace

PtArchive PtArchive::open(const std::filesystem::path& path) {
    PtArchive result;
    result.path_ = path;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        throw std::runtime_error("找不到 .pt 文件: " + utf8::to_utf8(path));
    }

    const std::vector<char> bytes = read_all_bytes(path);
    c10::IValue root;
    try {
        root = torch::jit::pickle_load(bytes);
    } catch (const std::exception& error) {
        // torch.save retains Dynamo dimension annotations attached to a Tensor.
        // The JIT unpickler cannot read these Python-only attributes.
        auto parsed = rvc::io::load_checkpoint_value(path);
        if (!parsed || !parsed->is_dict())
            throw std::runtime_error("反序列化张量字典失败 " + utf8::to_utf8(path) + ": " + error.what());
        c10::Dict<c10::IValue,c10::IValue> tensors(c10::AnyType::get(), c10::AnyType::get());
        for (const auto& [key,value] : parsed->as_dict()) {
            if (!key.is_string() || (!value.is_tensor() && !value.is_int())) throw;
            tensors.insert(key.as_string(), value.is_tensor() ? c10::IValue(value.as_tensor()) : c10::IValue(value.as_int()));
        }
        root = std::move(tensors);
    }
    if (!root.isGenericDict()) {
        throw std::runtime_error("张量字典的顶层对象不是 dict: " + utf8::to_utf8(path));
    }
    result.dict_ = root.toGenericDict();
    result.keys_.reserve(result.dict_.size());
    for (const auto& entry : result.dict_) {
        const c10::IValue& key = entry.key();
        if (key.isString()) {
            result.keys_.push_back(key.toStringRef());
        }
    }
    return result;
}

bool PtArchive::has(std::string_view key) const {
    return dict_.contains(c10::IValue(std::string(key)));
}

const c10::IValue* PtArchive::find_value(std::string_view key) const {
    const auto iterator = dict_.find(c10::IValue(std::string(key)));
    if (iterator == dict_.end()) {
        return nullptr;
    }
    return &iterator->value();
}

torch::Tensor PtArchive::read_tensor(std::string_view key) {
    const c10::IValue* value = find_value(key);
    if (value == nullptr) {
        throw std::runtime_error("字典 " + utf8::to_utf8(path_) + " 缺少键 '" + std::string(key) + "'");
    }
    if (!value->isTensor()) {
        throw std::runtime_error("键 '" + std::string(key) + "' 不是张量");
    }
    return value->toTensor().to(torch::kCPU).contiguous();
}

std::optional<torch::Tensor> PtArchive::try_read_tensor(std::string_view key) {
    if (!has(key)) {
        return std::nullopt;
    }
    return read_tensor(key);
}

std::optional<std::int64_t> PtArchive::try_read_int(std::string_view key) {
    const c10::IValue* value = find_value(key);
    if (value == nullptr) {
        return std::nullopt;
    }
    if (value->isInt()) {
        return value->toInt();
    }
    if (value->isTensor()) {
        const torch::Tensor tensor = value->toTensor();
        if (tensor.numel() != 1) {
            throw std::runtime_error("键 '" + std::string(key) + "' 期望标量，实际元素数 " +
                                     std::to_string(tensor.numel()));
        }
        return tensor.to(torch::kCPU).to(torch::kLong).item<std::int64_t>();
    }
    throw std::runtime_error("键 '" + std::string(key) + "' 既不是 int 也不是张量");
}

std::int64_t PtArchive::read_int(std::string_view key) {
    const std::optional<std::int64_t> value = try_read_int(key);
    if (!value.has_value()) {
        throw std::runtime_error("字典 " + utf8::to_utf8(path_) + " 缺少键 '" + std::string(key) + "'");
    }
    return *value;
}

}  // namespace gsv::model
