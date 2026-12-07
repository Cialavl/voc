#include "rvc/train/npy.hpp"

#include "rvc/core/utf8_path.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace rvc::train {
namespace {

constexpr char kMagic[6] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};
constexpr uint8_t kMaxSupportedRank = 2;

/// 从 ASCII 头里取出单引号包围的字符串值：key='value' 或 "key": "value"，找不到返回空。
std::string header_string(const std::string& header, const std::string& key) {
    const std::string pattern = "'" + key + "':";
    const auto start = header.find(pattern);
    if (start == std::string::npos) {
        return {};
    }
    auto position = start + pattern.size();
    while (position < header.size() && (header[position] == ' ' || header[position] == '\t')) {
        ++position;
    }
    if (position >= header.size() || header[position] != '\'') {
        return {};
    }
    const auto value_begin = ++position;
    const auto value_end = header.find('\'', value_begin);
    if (value_end == std::string::npos) {
        return {};
    }
    return header.substr(value_begin, value_end - value_begin);
}

/// 解析 "'shape': (3, 5)" / "(4,)"；返回维度列表（1D/2D）。
std::expected<std::vector<int64_t>, std::string> header_shape(const std::string& header) {
    const std::string pattern = "'shape':";
    const auto start = header.find(pattern);
    if (start == std::string::npos) {
        return std::unexpected("npy 头缺少 shape");
    }
    const auto open = header.find('(', start + pattern.size());
    const auto close = header.find(')', open == std::string::npos ? start : open);
    if (open == std::string::npos || close == std::string::npos || close < open) {
        return std::unexpected("npy 头 shape 格式非法");
    }
    std::string digits = header.substr(open + 1, close - open - 1);
    std::vector<int64_t> shape;
    std::string token;
    for (const char character : digits) {
        if (character == ',') {
            if (token.find_first_not_of(" \t") != std::string::npos) {
                try {
                    shape.push_back(std::stoll(token));
                } catch (const std::exception&) {
                    return std::unexpected("npy 头 shape 维度不是整数");
                }
            }
            token.clear();
        } else {
            token.push_back(character);
        }
    }
    if (token.find_first_not_of(" \t") != std::string::npos) {
        try {
            shape.push_back(std::stoll(token));
        } catch (const std::exception&) {
            return std::unexpected("npy 头 shape 维度不是整数");
        }
    }
    if (shape.empty() || shape.size() > kMaxSupportedRank) {
        return std::unexpected("npy 只支持 1D/2D 数组");
    }
    for (const int64_t dimension : shape) {
        if (dimension < 0) {
            return std::unexpected("npy shape 含负维度");
        }
    }
    return shape;
}

/// '<f4' / '|i1' 之类 descr → (torch dtype, 元素字节数, 是否浮点)。
struct NpyDtype {
    torch::ScalarType type = torch::kFloat32;
    size_t item_size = 4;
    bool is_float = true;
};

std::expected<NpyDtype, std::string> parse_descr(const std::string& descr) {
    if (descr.empty()) {
        return std::unexpected("npy 头缺少 descr");
    }
    if (descr[0] == '>') {
        return std::unexpected("npy 大端字节序不支持（官方 np.save 为小端）");
    }
    const std::string code = descr.size() >= 2 ? descr.substr(1) : std::string{};
    if (code == "f4") return NpyDtype{torch::kFloat32, 4, true};
    if (code == "f8") return NpyDtype{torch::kFloat32, 8, true};
    if (code == "i8") return NpyDtype{torch::kInt64, 8, false};
    if (code == "i4") return NpyDtype{torch::kInt64, 4, false};
    if (code == "i2") return NpyDtype{torch::kInt64, 2, false};
    if (code == "i1" || code == "u1") return NpyDtype{torch::kInt64, 1, false};
    return std::unexpected("npy dtype 不支持：" + descr);
}

std::expected<NpyDtype, std::string> dtype_for_tensor(const torch::Tensor& tensor) {
    if (tensor.scalar_type() == torch::kFloat32) {
        return NpyDtype{torch::kFloat32, 4, true};
    }
    if (tensor.scalar_type() == torch::kFloat64) {
        return NpyDtype{torch::kFloat32, 8, true};
    }
    if (tensor.scalar_type() == torch::kInt64 || tensor.scalar_type() == torch::kInt32 ||
        tensor.scalar_type() == torch::kInt16) {
        return NpyDtype{torch::kInt64, 8, false};
    }
    return std::unexpected("npy 写不支持该 dtype（只支持 float32/float64/int64/int32/int16）");
}

std::string shape_text(const std::vector<int64_t>& shape) {
    std::string text = "(";
    for (size_t index = 0; index < shape.size(); ++index) {
        if (index != 0) {
            text += ", ";
        }
        text += std::to_string(shape[index]);
    }
    if (shape.size() == 1) {
        text += ",";
    }
    text += ")";
    return text;
}

/// numpy.lib.format 头：descr/fortran_order/shape + 64 字节对齐空格 + '\n'。
std::string make_header(const std::string& descr, const std::string& shape) {
    std::string header = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + shape + ", }";
    // preamble = magic(6) + version(2) + header_len(2) + header 需为 64 的倍数。
    const size_t preamble_without_padding = 10 + header.size() + 1;  // +1 = 结尾换行
    const size_t padding = (64 - (preamble_without_padding % 64)) % 64;
    header.append(padding, ' ');
    header.push_back('\n');
    return header;
}

}  // namespace

std::expected<torch::Tensor, std::string> read_npy(const std::string& path) {
    try {
        std::ifstream stream(rvc::core::utf8_path(path), std::ios::binary);
        if (!stream) {
            return std::unexpected("无法打开 npy 文件：" + path);
        }
        char magic[6]{};
        stream.read(magic, sizeof(magic));
        if (!stream || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
            return std::unexpected("不是 numpy .npy 文件（magic 不匹配）：" + path);
        }
        uint8_t major = 0;
        uint8_t minor = 0;
        stream.read(reinterpret_cast<char*>(&major), 1);
        stream.read(reinterpret_cast<char*>(&minor), 1);
        if (!stream || major < 1 || major > 3) {
            return std::unexpected("npy 版本不支持：" + path);
        }
        uint32_t header_length = 0;
        if (major == 1) {
            uint8_t length16[2]{};
            stream.read(reinterpret_cast<char*>(length16), 2);
            if (!stream) {
                return std::unexpected("npy 头长度读取失败：" + path);
            }
            header_length = static_cast<uint32_t>(length16[0]) |
                            (static_cast<uint32_t>(length16[1]) << 8U);
        } else {
            uint8_t length32[4]{};
            stream.read(reinterpret_cast<char*>(length32), 4);
            if (!stream) {
                return std::unexpected("npy 头长度读取失败：" + path);
            }
            header_length = static_cast<uint32_t>(length32[0]) |
                            (static_cast<uint32_t>(length32[1]) << 8U) |
                            (static_cast<uint32_t>(length32[2]) << 16U) |
                            (static_cast<uint32_t>(length32[3]) << 24U);
        }
        if (header_length == 0 || header_length > (1U << 20)) {
            return std::unexpected("npy 头长度非法：" + path);
        }
        std::string header(header_length, '\0');
        stream.read(header.data(), static_cast<std::streamsize>(header_length));
        if (!stream) {
            return std::unexpected("npy 头读取失败：" + path);
        }
        const std::string descr = header_string(header, "descr");
        auto dtype = parse_descr(descr);
        if (!dtype) {
            return std::unexpected(dtype.error() + "：" + path);
        }
        const std::string fortran = header_string(header, "fortran_order");
        if (fortran == "True") {
            return std::unexpected("npy 为 Fortran order，不支持（官方 np.save 默认 C order）：" + path);
        }
        auto shape = header_shape(header);
        if (!shape) {
            return std::unexpected(shape.error() + "：" + path);
        }
        const int64_t elements = shape->size() == 1 ? (*shape)[0] : (*shape)[0] * (*shape)[1];
        if (elements < 0 || elements > (int64_t{1} << 30)) {
            return std::unexpected("npy 元素数过多：" + path);
        }
        const auto options = torch::TensorOptions()
                                 .dtype(dtype->is_float ? torch::kFloat32 : torch::kInt64)
                                 .device(torch::kCPU);
        auto tensor = torch::zeros(*shape, options);
        if (elements > 0) {
            // 分块读取并转换：float64→float32、int32/int16/int8→int64（官方产物都能无歧义转换）。
            std::vector<uint8_t> buffer(static_cast<size_t>(elements) * dtype->item_size);
            stream.read(reinterpret_cast<char*>(buffer.data()),
                        static_cast<std::streamsize>(buffer.size()));
            if (!stream) {
                return std::unexpected("npy 数据截断：" + path);
            }
            if (dtype->type == torch::kFloat32 && dtype->is_float) {
                std::vector<float> values(static_cast<size_t>(elements));
                if (dtype->item_size == 4) {
                    std::memcpy(values.data(), buffer.data(), values.size() * sizeof(float));
                } else {
                    for (size_t index = 0; index < values.size(); ++index) {
                        double value = 0.0;
                        std::memcpy(&value, buffer.data() + index * sizeof(double), sizeof(double));
                        values[index] = static_cast<float>(value);
                    }
                }
                std::memcpy(tensor.data_ptr<float>(), values.data(), values.size() * sizeof(float));
            } else {
                std::vector<int64_t> values(static_cast<size_t>(elements));
                for (size_t index = 0; index < values.size(); ++index) {
                    const uint8_t* source = buffer.data() + index * dtype->item_size;
                    switch (dtype->item_size) {
                        case 8: {
                            std::memcpy(&values[index], source, sizeof(int64_t));
                            break;
                        }
                        case 4: {
                            int32_t value = 0;
                            std::memcpy(&value, source, sizeof(int32_t));
                            values[index] = value;
                            break;
                        }
                        case 2: {
                            int16_t value = 0;
                            std::memcpy(&value, source, sizeof(int16_t));
                            values[index] = value;
                            break;
                        }
                        default: {
                            int8_t value = 0;
                            std::memcpy(&value, source, sizeof(int8_t));
                            values[index] = value;
                            break;
                        }
                    }
                }
                std::memcpy(tensor.data_ptr<int64_t>(), values.data(),
                            values.size() * sizeof(int64_t));
            }
        }
        return tensor;
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"读取 npy 失败（"} + path + "）：" + error.what());
    }
}

std::expected<void, std::string> write_npy(const std::string& path, const torch::Tensor& tensor) {
    try {
        if (!tensor.defined()) {
            return std::unexpected("write_npy: 张量未定义");
        }
        if (tensor.dim() < 1 || tensor.dim() > static_cast<int64_t>(kMaxSupportedRank)) {
            return std::unexpected("write_npy: 只支持 1D/2D 张量");
        }
        auto dtype = dtype_for_tensor(tensor);
        if (!dtype) {
            return std::unexpected(dtype.error());
        }
        const auto cpu = tensor.detach().to(torch::kCPU).contiguous();
        const std::vector<int64_t> shape(cpu.sizes().begin(), cpu.sizes().end());
        const std::string descr = dtype->is_float ? "<f4" : "<i8";
        const std::string header = make_header(descr, shape_text(shape));
        if (header.size() > 0xFFFFU) {
            return std::unexpected("write_npy: 头过大");
        }
        const auto target = rvc::core::utf8_path(path);
        if (!target.parent_path().empty()) {
            std::error_code error;
            std::filesystem::create_directories(target.parent_path(), error);
        }
        std::ofstream stream(target, std::ios::binary | std::ios::trunc);
        if (!stream) {
            return std::unexpected("无法写入 npy 文件：" + path);
        }
        stream.write(kMagic, sizeof(kMagic));
        const uint8_t version[2] = {1, 0};
        stream.write(reinterpret_cast<const char*>(version), 2);
        const auto length = static_cast<uint16_t>(header.size());
        const uint8_t length_bytes[2] = {static_cast<uint8_t>(length & 0xFFU),
                                         static_cast<uint8_t>((length >> 8U) & 0xFFU)};
        stream.write(reinterpret_cast<const char*>(length_bytes), 2);
        stream.write(header.data(), static_cast<std::streamsize>(header.size()));
        const int64_t elements = cpu.numel();
        if (dtype->is_float) {
            const auto values = cpu.to(torch::kFloat32).contiguous();
            stream.write(static_cast<const char*>(values.data_ptr()),
                         static_cast<std::streamsize>(elements * 4));
        } else {
            const auto values = cpu.to(torch::kInt64).contiguous();
            stream.write(static_cast<const char*>(values.data_ptr()),
                         static_cast<std::streamsize>(elements * 8));
        }
        stream.close();
        if (!stream) {
            return std::unexpected("写入 npy 数据失败：" + path);
        }
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"写 npy 失败（"} + path + "）：" + error.what());
    }
}

}  // namespace rvc::train
