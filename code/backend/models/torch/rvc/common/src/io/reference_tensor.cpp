module;
#include <torch/types.h>

#include <boost/json.hpp>

#include <cstring>

module rvc.io;
import std;

extern "C++" {
namespace rvc::io {
namespace {

std::vector<char> read_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("cannot open " + path.string());
    }
    const auto size = static_cast<size_t>(stream.tellg());
    stream.seekg(0);
    std::vector<char> bytes(size);
    if (size > 0) {
        stream.read(bytes.data(), static_cast<std::streamsize>(size));
    }
    return bytes;
}

torch::Tensor make_tensor(const std::filesystem::path& bin_path,
                          const std::vector<int64_t>& shape,
                          const std::string& dtype) {
    torch::ScalarType scalar_type = torch::kFloat32;
    if (dtype == "float32") {
        scalar_type = torch::kFloat32;
    } else if (dtype == "int64") {
        scalar_type = torch::kInt64;
    } else if (dtype == "int32") {
        scalar_type = torch::kInt32;
    } else {
        throw std::runtime_error("unsupported reference dtype: " + dtype);
    }
    const auto bytes = read_file(bin_path);
    int64_t numel = 1;
    for (const auto element : shape) {
        numel *= element;
    }
    const auto expected_bytes = static_cast<size_t>(numel) * torch::elementSize(scalar_type);
    if (bytes.size() != expected_bytes) {
        throw std::runtime_error("size mismatch for " + bin_path.string() + ": got " +
                                 std::to_string(bytes.size()) + ", expected " +
                                 std::to_string(expected_bytes));
    }
    auto tensor = torch::empty(shape, torch::TensorOptions().dtype(scalar_type).device(torch::kCPU));
    if (!bytes.empty()) {
        std::memcpy(tensor.data_ptr(), bytes.data(), bytes.size());
    }
    return tensor;
}

}  // namespace

bool ReferenceSet::contains(std::string_view name) const {
    return tensors.find(std::string{name}) != tensors.end();
}

const torch::Tensor& ReferenceSet::at(std::string_view name) const {
    const auto it = tensors.find(std::string{name});
    if (it == tensors.end()) {
        throw std::runtime_error("reference tensor not found: " + std::string{name});
    }
    return it->second;
}

std::expected<ReferenceSet, std::string> load_reference_set(const std::filesystem::path& dir) {
    try {
        ReferenceSet result;
        result.dir = dir;
        const auto manifest_path = dir / "manifest.json";
        std::ifstream stream(manifest_path, std::ios::binary);
        if (!stream) {
            return std::unexpected("cannot open " + manifest_path.string());
        }
        std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
        const auto manifest = boost::json::parse(text).as_object();
        for (const auto& [name, info_value] : manifest) {
            const auto& info = info_value.as_object();
            std::vector<int64_t> shape;
            for (const auto& dim : info.at("shape").as_array()) {
                shape.push_back(dim.to_number<int64_t>());
            }
            const std::string dtype(info.at("dtype").as_string());
            const auto bin_path = dir / (std::string{name} + ".bin");
            result.tensors.emplace(std::string{name}, make_tensor(bin_path, shape, dtype));
        }
        return result;
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"failed to load reference set: "} + error.what());
    }
}

}  // namespace rvc::io
} // extern "C++"
