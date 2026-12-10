#include "rvc/io/checkpoint.hpp"

#include "io/detail/pickle_reader.hpp"

#include <caffe2/serialize/inline_container.h>
#include <caffe2/serialize/istream_adapter.h>

#include <array>
#include <cstring>
#include <format>
#include <fstream>
#include <memory>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace rvc::io {
namespace {

c10::ScalarType storage_scalar_type(const std::string& class_name) {
    static const std::unordered_map<std::string, c10::ScalarType> mapping = {
        {"DoubleStorage", c10::kDouble},     {"FloatStorage", c10::kFloat},
        {"HalfStorage", c10::kHalf},         {"LongStorage", c10::kLong},
        {"IntStorage", c10::kInt},           {"ShortStorage", c10::kShort},
        {"CharStorage", c10::kChar},         {"ByteStorage", c10::kByte},
        {"BoolStorage", c10::kBool},         {"BFloat16Storage", c10::kBFloat16},
        {"ComplexFloatStorage", c10::kComplexFloat},
        {"ComplexDoubleStorage", c10::kComplexDouble},
    };
    const auto it = mapping.find(class_name);
    if (it == mapping.end()) {
        throw std::runtime_error("unsupported torch storage type: " + class_name);
    }
    return it->second;
}

std::vector<char> read_record(caffe2::serialize::PyTorchStreamReader& reader, const std::string& name) {
    auto [data, size] = reader.getRecord(name);
    std::vector<char> out(size);
    if (size > 0) {
        std::memcpy(out.data(), data.get(), size);
    }
    return out;
}

class ZipPrefixAdapter final : public caffe2::serialize::ReadAdapterInterface {
public:
    explicit ZipPrefixAdapter(std::istream& input) : stream_(&input) {}
    size_t size() const override { return stream_.size(); }
    size_t read(uint64_t position, void* buffer, size_t count, const char* what) const override {
        const auto size = stream_.read(position, buffer, count, what);
        constexpr std::array prefix{'P', 'K'};
        auto* bytes = static_cast<char*>(buffer);
        for (size_t i = 0; i < size && position + i < prefix.size(); ++i) {
            bytes[i] = prefix[position + i];
        }
        return size;
    }
private:
    caffe2::serialize::IStreamAdapter stream_;
};

}  // namespace

std::string format_shape(const torch::Tensor& tensor) {
    std::string out = "(";
    const auto& sizes = tensor.sizes();
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (i) out += ", ";
        out += std::to_string(sizes[i]);
    }
    out += ")";
    return out;
}

// The pre-ZIP torch.save stream stores a pickle of tensor views followed by the
// named raw storages. Fill their tensors in place so shared views retain aliasing.
static Value load_legacy_value(std::ifstream& file) {
    constexpr uint8_t header[]{0x80,2,0x8a,10,0x6c,0xfc,0x9c,0x46,0xf9,0x20,0x6a,0xa8,0x50,0x19,0x2e,
                               0x80,2,0x4d,0xe9,3,0x2e};
    std::array<uint8_t, sizeof(header)> prefix;
    if (!file.read(reinterpret_cast<char*>(prefix.data()), prefix.size()))
        throw std::runtime_error("truncated legacy torch header");
    if (std::memcmp(header, prefix.data(), sizeof(header))) throw std::runtime_error("unknown legacy torch format");
    const auto payload_start = file.tellg();
    file.seekg(0, std::ios::end);
    const auto length = file.tellg() - payload_start;
    if (length <= 0) throw std::runtime_error("empty legacy torch payload");
    file.seekg(payload_start);
    size_t remaining = static_cast<size_t>(length);
    std::unordered_map<std::string, torch::Tensor> storages;
    size_t available = remaining;
    const detail::StorageLoader load_storage = [&](const std::string& type, const std::string& key,
                                                  int64_t count, const std::string&) {
        const auto dtype = storage_scalar_type(type);
        const auto item_size = c10::elementSize(dtype);
        if (auto found = storages.find(key); found != storages.end()) {
            if (found->second.numel() != count || found->second.scalar_type() != dtype)
                throw std::runtime_error("conflicting legacy storage metadata");
            return found->second;
        }
        if (count < 0 || static_cast<uint64_t>(count) > available / item_size)
            throw std::runtime_error("invalid legacy storage size");
        available -= count * item_size;
        auto tensor = torch::empty({count}, torch::TensorOptions().dtype(dtype).device(torch::kCPU));
        storages.emplace(key, tensor);
        return tensor;
    };
    auto next_pickle = [&] {
        detail::PickleReader reader(file, remaining, load_storage);
        auto value = reader.load();
        remaining -= reader.consumed();
        return value;
    };
    const auto metadata = next_pickle();
    const auto* little = metadata.find("little_endian");
    if (!little || !little->is_bool() || !little->as_bool()) throw std::runtime_error("unsupported legacy byte order");
    auto root = next_pickle();
    const auto keys = next_pickle();
    for (const auto& key : keys.as_sequence()) {
        const auto it = storages.find(key.as_string());
        if (it == storages.end() || remaining < sizeof(int64_t))
            throw std::runtime_error("invalid legacy storage record");
        int64_t count{};
        if (!file.read(reinterpret_cast<char*>(&count), sizeof(count))) throw std::runtime_error("short storage header");
        remaining -= sizeof(count);
        const auto size = it->second.nbytes();
        if (count != it->second.numel() || size > remaining) throw std::runtime_error("truncated legacy storage");
        if (size && !file.read(static_cast<char*>(it->second.data_ptr()), static_cast<std::streamsize>(size)))
            throw std::runtime_error("short legacy storage read");
        remaining -= size;
        storages.erase(it);
    }
    if (!storages.empty() || remaining) throw std::runtime_error("legacy storage table length mismatch");
    return root;
}

static std::expected<Value, std::string> load_value(
    const std::filesystem::path& path, std::string_view marker) {
    try {
        std::ifstream file(path, std::ios::binary);
        if (!file) {
            return std::unexpected("unable to open checkpoint");
        }
        std::unique_ptr<caffe2::serialize::PyTorchStreamReader> reader;
        if (marker.empty()) {
            if (file.peek() == 0x80) return load_legacy_value(file);
            reader = std::make_unique<caffe2::serialize::PyTorchStreamReader>(&file);
        } else {
            std::array<char, 2> header{};
            if (marker.size() != header.size() || !file.read(header.data(), header.size()) ||
                std::string_view(header.data(), header.size()) != marker) {
                return std::unexpected("unexpected checkpoint marker");
            }
            file.seekg(0);
            reader = std::make_unique<caffe2::serialize::PyTorchStreamReader>(
                std::make_shared<ZipPrefixAdapter>(file));
        }

        // 只接受小端文件（Windows/PyTorch 导出的均为小端）。
        if (reader->hasRecord("byteorder")) {
            const auto order = read_record(*reader, "byteorder");
            const std::string text(order.begin(), order.end());
            if (text != "little") {
                return std::unexpected("unsupported byteorder: " + text);
            }
        }

        const auto pickle_bytes = read_record(*reader, "data.pkl");
        const auto pickle_data = std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(pickle_bytes.data()), pickle_bytes.size());

        auto* reader_ptr = reader.get();
        detail::StorageLoader storage_loader =
            [reader_ptr](const std::string& storage_class, const std::string& key, int64_t numel,
                         const std::string& location) -> torch::Tensor {
            // torch.save 总是把 storage 以 CPU 字节写入 zip，location 只是原始设备标记
            // （例如 "cuda:0"），这里忽略它，统一读成 CPU 张量。
            (void)location;
            const auto dtype = storage_scalar_type(storage_class);
            auto [data, nbytes] = reader_ptr->getRecord("data/" + key);
            const auto item_size = static_cast<int64_t>(c10::elementSize(dtype));
            if (static_cast<int64_t>(nbytes) < numel * item_size) {
                throw std::runtime_error("storage record is too small: data/" + key);
            }
            auto owner = std::make_shared<at::DataPtr>(std::move(data));
            return torch::from_blob(
                owner->get(), {numel},
                [owner](void*) mutable { owner.reset(); },
                torch::TensorOptions().dtype(dtype).device(torch::kCPU));
        };

        detail::PickleReader unpickler(pickle_data, std::move(storage_loader));
        return unpickler.load();
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"failed to load checkpoint: "} + error.what());
    }
}

std::expected<Value, std::string> load_checkpoint_value(const std::filesystem::path& path) {
    return load_value(path, {});
}

std::expected<Value, std::string> load_checkpoint_value_with_zip_prefix(
    const std::filesystem::path& path, std::string_view marker) {
    if (marker.size() != 2) return std::unexpected("checkpoint marker must have two bytes");
    return load_value(path, marker);
}

std::expected<Checkpoint, std::string> load_checkpoint(const std::filesystem::path& path) {
    auto loaded = load_checkpoint_value(path);
    if (!loaded) {
        return std::unexpected(loaded.error());
    }
    try {
        const Value& root = *loaded;
        if (!root.is_dict()) {
            return std::unexpected("checkpoint root is not a dict");
        }

        Checkpoint result;
        result.path = path;
        for (const auto& [key_value, value] : root.as_dict()) {
            if (!key_value.is_string()) {
                return std::unexpected("checkpoint dict has a non-string key");
            }
            const std::string& key = key_value.as_string();
            result.top_level_keys.push_back(key);
            if (key == "weight") {
                if (!value.is_dict()) {
                    return std::unexpected("'weight' is not a dict");
                }
                for (const auto& [name_value, tensor_value] : value.as_dict()) {
                    if (!name_value.is_string() || !tensor_value.is_tensor()) {
                        return std::unexpected("unexpected entry inside 'weight'");
                    }
                    result.weight.emplace(name_value.as_string(), tensor_value.as_tensor());
                }
            } else if (key == "config") {
                if (!value.is_sequence()) {
                    return std::unexpected("'config' is not a list");
                }
                result.config = value.as_sequence();
            } else {
                result.metadata.emplace(key, value);
            }
        }
        return result;
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"failed to load checkpoint: "} + error.what());
    }
}

// ============================================================================
// speaker_info（官方 savee / normalized_speaker_info 的语义）
// ============================================================================
namespace {

/// Python int(item["id"]) 的等价：接受 int / float / 数字字符串；其他类型返回 nullopt。
std::optional<int64_t> speaker_id_from_value(const Value& value) {
    if (value.is_int()) {
        return value.as_int();
    }
    if (value.is_double()) {
        return static_cast<int64_t>(value.as_double());
    }
    if (value.is_string()) {
        try {
            return static_cast<int64_t>(std::stoll(value.as_string()));
        } catch (...) {
            return std::nullopt;
        }
    }
    return std::nullopt;
}

/// Python str(item["name"]) 的等价：字符串直接用；int/float 转成十进制文本；其他类型跳过。
std::optional<std::string> speaker_name_from_value(const Value& value) {
    if (value.is_string()) {
        return value.as_string();
    }
    if (value.is_int()) {
        return std::to_string(value.as_int());
    }
    if (value.is_double()) {
        char buffer[64];
        std::snprintf(buffer, sizeof(buffer), "%.17g", value.as_double());
        return std::string(buffer);
    }
    return std::nullopt;
}

}  // namespace

int64_t speaker_count(const Checkpoint& checkpoint) {
    const auto weight = checkpoint.weight.find("emb_g.weight");
    if (weight != checkpoint.weight.end() && weight->second.dim() >= 1) {
        return weight->second.size(0);
    }
    // 官方 savee 的 config[15] 是 spk_embed_dim（无 emb_g 时兜底；例如底模 checkpoint）。
    if (checkpoint.config.size() > 15 && checkpoint.config[15].is_int()) {
        return checkpoint.config[15].as_int();
    }
    return 0;
}

std::vector<SpeakerEntry> parse_speaker_info(const Checkpoint& checkpoint, int64_t speaker_count) {
    std::vector<SpeakerEntry> result;
    const auto it = checkpoint.metadata.find("speaker_info");
    if (it == checkpoint.metadata.end() || !it->second.is_sequence()) {
        return result;
    }
    const int64_t max_speakers = speaker_count > 0 ? std::min<int64_t>(speaker_count, 110) : 110;
    std::vector<int64_t> seen;
    for (const Value& item : it->second.as_sequence()) {
        if (!item.is_dict()) {
            continue;
        }
        const Value* id_value = item.find("id");
        const Value* name_value = item.find("name");
        if (id_value == nullptr || name_value == nullptr) {
            continue;
        }
        const auto id = speaker_id_from_value(*id_value);
        const auto name = speaker_name_from_value(*name_value);
        if (!id.has_value() || !name.has_value()) {
            continue;
        }
        if (*id < 0 || *id >= max_speakers || name->empty()) {
            continue;
        }
        if (std::find(seen.begin(), seen.end(), *id) != seen.end()) {
            continue;
        }
        seen.push_back(*id);
        result.push_back(SpeakerEntry{*id, *name});
    }
    std::sort(result.begin(), result.end(),
              [](const SpeakerEntry& lhs, const SpeakerEntry& rhs) { return lhs.id < rhs.id; });
    return result;
}

}  // namespace rvc::io
