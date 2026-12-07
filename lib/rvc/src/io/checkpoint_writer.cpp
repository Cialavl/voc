#include "rvc/io/checkpoint_writer.hpp"

#include <caffe2/serialize/inline_container.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace rvc::io {
namespace {

// ============================================================================
// pickle 编码（protocol 2，无 memo；结构与 torch.save 输出一致）
// ============================================================================

class PickleWriter {
 public:
    void uint8(uint8_t value) { data_.push_back(static_cast<char>(value)); }
    void byte(char value) { data_.push_back(value); }

    void binint(int64_t value) {
        if (value >= 0 && value <= 0xFF) {
            byte('K');
            uint8(static_cast<uint8_t>(value));
        } else if (value >= 0 && value <= 0xFFFF) {
            byte('M');
            uint8(static_cast<uint8_t>(value & 0xFF));
            uint8(static_cast<uint8_t>((value >> 8) & 0xFF));
        } else if (value >= -2147483648LL && value <= 2147483647LL) {
            byte('J');
            const int32_t v = static_cast<int32_t>(value);
            for (int i = 0; i < 4; ++i) uint8(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
        } else {
            // LONG1：int64 小端
            byte(0x8A);
            uint8(8);
            for (int i = 0; i < 8; ++i) uint8(static_cast<uint8_t>((value >> (8 * i)) & 0xFF));
        }
    }

    void binfloat(double value) {
        byte('G');
        uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        for (int i = 7; i >= 0; --i) uint8(static_cast<uint8_t>((bits >> (8 * i)) & 0xFF));
    }

    void binunicode(const std::string& value) {
        byte('X');
        const uint32_t size = static_cast<uint32_t>(value.size());
        for (int i = 0; i < 4; ++i) uint8(static_cast<uint8_t>((size >> (8 * i)) & 0xFF));
        data_.append(value);
    }

    /// BINBYTES（'B'）：任意字节串（Python bytes），避免非法 UTF-8 文本。
    void binbytes(const std::string& value) {
        byte('B');
        const uint32_t size = static_cast<uint32_t>(value.size());
        for (int i = 0; i < 4; ++i) uint8(static_cast<uint8_t>((size >> (8 * i)) & 0xFF));
        data_.append(value);
    }

    void global(const std::string& module, const std::string& name) {
        byte('c');
        data_.append(module);
        byte('\n');
        data_.append(name);
        byte('\n');
    }

    void mark() { byte('('); }
    void tuple() { byte('t'); }
    void empty_tuple() { byte(')'); }
    void empty_dict() { byte('}'); }
    void empty_list() { byte(']'); }
    void appends() { byte('e'); }
    void setitems() { byte('u'); }
    void reduce() { byte('R'); }
    void newfalse() { byte(0x89); }
    void binpersid() { byte('Q'); }
    void proto2() {
        byte(0x80);
        uint8(2);
    }
    void stop() { byte('.'); }

    const std::string& data() const { return data_; }

 private:
    std::string data_;
};

const char* storage_class_name(c10::ScalarType type) {
    switch (type) {
    case c10::kFloat: return "FloatStorage";
    case c10::kHalf: return "HalfStorage";
    case c10::kDouble: return "DoubleStorage";
    case c10::kLong: return "LongStorage";
    case c10::kInt: return "IntStorage";
    case c10::kShort: return "ShortStorage";
    case c10::kChar: return "CharStorage";
    case c10::kByte: return "ByteStorage";
    case c10::kBool: return "BoolStorage";
    case c10::kBFloat16: return "BFloat16Storage";
    default: throw std::runtime_error("checkpoint writer: unsupported dtype");
    }
}

void write_tuple(PickleWriter& out, const std::vector<int64_t>& values) {
    out.mark();
    for (const int64_t value : values) out.binint(value);
    out.tuple();
}

// persistent id：('storage', <StorageClass>, key, 'cpu', numel)
void write_storage_persistent_id(PickleWriter& out, const std::string& storage_class,
                                 const std::string& key, int64_t numel) {
    out.mark();
    out.binunicode("storage");
    out.global("torch", storage_class);
    out.binunicode(key);
    out.binunicode("cpu");
    out.binint(numel);
    out.tuple();
    out.binpersid();
}

/// 通用 Value 序列化：Tensor 可出现在任意嵌套层级（storage 记录收集到 storages，
/// 最后按 key 写进 zip 的 data/<key>）。字典保持插入顺序（Python 读取后插入顺序一致）。
class ValueSerializer {
 public:
    explicit ValueSerializer(caffe2::serialize::PyTorchStreamWriter& writer) : writer_(writer) {}

    void write(const Value& value) {
        switch (value.kind()) {
        case Value::Kind::Null:
            out_.byte('N');
            return;
        case Value::Kind::Bool:
            out_.byte(value.as_bool() ? static_cast<char>(0x88) : static_cast<char>(0x89));
            return;
        case Value::Kind::Int:
            out_.binint(value.as_int());
            return;
        case Value::Kind::Double:
            out_.binfloat(value.as_double());
            return;
        case Value::Kind::String:
            out_.binunicode(value.as_string());
            return;
        case Value::Kind::Bytes:
            out_.binbytes(value.as_bytes());
            return;
        case Value::Kind::Path:
            out_.global("pathlib", "Path");
            out_.mark();
            out_.binunicode(value.as_path());
            out_.tuple();
            out_.reduce();
            return;
        case Value::Kind::List:
        case Value::Kind::Tuple: {
            // 统一按 list 写出（Python 侧是可迭代/可索引对象；torch.save 的 tuple 与 list
            // 在 load 后语义等价，训练检查点里的 betas 等按 list 读入仍可 load_state_dict）。
            const auto& items = value.as_sequence();
            out_.empty_list();
            if (!items.empty()) {
                out_.mark();
                for (const auto& item : items) write(item);
                out_.appends();
            }
            return;
        }
        case Value::Kind::Dict: {
            const auto& items = value.as_dict();
            out_.empty_dict();
            if (!items.empty()) {
                out_.mark();
                for (const auto& [key, item] : items) {
                    write(key);
                    write(item);
                }
                out_.setitems();
            }
            return;
        }
        case Value::Kind::Tensor:
            write_tensor(value.as_tensor());
            return;
        case Value::Kind::Global:
            out_.global(value.global_module(), value.global_name());
            return;
        }
        throw std::runtime_error("checkpoint writer: unsupported value");
    }

    void finish_and_write() {
        out_.stop();
        for (const auto& [key, tensor] : storages_) {
            const auto bytes = static_cast<size_t>(tensor.numel()) *
                               static_cast<size_t>(tensor.element_size());
            writer_.writeRecord("data/" + key, tensor.data_ptr(),
                                static_cast<std::streamsize>(bytes));
        }
        const std::string& pickle = out_.data();
        writer_.writeRecord("data.pkl", pickle.data(), pickle.size());
        writer_.writeRecord("byteorder", "little", 6);
        writer_.writeEndOfFile();
    }

    void proto2() { out_.proto2(); }

 private:
    void write_tensor(const torch::Tensor& tensor) {
        // 统一 detach + CPU + contiguous；zip 里的 storage 记录与设备无关。
        torch::Tensor cpu = tensor.detach().to(torch::kCPU).contiguous();
        const std::string key = std::to_string(storages_.size());
        storages_.push_back({key, cpu});

        out_.global("torch._utils", "_rebuild_tensor_v2");
        out_.mark();
        write_storage_persistent_id(out_, storage_class_name(cpu.scalar_type()), key,
                                    cpu.numel());
        out_.binint(0);   // storage_offset
        write_tuple(out_, cpu.sizes().vec());
        write_tuple(out_, cpu.strides().vec());
        out_.newfalse();
        out_.global("collections", "OrderedDict");
        out_.empty_tuple();
        out_.reduce();
        out_.tuple();
        out_.reduce();
    }

    caffe2::serialize::PyTorchStreamWriter& writer_;
    PickleWriter out_;
    std::vector<std::pair<std::string, torch::Tensor>> storages_;
};

Value dict_value(std::vector<std::pair<std::string, Value>> items) {
    std::vector<std::pair<Value, Value>> entries;
    entries.reserve(items.size());
    for (auto& [key, value] : items) {
        entries.emplace_back(Value::string(std::move(key)), std::move(value));
    }
    return Value::dict(std::move(entries));
}

}  // namespace

void write_value_checkpoint(std::ostream& stream, const Value& root) {
    caffe2::serialize::PyTorchStreamWriter writer([&stream](const void* data, size_t size) {
        if (data) stream.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
        else stream.seekp(static_cast<std::streamoff>(size), std::ios::cur);
        return stream ? size : 0;
    });
    ValueSerializer serializer(writer);
    serializer.proto2();
    serializer.write(root);
    serializer.finish_and_write();
}

std::expected<void, std::string> save_value_checkpoint(const std::filesystem::path& path,
                                                       const Value& root) {
    try {
        std::ofstream file(path, std::ios::binary);
        if (!file) return std::unexpected("unable to open output checkpoint");
        write_value_checkpoint(file,root);
        file.close();
        if (!file) {
            return std::unexpected("unable to finish output checkpoint");
        }
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(std::string("save value checkpoint failed: ") + error.what());
    }
}

std::expected<void, std::string> save_checkpoint(const std::filesystem::path& path,
                                                 const WritableCheckpoint& checkpoint) {
    try {
        std::vector<std::string> names;
        names.reserve(checkpoint.weight.size());
        for (const auto& [name, _] : checkpoint.weight) names.push_back(name);
        std::sort(names.begin(), names.end());

        std::vector<std::pair<Value, Value>> weight_items;
        weight_items.reserve(names.size());
        for (const std::string& name : names) {
            weight_items.emplace_back(Value::string(name),
                                      Value::tensor(checkpoint.weight.at(name)));
        }

        Value sr_value = Value::integer(checkpoint.sr);
        if (checkpoint.sr_override.has_value()) {
            if (!checkpoint.sr_override->is_int() && !checkpoint.sr_override->is_string()) {
                return std::unexpected("save checkpoint failed: sr_override 必须是 int 或 str");
            }
            sr_value = *checkpoint.sr_override;
        }
        std::vector<std::pair<std::string, Value>> fields = {
            {"weight", Value::dict(std::move(weight_items))},
            {"config", Value::list(checkpoint.config)},
            {"info", Value::string(checkpoint.info)},
            {"sr", std::move(sr_value)},
            {"f0", Value::integer(checkpoint.f0)},
            {"version", Value::string(checkpoint.version)},
        };
        if (checkpoint.speaker_info.has_value()) {
            if (!checkpoint.speaker_info->is_sequence()) {
                return std::unexpected("save checkpoint failed: speaker_info 必须是 list");
            }
            fields.emplace_back("speaker_info", *checkpoint.speaker_info);
        }
        const Value root = dict_value(std::move(fields));
        return save_value_checkpoint(path, root);
    } catch (const std::exception& error) {
        return std::unexpected(std::string("save checkpoint failed: ") + error.what());
    }
}

}  // namespace rvc::io
