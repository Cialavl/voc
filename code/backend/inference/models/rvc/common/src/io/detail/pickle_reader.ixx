module;
#include <torch/types.h>

export module rvc.io.detail.pickle_reader;
import std;
export import rvc.io;

export extern "C++" {

namespace rvc::io::detail {

/// 把 pickle 持久化 id 里的 storage 记录读成 1-D CPU 张量。
/// 参数：storage 类名（如 "FloatStorage"）、storage key、元素个数、设备标签。
using StorageLoader = std::function<torch::Tensor(const std::string& storage_class,
                                                  const std::string& key,
                                                  std::int64_t numel,
                                                  const std::string& location)>;

/// torch.save zip 里 data.pkl 的最小 pickle 解释器。
///
/// 支持 protocol 0/2/4 中 PyTorch 实际会写出的 opcode：
/// 基础标量、str/bytes、list/tuple/dict、GLOBAL/REDUCE/BUILD、memo，
/// 以及 torch 的持久化 storage（BINPERSID）、_rebuild_tensor_v2 / _rebuild_parameter。
class PickleReader {
 public:
    PickleReader(std::span<const std::uint8_t> data, StorageLoader loader);
    PickleReader(std::istream& input, std::size_t length, StorageLoader loader);

    /// 解出根对象（torch.save 的 dict）。
    Value load();
    std::size_t consumed() const { return pos_; }

 private:
    void ensure(std::size_t bytes) const;
    void read_into(void* destination, std::size_t length);
    std::int64_t read_long(std::size_t length);
    std::uint8_t read_u8();
    std::uint16_t read_u16();
    std::uint32_t read_u32();
    std::uint64_t read_u64();
    double read_double_be();
    std::string read_bytes(std::size_t length);
    std::string read_line();

    Value pop();
    void push(Value value);

    Value reduce(Value callable, Value args);
    void persistent_load(const Value& spec);

    static std::vector<std::int64_t> int_vector(const Value& value);

    std::span<const std::uint8_t> data_;
    std::istream* input_ = nullptr;
    std::size_t length_;
    StorageLoader loader_;
    std::size_t pos_ = 0;
    std::vector<Value> stack_;
    std::vector<std::size_t> marks_;
    std::vector<Value> memo_;
};

}  // namespace rvc::io::detail

}
