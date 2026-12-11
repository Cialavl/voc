export module rvc.index.binary_reader;
import std;

export namespace rvc::index::detail {

/// 顺序读取 faiss 序列化文件的小端 reader。
///
/// faiss 的 IOWriter 直接写宿主字节序的标量、vector 只写元素个数 + 原始
/// 元素（不写元素大小、不做对齐/填充）；faiss 实际支持的平台都是小端，
/// 因此 .index 布局就是“小端、无对齐、无填充”。所有越界都会变成显式错误，
/// 不会产生 UB；一旦出错后续读取返回 0/空，调用方检查 ok() 即可。
class LittleEndianReader {
 public:
    LittleEndianReader(std::vector<std::uint8_t> bytes, std::string source);

    bool ok() const { return error_.empty(); }
    const std::string& error() const { return error_; }
    const std::string& source() const { return source_; }

    std::size_t offset() const { return offset_; }
    std::size_t size() const { return bytes_.size(); }
    std::size_t remaining() const { return bytes_.size() - offset_; }

    std::uint8_t read_u8();
    std::int32_t read_i32();
    std::int64_t read_i64();
    float read_f32();
    /// 读 4 字节 fourcc：返回 4 个原始字节（可能含不可打印字符）。
    std::string read_fourcc();
    /// 读 count 个字节的只读视图；越界时置错误并返回空视图。
    std::span<const std::uint8_t> read_bytes(std::size_t count);
    /// 读 vector 的元素个数（8 字节小端 std::size_t），并校验剩余字节至少能容纳
    /// count * element_size，避免拿损坏的计数去分配巨大内存。
    std::size_t read_count(std::string_view what, std::size_t element_size);
    void skip(std::size_t count);

 private:
    void fail(std::string message);
    std::span<const std::uint8_t> take(std::size_t count);

    std::vector<std::uint8_t> bytes_;
    std::string source_;
    std::size_t offset_ = 0;
    std::string error_;
};

/// fourcc 的可打印形式：不可打印字节替换成 '?'，便于错误信息。
std::string printable_fourcc(std::string_view fourcc);

}  // namespace rvc::index::detail
