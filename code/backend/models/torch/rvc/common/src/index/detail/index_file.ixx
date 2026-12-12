export module rvc.index.file;
import std;

export namespace rvc::index::detail {

/// faiss IndexIVFFlat（Flat code、METRIC_L2）文件的解码结果。
///
/// codes / ids 已按倒排表的物理顺序拼接：第 list 个表的条目位于
/// [list_begin[list], list_begin[list + 1])。load 之后文件字节即可释放。
struct IvfFlatData {
    std::int64_t dimension = 0;
    std::int64_t ntotal = 0;
    std::int64_t nlist = 0;
    std::int64_t nprobe = 0;
    std::vector<float> quantizer;      // [nlist, dimension]
    std::vector<float> codes;          // [ntotal, dimension]
    std::vector<std::int64_t> ids;          // [ntotal]
    std::vector<std::int64_t> list_begin;   // [nlist + 1]，倒排表在 codes/ids 里的起始下标
};

/// 读取并校验 .index 文件；失败返回带路径/偏移的错误字符串。
std::expected<IvfFlatData, std::string> read_ivf_flat(const std::filesystem::path& path);

}  // namespace rvc::index::detail
