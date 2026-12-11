module;
// faiss 1.16 .index 文件（IndexIVFFlat,Flat / METRIC_L2）解析。
//
// 布局来自 faiss 源码 faiss/impl/index_write.cpp + index_read.cpp（v1.16.0），
// 并用 rvc_cpp/out/ref/index/test.index 与手工构造的变体逐字节核对过：
//
//   fourcc "IwFl"                         IndexIVFFlat
//   index header: int32 d, int64 ntotal,
//                 int64 dummy(1<<20), int64 dummy(1<<20),
//                 uint8 is_trained, int32 metric_type,
//                 [float metric_arg 当 metric_type > 1]
//   int64 nlist, int64 nprobe
//   quantizer:  fourcc "IxF2"             IndexFlatL2
//               index header（同上）
//               int64 float_count           WRITEXBVECTOR：float 个数
//               float_count * float32       [quantizer.ntotal, d]
//   direct_map: uint8 type, int64 array_count, int64 array[array_count],
//               若 type == Hashtable(2)：int64 map_count, (int64,int64)[map_count]
//   invlists:   fourcc "ilar"             ArrayInvertedLists
//               int64 nlist, int64 code_size
//               uint32 list_type: "full" -> int64 count(=nlist), int64 sizes[nlist]
//                                 "sprs" -> int64 count(偶数), (int64 list_no, int64 n)
//               然后按 list 下标升序、只对非空表写：
//                 uint8 codes[n * code_size]（紧跟）
//                 int64 ids[n]
//
// 注意：faiss 写文件时没有版本号/对齐/填充，字段按上面顺序紧密排列。

#include <cstddef>
#include <cstring>

module rvc.index.file;
import std;
import rvc.index.binary_reader;

namespace rvc::index::detail {
namespace {

using namespace std::string_view_literals;

constexpr std::string_view kIvfFlatFourcc = "IwFl"sv;
constexpr std::string_view kFlatL2Fourcc = "IxF2"sv;
constexpr std::string_view kArrayInvertedListsFourcc = "ilar"sv;
constexpr std::string_view kFullListMarker = "full"sv;
constexpr std::string_view kSparseListMarker = "sprs"sv;

constexpr std::int32_t kMetricL2 = 1;
constexpr std::uint8_t kDirectMapNone = 0;
constexpr std::uint8_t kDirectMapArray = 1;
constexpr std::uint8_t kDirectMapHashtable = 2;

std::expected<std::vector<std::uint8_t>, std::string> read_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        return std::unexpected("cannot open " + path.string());
    }
    const std::streampos end = stream.tellg();
    if (end < 0) {
        return std::unexpected("cannot determine size of " + path.string());
    }
    const auto size = static_cast<std::uint64_t>(end);
    if (size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        return std::unexpected(path.string() + ": file too large");
    }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    stream.seekg(0);
    if (!bytes.empty()) {
        stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    if (!stream) {
        return std::unexpected("failed to read " + path.string());
    }
    return bytes;
}

std::unexpected<std::string> format_error(const std::filesystem::path& path, std::string message) {
    return std::unexpected(path.string() + ": " + std::move(message));
}

/// 解析并校验一个 faiss Index header（不含 fourcc），返回 d/ntotal/metric。
struct IndexHeader {
    std::int64_t dimension = 0;
    std::int64_t ntotal = 0;
    std::int64_t metric_type = 0;
    bool is_trained = false;
};

std::expected<IndexHeader, std::string> read_index_header(LittleEndianReader& reader,
                                                          const std::filesystem::path& path,
                                                          std::string_view what) {
    IndexHeader header;
    const std::int32_t dimension = reader.read_i32();
    header.ntotal = reader.read_i64();
    (void)reader.read_i64();  // dummy = 1 << 20（faiss 的兼容字段）
    (void)reader.read_i64();  // dummy = 1 << 20
    header.is_trained = reader.read_u8() != 0;
    header.metric_type = reader.read_i32();
    if (header.metric_type > 1) {
        (void)reader.read_f32();  // metric_arg，只有 metric_type > 1 才写
    }
    if (!reader.ok()) {
        return std::unexpected(reader.error());
    }
    if (dimension <= 0) {
        return format_error(path, std::format("{} has invalid dimension {}", what, dimension));
    }
    header.dimension = dimension;
    if (header.ntotal < 0) {
        return format_error(path, std::format("{} has negative ntotal {}", what, header.ntotal));
    }
    return header;
}

/// uint32 fourcc -> 可打印字符串。
std::string fourcc_text(std::string raw) { return printable_fourcc(raw); }

}  // namespace

std::expected<IvfFlatData, std::string> read_ivf_flat(const std::filesystem::path& path) {
    auto bytes = read_file(path);
    if (!bytes) {
        return std::unexpected(std::move(bytes.error()));
    }
    LittleEndianReader reader(std::move(*bytes), path.string());

    const std::string ivf_fourcc = reader.read_fourcc();
    if (!reader.ok()) {
        return std::unexpected(reader.error());
    }
    if (ivf_fourcc != kIvfFlatFourcc) {
        return format_error(
            path, std::format("not a faiss IndexIVFFlat file (fourcc '{}', expected '{}')",
                              fourcc_text(ivf_fourcc), kIvfFlatFourcc));
    }

    const auto ivf_header = read_index_header(reader, path, "IndexIVFFlat header");
    if (!ivf_header) {
        return std::unexpected(std::move(ivf_header.error()));
    }
    const std::int64_t dimension = ivf_header->dimension;
    const std::int64_t ntotal = ivf_header->ntotal;
    if (!ivf_header->is_trained) {
        return format_error(path, "index is not trained (is_trained = false)");
    }
    if (ivf_header->metric_type != kMetricL2) {
        return format_error(
            path, std::format("unsupported metric_type {} (only METRIC_L2 = {} is supported)",
                              ivf_header->metric_type, kMetricL2));
    }
    if (dimension > std::numeric_limits<std::int64_t>::max() / 4) {
        return format_error(path, "dimension too large");
    }
    const std::int64_t flat_code_size = dimension * 4;  // Flat code：d 个 float

    const std::int64_t nlist = reader.read_i64();
    const std::int64_t nprobe = reader.read_i64();
    if (!reader.ok()) {
        return std::unexpected(reader.error());
    }
    if (nlist <= 0) {
        return format_error(path, std::format("invalid nlist {}", nlist));
    }
    if (nprobe <= 0) {
        return format_error(path, std::format("invalid nprobe {}", nprobe));
    }
    // nlist 来自文件，后面要按它分配；file size 是它的天然上限（每个 list 至少
    // 8 字节 size/pair 记录），这里再给一个宽松的硬上限防止坏文件。
    constexpr std::int64_t kMaxNlist = std::int64_t{1} << 26;
    if (nlist > kMaxNlist) {
        return format_error(path, std::format("nlist {} is unreasonably large", nlist));
    }
    if (nlist > std::numeric_limits<std::int64_t>::max() / dimension) {
        return format_error(path, "nlist * dimension overflows int64");
    }

    // ---- quantizer（IndexFlatL2）----
    const std::string quantizer_fourcc = reader.read_fourcc();
    if (!reader.ok()) {
        return std::unexpected(reader.error());
    }
    if (quantizer_fourcc != kFlatL2Fourcc) {
        return format_error(
            path, std::format("unsupported quantizer fourcc '{}' (only IndexFlatL2 '{}' is supported)",
                              fourcc_text(quantizer_fourcc), kFlatL2Fourcc));
    }
    const auto quantizer_header = read_index_header(reader, path, "quantizer header");
    if (!quantizer_header) {
        return std::unexpected(std::move(quantizer_header.error()));
    }
    if (!quantizer_header->is_trained) {
        return format_error(path, "quantizer is not trained");
    }
    if (quantizer_header->metric_type != kMetricL2) {
        return format_error(path, "quantizer metric_type differs from index metric_type");
    }
    if (quantizer_header->dimension != dimension) {
        return format_error(path, std::format("quantizer dimension {} != index dimension {}",
                                              quantizer_header->dimension, dimension));
    }
    if (quantizer_header->ntotal != nlist) {
        return format_error(
            path, std::format("quantizer holds {} centroids but nlist is {}",
                              quantizer_header->ntotal, nlist));
    }
    // WRITEXBVECTOR：先写 float 个数（= quantizer.ntotal * d），再写原始 float。
    const std::int64_t quantizer_float_count = reader.read_i64();
    if (!reader.ok()) {
        return std::unexpected(reader.error());
    }
    if (quantizer_float_count != nlist * dimension) {
        return format_error(
            path, std::format("quantizer stores {} floats, expected nlist * d = {}", quantizer_float_count,
                              nlist * dimension));
    }
    const std::size_t quantizer_bytes = static_cast<std::size_t>(quantizer_float_count) * sizeof(float);
    const auto quantizer_span = reader.read_bytes(quantizer_bytes);
    if (!reader.ok()) {
        return std::unexpected(reader.error());
    }
    std::vector<float> quantizer(static_cast<std::size_t>(quantizer_float_count));
    std::memcpy(quantizer.data(), quantizer_span.data(), quantizer_bytes);

    // ---- direct map（读取时只需按格式跳过；重建/搜索都不需要它）----
    const std::uint8_t direct_map_type = reader.read_u8();
    if (!reader.ok()) {
        return std::unexpected(reader.error());
    }
    if (direct_map_type != kDirectMapNone && direct_map_type != kDirectMapArray &&
        direct_map_type != kDirectMapHashtable) {
        return format_error(path, std::format("unsupported direct_map type {}", direct_map_type));
    }
    const std::size_t direct_map_array_count = reader.read_count("direct_map array", sizeof(std::int64_t));
    if (!reader.ok()) {
        return std::unexpected(reader.error());
    }
    reader.skip(direct_map_array_count * sizeof(std::int64_t));
    if (!reader.ok()) {
        return std::unexpected(reader.error());
    }
    if (direct_map_type == kDirectMapHashtable) {
        const std::size_t direct_map_map_count = reader.read_count("direct_map hashtable", 2 * sizeof(std::int64_t));
        if (!reader.ok()) {
            return std::unexpected(reader.error());
        }
        reader.skip(direct_map_map_count * 2 * sizeof(std::int64_t));
        if (!reader.ok()) {
            return std::unexpected(reader.error());
        }
    }

    // ---- inverted lists（ArrayInvertedLists）----
    const std::string invlists_fourcc = reader.read_fourcc();
    if (!reader.ok()) {
        return std::unexpected(reader.error());
    }
    if (invlists_fourcc != kArrayInvertedListsFourcc) {
        return format_error(
            path, std::format("unsupported inverted lists '{}' (only ArrayInvertedLists '{}')",
                              fourcc_text(invlists_fourcc), kArrayInvertedListsFourcc));
    }
    const std::int64_t invlists_nlist = reader.read_i64();
    const std::int64_t invlists_code_size = reader.read_i64();
    if (!reader.ok()) {
        return std::unexpected(reader.error());
    }
    if (invlists_nlist != nlist) {
        return format_error(path, std::format("inverted lists nlist {} != index nlist {}",
                                              invlists_nlist, nlist));
    }
    if (invlists_code_size != flat_code_size) {
        return format_error(
            path, std::format("unsupported inverted list code_size {} (IndexIVFFlat needs d * 4 = {})",
                              invlists_code_size, flat_code_size));
    }

    std::vector<std::int64_t> sizes(static_cast<std::size_t>(nlist), 0);
    const std::string list_marker = reader.read_fourcc();
    if (!reader.ok()) {
        return std::unexpected(reader.error());
    }
    if (list_marker == kFullListMarker) {
        const std::size_t size_count = reader.read_count("inverted list sizes", sizeof(std::int64_t));
        if (!reader.ok()) {
            return std::unexpected(reader.error());
        }
        if (size_count != static_cast<std::size_t>(nlist)) {
            return format_error(path, std::format("'full' inverted lists has {} sizes, expected {}",
                                                  size_count, nlist));
        }
        for (std::size_t list = 0; list < size_count; ++list) {
            const std::int64_t size = reader.read_i64();
            if (!reader.ok()) {
                return std::unexpected(reader.error());
            }
            if (size < 0) {
                return format_error(path, std::format("inverted list {} has negative size {}", list, size));
            }
            sizes[list] = size;
        }
    } else if (list_marker == kSparseListMarker) {
        const std::size_t pair_count = reader.read_count("sparse inverted list pairs", sizeof(std::int64_t));
        if (!reader.ok()) {
            return std::unexpected(reader.error());
        }
        if (pair_count % 2 != 0) {
            return format_error(path, std::format("'sprs' inverted lists has odd pair count {}",
                                                  pair_count));
        }
        for (std::size_t pair = 0; pair < pair_count; pair += 2) {
            const std::int64_t list_no = reader.read_i64();
            const std::int64_t size = reader.read_i64();
            if (!reader.ok()) {
                return std::unexpected(reader.error());
            }
            if (list_no < 0 || list_no >= nlist) {
                return format_error(path, std::format("'sprs' inverted lists references list {} (nlist {})",
                                                      list_no, nlist));
            }
            if (size <= 0) {
                return format_error(path, std::format("'sprs' inverted list {} has invalid size {}",
                                                      list_no, size));
            }
            sizes[static_cast<std::size_t>(list_no)] = size;
        }
    } else {
        return format_error(path, std::format("unsupported inverted list marker '{}'",
                                              fourcc_text(list_marker)));
    }

    // ---- 逐表读取 codes + ids（faiss 只给非空表写数据，顺序即 list 下标顺序）----
    std::int64_t total_entries = 0;
    for (const std::int64_t size : sizes) {
        if (size > ntotal - total_entries) {
            return format_error(path, std::format("inverted lists contain more vectors than ntotal {}",
                                                  ntotal));
        }
        total_entries += size;
    }
    if (total_entries != ntotal) {
        return format_error(path, std::format("inverted lists hold {} vectors but header ntotal is {}",
                                              total_entries, ntotal));
    }
    if (total_entries > std::numeric_limits<std::int64_t>::max() / dimension) {
        return format_error(path, "index too large: ntotal * dimension overflows int64");
    }
    // 每个条目在文件里占 code_size + 8 字节；先按剩余字节做总量校验，
    // 既避免坏文件触发超大分配，也避免下面的乘法溢出。
    const std::uint64_t entry_stride =
        static_cast<std::uint64_t>(flat_code_size) + static_cast<std::uint64_t>(sizeof(std::int64_t));
    std::uint64_t required_bytes = 0;
    for (const std::int64_t size : sizes) {
        if (size <= 0) {
            continue;
        }
        const auto unsigned_size = static_cast<std::uint64_t>(size);
        if (unsigned_size > (std::numeric_limits<std::uint64_t>::max() - required_bytes) / entry_stride) {
            return format_error(path, "inverted lists too large");
        }
        required_bytes += unsigned_size * entry_stride;
    }
    if (required_bytes != static_cast<std::uint64_t>(reader.remaining())) {
        return format_error(
            path, std::format("inverted lists need {} bytes but {} bytes remain in file",
                              required_bytes, reader.remaining()));
    }

    IvfFlatData data;
    data.dimension = dimension;
    data.ntotal = ntotal;
    data.nlist = nlist;
    data.nprobe = nprobe;
    data.quantizer = std::move(quantizer);
    data.codes.resize(static_cast<std::size_t>(total_entries * dimension));
    data.ids.resize(static_cast<std::size_t>(total_entries));
    data.list_begin.resize(static_cast<std::size_t>(nlist) + 1);

    std::int64_t entry = 0;
    for (std::int64_t list = 0; list < nlist; ++list) {
        data.list_begin[static_cast<std::size_t>(list)] = entry;
        const std::int64_t size = sizes[static_cast<std::size_t>(list)];
        if (size > 0) {
            const std::size_t code_bytes = static_cast<std::size_t>(size * flat_code_size);
            const auto code_span = reader.read_bytes(code_bytes);
            if (!reader.ok()) {
                return std::unexpected(reader.error());
            }
            std::memcpy(data.codes.data() + entry * dimension, code_span.data(), code_bytes);
            const std::size_t id_bytes = static_cast<std::size_t>(size) * sizeof(std::int64_t);
            const auto id_span = reader.read_bytes(id_bytes);
            if (!reader.ok()) {
                return std::unexpected(reader.error());
            }
            std::memcpy(data.ids.data() + entry, id_span.data(), id_bytes);
        }
        entry += size;
    }
    data.list_begin[static_cast<std::size_t>(nlist)] = entry;

    if (reader.remaining() != 0) {
        return format_error(path, std::format("unexpected trailing {} bytes after inverted lists",
                                              reader.remaining()));
    }
    return data;
}

}  // namespace rvc::index::detail
