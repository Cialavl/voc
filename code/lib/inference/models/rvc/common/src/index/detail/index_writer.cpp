// faiss 1.16 IndexIVFFlat（Flat code、METRIC_L2）写入器。
//
// 写出的字节流与 rvc::index::FaissIndex::load（src/index/detail/index_file.cpp）
// 以及 Python faiss.read_index 完全兼容；布局逐字段对应 faiss 源码
// faiss/impl/index_write.cpp（v1.16.0）：
//
//   fourcc "IwFl"
//   index header: int32 d, int64 ntotal, int64 dummy(1<<20) x2,
//                 uint8 is_trained=1, int32 metric_type=1（L2）
//   int64 nlist, int64 nprobe
//   quantizer: "IxF2" + header(d, ntotal=nlist) + int64 float_count(nlist*d)
//              + float[nlist*d]
//   direct_map: uint8 type(0=NoMap / 1=Array), int64 array_count,
//               int64 array[array_count]（Array 时值 = list_no<<32 | offset）
//   invlists: "ilar", int64 nlist, int64 code_size(=d*4),
//             "full"  + int64 nlist + int64 sizes[nlist]
//          或 "sprs" + int64 pair_count + (int64 list_no, int64 size)[...]
//             然后按 list 升序、只对非空表：codes（n*d 个 float 原样）
//             紧跟 ids（n 个 int64 = 原始向量下标）
//
// 构建流程：确定性 k-means（种子随机初始化 + Lloyd；空簇把最远点重新分配）
// → 全部向量按最终 centroid 归入倒排表 → 原样写 codes（Flat、无残差、不归一化）。
//
// 本文件另外实现官方 train/train_index.py 的工作流（不改动 build_ivf_index 的
// 任何字节写入顺序）：
//   precluster_features  —— N > 200000 时的 MiniBatchKMeans 预聚类；
//   train_ivf            —— 只训练 + 写 trained_IVF*.index（ntotal=0）；
//   build_ivf_index_from_centroids —— 用已有 centroids 写 added_IVF*.index；
//   load_trained_centroids / save_features_npy —— 读 trained 索引 / 写 total_fea.npy。

#include "rvc/index/index_writer.hpp"

#include "index_file.hpp"
#include "l2_kernel.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace rvc::index {
namespace {

constexpr int32_t kMetricL2 = 1;
constexpr int64_t kDummy = int64_t{1} << 20;  // faiss write_index_header 的兼容字段
constexpr std::string_view kIvfFlatFourcc = "IwFl";
constexpr std::string_view kFlatL2Fourcc = "IxF2";
constexpr std::string_view kArrayInvertedListsFourcc = "ilar";
constexpr std::string_view kFullListMarker = "full";
constexpr std::string_view kSparseListMarker = "sprs";
constexpr uint8_t kDirectMapNone = 0;
constexpr uint8_t kDirectMapArray = 1;

void check_index_stop(const std::stop_token& stop) {
    if (stop.stop_requested()) throw std::runtime_error("索引构建已取消");
}

/// 校验/规整后的输入向量：[N, d] CPU float32 连续张量。
struct PreparedVectors {
    torch::Tensor tensor;
    const float* data = nullptr;
    int64_t count = 0;
    int64_t dimension = 0;
};

std::expected<PreparedVectors, std::string> prepare_vectors(const torch::Tensor& vectors, std::stop_token stop) {
    check_index_stop(stop);
    if (!vectors.defined()) {
        return std::unexpected("vectors tensor is undefined");
    }
    torch::Tensor prepared;
    try {
        prepared = vectors.detach();
        if (!prepared.is_cpu()) {
            prepared = prepared.to(torch::kCPU);
        }
        if (prepared.scalar_type() != at::kFloat) {
            prepared = prepared.to(torch::kFloat32);
        }
        prepared = prepared.contiguous();
    } catch (const std::exception& error) {
        return std::unexpected(std::format("failed to convert vectors to CPU float32: {}", error.what()));
    }
    if (prepared.dim() != 2) {
        return std::unexpected(
            std::format("vectors must be 2-D [N, d] float32, got {} dimension(s)", prepared.dim()));
    }
    const int64_t count = prepared.size(0);
    const int64_t dimension = prepared.size(1);
    if (count <= 0) {
        return std::unexpected("vectors is empty: N must be >= 1");
    }
    if (dimension <= 0) {
        return std::unexpected(std::format("vectors dimension d must be >= 1, got {}", dimension));
    }
    if (count > std::numeric_limits<int32_t>::max()) {
        return std::unexpected(std::format("too many vectors: {}", count));
    }
    if (dimension > std::numeric_limits<int32_t>::max()) {
        return std::unexpected(std::format("dimension too large: {}", dimension));
    }
    if (count > std::numeric_limits<int64_t>::max() / dimension) {
        return std::unexpected("vectors numel overflows int64");
    }
    const float* data = prepared.const_data_ptr<float>();
    const int64_t numel = count * dimension;
    for (int64_t index = 0; index < numel; ++index) {
        if ((index & 0xffff) == 0) check_index_stop(stop);
        if (!std::isfinite(data[index])) {
            return std::unexpected(std::format("vectors contain non-finite value at row {}, column {}",
                                               index / dimension, index % dimension));
        }
    }
    PreparedVectors result;
    result.tensor = std::move(prepared);
    result.data = result.tensor.const_data_ptr<float>();
    result.count = count;
    result.dimension = dimension;
    return result;
}

// ---------------------------------------------------------------------------
// 小端顺序写文件（faiss 的 IOWriter 就是写宿主字节序；faiss 只支持小端平台，
// 这里显式按小端写，x86-64 上直接批量 memcpy）。
// ---------------------------------------------------------------------------
class IndexFileWriter {
 public:
    IndexFileWriter(const std::filesystem::path& path, std::stop_token stop)
        : stream_(path, std::ios::binary | std::ios::trunc), stop_(stop) {
        if (!stream_) {
            fail("cannot open temporary index for writing");
        }
    }

    bool ok() const { return !failed_; }
    const std::string& error() const { return error_; }

    void write_bytes(const void* data, size_t size) {
        if (failed_ || size == 0) {
            return;
        }
        constexpr size_t block_size = 1 << 20;
        const auto* bytes = static_cast<const char*>(data);
        while (size != 0) {
            check_index_stop(stop_);
            const auto block = std::min(size, block_size);
            stream_.write(bytes, static_cast<std::streamsize>(block));
            if (!stream_) {
                fail("write failed (disk full?)");
                return;
            }
            bytes += block;
            size -= block;
        }
    }

    void write_u8(uint8_t value) { write_bytes(&value, sizeof(value)); }

    void write_u16(uint16_t value) {
        const uint8_t bytes[2] = {static_cast<uint8_t>(value), static_cast<uint8_t>(value >> 8)};
        write_bytes(bytes, sizeof(bytes));
    }

    void write_i32(int32_t value) {
        const auto bits = static_cast<uint32_t>(value);
        const uint8_t bytes[4] = {static_cast<uint8_t>(bits), static_cast<uint8_t>(bits >> 8),
                                  static_cast<uint8_t>(bits >> 16), static_cast<uint8_t>(bits >> 24)};
        write_bytes(bytes, sizeof(bytes));
    }

    void write_i64(int64_t value) {
        const auto bits = static_cast<uint64_t>(value);
        uint8_t bytes[8];
        for (int shift = 0; shift < 64; shift += 8) {
            bytes[shift / 8] = static_cast<uint8_t>(bits >> shift);
        }
        write_bytes(bytes, sizeof(bytes));
    }

    void write_f32(float value) { write_i32(std::bit_cast<int32_t>(value)); }

    void write_fourcc(std::string_view fourcc) {
        if (fourcc.size() != 4) {
            fail("fourcc must be 4 bytes");
            return;
        }
        write_bytes(fourcc.data(), fourcc.size());
    }

    void write_floats(const float* values, size_t count) {
        static_assert(sizeof(float) == 4);
        if constexpr (std::endian::native == std::endian::little) {
            write_bytes(values, count * sizeof(float));
        } else {
            for (size_t index = 0; index < count; ++index) {
                write_f32(values[index]);
            }
        }
    }

    void write_i64_values(const int64_t* values, size_t count) {
        static_assert(sizeof(int64_t) == 8);
        if constexpr (std::endian::native == std::endian::little) {
            write_bytes(values, count * sizeof(int64_t));
        } else {
            for (size_t index = 0; index < count; ++index) {
                write_i64(values[index]);
            }
        }
    }

    bool close() {
        if (!failed_) {
            stream_.flush();
            stream_.close();
            if (!stream_) {
                fail("flush/close failed");
            }
        }
        return !failed_;
    }

 private:
    void fail(std::string message) {
        if (!failed_) {
            failed_ = true;
            error_ = std::move(message);
        }
    }

    std::ofstream stream_;
    bool failed_ = false;
    std::string error_;
    std::stop_token stop_;
};

class PendingIndexFile {
public:
    explicit PendingIndexFile(const std::filesystem::path& out) : path(out) {
        path += std::format(".tmp.{}.{}", std::chrono::steady_clock::now().time_since_epoch().count(),
                            std::random_device{}());
    }

    ~PendingIndexFile() {
        std::error_code ignored;
        if (!path.empty()) std::filesystem::remove(path, ignored);
    }

    std::expected<void, std::string> publish(IndexFileWriter& writer, const std::filesystem::path& out,
                                             std::stop_token stop) {
        if (!writer.close()) return std::unexpected(writer.error());
        check_index_stop(stop);
        std::error_code error;
        std::filesystem::rename(path, out, error);
        if (error) return std::unexpected("cannot publish index: " + error.message());
        path.clear();
        return {};
    }

    std::filesystem::path path;
};

// ---------------------------------------------------------------------------
// k-means（确定性）
// ---------------------------------------------------------------------------
struct TrainRows {
    std::vector<int64_t> storage;  // max_vectors 抽样时的行下标
    const int64_t* indices = nullptr;  // nullptr 表示 0..count-1
    int64_t count = 0;

    int64_t row(int64_t index) const { return indices == nullptr ? index : indices[index]; }
};

/// max_vectors > 0 时按等步长抽样；0 时用全部行。
TrainRows select_training_rows(int64_t count, int max_vectors) {
    TrainRows rows;
    rows.count = count;
    if (max_vectors <= 0 || static_cast<int64_t>(max_vectors) >= count) {
        return rows;
    }
    const int64_t wanted = max_vectors;
    rows.storage.resize(static_cast<size_t>(wanted));
    for (int64_t index = 0; index < wanted; ++index) {
        rows.storage[static_cast<size_t>(index)] = (index * count) / wanted;
    }
    rows.indices = rows.storage.data();
    rows.count = wanted;
    return rows;
}

struct KmeansOutcome {
    std::vector<float> centroids;      // [nlist, d]
    std::vector<int64_t> assignment;   // [n]（全部向量的最终归属）
    std::vector<float> min_distance;   // [n]（到归属 centroid 的平方 L2）
};

/// 只回调 BuildLog（不打印）；precluster 没有 IvfBuildOptions.verbose 开关。
void report_stage(const BuildLog& log, std::string_view stage, int done, int total, float loss) {
    if (log) {
        log(done, total, loss, std::string(stage));
    }
}

void report_progress(const BuildLog& log,
                     const IvfBuildOptions& options,
                     std::string_view stage,
                     int done,
                     int total,
                     float loss) {
    report_stage(log, stage, done, total, loss);
    if (options.verbose) {
        std::printf("[index_writer] %-7s %d/%d loss=%.6g\n", std::string(stage).c_str(), done, total,
                    static_cast<double>(loss));
    }
}

/// 随机挑 nlist 个互不相同的训练行作为初始 centroid；partial Fisher-Yates 保证确定性。
void initialize_centroids(const float* data,
                          int64_t dimension,
                          const TrainRows& rows,
                          int64_t nlist,
                          std::mt19937_64& rng,
                          std::vector<float>& centroids) {
    std::vector<int64_t> pool(static_cast<size_t>(rows.count));
    std::iota(pool.begin(), pool.end(), int64_t{0});
    for (int64_t cluster = 0; cluster < nlist; ++cluster) {
        const auto remaining = static_cast<uint64_t>(rows.count - cluster);
        const auto pick = static_cast<int64_t>(rng() % remaining);
        std::swap(pool[static_cast<size_t>(cluster)], pool[static_cast<size_t>(cluster + pick)]);
        const int64_t source = rows.row(pool[static_cast<size_t>(cluster)]);
        std::memcpy(centroids.data() + cluster * dimension, data + source * dimension,
                    static_cast<size_t>(dimension) * sizeof(float));
    }
}

/// 给 rows 里的每行找最近的 centroid（距离用与 reader 一致的 L2 内核）。
void assign_rows(const float* data,
                 int64_t dimension,
                 const TrainRows& rows,
                 const std::vector<float>& centroids,
                 int64_t nlist,
                 std::vector<int64_t>& assignment,
                 std::vector<float>& min_distance,
                 std::stop_token stop) {
    assignment.resize(static_cast<size_t>(rows.count));
    min_distance.resize(static_cast<size_t>(rows.count));
    const float* centroids_data = centroids.data();
    for (int64_t index = 0; index < rows.count; ++index) {
        check_index_stop(stop);
        const float* point = data + rows.row(index) * dimension;
        float best_distance = std::numeric_limits<float>::infinity();
        int64_t best_cluster = 0;
        for (int64_t cluster = 0; cluster < nlist; ++cluster) {
            const float distance =
                detail::l2_squared(point, centroids_data + cluster * dimension, dimension);
            if (distance < best_distance) {
                best_distance = distance;
                best_cluster = cluster;
            }
        }
        assignment[static_cast<size_t>(index)] = best_cluster;
        min_distance[static_cast<size_t>(index)] = best_distance;
    }
}

double mean_distance(const std::vector<float>& min_distance) {
    if (min_distance.empty()) {
        return 0.0;
    }
    double sum = 0.0;
    for (const float distance : min_distance) {
        sum += static_cast<double>(distance);
    }
    return sum / static_cast<double>(min_distance.size());
}

/// 空簇处理：按“到所在 centroid 的距离降序、行号升序”挑最远点，
/// 从仍有 >=2 个点的簇里搬一个过去，保证不会把别的簇搬空。
/// 前提：行数 >= 簇数（build_ivf_index 已保证 N >= nlist）。
bool repair_empty_clusters(std::vector<int64_t>& assignment,
                           const std::vector<float>& min_distance,
                           int64_t nlist, std::stop_token stop) {
    check_index_stop(stop);
    const int64_t count = static_cast<int64_t>(assignment.size());
    std::vector<int64_t> counts(static_cast<size_t>(nlist), 0);
    for (const int64_t cluster : assignment) {
        ++counts[static_cast<size_t>(cluster)];
    }
    std::vector<int64_t> empty_clusters;
    for (int64_t cluster = 0; cluster < nlist; ++cluster) {
        if (counts[static_cast<size_t>(cluster)] == 0) {
            empty_clusters.push_back(cluster);
        }
    }
    if (empty_clusters.empty()) {
        return true;
    }
    if (count < nlist) {
        return false;  // 理论不可达：N >= nlist
    }
    std::vector<int64_t> order(static_cast<size_t>(count));
    std::iota(order.begin(), order.end(), int64_t{0});
    std::sort(order.begin(), order.end(), [&min_distance, stop](int64_t lhs, int64_t rhs) {
        check_index_stop(stop);
        if (min_distance[static_cast<size_t>(lhs)] != min_distance[static_cast<size_t>(rhs)]) {
            return min_distance[static_cast<size_t>(lhs)] > min_distance[static_cast<size_t>(rhs)];
        }
        return lhs < rhs;
    });
    std::vector<uint8_t> used(static_cast<size_t>(count), 0);
    for (const int64_t empty_cluster : empty_clusters) {
        check_index_stop(stop);
        bool repaired = false;
        for (const int64_t candidate : order) {
            const auto candidate_index = static_cast<size_t>(candidate);
            if (used[candidate_index] != 0) {
                continue;
            }
            const auto old_cluster = static_cast<size_t>(assignment[candidate_index]);
            if (counts[old_cluster] <= 1) {
                continue;  // 只从还有富余的簇里搬，避免制造新的空簇
            }
            --counts[old_cluster];
            ++counts[static_cast<size_t>(empty_cluster)];
            assignment[candidate_index] = empty_cluster;
            used[candidate_index] = 1;
            repaired = true;
            break;
        }
        if (!repaired) {
            return false;
        }
    }
    return true;
}

/// 用当前 assignment 重算 centroid（double 累加；空簇先修复）。
bool update_centroids(const float* data,
                      int64_t dimension,
                      const TrainRows& rows,
                      int64_t nlist,
                      std::vector<int64_t>& assignment,
                      const std::vector<float>& min_distance,
                      std::vector<float>& centroids, std::stop_token stop) {
    if (!repair_empty_clusters(assignment, min_distance, nlist, stop)) {
        return false;
    }
    std::vector<double> sums(static_cast<size_t>(nlist * dimension), 0.0);
    std::vector<int64_t> counts(static_cast<size_t>(nlist), 0);
    for (int64_t index = 0; index < rows.count; ++index) {
        if ((index & 0xff) == 0) check_index_stop(stop);
        const auto cluster = static_cast<size_t>(assignment[static_cast<size_t>(index)]);
        ++counts[cluster];
        const float* point = data + rows.row(index) * dimension;
        double* sum = sums.data() + cluster * static_cast<size_t>(dimension);
        for (int64_t axis = 0; axis < dimension; ++axis) {
            sum[axis] += static_cast<double>(point[axis]);
        }
    }
    for (int64_t cluster = 0; cluster < nlist; ++cluster) {
        check_index_stop(stop);
        const int64_t count = counts[static_cast<size_t>(cluster)];
        if (count == 0) {
            continue;  // 理论不可达（repair 后不会有空簇）
        }
        const double inverse = 1.0 / static_cast<double>(count);
        const double* sum = sums.data() + static_cast<size_t>(cluster * dimension);
        float* centroid = centroids.data() + cluster * dimension;
        for (int64_t axis = 0; axis < dimension; ++axis) {
            centroid[axis] = static_cast<float>(sum[axis] * inverse);
        }
    }
    return true;
}

/// final_assignment=false 时只训练 centroids（train_ivf 用；随后
/// build_ivf_index_from_centroids 会重新做全量分配），centroid 结果与 true 完全相同。
std::expected<KmeansOutcome, std::string> train_kmeans(const PreparedVectors& vectors,
                                                       const IvfBuildOptions& options,
                                                       const BuildLog& log,
                                                       bool final_assignment) {
    const int64_t dimension = vectors.dimension;
    const auto nlist = static_cast<int64_t>(options.nlist);
    const TrainRows rows = select_training_rows(vectors.count, options.max_vectors);
    std::mt19937_64 rng(static_cast<uint64_t>(options.seed));
    KmeansOutcome outcome;
    outcome.centroids.resize(static_cast<size_t>(nlist * dimension));
    initialize_centroids(vectors.data, dimension, rows, nlist, rng, outcome.centroids);
    report_progress(log, options, "init", 1, 1, 0.0F);

    for (int iteration = 0; iteration < options.kmeans_iters; ++iteration) {
        assign_rows(vectors.data, dimension, rows, outcome.centroids, nlist, outcome.assignment,
                    outcome.min_distance, options.stop);
        const auto loss = static_cast<float>(mean_distance(outcome.min_distance));
        report_progress(log, options, "kmeans", iteration + 1, options.kmeans_iters, loss);
        if (!update_centroids(vectors.data, dimension, rows, nlist, outcome.assignment,
                              outcome.min_distance, outcome.centroids, options.stop)) {
            return std::unexpected("kmeans failed to repair an empty cluster");
        }
    }

    // 最终分配必须覆盖全部向量（训练可能只用了 max_vectors 子集）。
    // train_ivf 只训练 centroids 时可以跳过（build_ivf_index_from_centroids 会再分配）。
    if (final_assignment) {
        TrainRows all_rows;
        all_rows.count = vectors.count;
        assign_rows(vectors.data, dimension, all_rows, outcome.centroids, nlist, outcome.assignment,
                    outcome.min_distance, options.stop);
        if (!repair_empty_clusters(outcome.assignment, outcome.min_distance, nlist, options.stop)) {
            return std::unexpected("failed to repair an empty inverted list");
        }
        const auto final_loss = static_cast<float>(mean_distance(outcome.min_distance));
        report_progress(log, options, "assign", static_cast<int>(vectors.count),
                        static_cast<int>(vectors.count), final_loss);
    }
    check_index_stop(options.stop);
    return outcome;
}

// ---------------------------------------------------------------------------
// MiniBatchKMeans 预聚类（对齐官方 train/train_index.py 的 200k 特征降采样）
// ---------------------------------------------------------------------------

/// 官方 train_index.py：big_npy.shape[0] > 200000 时先
/// MiniBatchKMeans(n_clusters=10000, batch_size=256*n_cpu, init="random")。
///
/// 这里是“工作流对齐”的简化实现（不追求与 sklearn 逐位一致）：
///   - init：从输入里随机挑 clusters 个互不相同的行（与 kmeans 共用
///     initialize_centroids，对应官方 init="random"）；
///   - 每轮有放回采样 batch_size 行；用 GEMM 求 batch 到各中心的平方 L2 距离
///     （比逐对内核快、能跑真实规模数据；距离值有 BLAS 的 float 舍入差异，
///     但“最近中心”语义一致）；
///   - 每轮按 cluster 累计 batch 内的样本和与计数，用
///     (old_count * old_center + batch_sum) / (old_count + batch_count)
///     增量平均更新中心（与 sklearn MiniBatchKMeans._update_centers 同样的加权平均）；
///   - 一轮内中心的最大元素位移 <= tolerance 时提前停止。
///
/// 随机数只来自 seed 与采样参数，因此同输入 + 同参数的结果完全确定。
std::expected<std::vector<float>, std::string> run_minibatch_kmeans(
    const PreparedVectors& vectors, const PreclusterOptions& options, const BuildLog& log) {
    const int64_t count = vectors.count;
    const int64_t dimension = vectors.dimension;
    const int64_t clusters = options.clusters;
    const int64_t batch_size =
        options.batch_size > 0
            ? options.batch_size
            : 256 * std::max<int64_t>(
                        1, static_cast<int64_t>(std::thread::hardware_concurrency()));

    // init：随机不重复行（initialize_centroids 用 partial Fisher-Yates 保证确定性）。
    std::mt19937_64 rng(static_cast<uint64_t>(options.seed));
    std::vector<float> centroids(static_cast<size_t>(clusters * dimension));
    TrainRows all_rows;
    all_rows.count = count;
    initialize_centroids(vectors.data, dimension, all_rows, clusters, rng, centroids);
    if (options.max_iter <= 0) {
        report_stage(log, "precluster", 1, 1, 0.0F);
        check_index_stop(options.stop);
        return centroids;
    }

    const auto float_options =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
    const auto int64_options = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU);

    std::vector<int64_t> sample_rows(static_cast<size_t>(batch_size));
    std::vector<double> sums(static_cast<size_t>(clusters * dimension), 0.0);
    std::vector<int64_t> counts(static_cast<size_t>(clusters), 0);
    std::vector<int64_t> batch_counts(static_cast<size_t>(clusters), 0);
    std::vector<int64_t> touched;

    // 分块算距离，避免 batch_size * clusters 的临时矩阵过大（每块 <= 4M float）。
    constexpr int64_t kMaxDistanceChunkElements = int64_t{4} << 20;
    const int64_t chunk_rows = std::max<int64_t>(1, kMaxDistanceChunkElements / clusters);

    for (int64_t iteration = 0; iteration < options.max_iter; ++iteration) {
        check_index_stop(options.stop);
        // 1) 有放回采样一个 batch（只依赖 rng，保证确定性）。
        for (int64_t index = 0; index < batch_size; ++index) {
            sample_rows[static_cast<size_t>(index)] =
                static_cast<int64_t>(rng() % static_cast<uint64_t>(count));
        }
        torch::Tensor batch;
        {
            const torch::Tensor sample_index =
                torch::from_blob(sample_rows.data(), {batch_size}, int64_options).clone();
            batch = vectors.tensor.index_select(0, sample_index);
        }

        // 2) 用 GEMM 给 batch 找最近中心：|x-c|^2 = |x|^2 - 2*x.c + |c|^2。
        //    centroids 每轮从 vector 重建张量（中心已更新），保证 GEMM 输入连续。
        const torch::Tensor centroids_tensor =
            torch::from_blob(centroids.data(), {clusters, dimension}, float_options).clone();
        const torch::Tensor centroids_transposed = centroids_tensor.t().contiguous();
        const torch::Tensor centroid_norm = centroids_tensor.square().sum(1);
        torch::Tensor assignment = torch::empty({batch_size}, int64_options);
        for (int64_t begin = 0; begin < batch_size; begin += chunk_rows) {
            check_index_stop(options.stop);
            const int64_t rows = std::min(chunk_rows, batch_size - begin);
            const torch::Tensor part = batch.narrow(0, begin, rows);
            torch::Tensor distances = torch::mm(part, centroids_transposed);
            distances.mul_(-2.0F);
            distances.add_(centroid_norm);
            distances.add_(part.square().sum(1, /*keepdim=*/true));
            assignment.narrow(0, begin, rows).copy_(distances.argmin(1));
        }

        // 3) 累计 batch 内每个 cluster 的样本和/计数，并计算本 batch 的平均距离。
        const int64_t* const assignment_data = assignment.const_data_ptr<int64_t>();
        const float* const batch_data = batch.const_data_ptr<float>();
        touched.clear();
        double loss_sum = 0.0;
        for (int64_t index = 0; index < batch_size; ++index) {
            if ((index & 0xff) == 0) check_index_stop(options.stop);
            const auto cluster = static_cast<size_t>(assignment_data[index]);
            if (cluster >= static_cast<size_t>(clusters)) {
                return std::unexpected(std::format(
                    "internal error: precluster assigned row {} to cluster {}", index, cluster));
            }
            if (batch_counts[cluster] == 0) {
                touched.push_back(static_cast<int64_t>(cluster));
            }
            ++batch_counts[cluster];
            const float* point = batch_data + index * dimension;
            double* sum = sums.data() + cluster * static_cast<size_t>(dimension);
            for (int64_t axis = 0; axis < dimension; ++axis) {
                sum[axis] += static_cast<double>(point[axis]);
            }
            loss_sum += static_cast<double>(detail::l2_squared(
                point, centroids.data() + cluster * static_cast<size_t>(dimension), dimension));
        }

        // 4) 增量平均更新中心；记录本轮中心的最大元素位移。
        double max_shift = 0.0;
        for (const int64_t cluster : touched) {
            check_index_stop(options.stop);
            const auto index = static_cast<size_t>(cluster);
            const int64_t total = counts[index] + batch_counts[index];
            const double inverse = 1.0 / static_cast<double>(total);
            double* sum = sums.data() + index * static_cast<size_t>(dimension);
            float* centroid = centroids.data() + index * static_cast<size_t>(dimension);
            for (int64_t axis = 0; axis < dimension; ++axis) {
                const double updated =
                    (static_cast<double>(centroid[axis]) * static_cast<double>(counts[index]) +
                     sum[axis]) *
                    inverse;
                const double shift = std::abs(updated - static_cast<double>(centroid[axis]));
                if (shift > max_shift) {
                    max_shift = shift;
                }
                centroid[axis] = static_cast<float>(updated);
                sum[axis] = 0.0;  // 下一轮复用同一个缓冲
            }
            counts[index] = total;
            batch_counts[index] = 0;
        }

        report_stage(log, "precluster", static_cast<int>(iteration + 1),
                     static_cast<int>(options.max_iter),
                     batch_size > 0
                         ? static_cast<float>(loss_sum / static_cast<double>(batch_size))
                         : 0.0F);
        if (max_shift <= options.tolerance) {
            break;
        }
    }
    check_index_stop(options.stop);
    return centroids;
}

// ---------------------------------------------------------------------------
// 序列化
// ---------------------------------------------------------------------------
void write_index_header(IndexFileWriter& writer, int64_t dimension, int64_t ntotal) {
    writer.write_i32(static_cast<int32_t>(dimension));
    writer.write_i64(ntotal);
    writer.write_i64(kDummy);
    writer.write_i64(kDummy);
    writer.write_u8(1);  // is_trained
    writer.write_i32(kMetricL2);
}

/// 把 assignment 描述的“全部向量 → 倒排表”写成 added 索引（build_ivf_index 与
/// build_ivf_index_from_centroids 共用，保证两者字节格式完全一致）。
std::expected<void, std::string> write_index_file(const std::filesystem::path& out,
                                                  const PreparedVectors& vectors,
                                                  const std::vector<float>& centroids,
                                                  int64_t nlist,
                                                  const std::vector<int64_t>& assignment,
                                                  const IvfBuildOptions& options,
                                                  const BuildLog& log) {
    const int64_t count = vectors.count;
    const int64_t dimension = vectors.dimension;
    const int64_t code_size = dimension * 4;
    if (static_cast<int64_t>(assignment.size()) != count) {
        return std::unexpected(std::format("internal error: assignment has {} entries, expected {}",
                                           assignment.size(), count));
    }
    if (static_cast<int64_t>(centroids.size()) != nlist * dimension) {
        return std::unexpected("internal error: centroids size does not match nlist * dimension");
    }

    // 每个 id 归到哪个倒排表；保持 id 升序（与 faiss add 的顺序一致）。
    std::vector<std::vector<int32_t>> members(static_cast<size_t>(nlist));
    for (int64_t id = 0; id < count; ++id) {
        if ((id & 0xff) == 0) check_index_stop(options.stop);
        const int64_t cluster = assignment[static_cast<size_t>(id)];
        if (cluster < 0 || cluster >= nlist) {
            return std::unexpected(std::format("internal error: vector {} assigned to invalid list {}",
                                               id, cluster));
        }
        members[static_cast<size_t>(cluster)].push_back(static_cast<int32_t>(id));
    }
    std::vector<int64_t> sizes(static_cast<size_t>(nlist), 0);
    int64_t non_empty = 0;
    for (int64_t list = 0; list < nlist; ++list) {
        sizes[static_cast<size_t>(list)] = static_cast<int64_t>(members[static_cast<size_t>(list)].size());
        if (sizes[static_cast<size_t>(list)] > 0) {
            ++non_empty;
        }
    }

    // 可选的 DirectMap Array：array[id] = (list_no << 32) | offset（faiss lo_build）。
    std::vector<int64_t> direct_map;
    if (options.direct_map_array) {
        direct_map.resize(static_cast<size_t>(count));
        for (int64_t list = 0; list < nlist; ++list) {
            check_index_stop(options.stop);
            const auto& list_members = members[static_cast<size_t>(list)];
            for (size_t offset = 0; offset < list_members.size(); ++offset) {
                const auto id = static_cast<size_t>(list_members[offset]);
                direct_map[id] = static_cast<int64_t>((static_cast<uint64_t>(list) << 32) |
                                                      static_cast<uint64_t>(offset));
            }
        }
    }

    PendingIndexFile pending(out);
    IndexFileWriter writer(pending.path, options.stop);

    writer.write_fourcc(kIvfFlatFourcc);
    write_index_header(writer, dimension, count);
    writer.write_i64(nlist);
    writer.write_i64(static_cast<int64_t>(options.nprobe));

    // quantizer：IndexFlatL2，centroid 原样写（WRITEXBVECTOR 写的是 float 个数）。
    writer.write_fourcc(kFlatL2Fourcc);
    write_index_header(writer, dimension, nlist);
    writer.write_i64(nlist * dimension);
    writer.write_floats(centroids.data(), static_cast<size_t>(nlist * dimension));

    // direct map
    if (options.direct_map_array) {
        writer.write_u8(kDirectMapArray);
        writer.write_i64(count);
        writer.write_i64_values(direct_map.data(), static_cast<size_t>(count));
    } else {
        writer.write_u8(kDirectMapNone);
        writer.write_i64(0);
    }

    // inverted lists
    writer.write_fourcc(kArrayInvertedListsFourcc);
    writer.write_i64(nlist);
    writer.write_i64(code_size);
    const bool use_full_marker = non_empty > nlist / 2;
    if (use_full_marker) {
        writer.write_fourcc(kFullListMarker);
        writer.write_i64(nlist);
        for (int64_t list = 0; list < nlist; ++list) {
            writer.write_i64(sizes[static_cast<size_t>(list)]);
        }
    } else {
        writer.write_fourcc(kSparseListMarker);
        writer.write_i64(non_empty * 2);
        for (int64_t list = 0; list < nlist; ++list) {
            if (sizes[static_cast<size_t>(list)] > 0) {
                writer.write_i64(list);
                writer.write_i64(sizes[static_cast<size_t>(list)]);
            }
        }
    }
    for (int64_t list = 0; list < nlist; ++list) {
        check_index_stop(options.stop);
        const auto& list_members = members[static_cast<size_t>(list)];
        if (list_members.empty()) {
            report_progress(log, options, "write", static_cast<int>(list + 1), static_cast<int>(nlist),
                            0.0F);
            continue;
        }
        // codes：每个向量 d 个 float，原样（Flat、无残差、不归一化）
        for (const int32_t id : list_members) {
            writer.write_floats(vectors.data + static_cast<int64_t>(id) * dimension,
                                static_cast<size_t>(dimension));
        }
        // ids：原始向量下标（0..N-1）
        for (const int32_t id : list_members) {
            writer.write_i64(static_cast<int64_t>(id));
        }
        report_progress(log, options, "write", static_cast<int>(list + 1), static_cast<int>(nlist),
                        0.0F);
    }

    return pending.publish(writer, out, options.stop);
}

/// 写“只有 quantizer、没有任何向量”的 trained IVF 索引（官方
/// faiss.index_factory + index.train + faiss.write_index 的等价物）：
///   ntotal=0、is_trained=1、quantizer=centroids [nlist, d]、DirectMap NoMap、
///   ArrayInvertedLists "full" 且 nlist 个 size 全 0、nprobe 原样写入。
/// 注意：官方 faiss 对全空倒排表会写 "sprs" + 空表，这里按任务约定写 "full" +
/// nlist 个 0；Python faiss.read_index 与本地 reader 都能正常读取。
std::expected<void, std::string> write_trained_index_file(const std::filesystem::path& out,
                                                          int64_t dimension,
                                                          int64_t nlist,
                                                          int nprobe,
                                                          const std::vector<float>& centroids,
                                                          std::stop_token stop) {
    PendingIndexFile pending(out);
    IndexFileWriter writer(pending.path, stop);

    writer.write_fourcc(kIvfFlatFourcc);
    write_index_header(writer, dimension, 0);  // ntotal = 0（还没有 add 任何向量）
    writer.write_i64(nlist);
    writer.write_i64(static_cast<int64_t>(nprobe));

    // quantizer：IndexFlatL2，centroid 原样写（WRITEXBVECTOR 写 float 个数）。
    writer.write_fourcc(kFlatL2Fourcc);
    write_index_header(writer, dimension, nlist);
    writer.write_i64(nlist * dimension);
    writer.write_floats(centroids.data(), static_cast<size_t>(nlist * dimension));

    // direct map：NoMap（RVC 的 trained_*.index 同款）。
    writer.write_u8(kDirectMapNone);
    writer.write_i64(0);

    // inverted lists：full + nlist 个 size=0（没有向量）。
    writer.write_fourcc(kArrayInvertedListsFourcc);
    writer.write_i64(nlist);
    writer.write_i64(dimension * 4);  // Flat code_size = d * 4
    writer.write_fourcc(kFullListMarker);
    writer.write_i64(nlist);
    for (int64_t list = 0; list < nlist; ++list) {
        writer.write_i64(0);
    }
    return pending.publish(writer, out, stop);
}

// ---------------------------------------------------------------------------
// numpy .npy v1.0（官方 train_index.py 的 total_fea.npy）
// ---------------------------------------------------------------------------

/// 构造 numpy v1.0 头部：{'descr': '<f4', 'fortran_order': False, 'shape': (N, d), }
/// 按 numpy.lib.format 规则用空格填充，使 magic(6) + version(2) + header_len(2)
/// + header 的总长是 64 的倍数，并以换行符结尾（np.load 依赖这两点）。
std::string make_npy_header(int64_t rows, int64_t columns) {
    std::string header = std::format(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}), }}", rows, columns);
    constexpr std::size_t kPreambleSize = 6 + 2 + 2;
    const std::size_t pad = (64 - ((kPreambleSize + header.size() + 1) % 64)) % 64;
    header.append(pad, ' ');
    header.push_back(static_cast<char>(10));  // 换行符（不用 '\n' 以免转义歧义）
    return header;
}

std::expected<void, std::string> validate_output_path(const std::filesystem::path& out) {
    if (out.empty()) {
        return std::unexpected("output path is empty");
    }
    std::error_code status_error;
    if (std::filesystem::is_directory(out, status_error)) {
        return std::unexpected("output path is an existing directory: " + out.string());
    }
    return {};
}

/// 创建 out 的父目录（已存在时无操作）；失败返回错误。
std::expected<void, std::string> ensure_output_parent(const std::filesystem::path& out) {
    std::error_code directory_error;
    const auto parent = out.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, directory_error);
        if (directory_error) {
            return std::unexpected(std::format("cannot create output directory {}: {}",
                                               parent.string(), directory_error.message()));
        }
    }
    return {};
}

/// IvfBuildOptions 中与“训练 + 写向量”有关、与输出路径无关的校验
/// （build_ivf_index / train_ivf 共用；检查顺序与错误信息保持与旧实现一致）。
std::expected<void, std::string> validate_ivf_options(const PreparedVectors& vectors,
                                                      const IvfBuildOptions& options) {
    if (options.nlist <= 0) {
        return std::unexpected(std::format("nlist must be >= 1, got {}", options.nlist));
    }
    if (static_cast<int64_t>(options.nlist) > vectors.count) {
        return std::unexpected(
            std::format("nlist ({}) must be <= number of vectors ({})", options.nlist, vectors.count));
    }
    if (options.kmeans_iters < 0) {
        return std::unexpected(std::format("kmeans_iters must be >= 0, got {}", options.kmeans_iters));
    }
    if (options.max_vectors < 0) {
        return std::unexpected(std::format("max_vectors must be >= 0, got {}", options.max_vectors));
    }
    if (options.max_vectors > 0 && options.max_vectors < options.nlist) {
        return std::unexpected(std::format("max_vectors ({}) must be 0 or >= nlist ({})",
                                           options.max_vectors, options.nlist));
    }
    if (options.nprobe < 1) {
        return std::unexpected(std::format("nprobe must be >= 1, got {}", options.nprobe));
    }
    if (static_cast<int64_t>(options.nlist) > std::numeric_limits<int64_t>::max() / vectors.dimension) {
        return std::unexpected("nlist * dimension overflows int64");
    }
    return {};
}

std::expected<void, std::string> validate_options(const PreparedVectors& vectors,
                                                  const IvfBuildOptions& options,
                                                  const std::filesystem::path& out) {
    const auto path_check = validate_output_path(out);
    if (!path_check) {
        return path_check;
    }
    return validate_ivf_options(vectors, options);
}

}  // namespace

std::expected<void, std::string> build_ivf_index(const torch::Tensor& vectors,
                                                const std::filesystem::path& out,
                                                const IvfBuildOptions& options,
                                                const BuildLog& log) {
    try {
        auto prepared = prepare_vectors(vectors, options.stop);
        if (!prepared) {
            return std::unexpected(std::move(prepared.error()));
        }
        const auto validation = validate_options(*prepared, options, out);
        if (!validation) {
            return validation;
        }
        const auto parent_check = ensure_output_parent(out);
        if (!parent_check) {
            return parent_check;
        }
        torch::NoGradGuard no_grad;
        auto kmeans = train_kmeans(*prepared, options, log, /*final_assignment=*/true);
        if (!kmeans) {
            return std::unexpected(std::move(kmeans.error()));
        }
        return write_index_file(out, *prepared, kmeans->centroids,
                                static_cast<int64_t>(options.nlist), kmeans->assignment, options, log);
    } catch (const std::exception& error) {
        return std::unexpected(std::format("faiss index build failed: {}", error.what()));
    }
}

std::expected<PreclusterResult, std::string> precluster_features(const torch::Tensor& vectors,
                                                                 const PreclusterOptions& options,
                                                                 const BuildLog& log) {
    try {
        auto prepared = prepare_vectors(vectors, options.stop);
        if (!prepared) {
            return std::unexpected(std::move(prepared.error()));
        }
        if (options.threshold < 0) {
            return std::unexpected(
                std::format("precluster threshold must be >= 0, got {}", options.threshold));
        }
        if (options.clusters < 1) {
            return std::unexpected(
                std::format("precluster clusters must be >= 1, got {}", options.clusters));
        }
        if (options.clusters > prepared->count) {
            return std::unexpected(std::format("precluster clusters ({}) must be <= number of vectors ({})",
                                               options.clusters, prepared->count));
        }
        if (options.max_iter < 0) {
            return std::unexpected(
                std::format("precluster max_iter must be >= 0, got {}", options.max_iter));
        }
        if (!(options.tolerance >= 0.0)) {
            return std::unexpected(std::format("precluster tolerance must be >= 0, got {}",
                                               options.tolerance));
        }

        PreclusterResult result;
        if (prepared->count <= options.threshold) {
            // 官方：N <= 200000 时不做 MiniBatchKMeans，直接用原特征训练。
            result.features = prepared->tensor;
            result.clustered = false;
            result.cluster_count = 0;
            return result;
        }

        torch::NoGradGuard no_grad;
        auto centroids = run_minibatch_kmeans(*prepared, options, log);
        if (!centroids) {
            return std::unexpected(std::move(centroids.error()));
        }
        const auto float_options =
            torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
        result.features =
            torch::from_blob(centroids->data(), {options.clusters, prepared->dimension},
                             float_options)
                .clone();
        result.clustered = true;
        result.cluster_count = options.clusters;
        return result;
    } catch (const std::exception& error) {
        return std::unexpected(std::format("faiss feature preclustering failed: {}", error.what()));
    }
}

std::expected<torch::Tensor, std::string> train_ivf(const torch::Tensor& vectors,
                                                    const IvfBuildOptions& options,
                                                    const std::filesystem::path& trained_out,
                                                    const BuildLog& log) {
    try {
        auto prepared = prepare_vectors(vectors, options.stop);
        if (!prepared) {
            return std::unexpected(std::move(prepared.error()));
        }
        const auto validation = validate_ivf_options(*prepared, options);
        if (!validation) {
            return std::unexpected(validation.error());
        }
        if (!trained_out.empty()) {
            const auto path_check = validate_output_path(trained_out);
            if (!path_check) {
                return std::unexpected(path_check.error());
            }
            const auto parent_check = ensure_output_parent(trained_out);
            if (!parent_check) {
                return std::unexpected(parent_check.error());
            }
        }

        torch::NoGradGuard no_grad;
        auto kmeans = train_kmeans(*prepared, options, log, /*final_assignment=*/false);
        if (!kmeans) {
            return std::unexpected(std::move(kmeans.error()));
        }
        const int64_t nlist = options.nlist;
        if (!trained_out.empty()) {
            auto written = write_trained_index_file(trained_out, prepared->dimension, nlist,
                                                    options.nprobe, kmeans->centroids, options.stop);
            if (!written) {
                return std::unexpected(std::move(written.error()));
            }
            report_stage(log, "write", 1, 1, 0.0F);
        }

        auto result = torch::empty(
            {nlist, prepared->dimension},
            torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
        std::memcpy(result.data_ptr<float>(), kmeans->centroids.data(),
                    static_cast<size_t>(nlist * prepared->dimension) * sizeof(float));
        return result;
    } catch (const std::exception& error) {
        return std::unexpected(std::format("faiss IVF training failed: {}", error.what()));
    }
}

namespace {

/// 校验 build_ivf_index_from_centroids 的 centroids：2-D、CPU、float32、finite、
/// 维度与 vectors 一致；返回 [nlist, d] 连续副本。
std::expected<torch::Tensor, std::string> prepare_centroids(const torch::Tensor& centroids,
                                                            int64_t dimension, const std::stop_token& stop) {
    if (!centroids.defined()) {
        return std::unexpected("centroids tensor is undefined");
    }
    if (!centroids.is_cpu()) {
        return std::unexpected("centroids must be a CPU tensor");
    }
    if (centroids.scalar_type() != at::kFloat) {
        return std::unexpected("centroids must be float32");
    }
    if (centroids.dim() != 2) {
        return std::unexpected(std::format(
            "centroids must be 2-D [nlist, {}] float32, got {} dimension(s)", dimension,
            centroids.dim()));
    }
    if (centroids.size(1) != dimension) {
        return std::unexpected(std::format("centroids dimension {} != vectors dimension {}",
                                           centroids.size(1), dimension));
    }
    if (centroids.size(0) <= 0) {
        return std::unexpected("centroids is empty: nlist must be >= 1");
    }
    torch::Tensor prepared = centroids.detach().contiguous();
    const float* const data = prepared.const_data_ptr<float>();
    const int64_t numel = prepared.size(0) * prepared.size(1);
    for (int64_t index = 0; index < numel; ++index) {
        if ((index & 0xffff) == 0) check_index_stop(stop);
        if (!std::isfinite(data[index])) {
            return std::unexpected(std::format(
                "centroids contain non-finite value at row {}, column {}", index / prepared.size(1),
                index % prepared.size(1)));
        }
    }
    return prepared;
}

}  // namespace

std::expected<void, std::string> build_ivf_index_from_centroids(
    const torch::Tensor& vectors,
    const torch::Tensor& centroids,
    const std::filesystem::path& out,
    const IvfBuildOptions& options,
    const BuildLog& log) {
    try {
        auto prepared = prepare_vectors(vectors, options.stop);
        if (!prepared) {
            return std::unexpected(std::move(prepared.error()));
        }
        const auto path_check = validate_output_path(out);
        if (!path_check) {
            return std::unexpected(path_check.error());
        }
        if (options.nprobe < 1) {
            return std::unexpected(std::format("nprobe must be >= 1, got {}", options.nprobe));
        }
        auto prepared_centroids = prepare_centroids(centroids, prepared->dimension, options.stop);
        if (!prepared_centroids) {
            return std::unexpected(std::move(prepared_centroids.error()));
        }
        const auto parent_check = ensure_output_parent(out);
        if (!parent_check) {
            return std::unexpected(parent_check.error());
        }

        torch::NoGradGuard no_grad;
        const int64_t nlist = prepared_centroids->size(0);
        std::vector<float> centroid_values(static_cast<size_t>(nlist * prepared->dimension));
        std::memcpy(centroid_values.data(), prepared_centroids->const_data_ptr<float>(),
                    centroid_values.size() * sizeof(float));

        // 全量向量分到最近中心（空表允许：不在分配后用 repair_empty_clusters 搬点）。
        std::vector<int64_t> assignment;
        std::vector<float> min_distance;
        TrainRows all_rows;
        all_rows.count = prepared->count;
        assign_rows(prepared->data, prepared->dimension, all_rows, centroid_values, nlist,
                    assignment, min_distance, options.stop);
        report_progress(log, options, "assign", static_cast<int>(prepared->count),
                        static_cast<int>(prepared->count),
                        static_cast<float>(mean_distance(min_distance)));

        return write_index_file(out, *prepared, centroid_values, nlist, assignment, options, log);
    } catch (const std::exception& error) {
        return std::unexpected(
            std::format("faiss index build from centroids failed: {}", error.what()));
    }
}

std::expected<torch::Tensor, std::string> load_trained_centroids(
    const std::filesystem::path& trained_index) {
    auto decoded = detail::read_ivf_flat(trained_index);
    if (!decoded) {
        return std::unexpected(std::move(decoded.error()));
    }
    const auto& data = *decoded;
    torch::NoGradGuard no_grad;
    auto result = torch::empty(
        {data.nlist, data.dimension},
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
    std::memcpy(result.data_ptr<float>(), data.quantizer.data(),
                data.quantizer.size() * sizeof(float));
    return result;
}

std::expected<void, std::string> save_features_npy(const torch::Tensor& vectors,
                                                   const std::filesystem::path& out, std::stop_token stop) {
    try {
        auto prepared = prepare_vectors(vectors, stop);
        if (!prepared) {
            return std::unexpected(std::move(prepared.error()));
        }
        const auto path_check = validate_output_path(out);
        if (!path_check) {
            return std::unexpected(path_check.error());
        }
        const auto parent_check = ensure_output_parent(out);
        if (!parent_check) {
            return std::unexpected(parent_check.error());
        }

        torch::NoGradGuard no_grad;
        const std::string header = make_npy_header(prepared->count, prepared->dimension);
        if (header.size() > std::numeric_limits<uint16_t>::max()) {
            return std::unexpected("npy header is too large for numpy v1.0 format");
        }

        PendingIndexFile pending(out);
        IndexFileWriter writer(pending.path, stop);
        constexpr uint8_t kMagic[6] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
        writer.write_bytes(kMagic, sizeof(kMagic));
        writer.write_u8(1);  // major version
        writer.write_u8(0);  // minor version
        writer.write_u16(static_cast<uint16_t>(header.size()));
        writer.write_bytes(header.data(), header.size());
        writer.write_floats(prepared->data,
                            static_cast<size_t>(prepared->count * prepared->dimension));
        return pending.publish(writer, out, stop);
    } catch (const std::exception& error) {
        return std::unexpected(std::format("failed to save numpy features: {}", error.what()));
    }
}

std::expected<torch::Tensor, std::string> prepare_experiment_features(
    const torch::Tensor& vectors, const std::filesystem::path& directory,
    std::optional<int64_t> speaker, std::stop_token stop) {
    if (stop.stop_requested()) return std::unexpected("index preparation cancelled");
    const auto name = speaker ? std::format("total_fea_spkid{}.npy", *speaker) : "total_fea.npy";
    auto shuffled = vectors.index_select(0, torch::randperm(vectors.size(0), vectors.options().dtype(torch::kLong)));
    const auto saved = save_features_npy(shuffled, directory / name, stop);
    if (!saved) return std::unexpected(saved.error());
    return shuffled;
}

std::expected<std::filesystem::path, std::string> link_external_index(
    const std::filesystem::path& added, const std::filesystem::path& outside,
    const std::filesystem::path& experiment) {
    namespace fs = std::filesystem;
    try {
        if (experiment.empty() || experiment != experiment.filename() || experiment == "." || experiment == "..")
            return std::unexpected("invalid index experiment name");
        fs::create_directories(outside);
        const auto source = fs::canonical(added);
        const auto root = fs::canonical(outside);
        const auto relative = source.lexically_relative(root);
        if (!relative.empty() && *relative.begin() != "..") return source;
        auto name = experiment;
        name += "_";
        name += added.filename();
        const auto target = root / name;
        std::error_code ignored;
        if (fs::equivalent(source, target, ignored)) return target;
        auto temporary = target;
        temporary += std::format(".tmp.{}.{}", std::chrono::steady_clock::now().time_since_epoch().count(),
                                 std::random_device{}());
        std::error_code error;
        fs::create_hard_link(source, temporary, error);
        if (error) {
            if (error != std::errc::cross_device_link) return std::unexpected(error.message());
            fs::copy_file(source, temporary, fs::copy_options::none, error);
            if (error) { fs::remove(temporary, ignored); return std::unexpected(error.message()); }
        }
        fs::rename(temporary, target, error);
        if (error) { fs::remove(temporary, ignored); return std::unexpected(error.message()); }
        return target;
    } catch (const fs::filesystem_error& error) {
        return std::unexpected(error.what());
    }
}

}  // namespace rvc::index
