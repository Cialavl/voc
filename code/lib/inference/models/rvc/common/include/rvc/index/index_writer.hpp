#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <stop_token>
#include <string>

namespace rvc::index {

/// IndexIVFFlat,Flat（METRIC_L2）构建参数。
struct IvfBuildOptions {
    /// 倒排表数量（quantizer centroid 数）。要求 1 <= nlist <= vectors.size(0)。
    int nlist = 64;
    /// Lloyd 迭代次数；0 表示只做初始化 + 最终一次分配。
    int kmeans_iters = 10;
    /// kmeans 随机初始化种子；相同输入 + 相同 seed 产生逐字节相同的 .index。
    int64_t seed = 1234;
    /// 0 = 用全部向量训练 kmeans；>0 时只用等步长抽样出的至多 max_vectors 条训练
    ///（写入的仍是全部向量，id 保持 0..N-1 稠密，RVC 的 reconstruct_n 语义不变）。
    int max_vectors = 0;
    /// 写进文件的 nprobe（RVC 惯例 1）。
    int nprobe = 1;
    /// 是否多写 DirectMap Array（faiss reconstruct(id) 用）。RVC 的 added_*.index
    /// 是 NoMap；默认 false 与 RVC 一致。
    bool direct_map_array = false;
    /// true 时向 stdout 打印 kmeans / 写入进度（BuildLog 仍然照常回调）。
    bool verbose = false;
    std::stop_token stop;
};

/// 构建进度回调。
/// stage: "init"（初始化 centroid）/ "kmeans"（每轮 Lloyd 分配）/
///        "assign"（最终全量分配）/ "write"（写文件）/
///        "precluster"（MiniBatchKMeans 每轮更新，见 precluster_features）。
/// done/total: 阶段内进度；loss 仅 "kmeans"/"assign"/"precluster" 有意义。
using BuildLog = std::function<void(int done, int total, float loss, const std::string& stage)>;

/// 用给定特征向量构建 faiss 1.16 兼容的 IndexIVFFlat（Flat code、METRIC_L2）
/// 并写到 out，成功返回空 expected，失败返回错误字符串（不抛异常）。
///
/// 写出的文件：
///   - 可被 rvc::index::FaissIndex::load 读取（search/vectors 与 faiss 语义一致）；
///   - 可被 Python faiss.read_index 读取（refenv faiss-cpu 1.16 验证）；
///   - 结构与 RVC 的 added_IVF*_Flat_nprobe_1.index 相同（NoMap / ArrayInvertedLists）。
///
/// 向量保持原始值（不做 L2 归一化）；code 就是原始 float32 向量的字节
///（by_residual = false）。输入会先复制成 CPU float32 连续张量。
std::expected<void, std::string> build_ivf_index(const torch::Tensor& vectors,
                                                const std::filesystem::path& out,
                                                const IvfBuildOptions& options = {},
                                                const BuildLog& log = {});

// ============================================================================
// 官方 train/train_index.py 工作流
//
// 官方两阶段：N > 200000 时先用 MiniBatchKMeans 把特征聚成 10000 个中心
// （precluster_features），再用中心训练 IndexIVFFlat（train_ivf，只写
// trained_*.index），最后把全部向量 add 进去写 added_*.index
// （build_ivf_index_from_centroids）。total_fea.npy 由 save_features_npy 写。
// ============================================================================

/// MiniBatchKMeans 预聚类参数，默认值对齐官方 train_index.py：
///   n_clusters=10000、batch_size=256*n_cpu、init="random"、阈值 200000。
struct PreclusterOptions {
    /// 只有向量数 N > threshold 时才聚类（官方 big_npy.shape[0] > 200000）。
    int64_t threshold = 200000;
    /// 聚类中心数。要求 1 <= clusters <= N。
    int64_t clusters = 10000;
    /// 每轮采样的 batch 大小；<=0 表示 256 * max(1, hardware_concurrency())。
    int64_t batch_size = 0;
    /// 最多迭代轮数（sklearn 默认 max_iter=100）。
    int64_t max_iter = 100;
    /// 一轮内中心的最大元素位移 <= tolerance 时提前停止（sklearn 默认 tol=1e-4）。
    double tolerance = 1e-4;
    /// 采样随机种子；相同输入 + 参数 + seed 结果完全确定。
    int64_t seed = 1234;
    std::stop_token stop;
};

struct PreclusterResult {
    /// clustered=true：聚类中心 [clusters, d]（CPU float32 连续）；
    /// clustered=false：规整后的原特征 [N, d]（CPU float32 连续）。
    torch::Tensor features;
    bool clustered = false;
    /// clustered=true 时等于 clusters，否则为 0。
    int64_t cluster_count = 0;
};

/// 官方 train_index.py 的预聚类步骤：N > threshold 时跑简化的 MiniBatchKMeans
/// （init=随机不重复行、每轮有放回采样 batch、按 cluster 计数增量平均更新中心、
/// 一轮最大位移 <= tolerance 提前停），返回 [clusters, d] 的中心；N <= threshold
/// 时原样返回规整后的输入（clustered=false）。输入会先复制成 CPU float32 连续
/// 张量并校验 finite / 2-D。失败返回错误字符串（不抛异常）。
std::expected<PreclusterResult, std::string> precluster_features(
    const torch::Tensor& vectors,
    const PreclusterOptions& options = {},
    const BuildLog& log = {});

/// 只训练 IndexIVFFlat 的 centroids（不写 added 索引），对齐官方
/// index.train(big_npy)；nlist 来自 options.nlist（要求 1 <= nlist <= N）。
///
/// 若 trained_out 非空，额外写 faiss 1.16 兼容的 trained 索引文件：
/// ntotal=0、is_trained=1、quantizer=centroids [nlist, d]、DirectMap NoMap、
/// ArrayInvertedLists "full" 且 nlist 个 size 全 0、nprobe=options.nprobe
///（即官方 faiss.write_index(index, trained_path) 的等价物，可被
/// FaissIndex::load / Python faiss.read_index 读取）。
///
/// 返回 [nlist, d] CPU float32 连续 centroid 张量；失败返回错误（不抛异常）。
std::expected<torch::Tensor, std::string> train_ivf(const torch::Tensor& vectors,
                                                    const IvfBuildOptions& options,
                                                    const std::filesystem::path& trained_out,
                                                    const BuildLog& log = {});

/// 用已有 centroids 把全部 vectors 分到最近倒排表并写 added 索引（对齐官方
/// index.add(big_npy) + faiss.write_index(index, added_path)）。
///
/// - 输出文件格式与 build_ivf_index 完全一致（ntotal=N、ids=0..N-1、NoMap 或
///   options.direct_map_array、ArrayInvertedLists full/sprs 自动选择）；
/// - nlist 以 centroids.size(0) 为准（options.nlist 会被忽略），空倒排表允许；
/// - options.nprobe 必须 >= 1（写进文件），options.direct_map_array / verbose 生效。
/// 校验 centroids：2-D、CPU、float32、finite、维度与 vectors 一致、nlist >= 1。
std::expected<void, std::string> build_ivf_index_from_centroids(
    const torch::Tensor& vectors,
    const torch::Tensor& centroids,
    const std::filesystem::path& out,
    const IvfBuildOptions& options = {},
    const BuildLog& log = {});

/// 读 trained 索引文件（train_ivf 写出）的 quantizer，返回 [nlist, d] CPU float32
/// 连续张量；文件不存在 / 格式不支持时返回错误字符串（不抛异常）。
std::expected<torch::Tensor, std::string> load_trained_centroids(
    const std::filesystem::path& trained_index);

/// 写 numpy .npy v1.0（float32、C order，fortran_order=False）——官方
/// train_index.py 的 np.save(total_fea.npy, big_npy) 等价物，保证 Python
/// np.load 可读：magic 0x93 + "NUMPY"、版本 1.0、uint16 小端 header 长度、
/// header {'descr': '<f4', 'fortran_order': False, 'shape': (N, d), } 按 64 字节
/// 对齐（空格填充 + 结尾换行），随后是 N*d 个 float32 小端。
/// 输入会先复制成 CPU float32 连续张量并校验 2-D / finite；失败返回错误字符串。
std::expected<void, std::string> save_features_npy(const torch::Tensor& vectors,
                                                   const std::filesystem::path& out,
                                                   std::stop_token stop = {});

// Publish the unclustered rows in upstream experiment layout and return the
// same shuffled matrix for the subsequent index construction.
std::expected<torch::Tensor, std::string> prepare_experiment_features(
    const torch::Tensor& vectors, const std::filesystem::path& directory,
    std::optional<int64_t> speaker, std::stop_token stop = {});

std::expected<std::filesystem::path, std::string> link_external_index(
    const std::filesystem::path& added, const std::filesystem::path& outside,
    const std::filesystem::path& experiment);

}  // namespace rvc::index
