// test_index.cpp —— faiss .index（IndexIVFFlat,Flat / METRIC_L2）读取器对齐测试。
//
// 参考数据：rvc_cpp/out/ref/index（tools/ref/make_test_index.py 生成）
//   test.index          faiss 1.16 write_index(IVF16,Flat, d=768, nprobe=1, ntotal=500)
//   queries.bin         [20, 768] float32
//   search_scores.bin   [20, 8]  float32   faiss index.search(queries, 8) 的平方 L2 距离
//   search_ids.bin      [20, 8]  int64
//   vectors.bin         [500, 768] float32 reconstruct_n(0, ntotal)
//   mixed.bin           [20, 768] float32  Python 侧 (1/score)^2 归一权重混合的结果
//
// 验收：
//   1. vectors() 与 vectors.bin 逐 bit 相同（max_abs = 0）
//   2. search(queries, 8) 的 ids 与 search_ids.bin 完全一致；scores max_abs <= 1e-5
//   3. 按 Python 公式做混合，与 mixed.bin 的 max_abs <= 1e-5
//
// 用法：rvc_test_index [参考目录]
//   缺省参考目录是 rvc_cpp/out/ref/index（必须从仓库根目录运行）；
//   传另一个同格式目录时按同样规则回归（该目录可选 index_meta.txt，
//   每行 "<key> <value>"，key ∈ {d, ntotal, nlist, nprobe}，用于额外核对
//   dimension()/count()/nlist()/nprobe()）。

#include "rvc/index/index.hpp"
#include "test_util.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int64_t kSearchK = 8;
constexpr double kVectorTolerance = 0.0;   // 要求逐 bit 相同
constexpr double kScoreTolerance = 1e-5;
constexpr double kMixedTolerance = 1e-5;

/// 额外的非 Report 断言（load 失败路径、参数校验、padding 等）。
class Checks {
 public:
    void pass(const std::string& name) {
        std::printf("[PASS] %-24s ok\n", name.c_str());
    }

    void fail(const std::string& name, const std::string& detail) {
        ++failures_;
        std::printf("[FAIL] %-24s %s\n", name.c_str(), detail.c_str());
    }

    void require(bool condition, const std::string& name, const std::string& detail) {
        if (condition) {
            pass(name);
        } else {
            fail(name, detail);
        }
    }

    int failures() const { return failures_; }

 private:
    int failures_ = 0;
};

/// 逐 bit 相同（含 +0.0/-0.0 区别）；形状/dtype 不同直接 false。
bool bit_exact(const torch::Tensor& actual, const torch::Tensor& expected) {
    const auto a = actual.detach().to(torch::kCPU).contiguous();
    const auto e = expected.detach().to(torch::kCPU).contiguous();
    if (a.sizes() != e.sizes() || a.scalar_type() != e.scalar_type()) {
        return false;
    }
    const auto bytes = static_cast<size_t>(a.numel()) * a.element_size();
    if (bytes == 0) {
        return true;
    }
    return std::memcmp(a.const_data_ptr(), e.const_data_ptr(), bytes) == 0;
}

/// 复刻 infer/vc/pipeline.py 里 index_rate != 0 时的混合：
///   score, ix = index.search(npy, k=8)
///   weight = square(1 / score); weight /= weight.sum(axis=1, keepdims=True)
///   npy = sum(index_vectors[ix] * weight[..., None], axis=1)
///
/// 说明：
///   - ids 为 -1 的位置是 faiss 给“候选不足 k 个”的填充值，其权重是
///     (1 / FLT_MAX)^2 ~ 8.6e-77，对 float32 结果没有任何贡献，这里直接跳过
///     （参考数据里唯一一行带 -1，跳过与 Python 的负下标行为在 float32 下等价）。
///   - score == 0 时 Python 会得到 inf/nan；参考数据已避免，这里防御性地跳过。
torch::Tensor python_formula_mix(const torch::Tensor& vectors,
                                 const torch::Tensor& scores,
                                 const torch::Tensor& ids) {
    const auto weights_source = scores.detach().to(torch::kCPU).to(torch::kFloat64).contiguous();
    const auto ids_cpu = ids.detach().to(torch::kCPU).to(torch::kInt64).contiguous();
    const auto vectors_cpu = vectors.detach().to(torch::kCPU).to(torch::kFloat64).contiguous();
    const int64_t rows = weights_source.size(0);
    const int64_t k = weights_source.size(1);
    const int64_t dimension = vectors_cpu.size(1);
    auto result = torch::zeros({rows, dimension},
                               torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));

    const double* const raw_scores = weights_source.const_data_ptr<double>();
    const int64_t* const raw_ids = ids_cpu.const_data_ptr<int64_t>();
    const double* const raw_vectors = vectors_cpu.const_data_ptr<double>();
    float* const out = result.data_ptr<float>();

    std::vector<double> weights(static_cast<size_t>(k), 0.0);
    std::vector<double> accumulator(static_cast<size_t>(dimension), 0.0);
    for (int64_t row = 0; row < rows; ++row) {
        std::fill(weights.begin(), weights.end(), 0.0);
        double weight_sum = 0.0;
        for (int64_t column = 0; column < k; ++column) {
            if (raw_ids[row * k + column] < 0) {
                continue;
            }
            const double score = raw_scores[row * k + column];
            if (!(score > 0.0)) {
                continue;  // 防御 score == 0 / nan：Python 侧会得到 inf
            }
            const double inverse = 1.0 / score;
            const double weight = inverse * inverse;
            if (!std::isfinite(weight)) {
                continue;
            }
            weights[static_cast<size_t>(column)] = weight;
            weight_sum += weight;
        }
        if (!(weight_sum > 0.0)) {
            continue;  // 整行都没有有效结果（参考数据不会出现）
        }
        std::fill(accumulator.begin(), accumulator.end(), 0.0);
        for (int64_t column = 0; column < k; ++column) {
            if (weights[static_cast<size_t>(column)] == 0.0) {
                continue;
            }
            const double weight = weights[static_cast<size_t>(column)] / weight_sum;
            const int64_t id = raw_ids[row * k + column];
            if (id < 0 || id >= vectors_cpu.size(0)) {
                continue;
            }
            const double* const vector = raw_vectors + id * dimension;
            for (int64_t index = 0; index < dimension; ++index) {
                accumulator[static_cast<size_t>(index)] += weight * vector[index];
            }
        }
        for (int64_t index = 0; index < dimension; ++index) {
            out[row * dimension + index] = static_cast<float>(accumulator[static_cast<size_t>(index)]);
        }
    }
    return result;
}

/// 可选的 index_meta.txt：核对 dimension()/count()/nlist()/nprobe()。
void check_metadata(const std::filesystem::path& dir,
                    const rvc::index::FaissIndex& index,
                    Checks& checks) {
    std::ifstream stream(dir / "index_meta.txt");
    if (!stream) {
        std::printf("[index] 无 index_meta.txt，跳过 nlist/nprobe 元数据核对\n");
        return;
    }
    std::string key;
    long long expected = 0;
    while (stream >> key >> expected) {
        int64_t actual = 0;
        if (key == "d") {
            actual = index.dimension();
        } else if (key == "ntotal") {
            actual = index.count();
        } else if (key == "nlist") {
            actual = index.nlist();
        } else if (key == "nprobe") {
            actual = index.nprobe();
        } else {
            checks.fail("meta_" + key, "unknown key");
            continue;
        }
        checks.require(actual == expected, "meta_" + key,
                       std::string("actual ") + std::to_string(actual) + " vs expected " +
                           std::to_string(expected));
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::filesystem::path dir =
        argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path("rvc_cpp/out/ref/index");
    std::printf("[index] 参考目录: %s\n", dir.string().c_str());

    auto refs = rvc::io::load_reference_set(dir);
    if (!refs) {
        std::printf("[FATAL] %s\n", refs.error().c_str());
        return 2;
    }
    std::printf("[index] 参考张量 %zu 个\n", refs->tensors.size());

    auto loaded = rvc::index::FaissIndex::load(dir / "test.index");
    if (!loaded) {
        std::printf("[FAIL] load: %s\n", loaded.error().c_str());
        return 1;
    }
    const rvc::index::FaissIndex& index = **loaded;
    std::printf("[index] d=%lld ntotal=%lld nlist=%lld nprobe=%lld\n",
                static_cast<long long>(index.dimension()), static_cast<long long>(index.count()),
                static_cast<long long>(index.nlist()), static_cast<long long>(index.nprobe()));

    rvc::test::Report report;
    Checks checks;

    bool references_ok = true;
    for (const char* name : {"queries", "search_scores", "search_ids", "vectors", "mixed"}) {
        if (!refs->contains(name)) {
            checks.fail(std::string("reference_") + name, "missing from manifest.json");
            references_ok = false;
        }
    }
    if (!references_ok) {
        std::printf("[FAIL] 参考数据缺少必需张量\n");
        return 1;
    }
    check_metadata(dir, index, checks);

    const torch::Tensor& reference_queries = refs->at("queries");
    const torch::Tensor& reference_scores = refs->at("search_scores");
    const torch::Tensor& reference_ids = refs->at("search_ids");
    const torch::Tensor& reference_vectors = refs->at("vectors");
    const torch::Tensor& reference_mixed = refs->at("mixed");

    // dimension()/count() 必须与 reconstruct_n 的参考张量形状一致。
    checks.require(index.dimension() == reference_vectors.size(1), "dimension_matches_ref",
                   std::string("actual ") + std::to_string(index.dimension()) + " vs expected " +
                       std::to_string(reference_vectors.size(1)));
    checks.require(index.count() == reference_vectors.size(0), "count_matches_ref",
                   std::string("actual ") + std::to_string(index.count()) + " vs expected " +
                       std::to_string(reference_vectors.size(0)));

    // ---- 1. reconstruct_n(0, ntotal) 逐 bit 相同 ----
    const auto vectors = index.vectors();
    report.check("vectors", vectors, reference_vectors, kVectorTolerance);
    checks.require(bit_exact(vectors, reference_vectors), "vectors_bitwise",
                   "reconstruct_n 结果与 vectors.bin 不是逐 bit 相同");

    // ---- 2. search(queries, 8) ----
    const auto [scores, ids] = index.search(reference_queries, kSearchK);
    checks.require(scores.scalar_type() == at::kFloat && ids.scalar_type() == at::kLong,
                   "search_dtypes", "scores 必须是 float32、ids 必须是 int64");
    report.check("search_ids", ids, reference_ids, 0.0);
    report.check("search_scores", scores, reference_scores, kScoreTolerance);

    // ---- 3. Python 混合公式（index_rate 路径）----
    const auto mixed = python_formula_mix(vectors, scores, ids);
    report.check("mixed", mixed, reference_mixed, kMixedTolerance);

    // ---- 4. 防御性检查：坏文件 / 坏参数必须报错，padding 必须是 (-1, FLT_MAX) ----
    const auto [wide_scores, wide_ids] = index.search(reference_queries, 16);
    checks.require(wide_scores.size(1) == 16 && wide_ids.size(1) == 16, "search_k16_shape",
                   "k=16 时输出形状应为 [N, 16]");
    if (wide_scores.sizes() == wide_ids.sizes()) {
        const auto missing_ids = wide_ids.eq(-1);
        const auto missing_scores =
            wide_scores.eq(std::numeric_limits<float>::max());
        checks.require(missing_ids.equal(missing_scores), "search_padding",
                       "缺失位置必须同时是 id=-1 / score=FLT_MAX");
    }

    const auto missing_file = rvc::index::FaissIndex::load(dir / "does_not_exist.index");
    checks.require(!missing_file.has_value(), "load_missing_file",
                   "不存在的 .index 应当返回错误");
    const auto non_index_file = rvc::index::FaissIndex::load(dir / "manifest.json");
    checks.require(!non_index_file.has_value(), "load_non_index_file",
                   "非 faiss 索引文件应当返回错误");

    // 截断文件必须报错而不是越界读（保留前一半字节，最多 1024）。
    {
        std::error_code size_error;
        const auto file_size = std::filesystem::file_size(dir / "test.index", size_error);
        const auto keep = size_error ? uintmax_t{0}
                                     : std::min<uintmax_t>(1024, file_size / 2);
        if (keep > 0) {
            std::ifstream source(dir / "test.index", std::ios::binary);
            std::vector<char> head(static_cast<size_t>(keep));
            source.read(head.data(), static_cast<std::streamsize>(head.size()));
            const auto truncated_path =
                std::filesystem::temp_directory_path() / "rvc_cpp_index_truncated.index";
            std::ofstream sink(truncated_path, std::ios::binary);
            sink.write(head.data(), static_cast<std::streamsize>(source.gcount()));
            sink.close();
            const auto truncated = rvc::index::FaissIndex::load(truncated_path);
            checks.require(!truncated.has_value(), "load_truncated_file",
                           "截断的 .index 应当返回错误");
            std::error_code remove_error;
            std::filesystem::remove(truncated_path, remove_error);
        } else {
            std::printf("[index] test.index 太小，跳过截断文件检查\n");
        }
    }

    bool rejected_1d = false;
    try {
        (void)index.search(reference_queries.select(0, 0), kSearchK);
    } catch (const std::invalid_argument&) {
        rejected_1d = true;
    } catch (const std::exception&) {
    }
    checks.require(rejected_1d, "search_rejects_1d", "1-D queries 应当抛 std::invalid_argument");

    bool rejected_zero_k = false;
    try {
        (void)index.search(reference_queries, 0);
    } catch (const std::invalid_argument&) {
        rejected_zero_k = true;
    } catch (const std::exception&) {
    }
    checks.require(rejected_zero_k, "search_rejects_zero_k", "k=0 应当抛 std::invalid_argument");

    const int failures = report.failures() + checks.failures();
    std::printf("[index] %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
