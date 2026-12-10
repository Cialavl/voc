// test_index_writer.cpp —— M-T4 faiss IndexIVFFlat 写入器（rvc::index::build_ivf_index）测试。
//
// 测试 target：rvc_test_index_writer
//   （lib/rvc/CMakeLists.txt 的 RVC_BUILD_DEV_TESTS 分支；产物 out/bin/rvc_test_index_writer.exe）
// 构建：
//   cmake --build out/build/voc --config Release \
//       --target rvc_test_index_writer --parallel 12
// 运行（从 RVC 仓库根目录或任意目录均可，输出目录按 exe 位置解析）：
//   out/bin/rvc_test_index_writer.exe [输出目录]
//   缺省输出目录 = <exe>/../tmp/index_writer_test（即 voc/out/tmp/index_writer_test），
//   可用环境变量 RVC_INDEX_WRITER_OUT 覆盖。
//
// 覆盖内容：
//   1) N=2000, d=768, nlist=64 构建：耗时 < 5 s（打印毫秒数与文件大小）；
//   2) FaissIndex::load：dimension/count/nlist/nprobe 正确，vectors() 与输入逐 bit 相同；
//   3) Python faiss（refenv）读取同一个 .index：前 20 query 的 ids/scores 与 C++ reader
//      完全一致（ids 逐元素、scores max_abs <= 1e-5），并交叉校验 reconstruct_n 前 32 行；
//   4) 确定性：相同输入/相同 seed 两次构建，.index 逐字节相同；
//   5) DirectMap Array 变体：C++ reader 与 Python faiss 都能读取；
//   6) 参数错误（N<nlist / 空向量 / d<=0 / 1-D / nlist<=0 / nprobe<=0 / 非有限值 /
//      IO 失败）返回明确错误、不崩溃、不留 .tmp；
//   7) BuildLog 进度回调：init/kmeans/assign/write 阶段齐全、done 单调递增；
//   8) 空簇安全：所有向量完全相同时初始 centroid 全同（每轮都有空簇），
//      重新分配最远点后仍能构建出可读、可搜索的索引（无 NaN / 空倒排表问题）。
//   9) kmeans_iters=0 / float64 / 非连续输入 / verbose 路径；
//  10) 官方 train/train_index.py 命名 helper：make/parse roundtrip（trained/added、
//      有/无 spkid、experiment 含下划线）、matches_index_for_experiment 正反例；
//  11) 预聚类触发：N > 200000 跑 MiniBatchKMeans（shape/确定性/log 阶段），
//      N == threshold 不聚类且与输入逐 bit 一致；
//  12) 官方两步构建：train_ivf 写 trained 索引（FaissIndex::load / count==0 /
//      load_trained_centroids 逐 bit）→ build_ivf_index_from_centroids 写 added
//      索引（重建逐 bit / 自查询 top1 == 行号 / 空倒排表允许）；
//  13) save_features_npy：numpy .npy v1.0 magic/version/header shape/64 字节对齐/
//      数据区长度与小端 float32 内容（不调用 python）。
//
// Python 交叉校验依赖（缺失时打印 [SKIP] 并复用已有 python_ref；不算失败）：
//   - refenv Python（含 faiss-cpu）：环境变量 RVC_REFENV_PYTHON，或
//     cwd/rvc_cpp/tools/refenv/.pixi/envs/default/python.exe，或
//     <exe>/../../Retrieval-based-Voice-Conversion-WebUI/rvc_cpp/tools/refenv/.pixi/envs/default/python.exe
//     （新布局：RVC 仓库在 voc/Retrieval-based-Voice-Conversion-WebUI；旧布局 <exe>/../../../ 候选保留）；
//   - 参考脚本 code/tools/ref/dump_index_writer_ref.py：环境变量 RVC_INDEX_WRITER_REF_SCRIPT，
//     或 <exe>/../../code/tools/ref/dump_index_writer_ref.py 等候选路径。
// 手工生成参考（在 voc 根目录）：
//   Retrieval-based-Voice-Conversion-WebUI/rvc_cpp/tools/refenv/.pixi/envs/default/python.exe \
//       code/tools/ref/dump_index_writer_ref.py --index out/tmp/index_writer_test/test.index \
//       --queries out/tmp/index_writer_test/queries.bin --out out/tmp/index_writer_test/python_ref

#include "rvc/index/index.hpp"
#include "rvc/index/index_naming.hpp"
#include "rvc/index/index_writer.hpp"
#include "test_util.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <process.h>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <windows.h>

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr int64_t kSearchK = 8;
constexpr double kScoreTolerance = 1e-5;
constexpr double kBuildTimeLimitSeconds = 5.0;
constexpr int kQueryCount = 20;

/// 额外的非 Report 断言（错误路径、IO、确定性、回调等）。
class Checks {
 public:
    void pass(const std::string& name) { std::printf("[PASS] %-28s ok\n", name.c_str()); }

    void fail(const std::string& name, const std::string& detail) {
        ++failures_;
        std::printf("[FAIL] %-28s %s\n", name.c_str(), detail.c_str());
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

double milliseconds_between(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

fs::path executable_directory() {
    wchar_t buffer[32768];
    const DWORD length = GetModuleFileNameW(nullptr, buffer, static_cast<DWORD>(std::size(buffer)));
    if (length == 0 || length >= std::size(buffer)) {
        return fs::current_path();
    }
    return fs::path(std::wstring(buffer, length)).parent_path();
}

fs::path resolve_output_dir(int argc, char** argv) {
    if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
        return fs::absolute(fs::path(argv[1]));
    }
    if (const char* env = std::getenv("RVC_INDEX_WRITER_OUT"); env != nullptr && env[0] != '\0') {
        return fs::absolute(fs::path(env));
    }
    // 默认 <exe>/../tmp/index_writer_test（exe 在 out/bin，故为 out/tmp/index_writer_test）。
    return fs::absolute(executable_directory() / "../tmp/index_writer_test");
}

/// 依次尝试若干候选路径，返回第一个存在的文件；不存在返回空路径。
fs::path first_existing(const std::vector<fs::path>& candidates) {
    for (const auto& candidate : candidates) {
        std::error_code error;
        if (fs::is_regular_file(candidate, error)) {
            return candidate;
        }
    }
    return {};
}

fs::path find_refenv_python() {
    if (const char* env = std::getenv("RVC_REFENV_PYTHON"); env != nullptr && env[0] != '\0') {
        const fs::path configured(env);
        std::error_code error;
        if (fs::is_regular_file(configured, error)) {
            return configured;
        }
        std::printf("[test] RVC_REFENV_PYTHON=%s 不存在\n", env);
    }
    const fs::path exe = executable_directory();
    const fs::path cwd = fs::current_path();
    const std::vector<fs::path> candidates = {
        // 从 RVC 仓库根目录运行：rvc_cpp/tools/refenv/...
        cwd / "rvc_cpp/tools/refenv/.pixi/envs/default/python.exe",
        cwd / "../rvc_cpp/tools/refenv/.pixi/envs/default/python.exe",
        cwd / "../../rvc_cpp/tools/refenv/.pixi/envs/default/python.exe",
        // 从 voc 根目录运行：新布局 RVC 仓库在 voc/Retrieval-based-Voice-Conversion-WebUI
        cwd / "Retrieval-based-Voice-Conversion-WebUI/rvc_cpp/tools/refenv/.pixi/envs/default/python.exe",
        // voc/out/bin 上溯两级为 voc，新布局 RVC 仓库与其并列（../../Retrieval...）
        exe / "../../Retrieval-based-Voice-Conversion-WebUI/rvc_cpp/tools/refenv/.pixi/envs/default/python.exe",
        // 旧布局（Desktop 下 voc 与 RVC 仓库并列）：保留候选，无害
        exe / "../../../Retrieval-based-Voice-Conversion-WebUI/rvc_cpp/tools/refenv/.pixi/envs/default/python.exe",
        exe / "../../../../Retrieval-based-Voice-Conversion-WebUI/rvc_cpp/tools/refenv/.pixi/envs/default/python.exe",
        // 万一 refenv 被复制进 voc 工程
        exe / "../tools/refenv/.pixi/envs/default/python.exe",
        cwd / "tools/refenv/.pixi/envs/default/python.exe",
    };
    return first_existing(candidates);
}

fs::path find_reference_script() {
    if (const char* env = std::getenv("RVC_INDEX_WRITER_REF_SCRIPT"); env != nullptr && env[0] != '\0') {
        const fs::path configured(env);
        std::error_code error;
        if (fs::is_regular_file(configured, error)) {
            return configured;
        }
        std::printf("[test] RVC_INDEX_WRITER_REF_SCRIPT=%s 不存在\n", env);
    }
    const fs::path exe = executable_directory();
    const fs::path cwd = fs::current_path();
    const std::vector<fs::path> candidates = {
        exe / "../../code/tools/ref/dump_index_writer_ref.py",  // exe=out/bin → voc/code/tools/ref
        exe / "../../../code/tools/ref/dump_index_writer_ref.py",
        cwd / "code/tools/ref/dump_index_writer_ref.py",        // cwd=voc 根
        cwd / "../code/tools/ref/dump_index_writer_ref.py",     // cwd=voc/code/lib/rvc
        cwd / "../../code/tools/ref/dump_index_writer_ref.py",  // cwd=voc/code/lib
        cwd / "../../../code/tools/ref/dump_index_writer_ref.py",
    };
    return first_existing(candidates);
}

int run_python_reference(const fs::path& python,
                         const fs::path& script,
                         const fs::path& index_path,
                         const fs::path& queries_path,
                         const fs::path& ref_dir,
                         int k,
                         int n) {
    std::vector<std::wstring> arguments;
    arguments.push_back(python.wstring());
    arguments.push_back(script.wstring());
    arguments.push_back(L"--index");
    arguments.push_back(index_path.wstring());
    arguments.push_back(L"--queries");
    arguments.push_back(queries_path.wstring());
    arguments.push_back(L"--out");
    arguments.push_back(ref_dir.wstring());
    arguments.push_back(L"--k");
    arguments.push_back(std::to_wstring(k));
    arguments.push_back(L"--n");
    arguments.push_back(std::to_wstring(n));
    std::vector<const wchar_t*> argv;
    argv.reserve(arguments.size() + 1);
    for (const auto& argument : arguments) {
        argv.push_back(argument.c_str());
    }
    argv.push_back(nullptr);
    std::printf("[test] python: %s\n", python.string().c_str());
    const intptr_t status = _wspawnvp(_P_WAIT, argv[0], argv.data());
    if (status == -1) {
        std::printf("[test] spawn python 失败，errno=%d\n", errno);
        return -1;
    }
    return static_cast<int>(status);
}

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

bool write_float_tensor(const fs::path& path, const torch::Tensor& tensor) {
    const auto cpu = tensor.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        return false;
    }
    const auto bytes = static_cast<size_t>(cpu.numel()) * sizeof(float);
    stream.write(reinterpret_cast<const char*>(cpu.const_data_ptr<float>()),
                 static_cast<std::streamsize>(bytes));
    return static_cast<bool>(stream);
}

bool files_equal(const fs::path& lhs, const fs::path& rhs) {
    std::ifstream left(lhs, std::ios::binary);
    std::ifstream right(rhs, std::ios::binary);
    if (!left || !right) {
        return false;
    }
    const std::vector<char> left_bytes((std::istreambuf_iterator<char>(left)),
                                       std::istreambuf_iterator<char>());
    const std::vector<char> right_bytes((std::istreambuf_iterator<char>(right)),
                                        std::istreambuf_iterator<char>());
    return left_bytes == right_bytes;
}

bool remove_path(const fs::path& path) {
    std::error_code error;
    fs::remove_all(path, error);
    return !error;
}

struct BuildRun {
    bool ok = false;
    std::string error;
    double milliseconds = 0.0;
    std::uintmax_t file_size = 0;
};

BuildRun build_and_time(const torch::Tensor& vectors,
                        const fs::path& out,
                        const rvc::index::IvfBuildOptions& options,
                        const rvc::index::BuildLog& log = {}) {
    BuildRun run;
    const auto begin = Clock::now();
    auto result = rvc::index::build_ivf_index(vectors, out, options, log);
    const auto end = Clock::now();
    run.milliseconds = milliseconds_between(begin, end);
    if (!result) {
        run.error = std::move(result.error());
        return run;
    }
    run.ok = true;
    std::error_code error;
    run.file_size = fs::file_size(out, error);
    if (error) {
        run.ok = false;
        run.error = "file_size failed: " + error.message();
    }
    return run;
}

/// BuildLog 捕获：检查阶段齐全、done 单调。
struct LogCapture {
    std::vector<std::string> stages;
    std::vector<int> done;
    std::vector<float> losses;
    std::vector<int> totals;
    int init_calls = 0;
    int kmeans_calls = 0;
    int assign_calls = 0;
    int write_calls = 0;

    void operator()(int done_value, int total, float loss, const std::string& stage) {
        stages.push_back(stage);
        done.push_back(done_value);
        totals.push_back(total);
        losses.push_back(loss);
        if (stage == "init") {
            ++init_calls;
        } else if (stage == "kmeans") {
            ++kmeans_calls;
        } else if (stage == "assign") {
            ++assign_calls;
        } else if (stage == "write") {
            ++write_calls;
        }
    }

    bool kmeans_done_increasing() const {
        int previous = 0;
        for (size_t index = 0; index < stages.size(); ++index) {
            if (stages[index] != "kmeans") {
                continue;
            }
            if (done[index] != previous + 1 || done[index] > totals[index]) {
                return false;
            }
            previous = done[index];
        }
        return true;
    }
};

/// 加载 Python 参考目录并和 C++ reader 的结果对齐。
bool compare_python_reference(rvc::test::Report& report,
                              Checks& checks,
                              const std::string& prefix,
                              const fs::path& ref_dir,
                              const torch::Tensor& cpp_queries,
                              const torch::Tensor& cpp_scores,
                              const torch::Tensor& cpp_ids,
                              const torch::Tensor& cpp_vectors) {
    auto refs = rvc::io::load_reference_set(ref_dir);
    if (!refs) {
        checks.fail(prefix + "_ref_load", refs.error());
        return false;
    }
    for (const char* name : {"search_ids", "search_scores"}) {
        if (!refs->contains(name)) {
            checks.fail(prefix + "_ref_missing", std::string("manifest 缺少 ") + name);
            return false;
        }
    }
    report.check(prefix + "_ids", cpp_ids, refs->at("search_ids"), 0.0);
    report.check(prefix + "_scores", cpp_scores, refs->at("search_scores"), kScoreTolerance);
    if (refs->contains("queries")) {
        report.check(prefix + "_queries_echo", cpp_queries, refs->at("queries"), 0.0);
    }
    if (refs->contains("reconstruct")) {
        const auto& python_vectors = refs->at("reconstruct");
        const int64_t rows = python_vectors.size(0);
        if (rows >= 0 && rows <= cpp_vectors.size(0)) {
            report.check(prefix + "_reconstruct", cpp_vectors.narrow(0, 0, rows), python_vectors, 0.0);
        } else {
            checks.fail(prefix + "_reconstruct_shape",
                        std::string("reconstruct rows ") + std::to_string(rows) + " vs ntotal " +
                            std::to_string(cpp_vectors.size(0)));
        }
    }
    checks.pass(prefix + "_crosscheck");
    return true;
}

/// 主 index 的 queries（前 16 条训练特征 + 0.05 噪声，后 4 条纯随机）与搜索。
torch::Tensor make_queries(const torch::Tensor& vectors, int64_t seed) {
    torch::manual_seed(seed);
    const int64_t near_count = std::min<int64_t>(16, vectors.size(0));
    const int64_t random_count = kQueryCount - near_count;
    auto near_queries = vectors.narrow(0, 0, near_count) +
                        torch::randn({near_count, vectors.size(1)},
                                     torch::TensorOptions().dtype(torch::kFloat32)) *
                            0.05F;
    auto random_queries = torch::randn({random_count, vectors.size(1)},
                                       torch::TensorOptions().dtype(torch::kFloat32)) *
                          0.3F;
    return torch::cat({near_queries, random_queries}, 0).contiguous();
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const fs::path out_dir = resolve_output_dir(argc, argv);
    std::printf("[test] 输出目录: %s\n", out_dir.string().c_str());
    std::error_code create_error;
    fs::create_directories(out_dir, create_error);
    if (create_error) {
        std::printf("[FATAL] 无法创建输出目录 %s: %s\n", out_dir.string().c_str(),
                    create_error.message().c_str());
        return 2;
    }
    std::printf("[test] torch: %s (%d threads)\n", TORCH_VERSION, at::get_num_threads());

    rvc::test::Report report;
    Checks checks;

    // ---- 0) 参数错误：必须返回明确错误、不崩溃、不留临时文件 ----
    {
        const fs::path error_dir = out_dir / "errors";
        remove_path(error_dir);
        fs::create_directories(error_dir);
        auto expect_error = [&checks](const std::string& name, auto&& build_call,
                                      const std::string& expected_substring) {
            bool returned_error = false;
            std::string message = "unexpected success";
            try {
                auto result = build_call();
                if (!result) {
                    returned_error = true;
                    message = result.error();
                }
            } catch (const std::exception& error) {
                returned_error = true;
                message = std::string("exception: ") + error.what();
            }
            const bool matched = message.find(expected_substring) != std::string::npos;
            checks.require(returned_error && matched, name,
                           "期望包含 '" + expected_substring + "' 的错误，实际: " + message);
        };

        rvc::index::IvfBuildOptions options;
        options.nlist = 64;

        expect_error("error_n_lt_nlist",
                     [&] {
                         return rvc::index::build_ivf_index(
                             torch::randn({10, 8}, torch::TensorOptions().dtype(torch::kFloat32)),
                             error_dir / "n_lt_nlist.index", options);
                     },
                     "nlist");
        expect_error("error_empty_vectors",
                     [&] {
                         options.nlist = 1;
                         return rvc::index::build_ivf_index(
                             torch::empty({0, 8}, torch::TensorOptions().dtype(torch::kFloat32)),
                             error_dir / "empty.index", options);
                     },
                     "empty");
        expect_error("error_zero_dimension",
                     [&] {
                         return rvc::index::build_ivf_index(
                             torch::empty({10, 0}, torch::TensorOptions().dtype(torch::kFloat32)),
                             error_dir / "zero_dim.index", options);
                     },
                     "dimension");
        expect_error("error_one_dimensional",
                     [&] {
                         return rvc::index::build_ivf_index(
                             torch::randn({10}, torch::TensorOptions().dtype(torch::kFloat32)),
                             error_dir / "one_dim.index", options);
                     },
                     "2-D");
        expect_error("error_undefined_tensor",
                     [&] {
                         return rvc::index::build_ivf_index(torch::Tensor(), error_dir / "undefined.index",
                                                            options);
                     },
                     "undefined");
        expect_error("error_nlist_zero",
                     [&] {
                         options.nlist = 0;
                         return rvc::index::build_ivf_index(
                             torch::randn({10, 8}, torch::TensorOptions().dtype(torch::kFloat32)),
                             error_dir / "nlist_zero.index", options);
                     },
                     "nlist");
        expect_error("error_nprobe_zero",
                     [&] {
                         options.nlist = 2;
                         options.nprobe = 0;
                         return rvc::index::build_ivf_index(
                             torch::randn({10, 8}, torch::TensorOptions().dtype(torch::kFloat32)),
                             error_dir / "nprobe_zero.index", options);
                     },
                     "nprobe");
        expect_error("error_negative_iters",
                     [&] {
                         options.nprobe = 1;
                         options.kmeans_iters = -1;
                         return rvc::index::build_ivf_index(
                             torch::randn({10, 8}, torch::TensorOptions().dtype(torch::kFloat32)),
                             error_dir / "negative_iters.index", options);
                     },
                     "kmeans_iters");
        expect_error("error_non_finite",
                     [&] {
                         options.kmeans_iters = 4;
                         auto bad = torch::randn({20, 8}, torch::TensorOptions().dtype(torch::kFloat32));
                         bad.index_put_({0, 0}, std::numeric_limits<float>::quiet_NaN());
                         return rvc::index::build_ivf_index(bad, error_dir / "non_finite.index", options);
                     },
                     "non-finite");
        // 输出路径是已存在目录：rename 失败必须报错且删掉 .tmp。
        expect_error("error_out_is_directory",
                     [&] {
                         return rvc::index::build_ivf_index(
                             torch::randn({20, 8}, torch::TensorOptions().dtype(torch::kFloat32)), error_dir,
                             options);
                     },
                     "directory");
        checks.require(!fs::exists(fs::path(error_dir.string() + ".tmp")), "error_no_temp_left",
                       "失败后不应残留 .tmp");
        checks.require(!fs::exists(error_dir / "n_lt_nlist.index"), "error_no_partial_index",
                       "参数错误不应产生 .index");
    }

    // ---- 1) 预热 + 主用例：N=2000, d=768, nlist=64 ----
    {
        rvc::index::IvfBuildOptions warmup;
        warmup.nlist = 2;
        warmup.kmeans_iters = 1;
        const auto warmup_run = build_and_time(
            torch::randn({128, 8}, torch::TensorOptions().dtype(torch::kFloat32)),
            out_dir / "warmup.index", warmup);
        checks.require(warmup_run.ok, "warmup_build", warmup_run.error);
        std::printf("[test] warmup: %.1f ms\n", warmup_run.milliseconds);
    }

    torch::manual_seed(7);
    const torch::Tensor vectors =
        torch::randn({2000, 768}, torch::TensorOptions().dtype(torch::kFloat32)) * 0.3F;
    rvc::index::IvfBuildOptions options;
    options.nlist = 64;
    options.kmeans_iters = 10;
    options.seed = 1234;
    LogCapture log;
    const fs::path main_index = out_dir / "test.index";
    remove_path(main_index);
    const auto main_run = build_and_time(vectors, main_index, options,
                                         [&log](int done, int total, float loss, const std::string& stage) {
                                             log(done, total, loss, stage);
                                         });
    std::printf("[test] build N=2000 d=768 nlist=64 iters=10: %.1f ms, file=%llu bytes\n",
                main_run.milliseconds, static_cast<unsigned long long>(main_run.file_size));
    checks.require(main_run.ok, "build_ok", main_run.error);
    checks.require(main_run.milliseconds < kBuildTimeLimitSeconds * 1000.0, "build_under_5s",
                   std::to_string(main_run.milliseconds) + " ms >= 5000 ms");
    checks.require(main_run.file_size > 0, "build_file_size",
                   "文件为空: " + main_index.string());
    checks.require(log.init_calls >= 1, "log_init", "没有收到 init 阶段回调");
    checks.require(log.kmeans_calls == options.kmeans_iters, "log_kmeans",
                   "kmeans 回调 " + std::to_string(log.kmeans_calls) + " 次，期望 " +
                       std::to_string(options.kmeans_iters));
    checks.require(log.kmeans_done_increasing(), "log_kmeans_progress",
                   "kmeans done 不是 1..N 单调递增");
    checks.require(log.assign_calls >= 1, "log_assign", "没有收到 assign 阶段回调");
    checks.require(log.write_calls >= 1, "log_write", "没有收到 write 阶段回调");
    if (!main_run.ok) {
        std::printf("[test] 构建失败，跳过后续检查\n");
        return 1;
    }

    // ---- 2) C++ reader 读回：元数据 / vectors 逐 bit / search ----
    auto loaded = rvc::index::FaissIndex::load(main_index);
    checks.require(loaded.has_value(), "load_ok", loaded ? std::string{} : loaded.error());
    if (!loaded) {
        return 1;
    }
    const rvc::index::FaissIndex& index = **loaded;
    std::printf("[test] reader: d=%lld ntotal=%lld nlist=%lld nprobe=%lld\n",
                static_cast<long long>(index.dimension()), static_cast<long long>(index.count()),
                static_cast<long long>(index.nlist()), static_cast<long long>(index.nprobe()));
    checks.require(index.dimension() == 768 && index.count() == 2000 && index.nlist() == 64 &&
                       index.nprobe() == 1,
                   "reader_metadata", "dimension/count/nlist/nprobe 与构建参数不一致");

    const torch::Tensor reconstructed = index.vectors();
    report.check("reconstruct_vectors", reconstructed, vectors, 0.0);
    checks.require(bit_exact(reconstructed, vectors), "reconstruct_bitwise",
                   "vectors() 与输入向量不是逐 bit 相同");

    const torch::Tensor queries = make_queries(vectors, 11);
    const auto [cpp_scores, cpp_ids] = index.search(queries, kSearchK);
    checks.require(cpp_scores.size(0) == kQueryCount && cpp_scores.size(1) == kSearchK &&
                       cpp_ids.size(0) == kQueryCount && cpp_ids.size(1) == kSearchK,
                   "search_shape", "search 输出形状不是 [20, 8]");
    const fs::path queries_path = out_dir / "queries.bin";
    checks.require(write_float_tensor(queries_path, queries), "write_queries",
                   "无法写 " + queries_path.string());

    // ---- 3) Python faiss 交叉校验（读取同一个 .index 后重新 search）----
    const fs::path python = find_refenv_python();
    const fs::path script = find_reference_script();
    const fs::path python_ref_dir = out_dir / "python_ref";
    [[maybe_unused]] bool python_checked = false;
    if (!python.empty() && !script.empty()) {
        std::printf("[test] refenv python: %s\n", python.string().c_str());
        std::printf("[test] ref script:   %s\n", script.string().c_str());
        remove_path(python_ref_dir);
        const int status = run_python_reference(python, script, main_index, queries_path, python_ref_dir,
                                                static_cast<int>(kSearchK), kQueryCount);
        if (status != 0) {
            checks.fail("python_script", "python 脚本退出码 " + std::to_string(status));
        } else {
            python_checked = compare_python_reference(report, checks, "python", python_ref_dir, queries,
                                                      cpp_scores, cpp_ids, reconstructed);
        }
    } else {
        if (fs::exists(python_ref_dir / "manifest.json")) {
            std::printf("[test] 未找到 refenv python/脚本，复用已有参考: %s\n",
                        python_ref_dir.string().c_str());
            python_checked = compare_python_reference(report, checks, "python", python_ref_dir, queries,
                                                      cpp_scores, cpp_ids, reconstructed);
        } else {
            std::printf("[SKIP] python_crosscheck：未找到 refenv python 或参考脚本\n");
            std::printf("       手工生成: <refenv python> code/tools/ref/dump_index_writer_ref.py "
                        "--index %s --queries %s --out %s\n",
                        main_index.string().c_str(), queries_path.string().c_str(),
                        python_ref_dir.string().c_str());
        }
    }
    // ---- 4) 确定性：同输入 / 同 seed 两次构建逐字节相同 ----
    const fs::path second_index = out_dir / "deterministic.index";
    remove_path(second_index);
    const auto second_run = build_and_time(vectors, second_index, options);
    checks.require(second_run.ok, "deterministic_build", second_run.error);
    if (second_run.ok) {
        checks.require(second_run.file_size == main_run.file_size, "deterministic_size",
                       "两次文件大小不同");
        checks.require(files_equal(main_index, second_index), "deterministic_bytes",
                       "同输入同 seed 两次构建的 .index 不是逐字节相同");
    }

    // ---- 5) DirectMap Array 变体：C++ reader + Python faiss 都能读 ----
    {
        torch::manual_seed(21);
        const torch::Tensor dm_vectors =
            torch::randn({300, 32}, torch::TensorOptions().dtype(torch::kFloat32)) * 0.3F;
        rvc::index::IvfBuildOptions dm_options;
        dm_options.nlist = 8;
        dm_options.kmeans_iters = 8;
        dm_options.seed = 42;
        dm_options.nprobe = 2;
        dm_options.direct_map_array = true;
        const fs::path dm_index = out_dir / "direct_map.index";
        remove_path(dm_index);
        const auto dm_run = build_and_time(dm_vectors, dm_index, dm_options);
        checks.require(dm_run.ok, "direct_map_build", dm_run.error);
        if (dm_run.ok) {
            auto dm_loaded = rvc::index::FaissIndex::load(dm_index);
            checks.require(dm_loaded.has_value(), "direct_map_load",
                           dm_loaded ? std::string{} : dm_loaded.error());
            if (dm_loaded) {
                const rvc::index::FaissIndex& dm_index_ref = **dm_loaded;
                checks.require(dm_index_ref.dimension() == 32 && dm_index_ref.count() == 300 &&
                                   dm_index_ref.nlist() == 8 && dm_index_ref.nprobe() == 2,
                               "direct_map_metadata", "DirectMap Array 变体元数据不一致");
                const torch::Tensor dm_reconstructed = dm_index_ref.vectors();
                checks.require(bit_exact(dm_reconstructed, dm_vectors), "direct_map_vectors_bitwise",
                               "DirectMap Array 变体 vectors() 与输入不逐 bit 相同");
                const torch::Tensor dm_queries = make_queries(dm_vectors, 22);
                const auto [dm_scores, dm_ids] = dm_index_ref.search(dm_queries, kSearchK);
                const fs::path dm_queries_path = out_dir / "direct_map_queries.bin";
                checks.require(write_float_tensor(dm_queries_path, dm_queries), "direct_map_write_queries",
                               "无法写 " + dm_queries_path.string());
                if (!python.empty() && !script.empty()) {
                    const fs::path dm_ref_dir = out_dir / "python_ref_direct_map";
                    remove_path(dm_ref_dir);
                    const int status =
                        run_python_reference(python, script, dm_index, dm_queries_path, dm_ref_dir,
                                             static_cast<int>(kSearchK), kQueryCount);
                    if (status != 0) {
                        checks.fail("direct_map_python_script",
                                    "python 脚本退出码 " + std::to_string(status));
                    } else {
                        compare_python_reference(report, checks, "direct_map_python", dm_ref_dir,
                                                 dm_queries, dm_scores, dm_ids, dm_reconstructed);
                    }
                }
            }
        }
    }

    // ---- 6) 空簇安全：所有向量完全相同时，初始 centroid 全同 => 每轮都有空簇 ----
    {
        const torch::Tensor identical =
            torch::full({50, 8}, 0.5F, torch::TensorOptions().dtype(torch::kFloat32));
        rvc::index::IvfBuildOptions identical_options;
        identical_options.nlist = 4;
        identical_options.kmeans_iters = 2;
        const fs::path identical_index = out_dir / "identical_vectors.index";
        remove_path(identical_index);
        const auto identical_run = build_and_time(identical, identical_index, identical_options);
        checks.require(identical_run.ok, "empty_cluster_build", identical_run.error);
        if (identical_run.ok) {
            auto identical_loaded = rvc::index::FaissIndex::load(identical_index);
            checks.require(identical_loaded.has_value(), "empty_cluster_load",
                           identical_loaded ? std::string{} : identical_loaded.error());
            if (identical_loaded) {
                const rvc::index::FaissIndex& identical_ref = **identical_loaded;
                checks.require(identical_ref.count() == 50 && identical_ref.nlist() == 4,
                               "empty_cluster_metadata", "空簇用例的元数据不一致");
                checks.require(bit_exact(identical_ref.vectors(), identical),
                               "empty_cluster_bitwise", "空簇用例的 vectors() 与输入不逐 bit 相同");
                // 修复空簇后每个倒排表都非空；nprobe=1 的查询至少能拿到 8 个候选。
                const torch::Tensor identical_queries = identical.narrow(0, 0, kQueryCount);
                const auto [identical_scores, identical_ids] =
                    identical_ref.search(identical_queries, kSearchK);
                checks.require(identical_ids.ge(0).all().item<bool>(), "empty_cluster_search",
                               "空簇修复后 search 仍有 -1 padding（倒排表为空）");
                checks.require(identical_scores.ge(0).all().item<bool>(), "empty_cluster_scores",
                               "空簇用例的 search 距离出现负值/NaN");
            }
        }
    }

    // ---- 7) 边界：N == nlist（每个倒排表至少 1 条）----
    {
        torch::manual_seed(51);
        const torch::Tensor boundary_vectors =
            torch::randn({8, 16}, torch::TensorOptions().dtype(torch::kFloat32)) * 0.3F;
        rvc::index::IvfBuildOptions boundary_options;
        boundary_options.nlist = 8;
        boundary_options.kmeans_iters = 3;
        const fs::path boundary_index = out_dir / "n_equals_nlist.index";
        remove_path(boundary_index);
        const auto boundary_run = build_and_time(boundary_vectors, boundary_index, boundary_options);
        checks.require(boundary_run.ok, "n_equals_nlist_build", boundary_run.error);
        if (boundary_run.ok) {
            auto boundary_loaded = rvc::index::FaissIndex::load(boundary_index);
            checks.require(boundary_loaded.has_value(), "n_equals_nlist_load",
                           boundary_loaded ? std::string{} : boundary_loaded.error());
            if (boundary_loaded) {
                const rvc::index::FaissIndex& boundary_ref = **boundary_loaded;
                checks.require(boundary_ref.count() == 8 && boundary_ref.nlist() == 8,
                               "n_equals_nlist_metadata", "N == nlist 的元数据不一致");
                checks.require(bit_exact(boundary_ref.vectors(), boundary_vectors),
                               "n_equals_nlist_bitwise", "N == nlist 的 vectors() 与输入不一致");
            }
        }
    }

    // ---- 8) max_vectors 只限制 kmeans 训练集，写入仍是全部向量 ----
    {
        torch::manual_seed(31);
        const torch::Tensor cap_vectors =
            torch::randn({500, 32}, torch::TensorOptions().dtype(torch::kFloat32)) * 0.3F;
        rvc::index::IvfBuildOptions cap_options;
        cap_options.nlist = 8;
        cap_options.kmeans_iters = 5;
        cap_options.max_vectors = 100;
        const fs::path cap_index = out_dir / "max_vectors.index";
        remove_path(cap_index);
        const auto cap_run = build_and_time(cap_vectors, cap_index, cap_options);
        checks.require(cap_run.ok, "max_vectors_build", cap_run.error);
        if (cap_run.ok) {
            auto cap_loaded = rvc::index::FaissIndex::load(cap_index);
            checks.require(cap_loaded.has_value(), "max_vectors_load",
                           cap_loaded ? std::string{} : cap_loaded.error());
            if (cap_loaded) {
                const rvc::index::FaissIndex& cap_ref = **cap_loaded;
                checks.require(cap_ref.count() == 500 && cap_ref.dimension() == 32,
                               "max_vectors_count", "max_vectors 不应减少写入向量数");
                checks.require(bit_exact(cap_ref.vectors(), cap_vectors), "max_vectors_bitwise",
                               "max_vectors 变体 vectors() 与输入不逐 bit 相同");
            }
        }
    }

    // ---- 9) kmeans_iters=0 / float64 / 非连续 / verbose 路径 ----
    {
        torch::manual_seed(41);
        const torch::Tensor edge_vectors =
            torch::randn({200, 16}, torch::TensorOptions().dtype(torch::kFloat32)) * 0.3F;
        rvc::index::IvfBuildOptions edge_options;
        edge_options.nlist = 4;
        edge_options.kmeans_iters = 0;  // 只初始化 + 一次分配
        edge_options.verbose = true;
        const fs::path edge_index = out_dir / "zero_iters.index";
        remove_path(edge_index);
        const auto edge_run = build_and_time(edge_vectors, edge_index, edge_options);
        checks.require(edge_run.ok, "zero_iters_build", edge_run.error);
        if (edge_run.ok) {
            auto edge_loaded = rvc::index::FaissIndex::load(edge_index);
            checks.require(edge_loaded.has_value(), "zero_iters_load",
                           edge_loaded ? std::string{} : edge_loaded.error());
            if (edge_loaded) {
                const rvc::index::FaissIndex& edge_ref = **edge_loaded;
                checks.require(edge_ref.count() == 200 && edge_ref.nlist() == 4, "zero_iters_metadata",
                               "kmeans_iters=0 的索引元数据不一致");
                checks.require(bit_exact(edge_ref.vectors(), edge_vectors), "zero_iters_bitwise",
                               "kmeans_iters=0 的 vectors() 与输入不逐 bit 相同");
            }
        }

        // float64 输入：内部转 float32 后写文件。
        const torch::Tensor double_vectors = edge_vectors.to(torch::kFloat64);
        const fs::path double_index = out_dir / "float64.index";
        remove_path(double_index);
        const auto double_run = build_and_time(double_vectors, double_index, edge_options);
        checks.require(double_run.ok, "float64_build", double_run.error);
        if (double_run.ok) {
            auto double_loaded = rvc::index::FaissIndex::load(double_index);
            checks.require(double_loaded.has_value(), "float64_load",
                           double_loaded ? std::string{} : double_loaded.error());
            if (double_loaded) {
                const rvc::index::FaissIndex& double_ref = **double_loaded;
                checks.require(double_ref.count() == 200 && double_ref.dimension() == 16,
                               "float64_metadata", "float64 输入转换后的元数据不一致");
                checks.require(bit_exact(double_ref.vectors(), edge_vectors), "float64_bitwise",
                               "float64 输入的 vectors() 与 float32 输入不一致");
            }
        }

        // 非连续输入（transpose 出来的 [N, d]）。
        const torch::Tensor non_contiguous =
            torch::randn({16, 200}, torch::TensorOptions().dtype(torch::kFloat32)).transpose(0, 1) * 0.3F;
        const fs::path non_contiguous_index = out_dir / "non_contiguous.index";
        remove_path(non_contiguous_index);
        const auto non_contiguous_run = build_and_time(non_contiguous, non_contiguous_index, edge_options);
        checks.require(non_contiguous_run.ok, "non_contiguous_build", non_contiguous_run.error);
        if (non_contiguous_run.ok) {
            auto non_contiguous_loaded = rvc::index::FaissIndex::load(non_contiguous_index);
            checks.require(non_contiguous_loaded.has_value(), "non_contiguous_load",
                           non_contiguous_loaded ? std::string{} : non_contiguous_loaded.error());
            if (non_contiguous_loaded) {
                const rvc::index::FaissIndex& non_contiguous_ref = **non_contiguous_loaded;
                checks.require(non_contiguous_ref.count() == 200 && non_contiguous_ref.dimension() == 16,
                               "non_contiguous_metadata", "非连续输入的元数据不一致");
                checks.require(bit_exact(non_contiguous_ref.vectors(), non_contiguous.contiguous()),
                               "non_contiguous_bitwise", "非连续输入的 vectors() 与输入不一致");
            }
        }
    }

    // ---- 10) 官方索引命名 helper（train/train_index.py 的 added_/trained_ 文件名）----
    {
        using rvc::index::IvfIndexNameParts;
        using rvc::index::make_ivf_index_name;
        using rvc::index::matches_index_for_experiment;
        using rvc::index::parse_ivf_index_name;

        IvfIndexNameParts trained_parts;
        trained_parts.trained = true;
        trained_parts.nlist = 64;
        trained_parts.nprobe = 1;
        trained_parts.experiment = "my_exp";
        trained_parts.version = "v2";
        const std::string trained_name = make_ivf_index_name(trained_parts);
        checks.require(trained_name == "trained_IVF64_Flat_nprobe_1_my_exp_v2.index",
                       "naming_make_trained", "实际: " + trained_name);
        const auto trained_parsed = parse_ivf_index_name(trained_name);
        checks.require(trained_parsed.has_value() && trained_parsed->trained &&
                           trained_parsed->nlist == 64 && trained_parsed->nprobe == 1 &&
                           trained_parsed->experiment == "my_exp" &&
                           trained_parsed->version == "v2" && !trained_parsed->speaker_id.has_value(),
                       "naming_parse_trained", "trained 名字解析字段不一致");
        if (trained_parsed) {
            checks.require(make_ivf_index_name(*trained_parsed) == trained_name,
                           "naming_roundtrip_trained", "trained 名字 roundtrip 不一致");
        }

        IvfIndexNameParts added_parts;
        added_parts.nlist = 128;
        added_parts.nprobe = 2;
        added_parts.experiment = "foo_bar_baz";
        added_parts.version = "v1";
        added_parts.speaker_id = 7;
        const std::string added_name = make_ivf_index_name(added_parts);
        checks.require(added_name == "added_IVF128_Flat_nprobe_2_foo_bar_baz_v1_spkid7.index",
                       "naming_make_added", "实际: " + added_name);
        const auto added_parsed = parse_ivf_index_name(added_name);
        checks.require(added_parsed.has_value() && !added_parsed->trained &&
                           added_parsed->nlist == 128 && added_parsed->nprobe == 2 &&
                           added_parsed->experiment == "foo_bar_baz" &&
                           added_parsed->version == "v1" && added_parsed->speaker_id == 7,
                       "naming_parse_added", "added + spkid 名字解析字段不一致");
        if (added_parsed) {
            checks.require(make_ivf_index_name(*added_parsed) == added_name,
                           "naming_roundtrip_added", "added 名字 roundtrip 不一致");
        }

        // 单说话人（无 spkid）added 名字（官方最常见形态）。
        const std::string single_name = "added_IVF512_Flat_nprobe_1_my_model_v2.index";
        const auto single_parsed = parse_ivf_index_name(single_name);
        checks.require(single_parsed.has_value() && single_parsed->nlist == 512 &&
                           single_parsed->nprobe == 1 && single_parsed->experiment == "my_model" &&
                           single_parsed->version == "v2" && !single_parsed->speaker_id.has_value(),
                       "naming_parse_single", "无 spkid 的 added 名字解析失败");
        // 关键字大小写不敏感（官方 re.IGNORECASE），版本归一化为小写。
        const auto upper_parsed = parse_ivf_index_name("ADDED_IVF64_FLAT_NPROBE_1_my_model_V2.INDEX");
        checks.require(upper_parsed.has_value() && upper_parsed->nlist == 64 &&
                           upper_parsed->nprobe == 1 && upper_parsed->experiment == "my_model" &&
                           upper_parsed->version == "v2",
                       "naming_parse_case_insensitive", "大写关键字/版本解析失败");
        // 带目录的路径也能解析出文件名。
        checks.require(parse_ivf_index_name("C:/tmp/added_IVF32_Flat_nprobe_1_exp_v1.index")
                           .has_value(),
                       "naming_parse_path", "带目录的路径应能解析出文件名");

        checks.require(matches_index_for_experiment(added_name, "foo_bar_baz", "v1"),
                       "naming_match_positive", "experiment/version 匹配失败");
        checks.require(matches_index_for_experiment(trained_name, "MY_EXP", "V2"),
                       "naming_match_case_insensitive", "大小写不敏感匹配失败");
        checks.require(!matches_index_for_experiment(added_name, "foo_bar_baz", "v2"),
                       "naming_match_version_mismatch", "版本不同不应匹配");
        checks.require(!matches_index_for_experiment(added_name, "foo_bar", "v1"),
                       "naming_match_experiment_mismatch", "experiment 不同不应匹配");
        checks.require(!matches_index_for_experiment("added_IVF64_Flat_nprobe_1_exp_v3.index", "exp", "v3"),
                       "naming_match_bad_version", "v3 不是官方版本，不应匹配");
        checks.require(!parse_ivf_index_name("added_IVF64_Flat_nprobe_1_exp_v3.index").has_value(),
                       "naming_parse_bad_version", "版本 v3 不应解析成功");
        checks.require(!parse_ivf_index_name("added_IVF64_Flat_nprobe_1__v2.index").has_value(),
                       "naming_parse_empty_experiment", "空 experiment 不应解析成功");
        checks.require(!parse_ivf_index_name("index.index").has_value(), "naming_parse_plain",
                       "普通 .index 文件名不应解析成功");
    }

    // ---- 11) 预聚类触发（官方 N > 200000 才跑 MiniBatchKMeans）----
    {
        torch::manual_seed(63);
        const torch::Tensor big =
            torch::randn({200001, 4}, torch::TensorOptions().dtype(torch::kFloat32));
        rvc::index::PreclusterOptions precluster;
        precluster.clusters = 128;
        precluster.batch_size = 4096;
        precluster.max_iter = 2;
        LogCapture precluster_log;
        const auto begin = Clock::now();
        auto clustered = rvc::index::precluster_features(
            big, precluster,
            [&precluster_log](int done, int total, float loss, const std::string& stage) {
                precluster_log(done, total, loss, stage);
            });
        const double clustered_ms = milliseconds_between(begin, Clock::now());
        std::printf("[test] precluster N=200001 d=4 clusters=128 iters=2: %.1f ms\n", clustered_ms);
        checks.require(clustered.has_value(), "precluster_large_ok",
                       clustered ? std::string{} : clustered.error());
        if (clustered) {
            checks.require(clustered->clustered && clustered->cluster_count == 128,
                           "precluster_large_flag", "clustered/cluster_count 与预期不一致");
            checks.require(clustered->features.dim() == 2 && clustered->features.size(0) == 128 &&
                               clustered->features.size(1) == 4,
                           "precluster_large_shape", "features 形状不是 [128, 4]");
            checks.require(clustered->features.scalar_type() == torch::kFloat32 &&
                               clustered->features.is_cpu() && clustered->features.is_contiguous(),
                           "precluster_large_layout", "features 不是 CPU float32 连续张量");
            checks.require(clustered->features.isfinite().all().item<bool>(),
                           "precluster_large_finite", "聚类中心出现 NaN/Inf");
            const auto again = rvc::index::precluster_features(big, precluster);
            checks.require(again.has_value() && bit_exact(again->features, clustered->features),
                           "precluster_deterministic", "同输入同 seed 两次预聚类结果不同");
            bool all_precluster = !precluster_log.stages.empty();
            for (const auto& stage : precluster_log.stages) {
                all_precluster = all_precluster && stage == "precluster";
            }
            checks.require(all_precluster, "precluster_log_stage",
                           "BuildLog 阶段名不是 precluster");
        }

        // 阈值边界：N == threshold 不聚类，原样返回（逐 bit 相同）。
        const torch::Tensor exact =
            torch::randn({200000, 4}, torch::TensorOptions().dtype(torch::kFloat32));
        auto unclustered = rvc::index::precluster_features(exact, precluster);
        checks.require(unclustered.has_value(), "precluster_small_ok",
                       unclustered ? std::string{} : unclustered.error());
        if (unclustered) {
            checks.require(!unclustered->clustered && unclustered->cluster_count == 0,
                           "precluster_small_flag", "N == threshold 不应触发聚类");
            checks.require(unclustered->features.sizes() == exact.sizes(),
                           "precluster_small_shape", "未聚类时 features 形状应与输入一致");
            checks.require(bit_exact(unclustered->features, exact), "precluster_small_bitwise",
                           "未聚类时应原样返回输入特征");
        }
    }

    // ---- 12) 官方两步构建：train_ivf（trained 索引）→ from_centroids（added 索引）----
    {
        torch::manual_seed(71);
        const torch::Tensor vectors =
            torch::randn({400, 8}, torch::TensorOptions().dtype(torch::kFloat32)) * 0.3F;
        rvc::index::IvfBuildOptions ivf;
        ivf.nlist = 32;
        ivf.kmeans_iters = 4;
        ivf.nprobe = 1;
        const fs::path trained_path = out_dir / "trained_IVF32_Flat_nprobe_1_roundtrip_v2.index";
        const fs::path added_path = out_dir / "added_IVF32_Flat_nprobe_1_roundtrip_v2.index";
        remove_path(trained_path);
        remove_path(added_path);

        auto trained = rvc::index::train_ivf(vectors, ivf, trained_path);
        checks.require(trained.has_value(), "train_ivf_ok",
                       trained ? std::string{} : trained.error());
        if (trained) {
            const torch::Tensor centroids = *trained;
            checks.require(centroids.dim() == 2 && centroids.size(0) == 32 &&
                               centroids.size(1) == 8,
                           "train_ivf_shape", "centroids 形状不是 [32, 8]");
            checks.require(centroids.scalar_type() == torch::kFloat32 && centroids.is_cpu() &&
                               centroids.is_contiguous(),
                           "train_ivf_layout", "centroids 不是 CPU float32 连续张量");
            auto loaded_trained = rvc::index::FaissIndex::load(trained_path);
            checks.require(loaded_trained.has_value(), "train_ivf_load",
                           loaded_trained ? std::string{} : loaded_trained.error());
            if (loaded_trained) {
                const rvc::index::FaissIndex& trained_index = **loaded_trained;
                checks.require(trained_index.count() == 0, "train_ivf_empty",
                               "trained 索引的 ntotal 应为 0");
                checks.require(trained_index.dimension() == 8 && trained_index.nlist() == 32 &&
                                   trained_index.nprobe() == 1,
                               "train_ivf_metadata", "trained 索引的 dimension/nlist/nprobe 不一致");
                report.check("train_ivf_centroids", centroids, trained_index.centroids(), 0.0);
            }
            auto reloaded = rvc::index::load_trained_centroids(trained_path);
            checks.require(reloaded.has_value(), "train_ivf_load_centroids",
                           reloaded ? std::string{} : reloaded.error());
            if (reloaded) {
                checks.require(bit_exact(*reloaded, centroids), "train_ivf_centroids_bitwise",
                               "load_trained_centroids 与 train_ivf 返回值不是逐 bit 相同");
            }

            // 用 trained centroids 写 added 索引（官方 index.add + faiss.write_index）。
            auto built =
                rvc::index::build_ivf_index_from_centroids(vectors, centroids, added_path, ivf);
            checks.require(built.has_value(), "from_centroids_build",
                           built ? std::string{} : built.error());
            if (built) {
                auto loaded_added = rvc::index::FaissIndex::load(added_path);
                checks.require(loaded_added.has_value(), "from_centroids_load",
                               loaded_added ? std::string{} : loaded_added.error());
                if (loaded_added) {
                    const rvc::index::FaissIndex& added_index = **loaded_added;
                    checks.require(added_index.count() == 400 && added_index.dimension() == 8 &&
                                       added_index.nlist() == 32 && added_index.nprobe() == 1,
                                   "from_centroids_metadata", "added 索引元数据不一致");
                    const torch::Tensor reconstructed = added_index.vectors();
                    checks.require(bit_exact(reconstructed, vectors),
                                   "from_centroids_vectors_bitwise",
                                   "added 索引重建与输入不是逐 bit 相同");
                    // 每行自查询 top1 必须是自身行号（向量互异，nprobe=1 也命中）。
                    const auto [self_scores, self_ids] = added_index.search(vectors, 1);
                    const torch::Tensor expected_ids =
                        torch::arange(0, 400, torch::TensorOptions().dtype(torch::kInt64))
                            .reshape({400, 1});
                    checks.require(bit_exact(self_ids, expected_ids),
                                   "from_centroids_self_search", "每行自查询 top1 不是本行行号");
                    checks.require(self_scores.ge(0).all().item<bool>(),
                                   "from_centroids_self_scores", "自查询距离出现负值/NaN");
                }
            }
        }

        // 空倒排表允许：centroids 数（64）多于向量数（50），部分表为空也要能写/读。
        torch::manual_seed(72);
        const torch::Tensor few_vectors =
            torch::randn({50, 8}, torch::TensorOptions().dtype(torch::kFloat32)) * 0.3F;
        const torch::Tensor many_centroids =
            torch::randn({64, 8}, torch::TensorOptions().dtype(torch::kFloat32)) * 0.3F;
        const fs::path sparse_path = out_dir / "from_centroids_sparse.index";
        remove_path(sparse_path);
        auto sparse_built =
            rvc::index::build_ivf_index_from_centroids(few_vectors, many_centroids, sparse_path, ivf);
        checks.require(sparse_built.has_value(), "from_centroids_empty_lists",
                       sparse_built ? std::string{} : sparse_built.error());
        if (sparse_built) {
            auto sparse_loaded = rvc::index::FaissIndex::load(sparse_path);
            checks.require(sparse_loaded.has_value(), "from_centroids_empty_load",
                           sparse_loaded ? std::string{} : sparse_loaded.error());
            if (sparse_loaded) {
                checks.require((*sparse_loaded)->count() == 50 && (*sparse_loaded)->nlist() == 64,
                               "from_centroids_empty_metadata", "空表场景元数据不一致");
                checks.require(bit_exact((*sparse_loaded)->vectors(), few_vectors),
                               "from_centroids_empty_bitwise", "空表场景重建与输入不一致");
            }
        }
    }

    // ---- 13) save_features_npy：numpy .npy v1.0 头 + float32 小端数据 ----
    {
        torch::manual_seed(81);
        const torch::Tensor features =
            torch::randn({3, 5}, torch::TensorOptions().dtype(torch::kFloat32));
        const fs::path npy_path = out_dir / "features_roundtrip.npy";
        remove_path(npy_path);
        auto saved = rvc::index::save_features_npy(features, npy_path);
        checks.require(saved.has_value(), "npy_save_ok", saved ? std::string{} : saved.error());
        if (saved) {
            std::ifstream stream(npy_path, std::ios::binary);
            const std::vector<char> bytes((std::istreambuf_iterator<char>(stream)),
                                          std::istreambuf_iterator<char>());
            static const unsigned char kMagic[6] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
            checks.require(bytes.size() > 10 && std::memcmp(bytes.data(), kMagic, 6) == 0,
                           "npy_magic", "文件头不是 numpy magic（0x93 + NUMPY）");
            checks.require(bytes.size() > 10 &&
                               static_cast<unsigned char>(bytes[6]) == 1 &&
                               static_cast<unsigned char>(bytes[7]) == 0,
                           "npy_version", "npy 版本不是 1.0");
            std::size_t header_len = 0;
            if (bytes.size() > 10) {
                header_len = static_cast<std::size_t>(static_cast<unsigned char>(bytes[8])) |
                             (static_cast<std::size_t>(static_cast<unsigned char>(bytes[9])) << 8);
            }
            const std::size_t preamble = 10 + header_len;
            checks.require(preamble % 64 == 0, "npy_header_alignment",
                           "magic+version+header 总长 " + std::to_string(preamble) +
                               " 不是 64 的倍数");
            std::string header;
            if (bytes.size() >= preamble) {
                header.assign(bytes.data() + 10, header_len);
            }
            checks.require(!header.empty() && header.back() == static_cast<char>(10),
                           "npy_header_newline", "header 不以换行符结尾");
            checks.require(header.find("'descr': '<f4'") != std::string::npos, "npy_header_descr",
                           "header 缺少 descr '<f4'");
            checks.require(header.find("'fortran_order': False") != std::string::npos,
                           "npy_header_fortran", "header 缺少 fortran_order False");
            checks.require(header.find("'shape': (3, 5)") != std::string::npos, "npy_header_shape",
                           "header 缺少 shape (3, 5)");
            const std::size_t data_bytes = 3 * 5 * sizeof(float);
            checks.require(bytes.size() == preamble + data_bytes, "npy_data_size",
                           "文件大小 " + std::to_string(bytes.size()) + " != 头部 " +
                               std::to_string(preamble) + " + 数据 " +
                               std::to_string(data_bytes));
            if (bytes.size() == preamble + data_bytes) {
                std::vector<float> decoded_values(15);
                std::memcpy(decoded_values.data(), bytes.data() + preamble, data_bytes);
                const torch::Tensor decoded =
                    torch::from_blob(decoded_values.data(), {3, 5}, torch::kFloat32).clone();
                checks.require(bit_exact(decoded, features), "npy_data_bitwise",
                               "npy 数据区按小端 float32 解释后与输入不是逐 bit 相同");
            }
        }
    }

    {
        const auto vectors = torch::arange(256, torch::kFloat32).reshape({64, 4});
        const auto index = out_dir / "cancel_replace.index";
        const auto backup = out_dir / "cancel_before.index";
        rvc::index::IvfBuildOptions options;
        options.nlist = 4;
        options.kmeans_iters = 3;
        const auto original = rvc::index::build_ivf_index(vectors, index, options);
        checks.require(original.has_value(), "cancel_case_baseline", original ? "" : original.error());
        if (original) {
            fs::copy_file(index, backup, fs::copy_options::overwrite_existing);
            std::stop_source stop;
            options.stop = stop.get_token();
            const auto stopped = rvc::index::build_ivf_index(vectors * 2, index, options,
                [&](int, int, float, const std::string& stage) {
                    if (stage == "write") stop.request_stop();
                });
            bool temp_exists = false;
            for (const auto& file : fs::directory_iterator(out_dir)) {
                if (file.path().filename().string().starts_with("cancel_replace.index.tmp.")) temp_exists = true;
            }
            checks.require(!stopped && stop.stop_requested() && files_equal(index, backup) && !temp_exists,
                           "cancel_during_write_preserves_index", "cancelled index published or left temporary output");
            options.stop = {};
            const auto replaced = rvc::index::build_ivf_index(vectors * 2, index, options);
            checks.require(replaced && !files_equal(index, backup), "retry_replaces_index", "retry did not publish new index");
        }
        std::stop_source fit_stop;
        options.stop = fit_stop.get_token();
        const auto trained = rvc::index::train_ivf(vectors, options, {},
            [&](int, int, float, const std::string& stage) {
                if (stage == "kmeans") fit_stop.request_stop();
            });
        checks.require(!trained && fit_stop.stop_requested(), "cancel_lloyd_iteration", "centroid training ignored cancellation");
        std::stop_source precluster_stop;
        rvc::index::PreclusterOptions precluster;
        precluster.threshold = 0;
        precluster.clusters = 4;
        precluster.batch_size = 32;
        precluster.max_iter = 2;
        precluster.stop = precluster_stop.get_token();
        const auto clustered = rvc::index::precluster_features(vectors, precluster,
            [&](int, int, float, const std::string&) { precluster_stop.request_stop(); });
        checks.require(!clustered && precluster_stop.stop_requested(), "cancel_precluster", "preclustering ignored cancellation");
    }

    const int failures = report.failures() + checks.failures();
    std::printf("\n[summary] 失败 %d 项（%s）；输出目录 %s\n", failures,
                failures == 0 ? "全部通过" : "存在差异", out_dir.string().c_str());
    return failures == 0 ? 0 : 1;
}
