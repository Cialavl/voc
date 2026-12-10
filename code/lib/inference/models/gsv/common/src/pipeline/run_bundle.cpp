// ============================================================================
// gsv_cpp —— src/pipeline/run_bundle.cpp
//
// bundle 键（Python 侧约定）：
//   输入      ref16k, ref32k, phones0, phones1, bert0, bert1, top_k, seed
//   参考输出  ref_ssl, ref_codes, ref_ge, ref_mel2, ref_fea_ref, ref_pred_semantic,
//             ref_fea_todo, ref_final_mel_norm, ref_final_mel_denorm, ref_wav
//   逐块调试  chunk<i>_mu / _x_lens / _prompt / _x0 / _mel_full / _generated
// 缺某键时跳过该项并打印说明（不当作失败）；基准里出现未知 ref_/chunk 键时告警。
// ============================================================================
#include "pipeline/run_bundle.hpp"

#include "core/log.hpp"
#include "core/time.hpp"
#include "core/utf8.hpp"
#include "core/wav.hpp"
#include "model/compare.hpp"
#include "model/model_set.hpp"
#include "model/pt_archive.hpp"
#include "model/torch_env.hpp"
#include "pipeline/tolerances.hpp"
#include "pipeline/v5_pipeline.hpp"

#include <cstdint>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace gsv::pipeline {
namespace {

using torch::Tensor;
using gsv::model::compare_tensors;
using gsv::model::ModelFiles;
using gsv::model::PtArchive;
using gsv::model::TensorDiff;

constexpr std::int64_t kDefaultSeed = 20261121;
constexpr int kOutputSampleRate = 48000;

struct CompareStats {
    int compared = 0;
    int failures = 0;
    int exact = 0;           // 严格口径通过
    int tolerance_only = 0;  // 仅跨实现容差内通过
};

Tensor read_required_input(PtArchive& archive, const char* key) {
    if (!archive.has(key)) {
        throw std::runtime_error(std::string("bundle 缺少输入键 '") + key + "'");
    }
    return archive.read_tensor(key);
}

// 对拍一项并打印三种标记之一；返回 1 表示当前口径失败
int report_item(const std::string& name, const Tensor& actual, Tensor expected, const LayerTolerance& tolerance,
                const LayerTolerance& strict_tolerance, CompareStats& stats) {
    ++stats.compared;
    bool reshaped = false;
    if (expected.numel() == actual.numel() && expected.sizes() != actual.sizes()) {
        // 只对 ref_wav 等「元素一一对应、仅维度包装不同」的项启用展平比较，
        // 例：Python 侧 wav[0,0] 存成 1-D [N]，C++ 侧是 [1,1,N]。
        expected = expected.reshape(actual.sizes());
        reshaped = true;
    }
    const TensorDiff diff = compare_tensors(actual, expected);
    const bool ok = diff.ok(tolerance.max_abs, tolerance.mean_abs);
    const bool exact = diff.ok(strict_tolerance.max_abs, strict_tolerance.mean_abs);
    std::string detail = diff.summary() + "  tol=" + tolerance.describe();
    if (reshaped) {
        detail += "（形状不同但元素数相同，已展平比较）";
    }
    if (!ok) {
        ++stats.failures;
        gsv::log::fail("{:<24} {}", name, detail);
        if (diff.integer) {
            gsv::log::plain("{}", gsv::model::int_mismatch_report(actual, expected, 20));
        }
        return 1;
    }
    if (exact) {
        ++stats.exact;
        std::print("[OK-exact] ");
        std::println("{:<24} {}", name, detail);
    } else {
        ++stats.tolerance_only;
        std::print("[OK-tol]   ");
        std::println("{:<24} {}", name, detail);
    }
    return 0;
}

bool same_file(const std::filesystem::path& left, const std::filesystem::path& right) {
    std::error_code ec;
    if (std::filesystem::exists(left, ec) && std::filesystem::exists(right, ec)) {
        const bool equivalent = std::filesystem::equivalent(left, right, ec);
        if (!ec) {
            return equivalent;
        }
    }
    return left.lexically_normal() == right.lexically_normal();
}

std::string join_keys(const std::vector<std::string>& keys) {
    std::string joined;
    for (const std::string& key : keys) {
        joined += (joined.empty() ? "" : ", ") + key;
    }
    return joined;
}

bool looks_like_reference_key(const std::string& key) {
    return key.rfind("ref_", 0) == 0 || key.rfind("chunk", 0) == 0;
}

}  // namespace

int run_bundle(const RunBundleOptions& options) {
    gsv::model::initialize();
    gsv::log::section("run-bundle  (v5 全链路 + bundle 参考输出对拍)");

    const ModelFiles files = ModelFiles::resolve(options.models_dir);
    const std::filesystem::path reference_path =
        options.reference_path.empty() ? options.bundle_path : options.reference_path;
    const ToleranceMode mode = options.strict ? ToleranceMode::Strict : ToleranceMode::Parity;

    PtArchive bundle = PtArchive::open(options.bundle_path);
    std::optional<PtArchive> reference_holder;
    PtArchive* reference = &bundle;
    if (!same_file(options.bundle_path, reference_path)) {
        reference_holder.emplace(PtArchive::open(reference_path));
        reference = &reference_holder.value();
    }

    gsv::log::info("输入 bundle = {}", gsv::utf8::to_utf8(options.bundle_path));
    gsv::log::info("参考 bundle = {}（{}）", gsv::utf8::to_utf8(reference_path),
                   reference == &bundle ? "与输入同一文件" : "独立基准文件");
    gsv::log::info("模型目录 = {}", gsv::utf8::to_utf8(files.dir));
    gsv::log::info("torch    = {}", gsv::model::backend_summary());
    gsv::log::info("口径     = {}", options.strict ? "Strict 1e-5/1e-4（M1 原始）"
                                                  : "Parity 跨实现数值一致（默认，敏感层用实测阈值）");
    gsv::log::info("输入键（{} 个）: {}", bundle.keys().size(), join_keys(bundle.keys()));
    gsv::log::info("参考键（{} 个）: {}", reference->keys().size(), join_keys(reference->keys()));
    gsv::log::blank();

    // ---------------- 输入 ----------------
    PipelineInputs inputs;
    inputs.ref16k = read_required_input(bundle, "ref16k");
    inputs.ref32k = read_required_input(bundle, "ref32k");
    inputs.phones0 = read_required_input(bundle, "phones0");
    inputs.phones1 = read_required_input(bundle, "phones1");
    inputs.bert0 = read_required_input(bundle, "bert0");
    inputs.bert1 = read_required_input(bundle, "bert1");
    inputs.top_k = read_required_input(bundle, "top_k");
    // 可选采样参数（新 bundle 会带；旧 bundle 没有则用 WebUI 默认值，行为与以前一致）
    if (bundle.has("top_p")) {
        inputs.top_p = bundle.read_tensor("top_p").item<double>();
    }
    if (bundle.has("temperature")) {
        inputs.temperature = bundle.read_tensor("temperature").item<double>();
    }
    if (bundle.has("repetition_penalty")) {
        inputs.repetition_penalty = bundle.read_tensor("repetition_penalty").item<double>();
    }
    if (bundle.has("seed")) {
        inputs.seed = bundle.read_int("seed");
        gsv::log::info("seed = {}（来自 bundle）", inputs.seed);
    } else {
        inputs.seed = kDefaultSeed;
        gsv::log::info("seed = {}（bundle 无 seed 键，用默认值）", inputs.seed);
    }

    // ---------------- 管线 ----------------
    // cfm 初始噪声：优先用参考 bundle 里的 chunk{i}_x0（ground truth 用的噪声），
    // 其次输入 bundle 的同名键，最后才用 torch::randn 自行采样。
    // 这样对拍是确定性的：只要 chunk{i}_x0 存在，噪声就与参考完全一致。
    PipelineOptions options_pipeline;
    options_pipeline.use_exported_t2s = true;
    options_pipeline.keep_chunks = true;  // 保留逐块中间量，便于与 chunk<i>_* 对拍
    PtArchive* x0_reference = reference;
    PtArchive* x0_input = &bundle;
    options_pipeline.x0_provider = [x0_reference, x0_input](std::int64_t index, std::int64_t frames) -> Tensor {
        const std::string key = "chunk" + std::to_string(index) + "_x0";
        for (PtArchive* source : {x0_reference, x0_input}) {
            if (source == nullptr || !source->has(key)) {
                continue;
            }
            Tensor x0 = source->read_tensor(key);
            if (x0.dim() != 3 || x0.size(0) != 1 || x0.size(1) != 100 || x0.size(2) != frames) {
                throw std::runtime_error("bundle 内 " + key + " 形状 " + gsv::model::shape_string(x0) + " 与期望 [1,100," +
                                         std::to_string(frames) + "] 不符（分块规划不一致？）");
            }
            return x0.to(torch::kFloat32);
        }
        return torch::randn({1, 100, frames}, torch::TensorOptions().dtype(torch::kFloat32));
    };
    const core::Stopwatch timer;
    const PipelineOutput actual = run_v5_pipeline(options.models_dir, inputs, options_pipeline);
    gsv::log::info("管线耗时 {:.2f} s", timer.elapsed());

    // ---------------- 参考输出对拍 ----------------
    gsv::log::section("与参考 bundle 对拍（整数逐元素全等；浮点按容差表，标记见行首）");
    CompareStats stats;
    std::set<std::string> handled;

    struct RefEntry {
        std::string key;
        const Tensor* actual;
    };
    const std::vector<RefEntry> refs = {
        {"ref_ssl", &actual.ssl},
        {"ref_codes", &actual.codes},
        {"ref_ge", &actual.ge},
        {"ref_mel2", &actual.mel2},
        {"ref_fea_ref", &actual.fea_ref},
        {"ref_pred_semantic", &actual.pred_semantic},
        {"ref_fea_todo", &actual.fea_todo},
        {"ref_final_mel_norm", &actual.final_mel_norm},
        {"ref_final_mel_denorm", &actual.final_mel_denorm},
        {"ref_wav", &actual.wav},
    };
    for (const RefEntry& entry : refs) {
        if (!reference->has(entry.key)) {
            gsv::log::warn("{} 不在参考 bundle 中，跳过", entry.key);
            continue;
        }
        handled.insert(entry.key);
        report_item(entry.key, *entry.actual, reference->read_tensor(entry.key), bundle_tolerance(entry.key, mode),
                    bundle_tolerance(entry.key, ToleranceMode::Strict), stats);
    }

    // ---------------- 逐块调试量（可选） ----------------
    if (!actual.chunks.empty()) {
        gsv::log::section("逐块调试量对拍（可选键）");
        for (std::size_t index = 0; index < actual.chunks.size(); ++index) {
            const ChunkRecord& chunk = actual.chunks[index];
            const std::string prefix = "chunk" + std::to_string(index) + "_";
            struct ChunkEntry {
                std::string key;
                const Tensor* actual;
            };
            const std::vector<ChunkEntry> chunk_refs = {
                {prefix + "mu", &chunk.mu},        {prefix + "x_lens", &chunk.x_lens},
                {prefix + "prompt", &chunk.prompt}, {prefix + "x0", &chunk.x0},
                {prefix + "mel_full", &chunk.mel_full}, {prefix + "generated", &chunk.generated},
            };
            for (const ChunkEntry& entry : chunk_refs) {
                if (!reference->has(entry.key)) {
                    continue;
                }
                handled.insert(entry.key);
                report_item(entry.key, *entry.actual, reference->read_tensor(entry.key),
                            bundle_tolerance(entry.key, mode), bundle_tolerance(entry.key, ToleranceMode::Strict), stats);
            }
        }
    }

    // ---------------- 未被消费的参考键告警 ----------------
    std::vector<std::string> unknown;
    for (const std::string& key : reference->keys()) {
        if (looks_like_reference_key(key) && handled.find(key) == handled.end()) {
            unknown.push_back(key);
        }
    }
    if (!unknown.empty()) {
        gsv::log::warn("参考 bundle 中有 {} 个键未参与对拍（本版未定义）: {}", unknown.size(), join_keys(unknown));
    }

    // ---------------- 写 wav ----------------
    gsv::log::section("输出 wav");
    if (!options.out_wav.empty()) {
        const Tensor wav = actual.wav.to(torch::kCPU).contiguous();
        const auto frames = static_cast<std::size_t>(wav.size(-1));
        core::write_wav_pcm16(options.out_wav, std::span<const float>(wav.data_ptr<float>(), frames), frames,
                              core::WavSpec{kOutputSampleRate, 1});
        gsv::log::ok("已写出 {}（48 kHz / mono / PCM16，{:.2f} 秒，{} 帧，{} 字节）", gsv::utf8::to_utf8(options.out_wav),
                     static_cast<double>(frames) / kOutputSampleRate, frames, ModelFiles::file_size(options.out_wav));
    } else {
        gsv::log::warn("未指定 --out，跳过 wav 写出");
    }

    // ---------------- 汇总 ----------------
    gsv::log::blank();
    if (stats.compared == 0) {
        gsv::log::warn("参考 bundle 内没有任何参考输出键，仅验证了管线可运行（exit 0）");
        return 0;
    }
    gsv::log::info("对拍 {} 项：[OK-exact] {} 项，[OK-tol] {} 项，[FAIL] {} 项", stats.compared, stats.exact,
                   stats.tolerance_only, stats.failures);
    if (stats.failures == 0) {
        gsv::log::plain("=== run-bundle 通过（{} 口径）：{}/{} 项一致 ===",
                        options.strict ? "Strict" : "Parity", stats.compared - stats.failures, stats.compared);
        return 0;
    }
    gsv::log::plain("=== run-bundle 失败（{} 口径）：{}/{} 项不一致 ===", options.strict ? "Strict" : "Parity",
                    stats.failures, stats.compared);
    return 1;
}

}  // namespace gsv::pipeline
