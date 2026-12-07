// ============================================================================
// gsv_cpp —— src/pipeline/probe_pipeline.cpp
//
// --probe-pipeline：用 probe/ 里的输入跑完整 v5 管线（含分块 + 滚动尾），与 probe 的中间量对拍。
// 这是 --run-bundle 之外的独立验证：
//   * 逐层：ssl / codes / ge / mel2 / fea_ref / pred_semantic / fea_todo
//   * 分块：chunk0 的 mu / x_lens / prompt / x0 / mel_full 与 probe/cfm.pt 对拍
//     （probe 的 cfm 只跑过第一块，因此第 1 块没有参考输出，只验证结构能跑通）
// cfm 的初始噪声用 probe/cfm.pt 里保存的 x0 注入，保证第一块可确定性对拍。
//
// 注意：probe/fea.pt 的 fea_todo 是 **eager Python** 的结果，因此本命令能抓出
// 「导出模块对非 trace 形状不正确」这类缺陷（--run-bundle 若基准也来自导出模块会抓不到）。
// ============================================================================
#include "pipeline/probe_verify.hpp"

#include "core/log.hpp"
#include "core/time.hpp"
#include "core/utf8.hpp"
#include "model/compare.hpp"
#include "model/model_set.hpp"
#include "model/pt_archive.hpp"
#include "model/torch_env.hpp"
#include "pipeline/probe_common.hpp"
#include "pipeline/tolerances.hpp"
#include "pipeline/v5_pipeline.hpp"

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

struct Stats {
    int compared = 0;
    int failures = 0;
    int exact = 0;
    int tolerance_only = 0;
};

// 三种标记：[OK-exact] 严格口径通过 / [OK-tol] 跨实现容差内 / [FAIL]
int report(const std::string& name, const Tensor& actual, const Tensor& expected, const LayerTolerance& tolerance,
           const LayerTolerance& strict_tolerance, Stats& stats) {
    ++stats.compared;
    const TensorDiff diff = compare_tensors(actual, expected);
    const bool ok = diff.ok(tolerance.max_abs, tolerance.mean_abs);
    const bool exact = diff.ok(strict_tolerance.max_abs, strict_tolerance.mean_abs);
    const std::string detail = diff.summary() + "  tol=" + tolerance.describe();
    if (!ok) {
        ++stats.failures;
        gsv::log::fail("{:<20} {}", name, detail);
        if (diff.integer) {
            gsv::log::plain("{}", gsv::model::int_mismatch_report(actual, expected, 20));
        }
        return 1;
    }
    if (exact) {
        ++stats.exact;
        std::print("[OK-exact] ");
        std::println("{:<20} {}", name, detail);
    } else {
        ++stats.tolerance_only;
        std::print("[OK-tol]   ");
        std::println("{:<20} {}", name, detail);
    }
    return 0;
}

}  // namespace

int run_probe_pipeline(const ProbePipelineOptions& options) {
    gsv::model::initialize();
    gsv::log::section("probe-pipeline  (用 probe 输入跑完整 v5 管线，验证分块与模块串联)");

    const ModelFiles files = ModelFiles::resolve(options.models_dir);
    const std::filesystem::path probe_dir = probe::resolve_probe_dir(options.models_dir, options.probe_dir);
    const std::int64_t seed = probe::read_seed_from_text_json(probe_dir / "text.json").value_or(probe::kDefaultSeed);
    const ToleranceMode mode = options.strict ? ToleranceMode::Strict : ToleranceMode::Parity;

    gsv::log::info("模型目录 = {}", gsv::utf8::to_utf8(files.dir));
    gsv::log::info("探针目录 = {}", gsv::utf8::to_utf8(probe_dir));
    gsv::log::info("t2s seed = {}；口径 = {}", seed, options.strict ? "Strict 1e-5/1e-4" : "Parity（默认）");

    // ---- 输入：audio_ref.pt(ref16k/ref32k) + t2s.pt(phones/bert/top_k) ----
    PtArchive audio_probe = PtArchive::open(probe_dir / "audio_ref.pt");
    PtArchive t2s_probe = PtArchive::open(probe_dir / "t2s.pt");
    PtArchive cfm_probe = PtArchive::open(probe_dir / "cfm.pt");

    PipelineInputs inputs;
    inputs.ref16k = audio_probe.read_tensor("ref16k");
    inputs.ref32k = audio_probe.read_tensor("ref32k");
    inputs.phones0 = t2s_probe.read_tensor("phones0");
    inputs.phones1 = t2s_probe.read_tensor("phones1");
    inputs.bert0 = t2s_probe.read_tensor("bert0");
    inputs.bert1 = t2s_probe.read_tensor("bert1");
    inputs.top_k = t2s_probe.read_tensor("top_k");
    inputs.seed = seed;

    const Tensor probe_x0 = cfm_probe.read_tensor("x0");
    PipelineOptions options_pipeline;
    options_pipeline.use_exported_t2s = true;
    options_pipeline.keep_chunks = true;
    options_pipeline.x0_provider = [probe_x0](std::int64_t index, std::int64_t frames) -> Tensor {
        if (index != 0) {
            // 后续块没有参考噪声，用 randn 保持可运行即可（不做对拍）
            return torch::randn({1, 100, frames}, torch::TensorOptions().dtype(torch::kFloat32));
        }
        if (probe_x0.size(-1) != frames) {
            throw std::runtime_error("probe cfm x0 帧数 " + std::to_string(probe_x0.size(-1)) +
                                     " 与第一块 mu 帧数 " + std::to_string(frames) + " 不一致");
        }
        return probe_x0;
    };

    const PipelineOutput actual = run_v5_pipeline(options.models_dir, inputs, options_pipeline);

    // ---- 逐层对拍 ----
    gsv::log::section("与 probe 中间量对拍");
    Stats stats;
    {
        PtArchive ssl_probe = PtArchive::open(probe_dir / "ssl.pt");
        report("ssl", actual.ssl, ssl_probe.read_tensor("ssl"), probe_tolerance("ssl", mode), kToleranceStrict, stats);
    }
    {
        PtArchive vq_probe = PtArchive::open(probe_dir / "vq.pt");
        report("codes", actual.codes, vq_probe.read_tensor("codes"), kToleranceStrict, kToleranceStrict, stats);
    }
    {
        PtArchive refprep_probe = PtArchive::open(probe_dir / "refprep.pt");
        report("ge", actual.ge, refprep_probe.read_tensor("ge"), kToleranceStrict, kToleranceStrict, stats);
        report("mel2", actual.mel2, refprep_probe.read_tensor("mel2"), probe_tolerance("refprep", mode),
               kToleranceStrict, stats);
    }
    {
        PtArchive fea_probe = PtArchive::open(probe_dir / "fea.pt");
        report("pred_semantic", actual.pred_semantic, fea_probe.read_tensor("pred_semantic"), kToleranceStrict,
               kToleranceStrict, stats);
        report("fea_ref", actual.fea_ref, fea_probe.read_tensor("fea_ref"), kToleranceStrict, kToleranceStrict, stats);
        report("fea_todo", actual.fea_todo, fea_probe.read_tensor("fea_todo"), kToleranceStrict, kToleranceStrict, stats);
    }

    // ---- 分块结构 / 第一块中间量对拍 ----
    gsv::log::section("分块规划与第一块中间量对拍");
    gsv::log::info("分块: min_reference_frames={} reference_frames={} chunk_frames={} chunks={}",
                   actual.plan.min_reference_frames, actual.plan.reference_frames, actual.plan.chunk_frames,
                   actual.plan.chunks.size());
    if (actual.chunks.empty()) {
        gsv::log::fail("管线没有产出任何 chunk");
        return 1;
    }
    const auto& chunk0 = actual.chunks.front();
    report("chunk0_mu", chunk0.mu, cfm_probe.read_tensor("mu"), kToleranceStrict, kToleranceStrict, stats);
    report("chunk0_x_lens", chunk0.x_lens, cfm_probe.read_tensor("x_lens"), kToleranceStrict, kToleranceStrict, stats);
    report("chunk0_prompt", chunk0.prompt, cfm_probe.read_tensor("prompt"), probe_tolerance("refprep", mode),
           kToleranceStrict, stats);
    report("chunk0_x0", chunk0.x0, probe_x0, kToleranceStrict, kToleranceStrict, stats);
    report("chunk0_mel_full", chunk0.mel_full, cfm_probe.read_tensor("mel"), bundle_tolerance("chunk0_mel_full", mode),
           kToleranceStrict, stats);

    // ---- 结构自检：块数 / 总帧数 / wav 长度 ----
    int structural_failures = 0;
    const std::int64_t expected_chunks =
        (actual.plan.target_frames + actual.plan.chunk_frames - 1) / actual.plan.chunk_frames;
    if (static_cast<std::int64_t>(actual.chunks.size()) != expected_chunks) {
        gsv::log::fail("chunk 数量 {} != 期望 {}", actual.chunks.size(), expected_chunks);
        ++structural_failures;
    }
    if (actual.final_mel_norm.size(-1) != actual.plan.target_frames) {
        gsv::log::fail("final_mel_norm 帧数 {} != fea_todo 帧数 {}", actual.final_mel_norm.size(-1),
                       actual.plan.target_frames);
        ++structural_failures;
    } else {
        gsv::log::ok("final_mel_norm = {}（= fea_todo 帧数）", gsv::model::shape_string(actual.final_mel_norm));
    }
    if (actual.wav.size(-1) != actual.final_mel_norm.size(-1) * 480) {
        gsv::log::fail("wav 采样点数 {} != mel 帧数*480 {}", actual.wav.size(-1), actual.final_mel_norm.size(-1) * 480);
        ++structural_failures;
    } else {
        gsv::log::ok("wav = {}（{:.2f} 秒 @48 kHz）", gsv::model::shape_string(actual.wav),
                     static_cast<double>(actual.wav.size(-1)) / 48000.0);
    }

    gsv::log::blank();
    gsv::log::info("对拍 {} 项：[OK-exact] {} 项，[OK-tol] {} 项，[FAIL] {} 项；结构问题 {} 项", stats.compared,
                   stats.exact, stats.tolerance_only, stats.failures, structural_failures);
    if (stats.failures == 0 && structural_failures == 0) {
        gsv::log::plain("=== probe-pipeline 通过（{} 口径）===", options.strict ? "Strict" : "Parity");
        return 0;
    }
    gsv::log::plain("=== probe-pipeline 失败（{} 口径）：{} 项数值 + {} 项结构 ===",
                    options.strict ? "Strict" : "Parity", stats.failures, structural_failures);
    return 1;
}

}  // namespace gsv::pipeline
