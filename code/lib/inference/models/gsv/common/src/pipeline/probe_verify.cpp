// ============================================================================
// gsv_cpp —— src/pipeline/probe_verify.cpp
//
// 任务 A：--probe-verify
//   逐层：加载模块 -> 用 probe 输入前向 -> 与 probe 参考输出比较。
//   整数张量（vq codes / t2s 采样）要求逐元素完全一致；浮点用容差表（见 tolerances.hpp）：
//     * 默认 Parity 口径：跨实现数值一致（ssl / mel2 用实测阈值 + 平均误差双条件）
//     * --strict 口径：M1 原始 1e-5（vocoder 1e-4）
//   两种口径的结果都会打印，不做隐藏。
//   t2s 是随机采样：比较前必须 torch::manual_seed(seed)，seed 从 probe/text.json 读。
//
// 探针键名（来自 tools/py/export_v5.py::save_probe）：
//   ssl.pt      wav16k, ssl
//   bert.pt     input_ids, attention_mask, token_type_ids, word2ph, phone_feature
//   vq.pt       ssl, codes
//   refprep.pt  ref32k, ge, mel2
//   encp.pt     codes, phones, ge, fea
//   t2s.pt      prompt_semantic, phones0, phones1, bert0, bert1, top_k, pred_semantic
//   cfm.pt      mu, x_lens, prompt, x0, mel
//   vocoder.pt  mel, wav
//
// 另提供 --probe-pipeline：用 probe 输入跑完整管线（分块 + 滚动尾），与 probe 的
// fea/cfm 中间量对拍，用来在 bundle 之外独立验证分块语义。
// ============================================================================
#include "pipeline/probe_verify.hpp"

#include "core/log.hpp"
#include "core/time.hpp"
#include "core/utf8.hpp"
#include "model/compare.hpp"
#include "model/model_set.hpp"
#include "model/pt_archive.hpp"
#include "model/script_module.hpp"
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
using gsv::model::ScriptModule;
using gsv::model::TensorDiff;

using probe::read_seed_from_text_json;
using probe::resolve_probe_dir;
using probe::size_text;

constexpr std::int64_t kDefaultSeed = probe::kDefaultSeed;

struct LayerOutcome {
    std::string name;
    bool ok = false;         // 当前口径是否通过
    bool strict_ok = false;  // 严格 1e-5/1e-4 口径是否通过
    std::string detail;
    double seconds = 0.0;
};

LayerOutcome judge(const std::string& name, const Tensor& actual, const Tensor& expected,
                   const LayerTolerance& tolerance, const LayerTolerance& strict_tolerance) {
    const TensorDiff diff = compare_tensors(actual, expected);
    LayerOutcome outcome;
    outcome.name = name;
    outcome.ok = diff.ok(tolerance.max_abs, tolerance.mean_abs);
    outcome.strict_ok = diff.ok(strict_tolerance.max_abs, strict_tolerance.mean_abs);
    outcome.detail = diff.summary() + "  tol=" + tolerance.describe();
    if (!outcome.ok && diff.integer) {
        // 整数张量不一致时打印长度与前 20 个 token 差异（t2s 采样对不上时最关键的信息）
        outcome.detail += "\n" + gsv::model::int_mismatch_report(actual, expected, 20);
    }
    return outcome;
}

// 三种标记：
//   [OK-exact] 严格口径（1e-5 / vocoder 1e-4 / 整数全等）通过 —— 与 Python 参考精确一致
//   [OK-tol]   仅在跨实现容差内通过（见 tolerances.hpp，ssl / mel2 等敏感层）
//   [FAIL]     当前口径不通过
void print_outcome(const LayerOutcome& outcome) {
    if (!outcome.ok) {
        gsv::log::fail("{:<9} {:<92} ({:6.2f} s)", outcome.name, outcome.detail, outcome.seconds);
    } else if (outcome.strict_ok) {
        std::print("[OK-exact] ");
        std::println("{:<9} {:<92} ({:6.2f} s)", outcome.name, outcome.detail, outcome.seconds);
    } else {
        std::print("[OK-tol]   ");
        std::println("{:<9} {:<92} ({:6.2f} s)", outcome.name, outcome.detail, outcome.seconds);
    }
}

// ---------------------------------------------------------------- 逐层验证
LayerOutcome verify_ssl(const ModelFiles& files, const std::filesystem::path& probe_dir, ToleranceMode mode) {
    const core::Stopwatch timer;
    PtArchive probe = PtArchive::open(probe_dir / "ssl.pt");
    const Tensor wav = probe.read_tensor("wav16k");
    const Tensor expected = probe.read_tensor("ssl");
    gsv::log::info("ssl: module={} wav16k={} -> ssl(参考)={}", size_text(files.ssl), gsv::model::shape_string(wav),
                   gsv::model::shape_string(expected));
    ScriptModule module = ScriptModule::load(files.ssl);
    const Tensor actual = module.forward({wav});
    LayerOutcome outcome = judge("ssl", actual, expected, probe_tolerance("ssl", mode),
                                 probe_tolerance("ssl", ToleranceMode::Strict));
    outcome.seconds = timer.elapsed();
    return outcome;
}

LayerOutcome verify_bert(const ModelFiles& files, const std::filesystem::path& probe_dir, ToleranceMode mode) {
    const core::Stopwatch timer;
    PtArchive probe = PtArchive::open(probe_dir / "bert.pt");
    const Tensor input_ids = probe.read_tensor("input_ids");
    const Tensor attention_mask = probe.read_tensor("attention_mask");
    const Tensor token_type_ids = probe.read_tensor("token_type_ids");
    const Tensor word2ph = probe.read_tensor("word2ph");
    const Tensor expected = probe.read_tensor("phone_feature");
    gsv::log::info("bert: module={} ids={} word2ph={} -> phone_feature(参考)={}", size_text(files.bert),
                   gsv::model::shape_string(input_ids), gsv::model::shape_string(word2ph),
                   gsv::model::shape_string(expected));
    ScriptModule module = ScriptModule::load(files.bert);
    const Tensor actual = module.forward({input_ids, attention_mask, token_type_ids, word2ph});
    LayerOutcome outcome = judge("bert", actual, expected, probe_tolerance("bert", mode),
                                 probe_tolerance("bert", ToleranceMode::Strict));
    outcome.seconds = timer.elapsed();
    return outcome;
}

LayerOutcome verify_vq(const ModelFiles& files, const std::filesystem::path& probe_dir, ToleranceMode mode) {
    const core::Stopwatch timer;
    PtArchive probe = PtArchive::open(probe_dir / "vq.pt");
    const Tensor ssl = probe.read_tensor("ssl");
    const Tensor expected = probe.read_tensor("codes");
    gsv::log::info("vq: module={} ssl={} -> codes(参考)={}", size_text(files.vq), gsv::model::shape_string(ssl),
                   gsv::model::shape_string(expected));
    ScriptModule module = ScriptModule::load(files.vq);
    const Tensor actual = module.forward({ssl});
    LayerOutcome outcome = judge("vq", actual, expected, probe_tolerance("vq", mode),
                                 probe_tolerance("vq", ToleranceMode::Strict));
    outcome.seconds = timer.elapsed();
    return outcome;
}

LayerOutcome verify_refprep(const ModelFiles& files, const std::filesystem::path& probe_dir, ToleranceMode mode) {
    const core::Stopwatch timer;
    PtArchive probe = PtArchive::open(probe_dir / "refprep.pt");
    const Tensor ref32k = probe.read_tensor("ref32k");
    const Tensor expected_ge = probe.read_tensor("ge");
    const Tensor expected_mel2 = probe.read_tensor("mel2");
    gsv::log::info("refprep: module={} ref32k={} -> ge(参考)={} mel2(参考)={}", size_text(files.refprep),
                   gsv::model::shape_string(ref32k), gsv::model::shape_string(expected_ge),
                   gsv::model::shape_string(expected_mel2));
    ScriptModule module = ScriptModule::load(files.refprep);
    const std::vector<Tensor> actual = module.forward_multi({ref32k});
    LayerOutcome outcome;
    outcome.name = "refprep";
    outcome.seconds = timer.elapsed();
    if (actual.size() != 2) {
        outcome.ok = false;
        outcome.strict_ok = false;
        outcome.detail = "forward 未返回 (ge, mel2) 两个张量，实际 " + std::to_string(actual.size());
        return outcome;
    }
    // ge 是单算子（MelStyleEncoder）→ 严格 1e-5；mel2 含 stft+log → 用容差表
    const LayerTolerance ge_tolerance = kToleranceStrict;
    const LayerTolerance mel_tolerance = probe_tolerance("refprep", mode);
    const LayerOutcome ge_outcome =
        judge("refprep.ge", actual[0], expected_ge, ge_tolerance, kToleranceStrict);
    const LayerOutcome mel_outcome =
        judge("refprep.mel2", actual[1], expected_mel2, mel_tolerance, kToleranceStrict);
    outcome.ok = ge_outcome.ok && mel_outcome.ok;
    outcome.strict_ok = ge_outcome.strict_ok && mel_outcome.strict_ok;
    outcome.detail = "ge: " + ge_outcome.detail + "  |  mel2: " + mel_outcome.detail;
    return outcome;
}

LayerOutcome verify_encp(const ModelFiles& files, const std::filesystem::path& probe_dir, ToleranceMode mode) {
    const core::Stopwatch timer;
    PtArchive probe = PtArchive::open(probe_dir / "encp.pt");
    const Tensor codes = probe.read_tensor("codes");
    const Tensor phones = probe.read_tensor("phones");
    const Tensor ge = probe.read_tensor("ge");
    const Tensor expected = probe.read_tensor("fea");
    gsv::log::info("encp: module={} codes={} phones={} ge={} -> fea(参考)={}", size_text(files.encp),
                   gsv::model::shape_string(codes), gsv::model::shape_string(phones), gsv::model::shape_string(ge),
                   gsv::model::shape_string(expected));
    ScriptModule module = ScriptModule::load(files.encp);
    const Tensor actual = module.forward({codes, phones, ge});
    LayerOutcome outcome = judge("encp", actual, expected, probe_tolerance("encp", mode),
                                 probe_tolerance("encp", ToleranceMode::Strict));
    outcome.seconds = timer.elapsed();
    return outcome;
}

LayerOutcome verify_t2s(const ModelFiles& files, const std::filesystem::path& probe_dir, ToleranceMode mode,
                        std::int64_t seed) {
    const core::Stopwatch timer;
    PtArchive probe = PtArchive::open(probe_dir / "t2s.pt");
    const Tensor prompt_semantic = probe.read_tensor("prompt_semantic");
    const Tensor phones0 = probe.read_tensor("phones0");
    const Tensor phones1 = probe.read_tensor("phones1");
    const Tensor bert0 = probe.read_tensor("bert0");
    const Tensor bert1 = probe.read_tensor("bert1");
    const Tensor top_k = probe.read_tensor("top_k");
    const double top_p = probe.has("top_p") ? probe.read_tensor("top_p").item<double>() : 1.0;
    const double sample_temperature =
        probe.has("temperature") ? probe.read_tensor("temperature").item<double>() : 1.0;
    const double repetition_penalty =
        probe.has("repetition_penalty") ? probe.read_tensor("repetition_penalty").item<double>() : 1.35;
    const Tensor expected = probe.read_tensor("pred_semantic");
    gsv::log::info("t2s: module={} prompt_semantic={} phones0={} phones1={} bert0={} bert1={} top_k={}",
                   size_text(files.t2s), gsv::model::shape_string(prompt_semantic),
                   gsv::model::shape_string(phones0), gsv::model::shape_string(phones1),
                   gsv::model::shape_string(bert0), gsv::model::shape_string(bert1),
                   gsv::model::shape_string(top_k));
    gsv::log::info("t2s: pred(参考)={}  采样种子 seed={}", gsv::model::shape_string(expected), seed);
    ScriptModule module = ScriptModule::load(files.t2s);
    gsv::model::set_seed(seed);  // 随机采样前固定种子（本层验证的关键步骤）
    const std::vector<torch::jit::IValue> t2s_args{
        prompt_semantic, phones0, phones1, bert0, bert1,
        top_k.reshape({-1})[0].item<int64_t>(), top_p, sample_temperature, repetition_penalty};
    const Tensor actual = module.forward_ivalues(t2s_args);
    LayerOutcome outcome = judge("t2s", actual, expected, probe_tolerance("t2s", mode),
                                 probe_tolerance("t2s", ToleranceMode::Strict));
    outcome.seconds = timer.elapsed();
    return outcome;
}

LayerOutcome verify_cfm(const ModelFiles& files, const std::filesystem::path& probe_dir, ToleranceMode mode) {
    const core::Stopwatch timer;
    PtArchive probe = PtArchive::open(probe_dir / "cfm.pt");
    const Tensor mu = probe.read_tensor("mu");
    const Tensor x_lens = probe.read_tensor("x_lens");
    const Tensor prompt = probe.read_tensor("prompt");
    const Tensor x0 = probe.read_tensor("x0");
    const Tensor expected = probe.read_tensor("mel");
    gsv::log::info("cfm: module={} mu={} x_lens={} prompt={} x0={} -> mel(参考)={}", size_text(files.cfm),
                   gsv::model::shape_string(mu), gsv::model::shape_string(x_lens), gsv::model::shape_string(prompt),
                   gsv::model::shape_string(x0), gsv::model::shape_string(expected));
    ScriptModule module = ScriptModule::load(files.cfm);
    const Tensor actual = module.forward({mu, x_lens, prompt, x0});
    LayerOutcome outcome = judge("cfm", actual, expected, probe_tolerance("cfm", mode),
                                 probe_tolerance("cfm", ToleranceMode::Strict));
    outcome.seconds = timer.elapsed();
    return outcome;
}

LayerOutcome verify_vocoder(const ModelFiles& files, const std::filesystem::path& probe_dir, ToleranceMode mode) {
    const core::Stopwatch timer;
    PtArchive probe = PtArchive::open(probe_dir / "vocoder.pt");
    const Tensor mel = probe.read_tensor("mel");
    const Tensor expected = probe.read_tensor("wav");
    gsv::log::info("vocoder: module={} mel={} -> wav(参考)={}", size_text(files.vocoder),
                   gsv::model::shape_string(mel), gsv::model::shape_string(expected));
    ScriptModule module = ScriptModule::load(files.vocoder);
    const Tensor actual = module.forward({mel});
    LayerOutcome outcome = judge("vocoder", actual, expected, probe_tolerance("vocoder", mode),
                                 probe_tolerance("vocoder", ToleranceMode::Strict));
    outcome.seconds = timer.elapsed();
    return outcome;
}

std::string join_names(const std::vector<LayerOutcome>& outcomes, bool strict_only) {
    std::string joined;
    for (const LayerOutcome& outcome : outcomes) {
        const bool failed = strict_only ? !outcome.strict_ok : !outcome.ok;
        if (failed) {
            joined += (joined.empty() ? "" : "、") + outcome.name;
        }
    }
    return joined.empty() ? "无" : joined;
}

int count_failed(const std::vector<LayerOutcome>& outcomes, bool strict_only) {
    int failed = 0;
    for (const LayerOutcome& outcome : outcomes) {
        const bool ok = strict_only ? outcome.strict_ok : outcome.ok;
        if (!ok) {
            ++failed;
        }
    }
    return failed;
}

}  // namespace

int run_probe_verify(const ProbeVerifyOptions& options) {
    gsv::model::initialize();
    gsv::log::section("probe-verify  (8 个 TorchScript 模块逐层对拍)");

    const ModelFiles files = ModelFiles::resolve(options.models_dir);
    const std::filesystem::path probe_dir = resolve_probe_dir(options.models_dir, options.probe_dir);
    const std::optional<std::int64_t> seed_from_json = read_seed_from_text_json(probe_dir / "text.json");
    const std::int64_t seed = seed_from_json.value_or(kDefaultSeed);
    const ToleranceMode mode = options.strict ? ToleranceMode::Strict : ToleranceMode::Parity;

    gsv::log::info("模型目录 = {}", gsv::utf8::to_utf8(files.dir));
    gsv::log::info("探针目录 = {}", gsv::utf8::to_utf8(probe_dir));
    gsv::log::info("torch    = {}", gsv::model::backend_summary());
    gsv::log::info("口径     = {}（{}）", options.strict ? "Strict 1e-5/1e-4" : "Parity 跨实现数值一致",
                   options.strict ? "M1 原始验收口径" : "默认；敏感层用实测阈值，见 tolerances.hpp");
    gsv::log::info("t2s seed = {}（text.json {}）；整数张量一律逐元素完全一致", seed,
                   seed_from_json.has_value() ? "已读取" : "缺失，用默认值");
    gsv::log::blank();

    std::vector<LayerOutcome> outcomes;
    auto run_layer = [&outcomes, mode](const char* name, auto&& function) {
        try {
            outcomes.push_back(function(mode));
        } catch (const std::exception& error) {
            LayerOutcome failed;
            failed.name = name;
            failed.ok = false;
            failed.strict_ok = false;
            failed.detail = std::string("异常: ") + error.what();
            outcomes.push_back(std::move(failed));
        }
        print_outcome(outcomes.back());
    };

    run_layer("ssl", [&](ToleranceMode m) { return verify_ssl(files, probe_dir, m); });
    run_layer("bert", [&](ToleranceMode m) { return verify_bert(files, probe_dir, m); });
    run_layer("vq", [&](ToleranceMode m) { return verify_vq(files, probe_dir, m); });
    run_layer("refprep", [&](ToleranceMode m) { return verify_refprep(files, probe_dir, m); });
    run_layer("encp", [&](ToleranceMode m) { return verify_encp(files, probe_dir, m); });
    run_layer("t2s", [&](ToleranceMode m) { return verify_t2s(files, probe_dir, m, seed); });
    run_layer("cfm", [&](ToleranceMode m) { return verify_cfm(files, probe_dir, m); });
    run_layer("vocoder", [&](ToleranceMode m) { return verify_vocoder(files, probe_dir, m); });

    double total_seconds = 0.0;
    for (const LayerOutcome& outcome : outcomes) {
        total_seconds += outcome.seconds;
    }
    const int failed = count_failed(outcomes, options.strict);
    const int strict_failed = count_failed(outcomes, true);
    const std::size_t total = outcomes.size();

    gsv::log::blank();
    gsv::log::info("累计 {:.2f} s", total_seconds);
    if (!options.strict) {
        gsv::log::info("[OK-exact] {}/{} 层；[OK-tol] {}/{} 层（敏感层：{}）",
                       total - static_cast<std::size_t>(strict_failed), total,
                       static_cast<std::size_t>(strict_failed), total, join_names(outcomes, true));
    }
    if (failed == 0) {
        gsv::log::plain("=== probe-verify 通过：{}/{} 层一致（{} 口径）===", total - static_cast<std::size_t>(failed),
                        total, options.strict ? "Strict" : "Parity");
        return 0;
    }
    gsv::log::plain("=== probe-verify 失败：{}/{} 层不一致（{} 口径）：{} ===", failed, total,
                    options.strict ? "Strict" : "Parity", join_names(outcomes, options.strict));
    return 1;
}

}  // namespace gsv::pipeline
