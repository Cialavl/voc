// ============================================================================
// gsv_cpp —— src/pipeline/fp16_probe.cpp
// ============================================================================
#include "pipeline/fp16_probe.hpp"

#include "core/log.hpp"
#include "core/time.hpp"
#include "core/utf8.hpp"
#include "model/compare.hpp"
#include "model/model_set.hpp"
#include "model/pt_archive.hpp"
#include "model/script_module.hpp"
#include "model/torch_env.hpp"

#include <torch/torch.h>
#ifdef GSV_WITH_CUDA
#include <torch/cuda.h>
#endif

#include <algorithm>
#include <cmath>
#include <exception>
#include <format>
#include <string>
#include <vector>

namespace gsv::pipeline {
namespace {

using torch::Tensor;

struct DiffStat {
    bool ok = false;
    bool integer = false;
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double snr_db = 0.0;
    double corr = 0.0;
    long long matched = 0;
    long long total = 0;
    std::string error;
};

DiffStat compare_tensors(const Tensor& reference, const Tensor& actual) {
    DiffStat stat;
    try {
        const Tensor a = reference.detach().to(torch::kCPU);
        const Tensor b = actual.detach().to(torch::kCPU);
        if (a.sizes() != b.sizes()) {
            stat.error = std::format("shape mismatch {} vs {}", gsv::model::shape_string(a),
                                     gsv::model::shape_string(b));
            return stat;
        }
        if (!a.is_floating_point() || !b.is_floating_point()) {
            stat.integer = true;
            const Tensor same = (a.to(torch::kLong) == b.to(torch::kLong));
            stat.matched = same.sum().item<long long>();
            stat.total = a.numel();
            stat.ok = stat.matched == stat.total;
            stat.max_abs = static_cast<double>(stat.total - stat.matched);
            return stat;
        }
        const Tensor x = a.to(torch::kFloat32);
        const Tensor y = b.to(torch::kFloat32);
        const Tensor diff = (x - y).abs();
        stat.max_abs = diff.max().item<double>();
        stat.mean_abs = diff.mean().item<double>();
        const double energy = (x * x).sum().item<double>();
        const double noise = ((x - y) * (x - y)).sum().item<double>();
        stat.snr_db = noise <= 0.0 ? 999.0 : 10.0 * std::log10(std::max(energy, 1e-30) / noise);
        const Tensor xf = x.reshape({-1});
        const Tensor yf = y.reshape({-1});
        const int64_t n = xf.numel();
        if (n > 1) {
            const Tensor xm = xf - xf.mean();
            const Tensor ym = yf - yf.mean();
            const double denom = (xm * xm).sum().item<double>() * (ym * ym).sum().item<double>();
            if (denom > 0.0) {
                stat.corr = (xm * ym).sum().item<double>() / std::sqrt(denom);
            }
        }
        stat.ok = true;
    } catch (const std::exception& error) {
        stat.error = error.what();
    }
    return stat;
}

void print_stat(const std::string& label, const DiffStat& stat) {
    if (!stat.error.empty() && !stat.ok) {
        gsv::log::plain("[fp16-probe] {:<14} FAILED: {}", label, stat.error);
        return;
    }
    if (stat.integer) {
        const double percent = stat.total > 0 ? 100.0 * static_cast<double>(stat.matched) / stat.total : 100.0;
        gsv::log::plain("[fp16-probe] {:<14} int  {}/{} 相同（{:.2f}%）", label, stat.matched, stat.total, percent);
        return;
    }
    gsv::log::plain("[fp16-probe] {:<14} max={:.6e} mean={:.3e} snr={:.2f} dB corr={:.8f}", label, stat.max_abs,
                    stat.mean_abs, stat.snr_db, stat.corr);
}

struct CaseResult {
    std::string label;
    bool run = false;        // 是否成功跑完 fp32+fp16
    bool supported = false;  // fp16 前向是否成功
    DiffStat diff;
    std::string reason;      // 不支持/跳过原因
};

CaseResult run_case(const std::string& label, const std::filesystem::path& module_path,
                    const std::vector<Tensor>& inputs, bool integer_compare) {
    (void)integer_compare;
    CaseResult result;
    result.label = label;
    try {
        gsv::model::ScriptModule fp32 =
            gsv::model::ScriptModule::load(module_path);
        fp32.to_device(torch::Device(torch::kCUDA, 0));
        const core::Stopwatch t32;
        std::vector<Tensor> fp32_inputs;
        fp32_inputs.reserve(inputs.size());
        for (const Tensor& input : inputs) {
            fp32_inputs.push_back(input.to(torch::kCUDA));
        }
        const Tensor reference = fp32.forward(fp32_inputs);
        const double seconds32 = t32.elapsed();
        gsv::model::ScriptModule half = gsv::model::ScriptModule::load(module_path);
        half.to_device(torch::Device(torch::kCUDA, 0));
        half.to_half();
        const core::Stopwatch t16;
        std::vector<Tensor> half_inputs;
        half_inputs.reserve(inputs.size());
        for (const Tensor& input : inputs) {
            Tensor value = input.to(torch::kCUDA);
            if (value.is_floating_point()) {
                value = value.to(torch::kHalf);
            }
            half_inputs.push_back(value);
        }
        const Tensor actual = half.forward(half_inputs);
        const double seconds16 = t16.elapsed();
        result.run = true;
        result.supported = true;
        result.diff = compare_tensors(reference, actual);
        if (integer_compare) {
            result.diff.integer = true;
        }
        gsv::log::plain("[fp16-probe] {:<14} fp32={:.3f}s fp16={:.3f}s", label, seconds32, seconds16);
        print_stat(label, result.diff);
        return result;
    } catch (const std::exception& error) {
        result.run = false;
        result.supported = false;
        result.reason = error.what();
        std::string compact = result.reason;
        const std::size_t newline = compact.find('\n');
        if (newline != std::string::npos) {
            compact = compact.substr(0, newline);
        }
        gsv::log::plain("[fp16-probe] {:<14} HALF-UNSUPPORTED: {}", label, compact);
        return result;
    }
}

Tensor read_probe_tensor(gsv::model::PtArchive& probe, const char* key, const char* file) {
    if (!probe.has(key)) {
        throw std::runtime_error(std::format("probe/{} 缺少 key '{}'", file, key));
    }
    return probe.read_tensor(key);
}

// device-safe 变体验证：同一固定输入，CPU fp32 参考 vs CUDA fp32（必要时再测 CUDA half）。
// 用于 refprep_gpu.pt / bert_gpu.pt（主收益是「能搬 GPU」；bert 的 half 只是可选尝试）。
CaseResult run_device_case(const std::string& label, const std::filesystem::path& module_path,
                           const std::vector<Tensor>& inputs,
                           const std::vector<Tensor>& expected, bool try_half) {
    CaseResult result;
    result.label = label;
    try {
        const auto device = torch::Device(torch::kCUDA, 0);
        gsv::model::ScriptModule fp32 = gsv::model::ScriptModule::load(module_path);
        fp32.to_device(device);
        std::vector<Tensor> dev_inputs;
        dev_inputs.reserve(inputs.size());
        for (const Tensor& input : inputs) {
            dev_inputs.push_back(input.to(device));
        }
        const core::Stopwatch t32;
        const std::vector<Tensor> outs = fp32.forward_multi(dev_inputs);
        const double seconds32 = t32.elapsed();
        if (outs.size() != expected.size()) {
            result.reason = std::format("输出个数 {} != 期望 {}", outs.size(), expected.size());
            return result;
        }
        DiffStat combined;
        combined.ok = true;
        combined.snr_db = 1.0e9;
        combined.corr = 1.0;
        for (std::size_t i = 0; i < outs.size(); ++i) {
            const DiffStat stat = compare_tensors(expected[i], outs[i]);
            print_stat(std::format("{}.{}", label, i), stat);
            combined.max_abs = std::max(combined.max_abs, stat.max_abs);
            combined.snr_db = std::min(combined.snr_db, stat.snr_db);
            combined.corr = std::min(combined.corr, stat.corr);
            combined.ok = combined.ok && stat.ok;
        }
        result.run = true;
        result.supported = true;
        result.diff = combined;
        gsv::log::plain("[fp16-probe] {:<14} CUDA-fp32 {:.3f}s  max={:.3e} snr={:.2f} dB corr={:.8f}", label,
                        seconds32, combined.max_abs, combined.snr_db, combined.corr);
        if (try_half) {
            try {
                gsv::model::ScriptModule half = gsv::model::ScriptModule::load(module_path);
                half.to_device(device);
                half.to_half();
                std::vector<Tensor> half_inputs;
                half_inputs.reserve(inputs.size());
                for (const Tensor& input : inputs) {
                    Tensor value = input.to(device);
                    if (value.is_floating_point()) {
                        value = value.to(torch::kHalf);
                    }
                    half_inputs.push_back(value);
                }
                const core::Stopwatch t16;
                const std::vector<Tensor> half_outs = half.forward_multi(half_inputs);
                const double seconds16 = t16.elapsed();
                for (std::size_t i = 0; i < half_outs.size() && i < expected.size(); ++i) {
                    print_stat(std::format("{}.half.{}", label, i), compare_tensors(expected[i], half_outs[i]));
                }
                gsv::log::plain("[fp16-probe] {:<14} CUDA-half {:.3f}s", label, seconds16);
            } catch (const std::exception& error) {
                std::string compact = error.what();
                const std::size_t newline = compact.find('\n');
                if (newline != std::string::npos) {
                    compact = compact.substr(0, newline);
                }
                gsv::log::plain("[fp16-probe] {:<14} CUDA-half 不支持（保持 fp32）：{}", label, compact);
            }
        }
    } catch (const std::exception& error) {
        result.run = false;
        result.supported = false;
        std::string compact = error.what();
        const std::size_t newline = compact.find('\n');
        if (newline != std::string::npos) {
            compact = compact.substr(0, newline);
        }
        result.reason = compact;
        gsv::log::plain("[fp16-probe] {:<14} SKIP（CUDA 前向失败）：{}", label, compact);
    }
    return result;
}

// t2s：CPU fp32（默认 t2s.pt）vs CUDA half（t2s_gpu_half.pt）——token 整数比较 + 耗时。
// 说明：官方/CPU 图在 CUDA 上不可用（T2SBlock/T2SMLP 权重是普通张量属性，搬不动），
// 这里用 export_v5.py --half-safe 产出的 buffered 图；CPU/GPU 的 RNG generator 不同，
// 同 seed 下 token 序列允许不同（官方 GPU 采样同样如此），比较 token 一致率 + 长度。
CaseResult run_t2s_case(const std::filesystem::path& cpu_graph, const std::filesystem::path& gpu_half_graph,
                        const std::filesystem::path& probe_dir) {
    CaseResult result;
    result.label = "t2s_gpu";
    try {
        auto probe = gsv::model::PtArchive::open(probe_dir / "t2s.pt");
        const Tensor prompt_semantic = read_probe_tensor(probe, "prompt_semantic", "t2s.pt");
        const Tensor phones0 = read_probe_tensor(probe, "phones0", "t2s.pt");
        const Tensor phones1 = read_probe_tensor(probe, "phones1", "t2s.pt");
        const Tensor bert0 = read_probe_tensor(probe, "bert0", "t2s.pt");
        const Tensor bert1 = read_probe_tensor(probe, "bert1", "t2s.pt");
        const int64_t top_k = read_probe_tensor(probe, "top_k", "t2s.pt").reshape({-1})[0].item<int64_t>();
        const double top_p = read_probe_tensor(probe, "top_p", "t2s.pt").reshape({-1})[0].item<double>();
        const double temperature =
            read_probe_tensor(probe, "temperature", "t2s.pt").reshape({-1})[0].item<double>();
        const double repetition_penalty =
            read_probe_tensor(probe, "repetition_penalty", "t2s.pt").reshape({-1})[0].item<double>();
        const std::vector<torch::jit::IValue> cpu_args{prompt_semantic, phones0, phones1, bert0, bert1, top_k,
                                                       top_p, temperature, repetition_penalty};
        gsv::model::ScriptModule cpu_module = gsv::model::ScriptModule::load(cpu_graph);
        gsv::model::set_seed(20261121);
        cpu_module.forward_ivalues(cpu_args);  // 预热（oneDNN/JIT 首次调用）
        gsv::model::set_seed(20261121);
        const core::Stopwatch t32;
        const Tensor reference = cpu_module.forward_ivalues(cpu_args).to(torch::kCPU);
        const double seconds32 = t32.elapsed();

        const torch::Device cuda_device(torch::kCUDA, 0);
        const std::vector<torch::jit::IValue> gpu_args{prompt_semantic.to(cuda_device), phones0.to(cuda_device),
                                                       phones1.to(cuda_device), bert0.to(cuda_device),
                                                       bert1.to(cuda_device), top_k, top_p, temperature,
                                                       repetition_penalty};
        // GPU fp32 与 GPU half 都跑同一张 buffered 图：同设备同 seed 可直接比 token（RNG generator 相同），
        // 这是「t2s half-safe」的数值验证；CPU 与 GPU 的 RNG generator 不同，只允许作为「另一次生成」参考。
        gsv::model::ScriptModule gpu_fp32_module = gsv::model::ScriptModule::load(gpu_half_graph);
        gpu_fp32_module.to_device(cuda_device);
        gsv::model::set_seed(20261121);
        gpu_fp32_module.forward_ivalues(gpu_args);  // 预热
        gsv::model::set_seed(20261121);
        const core::Stopwatch t32g;
        const Tensor gpu_fp32 = gpu_fp32_module.forward_ivalues(gpu_args).to(torch::kCPU);
        const double seconds32g = t32g.elapsed();

        gsv::model::ScriptModule gpu_module = gsv::model::ScriptModule::load(gpu_half_graph);
        gpu_module.to_device(cuda_device);
        gpu_module.to_half();
        gsv::model::set_seed(20261121);
        gpu_module.forward_ivalues(gpu_args);  // 预热
        gsv::model::set_seed(20261121);
        const core::Stopwatch t16;
        const Tensor actual = gpu_module.forward_ivalues(gpu_args).to(torch::kCPU);
        const double seconds16 = t16.elapsed();

        const Tensor a = reference.to(torch::kLong).reshape({-1});
        const Tensor b = actual.to(torch::kLong).reshape({-1});
        const Tensor g = gpu_fp32.to(torch::kLong).reshape({-1});
        const int64_t n = std::min(a.numel(), b.numel());
        const int64_t same = n > 0 ? (a.narrow(0, 0, n) == b.narrow(0, 0, n)).sum().item<int64_t>() : 0;
        const int64_t prefix = [&] {
            const int64_t limit = n;
            int64_t matched = 0;
            while (matched < limit && a[matched].item<int64_t>() == b[matched].item<int64_t>()) {
                ++matched;
            }
            return matched;
        }();
        const int64_t n_gpu = std::min(g.numel(), b.numel());
        const int64_t same_half = n_gpu > 0 ? (g.narrow(0, 0, n_gpu) == b.narrow(0, 0, n_gpu)).sum().item<int64_t>() : 0;
        const double percent_half = n_gpu > 0 ? 100.0 * static_cast<double>(same_half) / static_cast<double>(n_gpu) : 0.0;
        result.run = true;
        result.supported = true;
        result.diff.integer = true;
        result.diff.matched = same_half;
        result.diff.total = n_gpu;
        result.diff.ok = same_half == n_gpu;
        gsv::log::plain("[fp16-probe] {:<12} cpu_tokens={} gpu_tokens={}（CPU/GPU 为不同 RNG 的另一次生成，"
                        "仅参考：相同 {}/{}（{:.2f}%），前缀 {}/{}）；GPU fp32 vs half token 相同 {}/{}（{:.2f}%）；"
                        "耗时 cpu={:.3f}s gpu_fp32={:.3f}s gpu_half={:.3f}s",
                        "t2s_cpu_gpu_half", a.numel(), b.numel(), same, n,
                        n > 0 ? 100.0 * static_cast<double>(same) / static_cast<double>(n) : 0.0, prefix, n,
                        same_half, n_gpu, percent_half, seconds32, seconds32g, seconds16);
        return result;
    } catch (const std::exception& error) {
        result.run = false;
        result.supported = false;
        result.reason = error.what();
        std::string compact = result.reason;
        const std::size_t newline = compact.find('\n');
        if (newline != std::string::npos) {
            compact = compact.substr(0, newline);
        }
        gsv::log::plain("[fp16-probe] {:<12} HALF-UNSUPPORTED/SKIP: {}", "t2s_cpu_gpu_half", compact);
        return result;
    }
}

}  // namespace

int run_fp16_probe(const Fp16ProbeOptions& options) {
#ifndef GSV_WITH_CUDA
    gsv::log::error("--fp16-probe 需要 CUDA 构建（-DGSV_WITH_CUDA=ON）");
    return 2;
#else
    if (!torch::cuda::is_available()) {
        gsv::log::error("--fp16-probe 需要可用 CUDA 设备（当前 torch::cuda::is_available()=false）");
        return 2;
    }
    const gsv::model::ModelFiles files = gsv::model::ModelFiles::resolve(options.models_dir);
    const std::filesystem::path probe_dir =
        options.probe_dir.empty() ? files.probe_dir() : options.probe_dir;
    if (!std::filesystem::is_directory(probe_dir)) {
        gsv::log::error("--fp16-probe 需要 probe 目录: {}", gsv::utf8::to_utf8(probe_dir));
        return 2;
    }
    if (options.device_index != 0) {
        gsv::log::warn("--fp16-probe 当前固定 cuda:0（请求 index={}）", options.device_index);
    }
    gsv::log::plain("== fp16-probe: models={} probe={} device=cuda:0 ==", gsv::utf8::to_utf8(files.dir),
                    gsv::utf8::to_utf8(probe_dir));

    std::vector<CaseResult> results;
    // ssl
    {
        auto probe = gsv::model::PtArchive::open(probe_dir / "ssl.pt");
        results.push_back(run_case("ssl", files.ssl, {read_probe_tensor(probe, "wav16k", "ssl.pt")}, false));
    }
    // vq
    {
        auto probe = gsv::model::PtArchive::open(probe_dir / "vq.pt");
        CaseResult r = run_case("vq", files.vq, {read_probe_tensor(probe, "ssl", "vq.pt")}, true);
        results.push_back(std::move(r));
    }
    // encp split
    try {
    if (files.has_encp_split()) {
        auto probe_s1 = gsv::model::PtArchive::open(probe_dir / "encp_s1.pt");
        const Tensor codes = read_probe_tensor(probe_s1, "codes", "encp_s1.pt");
        const Tensor phones = read_probe_tensor(probe_s1, "phones", "encp_s1.pt");
        const Tensor ge = read_probe_tensor(probe_s1, "ge", "encp_s1.pt");
        results.push_back(run_case("encp_s1", files.encp_s1, {codes, phones, ge}, false));
        {
            // half-safe 图（--half-safe 导出）：dtype 动态，half 前向应可跑
            const std::filesystem::path s1_half_path = files.encp_s1.parent_path() / "encp_s1_half.pt";
            std::error_code half_ec;
            if (std::filesystem::is_regular_file(s1_half_path, half_ec)) {
                results.push_back(run_case("encp_s1_half", s1_half_path, {codes, phones, ge}, false));
            } else {
                results.push_back(CaseResult{"encp_s1_half", false, false, {},
                                             "未导出 encp_s1_half.pt（tools/py/export_encp_split.py --half-safe）"});
            }
        }
        if (probe_s1.has("y")) {
            results.push_back(run_case("encp_bridge", files.encp_bridge,
                                       {read_probe_tensor(probe_s1, "y", "encp_s1.pt")}, false));
        }
        auto probe_s2 = gsv::model::PtArchive::open(probe_dir / "encp_s2.pt");
        results.push_back(run_case("encp_s2", files.encp_s2,
                                   {read_probe_tensor(probe_s2, "fea50", "encp_s2.pt"),
                                    read_probe_tensor(probe_s2, "x_mask", "encp_s2.pt"),
                                    read_probe_tensor(probe_s2, "ge", "encp_s2.pt")},
                                   false));
    } else {
        auto probe = gsv::model::PtArchive::open(probe_dir / "encp.pt");
        results.push_back(run_case("encp", files.encp,
                                   {read_probe_tensor(probe, "codes", "encp.pt"),
                                    read_probe_tensor(probe, "phones", "encp.pt"),
                                    read_probe_tensor(probe, "ge", "encp.pt")},
                                   false));
    }
    } catch (const std::exception& error) {
        gsv::log::plain("[fp16-probe] encp*          SKIP（probe 读取/前向失败）：{}", error.what());
    }
    // t2s：默认 CPU fp32 图 vs CUDA half 图（t2s_gpu_half.pt）；缺图时记录原因
    {
        const std::filesystem::path t2s_half_path = files.t2s.parent_path() / "t2s_gpu_half.pt";
        std::error_code t2s_ec;
        if (std::filesystem::is_regular_file(t2s_half_path, t2s_ec)) {
            results.push_back(run_t2s_case(files.t2s, t2s_half_path, probe_dir));
        } else {
            results.push_back(CaseResult{"t2s_gpu", false, false, {},
                                         "未导出 t2s_gpu_half.pt（tools/py/export_v5.py --half-safe）"});
        }
    }
    // refprep_gpu / bert_gpu（--device-safe 变体）：CPU fp32 参考 vs CUDA fp32（bert 再测 half）
    try {
        auto probe = gsv::model::PtArchive::open(probe_dir / "refprep.pt");
        const std::vector<Tensor> inputs{read_probe_tensor(probe, "ref32k", "refprep.pt")};
        const std::vector<Tensor> expected{read_probe_tensor(probe, "ge", "refprep.pt"),
                                           read_probe_tensor(probe, "mel2", "refprep.pt")};
        if (!files.refprep_gpu.empty()) {
            results.push_back(run_device_case("refprep_gpu", files.refprep_gpu, inputs, expected, false));
        } else {
            results.push_back(CaseResult{"refprep_gpu", false, false, {},
                                         "未导出 refprep_gpu.pt（tools/py/export_v5.py --device-safe）"});
        }
    } catch (const std::exception& error) {
        gsv::log::plain("[fp16-probe] refprep_gpu    SKIP（probe 读取失败）：{}", error.what());
    }
    try {
        auto probe = gsv::model::PtArchive::open(probe_dir / "bert.pt");
        const std::vector<Tensor> inputs{read_probe_tensor(probe, "input_ids", "bert.pt"),
                                         read_probe_tensor(probe, "attention_mask", "bert.pt"),
                                         read_probe_tensor(probe, "token_type_ids", "bert.pt"),
                                         read_probe_tensor(probe, "word2ph", "bert.pt")};
        const std::vector<Tensor> expected{read_probe_tensor(probe, "phone_feature", "bert.pt")};
        if (!files.bert_gpu.empty()) {
            results.push_back(run_device_case("bert_gpu", files.bert_gpu, inputs, expected, true));
        } else {
            results.push_back(CaseResult{"bert_gpu", false, false, {},
                                         "未导出 bert_gpu.pt（tools/py/export_v5.py --device-safe）"});
        }
    } catch (const std::exception& error) {
        gsv::log::plain("[fp16-probe] bert_gpu       SKIP（probe 读取失败）：{}", error.what());
    }
    // cfm（cfm_cuda 优先）
    try {
        auto probe = gsv::model::PtArchive::open(probe_dir / "cfm.pt");
        const std::filesystem::path cfm_path =
            std::filesystem::is_regular_file(files.cfm_cuda) ? files.cfm_cuda : files.cfm;
        const std::vector<Tensor> cfm_inputs{read_probe_tensor(probe, "mu", "cfm.pt"),
                                             read_probe_tensor(probe, "x_lens", "cfm.pt"),
                                             read_probe_tensor(probe, "prompt", "cfm.pt"),
                                             read_probe_tensor(probe, "x0", "cfm.pt")};
        results.push_back(run_case(std::filesystem::is_regular_file(files.cfm_cuda) ? "cfm_cuda" : "cfm",
                                   cfm_path, cfm_inputs, false));
        {
            // half-safe 图（export_cfm_cuda.py --half-safe）：dtype 动态，half 前向应可跑
            const std::filesystem::path cfm_half_path = cfm_path.parent_path() / "cfm_cuda_half.pt";
            std::error_code half_ec;
            if (std::filesystem::is_regular_file(cfm_half_path, half_ec)) {
                results.push_back(run_case("cfm_half", cfm_half_path, cfm_inputs, false));
            } else {
                results.push_back(CaseResult{"cfm_half", false, false, {},
                                             "未导出 cfm_cuda_half.pt（tools/py/export_cfm_cuda.py --half-safe）"});
            }
        }
    } catch (const std::exception& error) {
        gsv::log::plain("[fp16-probe] cfm            SKIP（probe 读取/前向失败）：{}", error.what());
    }
    // vocoder
    try {
        auto probe = gsv::model::PtArchive::open(probe_dir / "vocoder.pt");
        results.push_back(run_case("vocoder", files.vocoder, {read_probe_tensor(probe, "mel", "vocoder.pt")}, false));
    } catch (const std::exception& error) {
        gsv::log::plain("[fp16-probe] vocoder        SKIP（probe 读取/前向失败）：{}", error.what());
    }

    int supported = 0;
    int unsupported = 0;
    for (const auto& result : results) {
        if (result.run) {
            ++supported;
        } else {
            ++unsupported;
        }
    }
    gsv::log::plain("== fp16-probe 完成：{} 个 case 支持 half，{} 个回退/跳过 ==", supported, unsupported);
    return 0;
#endif
}

}  // namespace gsv::pipeline
