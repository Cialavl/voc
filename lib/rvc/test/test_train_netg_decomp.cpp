// test_train_netg_decomp.cpp —— NetG 训练分解 API（prior / flow_forward / flow_reverse / dec）
// 与 Python 官方训练前向的逐项对齐测试。
//
// 背景：RVC 官方 train/train.py 的训练前向与推理不同：
//     z, m_q, logs_q, y_mask = enc_q(spec, spec_lengths, g)
//     m_p, logs_p, x_mask    = enc_p(phone×2, pitch, phone_lengths)
//     z_p = flow(z, y_mask, g)          # flow 正方向
//     o   = dec(z, pitchf, g)           # dec 吃后验 z
//     KL  = kl_loss(z_p, logs_q, m_p, logs_p, y_mask)
// 本测试用 Python 参考 dump（rvc_cpp/out/ref/train_netg_decomp，由
// code/tools/ref/dump_train_netg_decomp_ref.py 生成）逐项对齐 C++ 的分解 API。
//
// 需要 CMake target：rvc_test_train_netg_decomp。
// 运行：rvc_test_train_netg_decomp.exe [ref_dir]
//
// 覆盖：
//   a) NetG::prior → m_p/logs_p/x_mask；PosteriorEncoder 得 z、NetG::flow_forward 得 z_p、
//      NetG::dec 得 o，均与 Python max_abs <= 1e-5；KL <= 1e-6；
//   b) flow_forward/flow_reverse 互逆（同 mask 下 round-trip <= 1e-5）；
//   c) 分解 API 保持 autograd：组合 loss backward 后 NetG（和 enc_q）参数 grad 有限非零；
//   d) 旧的推理 forward() 语义不变（另跑 test_train_netg 验证与 Synthesizer::infer_stages 全 0）。

#include "rvc/io/checkpoint.hpp"
#include "rvc/io/reference_tensor.hpp"
#include "rvc/train/netg_train.hpp"
#include "rvc/train/posterior_encoder.hpp"

#include "test_util.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr double kForwardTolerance = 1e-5;
constexpr double kKlTolerance = 1e-6;

int failures = 0;

using RefMap = std::unordered_map<std::string, torch::Tensor>;

void print_check(const std::string& name, bool ok, const std::string& detail) {
    if (!ok) {
        ++failures;
    }
    std::printf("[%s] %-40s %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
}

std::string find_path(const std::vector<std::string>& relative_candidates) {
    std::error_code error;
    auto current = std::filesystem::current_path(error);
    std::vector<std::filesystem::path> candidates;
    for (const auto& relative : relative_candidates) {
        candidates.emplace_back(relative);
        if (error) {
            continue;
        }
        auto probe = current;
        for (int depth = 0; depth < 6 && !probe.empty(); ++depth) {
            candidates.push_back(probe / relative);
            candidates.push_back(probe / "Retrieval-based-Voice-Conversion-WebUI" / relative);
            const auto parent = probe.parent_path();
            if (parent == probe) {
                break;
            }
            probe = parent;
        }
    }
    for (const auto& candidate : candidates) {
        if (std::filesystem::exists(candidate, error) && !error) {
            return std::filesystem::absolute(candidate).string();
        }
    }
    return {};
}

std::string find_reference_dir(int argc, char** argv) {
    std::error_code error;
    if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
        if (std::filesystem::exists(std::filesystem::path{argv[1]} / "manifest.json", error) &&
            !error) {
            return argv[1];
        }
    }
    if (const char* env = std::getenv("RVC_TRAIN_NETG_DECOMP_REF");
        env != nullptr && env[0] != '\0') {
        if (std::filesystem::exists(std::filesystem::path{env} / "manifest.json", error) &&
            !error) {
            return env;
        }
    }
    return find_path({"rvc_cpp/out/ref/train_netg_decomp"});
}

void compare_tensor(const std::string& label,
                    const torch::Tensor& actual,
                    const torch::Tensor& expected,
                    double tolerance) {
    try {
        const auto stats = rvc::test::compare_tensors(actual, expected);
        const bool ok = stats.max_abs <= tolerance;
        if (!ok) {
            ++failures;
        }
        std::printf("[%s] %-40s max_abs=%.6e mean_abs=%.6e (tol=%.1e)\n", ok ? "PASS" : "FAIL",
                    label.c_str(), stats.max_abs, stats.mean_abs, tolerance);
    } catch (const std::exception& error) {
        ++failures;
        std::printf("[FAIL] %-40s %s\n", label.c_str(), error.what());
    }
}

void compare_scalar(const std::string& label,
                    const torch::Tensor& actual,
                    const torch::Tensor& expected,
                    double tolerance) {
    try {
        auto flat_actual = actual.detach().to(torch::kCPU).to(torch::kFloat64).reshape({-1});
        auto flat_expected = expected.detach().to(torch::kCPU).to(torch::kFloat64).reshape({-1});
        const auto stats = rvc::test::compare_tensors(flat_actual, flat_expected);
        const bool ok = stats.max_abs <= tolerance;
        if (!ok) {
            ++failures;
        }
        std::printf("[%s] %-40s max_abs=%.6e (actual=%.8f expected=%.8f)\n",
                    ok ? "PASS" : "FAIL", label.c_str(), stats.max_abs,
                    flat_actual.item<double>(), flat_expected.item<double>());
    } catch (const std::exception& error) {
        ++failures;
        std::printf("[FAIL] %-40s %s\n", label.c_str(), error.what());
    }
}

/// 检查全部参数都有有限梯度（且至少部分非零）。
void check_backward(const std::string& label, const std::vector<torch::Tensor>& parameters) {
    std::size_t with_grad = 0;
    std::size_t finite = 0;
    std::size_t nonzero = 0;
    double max_grad = 0.0;
    for (const auto& parameter : parameters) {
        if (!parameter.grad().defined()) {
            continue;
        }
        ++with_grad;
        const auto grad = parameter.grad().detach().to(torch::kCPU).to(torch::kFloat32);
        const bool is_finite = torch::isfinite(grad).all().item<bool>();
        if (is_finite) {
            ++finite;
        }
        const double abs_max = grad.abs().max().item<double>();
        max_grad = std::max(max_grad, abs_max);
        if (is_finite && abs_max > 0.0) {
            ++nonzero;
        }
    }
    const bool ok = with_grad == parameters.size() && finite == with_grad && nonzero > 0;
    print_check(label, ok,
                "params=" + std::to_string(parameters.size()) + " grad=" +
                    std::to_string(with_grad) + " finite=" + std::to_string(finite) +
                    " nonzero=" + std::to_string(nonzero) + " max_abs=" +
                    std::to_string(max_grad));
}

int run(int argc, char** argv) {
    const std::string reference_dir = find_reference_dir(argc, argv);
    if (reference_dir.empty()) {
        std::printf(
            "[FATAL] 找不到 NetG 分解参考数据；请先运行 "
            "code/tools/ref/dump_train_netg_decomp_ref.py，或用 argv[1] / "
            "RVC_TRAIN_NETG_DECOMP_REF 指定 rvc_cpp/out/ref/train_netg_decomp\n");
        return 2;
    }
    std::printf("[train-netg-decomp] 参考数据：%s\n", reference_dir.c_str());
    auto loaded = rvc::io::load_reference_set(reference_dir);
    if (!loaded) {
        std::printf("[FATAL] %s\n", loaded.error().c_str());
        return 2;
    }
    const RefMap& refs = loaded->tensors;

    // ---- 模型权重 ----
    const std::string infer_weights = find_path(
        {"assets/weights/f0G48k_infer.pth"});
    const std::string pretrained_weights = find_path(
        {"assets/pretrained_v2/f0G48k.pth"});
    if (infer_weights.empty() || pretrained_weights.empty()) {
        std::printf("[FATAL] 找不到 f0G48k_infer.pth / pretrained_v2/f0G48k.pth\n");
        return 2;
    }

    auto infer_checkpoint = rvc::io::load_checkpoint(infer_weights);
    if (!infer_checkpoint) {
        std::printf("[FATAL] 读取 infer 检查点失败：%s\n", infer_checkpoint.error().c_str());
        return 2;
    }
    auto netg_expected = rvc::train::NetG::load(*infer_checkpoint, torch::kCPU);
    if (!netg_expected) {
        std::printf("[FATAL] NetG::load 失败：%s\n", netg_expected.error().c_str());
        return 2;
    }
    auto& netg = **netg_expected;
    print_check("NetG params", netg.parameters().size() == 457,
                "params=" + std::to_string(netg.parameters().size()));

    auto pretrained_checkpoint = rvc::io::load_checkpoint(pretrained_weights);
    if (!pretrained_checkpoint) {
        std::printf("[FATAL] 读取 pretrained 检查点失败：%s\n",
                    pretrained_checkpoint.error().c_str());
        return 2;
    }
    auto encoder_expected =
        rvc::train::PosteriorEncoder::load(*pretrained_checkpoint, torch::kCPU);
    if (!encoder_expected) {
        std::printf("[FATAL] PosteriorEncoder::load 失败：%s\n",
                    encoder_expected.error().c_str());
        return 2;
    }
    auto& encoder = **encoder_expected;

    // ---- 输入 ----
    const auto phone = refs.at("input__phone");
    const auto phone_lengths = refs.at("input__phone_lengths");
    const auto pitch = refs.at("input__pitch");
    const auto pitchf = refs.at("input__pitchf");
    const auto spec = refs.at("input__spec");
    const auto spec_lengths = refs.at("input__spec_lengths");
    const auto sid = refs.at("input__sid");
    const auto noise_z = refs.at("input__noise_z");
    const auto source_noise = refs.at("input__source_noise");

    // ---- a) g / prior / enc_q z / flow_forward / dec / KL ----
    const auto g = netg.speaker_embedding(sid);
    compare_tensor("speaker_embedding g", g, refs.at("out__g"), 1e-5);

    const auto prior = netg.prior(phone, phone_lengths, pitch);
    compare_tensor("prior m_p", prior.m_p, refs.at("out__m_p"), kForwardTolerance);
    compare_tensor("prior logs_p", prior.logs_p, refs.at("out__logs_p"), kForwardTolerance);
    compare_tensor("prior x_mask", prior.x_mask, refs.at("out__x_mask"), 0.0);
    print_check("prior shapes",
                prior.m_p.dim() == 3 && prior.m_p.size(1) == 192 &&
                    prior.m_p.size(2) == refs.at("out__m_p").size(2) &&
                    prior.x_mask.size(1) == 1,
                "m_p=[" + std::to_string(prior.m_p.size(0)) + "," +
                    std::to_string(prior.m_p.size(1)) + "," +
                    std::to_string(prior.m_p.size(2)) + "]");

    const auto enc_q = encoder.forward(spec, spec_lengths, g, noise_z);
    compare_tensor("enc_q z", enc_q.z, refs.at("out__z"), kForwardTolerance);
    compare_tensor("enc_q y_mask", enc_q.y_mask, refs.at("out__y_mask"), 0.0);

    const auto z_p = netg.flow_forward(enc_q.z, refs.at("out__y_mask"), g);
    compare_tensor("flow_forward z_p", z_p, refs.at("out__z_p"), kForwardTolerance);

    const auto decoded = netg.dec(enc_q.z, pitchf, g, source_noise);
    compare_tensor("dec o", decoded, refs.at("out__o"), kForwardTolerance);
    print_check("dec shape",
                decoded.dim() == 3 && decoded.size(0) == 1 && decoded.size(1) == 1 &&
                    decoded.size(2) == refs.at("out__o").size(2),
                "o=[" + std::to_string(decoded.size(0)) + "," +
                    std::to_string(decoded.size(1)) + "," + std::to_string(decoded.size(2)) + "]");

    const auto kl = rvc::train::kl_loss(z_p, enc_q.logs_q, prior.m_p, prior.logs_p,
                                        refs.at("out__y_mask"));
    compare_scalar("kl_loss", kl, refs.at("kl__value"), kKlTolerance);

    // ---- b) flow_forward / flow_reverse 互逆（同一 mask）----
    {
        const auto mask = refs.at("out__y_mask");
        const auto roundtrip = netg.flow_reverse(netg.flow_forward(enc_q.z, mask, g), mask, g);
        compare_tensor("flow round-trip", roundtrip, enc_q.z, kForwardTolerance);
        const auto from_ref = netg.flow_reverse(refs.at("out__z_p"), mask, g);
        compare_tensor("flow_reverse(ref z_p)", from_ref, refs.at("out__z"), kForwardTolerance);
    }

    // ---- c) autograd：组合 loss（prior + flow + dec + enc_q）反传 ----
    {
        auto loss = prior.m_p.mean() + prior.logs_p.mean() + z_p.mean() + decoded.mean();
        loss.backward();
        check_backward("NetG backward", netg.parameters());
        check_backward("enc_q backward", encoder.parameters());
    }

    // ---- d) 旧推理 forward() 语义不变：只做形状/有限值冒烟 ----
    {
        auto noise = torch::randn({1, netg.inter_channels(), 64});
        auto audio = netg.forward(phone, phone_lengths, pitch, pitchf, sid, noise, source_noise);
        const bool finite = torch::isfinite(audio.audio).all().item<bool>();
        print_check("inference forward() 冒烟", finite && audio.audio.dim() == 3,
                    finite ? "finite（详细逐项对齐由 test_train_netg 覆盖）" : "非有限值");
    }

    if (failures != 0) {
        std::printf("[train-netg-decomp] 失败 %d 项\n", failures);
        return 1;
    }
    std::printf("[train-netg-decomp] 全部通过\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::printf("[FAIL] uncaught exception: %s\n", error.what());
        return 1;
    }
}
