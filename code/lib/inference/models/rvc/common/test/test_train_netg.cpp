// test_train_netg.cpp —— 可训练 net_g（NetG）的 CPU 验收测试。
//
// 覆盖：
//   a) 与推理实现逐阶段对齐：同权重/同输入/注入同噪声时，NetG::forward 的
//      m_p / logs_p / z_p / z(flow) / x_mask / audio 与 rvc::models::Synthesizer::infer_stages
//      完全一致（目标 max_abs <= 1e-5，实测通常为 0）。
//   b) 反传：audio.pow(2).mean().backward() 后所有参数都有有限梯度，且至少部分非零。
//   c) state_dict 与检查点折叠 weight_norm 后的键集合/形状/dtype 一致。
//   d) 非 f0（nono）模型的合成检查点：前向也能与合成器对齐，反传正常。
//
// 运行（仓库根目录或任意目录均可；先按 RVC_TRAIN_WEIGHTS 环境变量/常见路径找模型）：
//   rvc_test_train_netg.exe [weights.pth]

#include "rvc/io/checkpoint.hpp"
#include "rvc/io/checkpoint_writer.hpp"
#include "rvc/models/synthesizer.hpp"
#include "rvc/train/netg_train.hpp"

#include "test_util.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

constexpr double kAlignTolerance = 1e-5;

int failures = 0;

void print_check(const char* name, bool ok, const std::string& detail) {
    if (!ok) {
        ++failures;
    }
    std::printf("[%s] %-32s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
}

void print_tensor_check(const char* name,
                        const torch::Tensor& actual,
                        const torch::Tensor& expected,
                        double tolerance) {
    rvc::test::CompareStats stats;
    try {
        stats = rvc::test::compare_tensors(actual, expected);
    } catch (const std::exception& error) {
        ++failures;
        std::printf("[FAIL] %-32s %s\n", name, error.what());
        return;
    }
    const bool ok = stats.max_abs <= tolerance;
    if (!ok) {
        ++failures;
    }
    std::printf("[%s] %-32s max_abs=%.6e mean_abs=%.6e (tol=%.1e)\n", ok ? "PASS" : "FAIL", name,
                stats.max_abs, stats.mean_abs, tolerance);
    if (ok) {
        return;
    }
    auto a = actual.detach().to(torch::kCPU).to(torch::kFloat64).contiguous().reshape({-1});
    auto e = expected.detach().to(torch::kCPU).to(torch::kFloat64).contiguous().reshape({-1});
    int printed = 0;
    for (int64_t index = 0; index < a.numel() && printed < 5; ++index) {
        const double diff = std::fabs(a[index].item<double>() - e[index].item<double>());
        if (diff > tolerance) {
            std::printf("    idx=%" PRId64 " actual=%.8f expected=%.8f diff=%.3e\n", index,
                        a[index].item<double>(), e[index].item<double>(), diff);
            ++printed;
        }
    }
}

std::string find_weights(int argc, char** argv) {
    std::vector<std::string> candidates;
    if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
        candidates.emplace_back(argv[1]);
    }
    if (const char* env = std::getenv("RVC_TRAIN_WEIGHTS"); env != nullptr && env[0] != '\0') {
        candidates.emplace_back(env);
    }
    candidates.emplace_back("assets/weights/f0G48k_infer.pth");
    candidates.emplace_back("../assets/weights/f0G48k_infer.pth");
    candidates.emplace_back("../../assets/weights/f0G48k_infer.pth");
    candidates.emplace_back("../../../assets/weights/f0G48k_infer.pth");
    // 新布局：RVC 仓库在 voc/Retrieval-based-Voice-Conversion-WebUI（相对 out/bin 为 ../../）
    candidates.emplace_back(
        "Retrieval-based-Voice-Conversion-WebUI/assets/weights/f0G48k_infer.pth");
    candidates.emplace_back(
        "../../Retrieval-based-Voice-Conversion-WebUI/assets/weights/f0G48k_infer.pth");
    for (const auto& candidate : candidates) {
        std::error_code error;
        if (std::filesystem::exists(candidate, error) && !error) {
            return std::filesystem::absolute(candidate).string();
        }
    }
    return {};
}

/// 与 NetG::forward / 推理管线一致：原始 50 Hz 帧 ×2 最近邻插值到 100 Hz。
torch::Tensor interpolate_x2(const torch::Tensor& phone) {
    return torch::nn::functional::interpolate(
               phone.permute({0, 2, 1}),
               torch::nn::functional::InterpolateFuncOptions()
                   .scale_factor(std::vector<double>{2.0})
                   .mode(torch::kNearest))
        .permute({0, 2, 1});
}

int64_t product(const std::vector<int64_t>& values) {
    int64_t result = 1;
    for (const int64_t value : values) {
        result *= value;
    }
    return result;
}

struct BackwardStats {
    std::size_t parameters = 0;
    std::size_t trainable = 0;
    std::size_t with_grad = 0;
    std::size_t finite = 0;
    std::size_t nonzero = 0;
    double max_abs = 0.0;
};

BackwardStats check_backward(const std::vector<torch::Tensor>& parameters,
                             const torch::Tensor& loss,
                             const char* name) {
    BackwardStats stats;
    stats.parameters = parameters.size();
    loss.backward();
    for (const auto& parameter : parameters) {
        if (parameter.requires_grad()) {
            ++stats.trainable;
        }
        if (!parameter.grad().defined()) {
            continue;
        }
        ++stats.with_grad;
        const auto grad = parameter.grad().detach().to(torch::kCPU).to(torch::kFloat32);
        const bool finite = torch::isfinite(grad).all().item<bool>();
        const double max_abs = grad.abs().max().item<double>();
        if (finite) {
            ++stats.finite;
        }
        if (finite && max_abs > 0.0) {
            ++stats.nonzero;
        }
        stats.max_abs = std::max(stats.max_abs, max_abs);
    }
    std::printf(
        "[%s] %-32s params=%zu trainable=%zu grad=%zu finite=%zu nonzero=%zu max_abs=%.3e\n",
        (stats.with_grad == stats.parameters && stats.finite == stats.with_grad &&
         stats.nonzero > 0)
            ? "PASS"
            : "FAIL",
        name, stats.parameters, stats.trainable, stats.with_grad, stats.finite, stats.nonzero,
        stats.max_abs);
    if (!(stats.with_grad == stats.parameters && stats.finite == stats.with_grad &&
          stats.nonzero > 0)) {
        ++failures;
    }
    return stats;
}

/// 逐阶段对齐：NetG::forward vs Synthesizer::infer_stages。
void check_alignment(const std::string& prefix,
                     const rvc::train::NetG& netg,
                     const rvc::models::Synthesizer& synthesizer,
                     const torch::Tensor& phone,
                     const torch::Tensor& phone_lengths,
                     const torch::Tensor& pitch,
                     const torch::Tensor& pitchf,
                     const torch::Tensor& sid,
                     const torch::Tensor& noise,
                     const torch::Tensor& source_noise) {
    const auto& config = synthesizer.config();
    const int64_t t100 = phone.size(1) * 2;
    auto lengths100 = torch::tensor({t100}, torch::kLong);

    torch::Tensor reference_audio;
    torch::Tensor reference_m;
    torch::Tensor reference_logs;
    torch::Tensor reference_z_p;
    torch::Tensor reference_z;
    torch::Tensor reference_mask;
    {
        rvc::models::Synthesizer::InferOptions options;
        options.noise = noise;
        options.source_noise = source_noise;
        const auto stages = synthesizer.infer_stages(interpolate_x2(phone), lengths100, pitch,
                                                     pitchf, sid, options);
        reference_audio = stages.audio;
        reference_m = stages.m_p;
        reference_logs = stages.logs_p;
        reference_z_p = stages.z_p;
        reference_z = stages.z;
        reference_mask = stages.x_mask;
    }
    const auto output = netg.forward(phone, phone_lengths, pitch, pitchf, sid, noise, source_noise);

    print_tensor_check((prefix + " m_p").c_str(), output.m_p, reference_m, kAlignTolerance);
    print_tensor_check((prefix + " logs_p").c_str(), output.logs_p, reference_logs,
                       kAlignTolerance);
    print_tensor_check((prefix + " z_p").c_str(), output.z_p, reference_z_p, kAlignTolerance);
    print_tensor_check((prefix + " z(flow)").c_str(), output.z, reference_z, kAlignTolerance);
    print_tensor_check((prefix + " x_mask").c_str(), output.x_mask, reference_mask, 0.0);
    print_tensor_check((prefix + " audio").c_str(), output.audio, reference_audio, kAlignTolerance);
    print_check((prefix + " audio finite").c_str(), torch::isfinite(output.audio).all().item<bool>(),
                std::string("samples=") + std::to_string(output.audio.numel()));
    (void)config;
}

/// state_dict 与检查点原始 weight 的键/形状/dtype/数值对比（保留 weight_g/weight_v schema）。
void check_state_dict(const rvc::train::NetG& netg, const rvc::io::Checkpoint& checkpoint) {
    const auto& expected_map = checkpoint.weight;
    const auto state = netg.state_dict();

    bool keys_match = state.size() == expected_map.size();
    if (keys_match) {
        for (const auto& [name, tensor] : expected_map) {
            (void)tensor;
            if (state.find(name) == state.end()) {
                keys_match = false;
                std::printf("[FAIL] state_dict 缺少键：%s\n", name.c_str());
                break;
            }
        }
    }
    print_check("state_dict keys", keys_match,
                std::to_string(state.size()) + " vs " + std::to_string(expected_map.size()));

    const auto parameters = netg.parameters();
    print_check("parameters == state_dict", parameters.size() == state.size(),
                std::to_string(parameters.size()) + " vs " + std::to_string(state.size()));

    std::size_t shape_mismatch = 0;
    std::size_t dtype_mismatch = 0;
    std::size_t value_mismatch = 0;
    double max_value_diff = 0.0;
    for (const auto& [name, expected] : expected_map) {
        const auto it = state.find(name);
        if (it == state.end()) {
            continue;
        }
        const auto& actual = it->second;
        if (actual.defined() != expected.defined()) {
            ++shape_mismatch;
            std::printf("[FAIL] state_dict 定义状态不一致：%s\n", name.c_str());
            continue;
        }
        if (!actual.defined()) {
            continue;
        }
        if (actual.sizes() != expected.sizes()) {
            ++shape_mismatch;
            std::printf("[FAIL] state_dict 形状不一致：%s\n", name.c_str());
            continue;
        }
        if (actual.scalar_type() != torch::kFloat32) {
            ++dtype_mismatch;
            std::printf("[FAIL] state_dict dtype 不是 float32：%s\n", name.c_str());
            continue;
        }
        try {
            const auto diff = (actual.detach().to(torch::kCPU).to(torch::kFloat64) -
                               expected.detach().to(torch::kCPU).to(torch::kFloat64))
                                  .abs()
                                  .max()
                                  .item<double>();
            max_value_diff = std::max(max_value_diff, diff);
            if (diff != 0.0) {
                ++value_mismatch;
            }
        } catch (const std::exception& error) {
            ++value_mismatch;
            std::printf("[FAIL] state_dict 数值比较失败：%s (%s)\n", name.c_str(), error.what());
        }
    }
    print_check("state_dict shapes", shape_mismatch == 0,
                "mismatch=" + std::to_string(shape_mismatch));
    print_check("state_dict dtype", dtype_mismatch == 0,
                "mismatch=" + std::to_string(dtype_mismatch));
    print_check("state_dict values", value_mismatch == 0,
                "mismatch=" + std::to_string(value_mismatch) +
                    " max_abs=" + std::to_string(max_value_diff));
}

/// 训练产物 round-trip：state_dict() → io::save_checkpoint（savee 格式）→
/// io::load_checkpoint → rvc::models::Synthesizer::load（推理链会自动折叠 weight_g/v），
/// 前向应能加载且数值与底模推理一致（参数未更新时应当逐位一致）。
void check_roundtrip(const rvc::train::NetG& netg,
                     const rvc::io::Checkpoint& checkpoint,
                     const rvc::models::Synthesizer& synthesizer,
                     const torch::Tensor& phone,
                     const torch::Tensor& phone_lengths,
                     const torch::Tensor& pitch,
                     const torch::Tensor& pitchf,
                     const torch::Tensor& sid,
                     const torch::Tensor& noise,
                     const torch::Tensor& source_noise) {
    const auto& config = synthesizer.config();
    rvc::io::WritableCheckpoint writable;
    writable.weight = netg.state_dict();
    writable.config = checkpoint.config;
    writable.version = config.version;
    writable.sr = config.sr;
    writable.f0 = config.if_f0;
    writable.info = "netg_train roundtrip test";

    const auto path =
        std::filesystem::temp_directory_path() / "rvc_test_train_netg_roundtrip.pth";
    std::error_code ignore;
    std::filesystem::remove(path, ignore);

    auto saved = rvc::io::save_checkpoint(path, writable);
    if (!saved) {
        ++failures;
        std::printf("[FAIL] roundtrip save：%s\n", saved.error().c_str());
        return;
    }
    auto reloaded = rvc::io::load_checkpoint(path);
    rvc::models::Synthesizer::InferOptions options;
    options.noise = noise;
    options.source_noise = source_noise;
    const int64_t t100 = phone.size(1) * 2;
    auto lengths100 = torch::tensor({t100}, torch::kLong);
    if (!reloaded) {
        ++failures;
        std::printf("[FAIL] roundtrip load_checkpoint：%s\n", reloaded.error().c_str());
        std::filesystem::remove(path, ignore);
        return;
    }
    auto reloaded_synth = rvc::models::Synthesizer::load(*reloaded);
    if (!reloaded_synth) {
        ++failures;
        std::printf("[FAIL] roundtrip Synthesizer::load：%s\n", reloaded_synth.error().c_str());
        std::filesystem::remove(path, ignore);
        return;
    }
    print_check("roundtrip Synthesizer::load", true, "weight_g/v 可被推理链折叠加载");

    const auto feats = interpolate_x2(phone);
    const auto reference =
        synthesizer.infer_stages(feats, lengths100, pitch, pitchf, sid, options);
    const auto actual = (*reloaded_synth)->infer_stages(feats, lengths100, pitch, pitchf, sid, options);
    print_tensor_check("roundtrip audio", actual.audio, reference.audio, kAlignTolerance);
    print_tensor_check("roundtrip m_p", actual.m_p, reference.m_p, kAlignTolerance);
    print_check("roundtrip audio finite", torch::isfinite(actual.audio).all().item<bool>(),
                "samples=" + std::to_string(actual.audio.numel()));
    std::filesystem::remove(path, ignore);
}

/// 由 f0 检查点造一个 nono 检查点：去掉 pitch embedding / SineGen 源 / noise_convs。
rvc::io::Checkpoint make_nono_checkpoint(const rvc::io::Checkpoint& checkpoint) {
    rvc::io::Checkpoint nono = checkpoint;
    nono.metadata["f0"] = rvc::io::Value::integer(0);
    const std::vector<std::string> removed = {
        "enc_p.emb_pitch.weight",
        "dec.m_source.l_linear.weight",
        "dec.m_source.l_linear.bias",
        "dec.noise_convs.0.weight", "dec.noise_convs.0.bias",
        "dec.noise_convs.1.weight", "dec.noise_convs.1.bias",
        "dec.noise_convs.2.weight", "dec.noise_convs.2.bias",
        "dec.noise_convs.3.weight", "dec.noise_convs.3.bias",
    };
    for (const auto& name : removed) {
        nono.weight.erase(name);
    }
    return nono;
}

void run_f0_tests(const std::string& weights_path) {
    auto checkpoint = rvc::io::load_checkpoint(weights_path);
    if (!checkpoint) {
        std::printf("[FATAL] 读取检查点失败：%s\n", checkpoint.error().c_str());
        std::exit(2);
    }
    auto synthesizer = rvc::models::Synthesizer::load(*checkpoint);
    if (!synthesizer) {
        std::printf("[FATAL] Synthesizer::load 失败：%s\n", synthesizer.error().c_str());
        std::exit(2);
    }
    auto netg_expected = rvc::train::NetG::load(*checkpoint, torch::kCPU);
    if (!netg_expected) {
        std::printf("[FATAL] NetG::load 失败：%s\n", netg_expected.error().c_str());
        std::exit(2);
    }
    auto& netg = **netg_expected;

    const auto& config = (**synthesizer).config();
    std::printf("[train-netg] model: version=%s if_f0=%" PRId64 " sr=%" PRId64
                " inter=%" PRId64 " hop=%" PRId64 " params=%zu state=%zu\n",
                config.version.c_str(), config.if_f0, config.sr, config.inter_channels,
                netg.hop_length(), netg.parameters().size(), netg.state_dict().size());
    print_check("getter sample_rate", netg.sample_rate() == config.sr,
                std::to_string(netg.sample_rate()));
    print_check("getter if_f0", netg.if_f0() == config.if_f0, std::to_string(netg.if_f0()));
    print_check("getter inter_channels", netg.inter_channels() == config.inter_channels,
                std::to_string(netg.inter_channels()));
    print_check("getter hop_length", netg.hop_length() == config.sr / 100,
                std::to_string(netg.hop_length()));
    print_check("device CPU", netg.device().is_cpu(), netg.device().str());
    netg.train_mode(true);
    print_check("train_mode", netg.training(), "true");
    netg.train_mode(false);

    // ---- 输入（T50=32 → T100=64）----
    torch::manual_seed(20261122);
    const int64_t t50 = 32;
    const int64_t t100 = t50 * 2;
    const int64_t channels = config.text_channels();
    const int64_t upp = product(config.upsample_rates);
    auto phone = torch::randn({1, t50, channels});
    auto phone_lengths = torch::tensor({t50}, torch::kLong);
    auto pitch = torch::randint(1, 256, {1, t100}, torch::kLong);
    auto pitchf = torch::rand({1, t100}) * 200.0F + 60.0F;
    auto sid = torch::tensor({0}, torch::kLong);
    auto noise = torch::randn({1, config.inter_channels, t100});
    auto source_noise = torch::randn({1, t100 * upp, 1});

    // ---- (a) 与推理实现逐阶段对齐 ----
    torch::Tensor loss;
    {
        const auto output =
            netg.forward(phone, phone_lengths, pitch, pitchf, sid, noise, source_noise);
        check_alignment("f0", netg, **synthesizer, phone, phone_lengths, pitch, pitchf, sid, noise,
                        source_noise);
        // 重复一次以确认确定性（同输入两次前向应当逐位一致）
        const auto second =
            netg.forward(phone, phone_lengths, pitch, pitchf, sid, noise, source_noise);
        print_tensor_check("f0 deterministic audio", second.audio, output.audio, 0.0);
        loss = output.audio.pow(2).mean();
    }

    // ---- (b) 反传 ----
    check_backward(netg.parameters(), loss, "f0 backward");

    // ---- (c) state_dict ----
    check_state_dict(netg, *checkpoint);

    // ---- (d) 训练产物 round-trip（savee → 推理链加载）----
    check_roundtrip(netg, *checkpoint, **synthesizer, phone, phone_lengths, pitch, pitchf, sid,
                    noise, source_noise);
}

void run_nono_tests(const rvc::io::Checkpoint& f0_checkpoint) {
    const auto nono_checkpoint = make_nono_checkpoint(f0_checkpoint);
    auto synthesizer = rvc::models::Synthesizer::load(nono_checkpoint);
    if (!synthesizer) {
        std::printf("[FATAL] nono Synthesizer::load 失败：%s\n", synthesizer.error().c_str());
        std::exit(2);
    }
    auto netg_expected = rvc::train::NetG::load(nono_checkpoint, torch::kCPU);
    if (!netg_expected) {
        std::printf("[FATAL] nono NetG::load 失败：%s\n", netg_expected.error().c_str());
        std::exit(2);
    }
    auto& netg = **netg_expected;
    const auto& config = (**synthesizer).config();
    print_check("nono if_f0", netg.if_f0() == 0, std::to_string(netg.if_f0()));
    print_check("nono inter_channels", netg.inter_channels() == config.inter_channels,
                std::to_string(netg.inter_channels()));

    torch::manual_seed(20261123);
    const int64_t t50 = 24;
    const int64_t t100 = t50 * 2;
    const int64_t upp = product(config.upsample_rates);
    auto phone = torch::randn({1, t50, config.text_channels()});
    auto phone_lengths = torch::tensor({t50}, torch::kLong);
    auto sid = torch::tensor({0}, torch::kLong);
    auto noise = torch::randn({1, config.inter_channels, t100});
    const torch::Tensor empty;

    const auto output = netg.forward(phone, phone_lengths, empty, empty, sid, noise, empty);
    {
        rvc::models::Synthesizer::InferOptions options;
        options.noise = noise;
        const auto stages = (**synthesizer).infer_stages(
            interpolate_x2(phone), torch::tensor({t100}, torch::kLong), torch::Tensor(),
            torch::Tensor(), sid, options);
        print_tensor_check("nono m_p", output.m_p, stages.m_p, kAlignTolerance);
        print_tensor_check("nono logs_p", output.logs_p, stages.logs_p, kAlignTolerance);
        print_tensor_check("nono z_p", output.z_p, stages.z_p, kAlignTolerance);
        print_tensor_check("nono z(flow)", output.z, stages.z, kAlignTolerance);
        print_tensor_check("nono audio", output.audio, stages.audio, kAlignTolerance);
        print_check("nono audio finite", torch::isfinite(output.audio).all().item<bool>(),
                    "samples=" + std::to_string(output.audio.numel()));
    }
    check_backward(netg.parameters(), output.audio.pow(2).mean(), "nono backward");
    (void)upp;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        const std::string weights_path = find_weights(argc, argv);
        if (weights_path.empty()) {
            std::printf(
                "[FATAL] 找不到 f0G48k_infer.pth；请设置 RVC_TRAIN_WEIGHTS 或作为 argv[1] 传入\n");
            return 2;
        }
        std::printf("[train-netg] 检查点：%s\n", weights_path.c_str());
        auto checkpoint = rvc::io::load_checkpoint(weights_path);
        if (!checkpoint) {
            std::printf("[FATAL] 读取检查点失败：%s\n", checkpoint.error().c_str());
            return 2;
        }
        run_f0_tests(weights_path);
        run_nono_tests(*checkpoint);
        if (failures != 0) {
            std::printf("[train-netg] 失败 %d 项\n", failures);
            return 1;
        }
        std::printf("[train-netg] 全部通过\n");
        return 0;
    } catch (const std::exception& error) {
        std::printf("[FAIL] uncaught exception: %s\n", error.what());
        return 1;
    }
}
