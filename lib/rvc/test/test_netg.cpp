// net_g（VITS/NSF 生成器）数值对齐测试。
//
// 参考张量（rvc_cpp/out/ref）由 tools/ref/dump_reference.py 从 Python 侧导出，
// 本测试逐阶段与 Python 对比：
//   feats_x2/pitch → enc_p_m、enc_p_logs → z_p（注入 z_noise）→ flow_z
//   （注入 dec_noise_0）→ net_g_audio。
//
// 运行（仓库根目录）：.\rvc_cpp\out\bin\rvc_test_netg.exe
// 退出码 0 表示全部通过。

#include "rvc/io/checkpoint.hpp"
#include "rvc/io/reference_tensor.hpp"
#include "rvc/models/synthesizer.hpp"

#include "test_util.hpp"

#include <torch/torch.h>

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

constexpr const char* kWeightsPath = "assets/weights/f0G48k_infer.pth";
/// 对齐阈值：隐藏层 1e-4（fp32 逐层累积），音频 1e-3（100 帧 × 480 倍上采样 + 12 层 ResBlock）。
constexpr double kHiddenTolerance = 1e-4;
constexpr double kAudioTolerance = 1e-3;
/// 同一实现内部的等价路径（skip_head=0 / return_length2=T）应当几乎逐位相同。
constexpr double kConsistencyTolerance = 1e-6;

int failures = 0;

void check_scalar_bool(const char* name, bool ok, const std::string& detail) {
    if (!ok) {
        ++failures;
    }
    std::printf("[%s] %-24s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
}

template <typename T>
void check_scalar(const char* name, T actual, T expected) {
    const bool ok = actual == expected;
    check_scalar_bool(name, ok,
                      "actual=" + std::to_string(static_cast<long long>(actual)) +
                          " expected=" + std::to_string(static_cast<long long>(expected)));
}

}  // namespace

namespace {

int run_tests() {
    torch::NoGradGuard guard;

    std::printf("[netg] 参考张量：rvc_cpp/out/ref\n");
    auto refs = rvc::test::load_refs();

    std::printf("[netg] 权重：%s\n", kWeightsPath);
    auto checkpoint = rvc::io::load_checkpoint(kWeightsPath);
    if (!checkpoint) {
        std::printf("[FATAL] %s\n", checkpoint.error().c_str());
        return 2;
    }

    auto synthesizer = rvc::models::Synthesizer::load(*checkpoint);
    if (!synthesizer) {
        std::printf("[FATAL] %s\n", synthesizer.error().c_str());
        return 2;
    }
    const auto& model = **synthesizer;
    const auto& config = model.config();
    std::printf(
        "[netg] config: version=%s if_f0=%" PRId64 " sr=%" PRId64 " inter=%" PRId64
        " hidden=%" PRId64 " filter=%" PRId64 " n_heads=%" PRId64 " n_layers=%" PRId64
        " upsample=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] spk=%" PRId64
        " gin=%" PRId64 " hop=%" PRId64 "\n",
        config.version.c_str(), config.if_f0, config.sr, config.inter_channels,
        config.hidden_channels, config.filter_channels, config.n_heads, config.n_layers,
        config.upsample_rates.at(0), config.upsample_rates.at(1), config.upsample_rates.at(2),
        config.upsample_rates.at(3), config.spk_embed_dim, config.gin_channels,
        config.hop_length());

    check_scalar_bool("config.version", config.version == "v2", config.version);
    check_scalar("config.if_f0", config.if_f0, static_cast<int64_t>(1));
    check_scalar("config.sr", config.sr, static_cast<int64_t>(48000));
    check_scalar("config.inter_channels", config.inter_channels, static_cast<int64_t>(192));
    check_scalar("config.hidden_channels", config.hidden_channels, static_cast<int64_t>(192));
    check_scalar("config.n_layers", config.n_layers, static_cast<int64_t>(6));
    check_scalar("config.hop_length", config.hop_length(), static_cast<int64_t>(480));

    // ---- 输入 ----
    auto feats = refs.at("feats_x2").to(torch::kFloat32).contiguous();  // [1, 318, 768]
    auto pitch = refs.at("pitch").to(torch::kLong).contiguous();        // [1, 318]
    auto pitchf = refs.at("pitchf").to(torch::kFloat32).contiguous();   // [1, 318]
    auto z_noise = refs.at("z_noise").to(torch::kFloat32).contiguous(); // [1, 192, 318]
    auto dec_noise = refs.at("dec_noise_0").to(torch::kFloat32).contiguous();  // [1, 152640, 1]
    const int64_t frames = feats.size(1);
    auto lengths = torch::tensor({frames}, torch::kLong);
    auto sid = torch::tensor({0}, torch::kLong);
    std::printf("[netg] 输入帧数 T=%" PRId64 "，采样点 T*hop=%" PRId64 "\n", frames,
                frames * config.hop_length());

    // ---- 一次完整推理（注入两处噪声，覆盖 enc_p / flow / dec）----
    rvc::models::Synthesizer::InferOptions options;
    options.noise = z_noise;
    options.source_noise = dec_noise;
    auto stages = model.infer_stages(feats, lengths, pitch, pitchf, sid, options);
    std::printf("[netg] 推理完成：audio=%s\n", rvc::io::format_shape(stages.audio).c_str());

    rvc::test::Report report;
    report.check("enc_p_m", stages.m_p, refs.at("enc_p_m"), kHiddenTolerance);
    report.check("enc_p_logs", stages.logs_p, refs.at("enc_p_logs"), kHiddenTolerance);
    report.check("z_p", stages.z_p, refs.at("z_p"), kHiddenTolerance);
    report.check("flow_z", stages.z, refs.at("flow_z"), kHiddenTolerance);
    report.check("net_g_audio", stages.audio, refs.at("net_g_audio"), kAudioTolerance);


    // ---- infer() 与 infer_stages() 必须给出同一份音频 ----
    auto audio_direct = model.infer(feats, lengths, pitch, pitchf, sid, options);
    report.check("infer==infer_stages", audio_direct, stages.audio, kConsistencyTolerance);

    // ---- 实时路径（skip_head/return_length/return_length2）语义 ----
    // skip_head=0, return_length=T, return_length2=T 时与离线路径完全等价。
    {
        rvc::models::Synthesizer::InferOptions realtime = options;
        realtime.skip_head = 0;
        realtime.return_length = frames;
        realtime.return_length2 = frames;
        auto audio_realtime = model.infer(feats, lengths, pitch, pitchf, sid, realtime);
        report.check("realtime==offline", audio_realtime, stages.audio, kConsistencyTolerance);
    }
    // 真正的实时切片：只保留 24 帧上下文之后的一段。
    {
        constexpr int64_t kHead = 48;
        constexpr int64_t kLength = 150;
        rvc::models::Synthesizer::InferOptions realtime = options;
        realtime.skip_head = kHead;
        realtime.return_length = kLength;
        realtime.return_length2 = kLength;
        // 切片后 enc_p 序列长度/谐波源长度都变了，注入的参考噪声形状不再匹配，
        // 这里走内部 randn（只校验实时路径的形状与不崩溃）。
        realtime.noise = torch::Tensor();
        realtime.source_noise = torch::Tensor();
        auto audio_slice = model.infer(feats, lengths, pitch, pitchf, sid, realtime);
        const int64_t expected = kLength * config.hop_length();
        check_scalar_bool("realtime slice shape",
                          audio_slice.dim() == 3 && audio_slice.size(0) == 1 &&
                              audio_slice.size(1) == 1 && audio_slice.size(2) == expected,
                          rvc::io::format_shape(audio_slice));
        // return_length2 != return_length（rtrvc 的变调实时路径）：dec 内部用
        // F.interpolate(mode="linear") 把 z 与谐波源对齐到 n_res 帧。
        rvc::models::Synthesizer::InferOptions stretched = realtime;
        stretched.return_length2 = kLength * 4 / 3;  // 200 帧 ≠ 150 帧 → 触发线性插值分支
        auto audio_stretched = model.infer(feats, lengths, pitch, pitchf, sid, stretched);
        const int64_t stretched_expected = *stretched.return_length2 * config.hop_length();
        check_scalar_bool("realtime n_res shape",
                          audio_stretched.dim() == 3 && audio_stretched.size(0) == 1 &&
                              audio_stretched.size(1) == 1 &&
                              audio_stretched.size(2) == stretched_expected,
                          rvc::io::format_shape(audio_stretched));
    }

    if (report.failures() != 0 || failures != 0) {
        std::printf("[netg] 失败：report=%d checks=%d\n", report.failures(), failures);
        return 1;
    }
    std::printf("[netg] 全部通过\n");
    return 0;
}

}  // namespace

int main() {
    // 立即输出：异常/崩溃时也能看到已经跑完的阶段，便于定位。
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        return run_tests();
    } catch (const std::exception& error) {
        std::printf("[FAIL] uncaught exception: %s\n", error.what());
        return 1;
    }
}
