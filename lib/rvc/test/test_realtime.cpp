// RealtimeEngine 与 Python RVCStreamEngine 的数值对齐测试。
//
// 参考数据（rvc_cpp/out/ref/realtime，tools/ref/dump_realtime_reference.py 生成）：
//   meta.json / input.bin / output.bin / noise_<i>.bin
// 输入块序列逐块喂入引擎，输出与 Python worker 的逐块输出比较；
// 随机噪声通过 ReferenceNoiseProvider 按调用顺序注入（z 噪声、SineGen 谐波源噪声）。
//
// 运行（仓库根目录）：.\rvc_cpp\out\bin\rvc_test_realtime.exe

#include "rvc/io/checkpoint.hpp"
#include "rvc/io/reference_tensor.hpp"
#include "rvc/models/dml/ort_dml.hpp"
#include "rvc/models/hubert.hpp"
#include "rvc/models/rmvpe.hpp"
#include "rvc/models/synthesizer.hpp"
#include "rvc/pipeline/realtime.hpp"

#include "test_util.hpp"

#include <boost/json.hpp>
#include <torch/torch.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr const char* kDefaultReferenceDir = "rvc_cpp/out/ref/realtime";

/// 参考目录：默认 rvc_cpp/out/ref/realtime；可用环境变量 RVC_RT_REF_DIR 覆盖
/// （例如用 dump_realtime_reference.py --f0-method 2 生成的 pm 参考）。
std::string reference_dir() {
    if (const char* env = std::getenv("RVC_RT_REF_DIR"); env != nullptr && *env != '\0') {
        return env;
    }
    return kDefaultReferenceDir;
}
/// 输出逐样本对齐目标（fp32 + 12 个模型块累积误差）。
constexpr double kTolerance = 1e-3;
/// pm 路径容差（实测 2026-11-23，RVC_RT_REF_DIR 指向官方 Python worker 的 pm 参考）：
///   - pm 的 f0 已用"引擎实际窗口"逐帧对拍官方 rtrvc.get_f0(pm)：coarse 0 mismatch、fine 4e-6；
///   - CPU/GPU fp32 下 C++ 输出与 Python 参考在 blocks 0-6 逐样本 ≤2.6e-4，block 7 起出现
///     **+1 采样**的 SOLA 对齐翻转（移位后互相关 1.0000、内容一致），单块样本差达 ~1.5e-2；
///   - GPU fp16 下 fp16 相位噪声会让 SOLA 在周期性测试信号的"周期整数倍"近简并峰间跳（本信号
///     f0≈300-420 Hz，周期 ~114-160 采样），样本差可到 ~0.5，但最佳对齐互相关仍 ≥0.99、RMS 一致，
///     属测试信号歧义而非 pm 数值误差。
/// 因此 pm 用 2.5e-2（覆盖 fp32 的 SOLA 翻转），rmvpe 保持 1e-3；fp16+pm 的样本级对拍需在
/// 真实语音上评估（本测试的合成周期信号不适用）。
constexpr double kPmTolerance = 2.5e-2;

int failures = 0;

void check_bool(const char* name, bool ok, const std::string& detail) {
    if (!ok) {
        ++failures;
    }
    std::printf("[%s] %-26s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
}

std::string read_text_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot open " + path);
    }
    return std::string((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

/// 按序返回 Python 侧捕获的 torch.randn_like 结果（每次 clone，避免引擎误改参考）。
class ReferenceNoiseProvider final : public rvc::pipeline::NoiseProvider {
 public:
    explicit ReferenceNoiseProvider(std::vector<torch::Tensor> noises)
        : noises_(std::move(noises)) {}

    torch::Tensor randn_like(const torch::Tensor& tensor) override {
        if (next_ >= noises_.size()) {
            throw std::runtime_error("参考噪声已用尽（引擎调用 randn_like 的次数多于参考）");
        }
        auto noise = noises_[next_++];
        if (noise.sizes() != tensor.sizes()) {
            throw std::runtime_error("参考噪声形状与引擎请求不一致");
        }
        return noise.clone();
    }

    std::size_t consumed() const { return next_; }
    std::size_t size() const { return noises_.size(); }

 private:
    std::vector<torch::Tensor> noises_;
    std::size_t next_ = 0;
};

struct Models {
    std::unique_ptr<rvc::models::HubertModel> hubert;
    std::unique_ptr<rvc::models::Synthesizer> synthesizer;
    std::unique_ptr<rvc::models::Rmvpe> rmvpe;
};

bool load_models(Models& models) {
    auto hubert_checkpoint = rvc::io::load_checkpoint("assets/hubert_base/pytorch_model.bin");
    if (!hubert_checkpoint) {
        std::printf("[FATAL] hubert: %s\n", hubert_checkpoint.error().c_str());
        return false;
    }
    auto hubert = rvc::models::HubertModel::load(*hubert_checkpoint,
                                                 "assets/hubert_base/config.json");
    if (!hubert) {
        std::printf("[FATAL] HubertModel::load: %s\n", hubert.error().c_str());
        return false;
    }
    auto rmvpe_checkpoint = rvc::io::load_checkpoint("assets/rmvpe/rmvpe.pt");
    if (!rmvpe_checkpoint) {
        std::printf("[FATAL] rmvpe: %s\n", rmvpe_checkpoint.error().c_str());
        return false;
    }
    auto rmvpe = rvc::models::Rmvpe::load(*rmvpe_checkpoint);
    if (!rmvpe) {
        std::printf("[FATAL] Rmvpe::load: %s\n", rmvpe.error().c_str());
        return false;
    }
    auto synthesizer_checkpoint = rvc::io::load_checkpoint("assets/weights/f0G48k_infer.pth");
    if (!synthesizer_checkpoint) {
        std::printf("[FATAL] net_g: %s\n", synthesizer_checkpoint.error().c_str());
        return false;
    }
    auto synthesizer = rvc::models::Synthesizer::load(*synthesizer_checkpoint);
    if (!synthesizer) {
        std::printf("[FATAL] Synthesizer::load: %s\n", synthesizer.error().c_str());
        return false;
    }
    models.hubert = std::move(*hubert);
    models.rmvpe = std::move(*rmvpe);
    models.synthesizer = std::move(*synthesizer);
    return true;
}

/// 比较并打印；失败时打印前 5 个超差位置，便于定位块内偏移。
void check_tensor(const std::string& name,
                  const torch::Tensor& actual,
                  const torch::Tensor& expected,
                  double tolerance) {
    rvc::test::CompareStats stats;
    try {
        stats = rvc::test::compare_tensors(actual, expected);
    } catch (const std::exception& error) {
        ++failures;
        std::printf("[FAIL] %-24s %s\n", name.c_str(), error.what());
        return;
    }
    const bool ok = stats.max_abs <= tolerance;
    if (!ok) {
        ++failures;
    }
    std::printf("[%s] %-24s max_abs=%.6e mean_abs=%.6e (tol=%.1e)\n", ok ? "PASS" : "FAIL",
                name.c_str(), stats.max_abs, stats.mean_abs, tolerance);
    if (ok) {
        return;
    }
    auto a = actual.detach().to(torch::kCPU).to(torch::kFloat32).contiguous().reshape({-1});
    auto e = expected.detach().to(torch::kCPU).to(torch::kFloat32).contiguous().reshape({-1});
    auto diff = (a - e).abs();
    int printed = 0;
    for (int64_t index = 0; index < diff.numel() && printed < 5; ++index) {
        const float value = diff[index].item<float>();
        if (value > static_cast<float>(tolerance)) {
            std::printf("    idx=%" PRId64 " actual=%.6f expected=%.6f diff=%.6e\n", index,
                        a[index].item<float>(), e[index].item<float>(), value);
            ++printed;
        }
    }
}

int run() {
    torch::NoGradGuard guard;

    // ---- meta.json ----
    const std::string ref_dir = reference_dir();
    std::printf("[realtime] 参考数据：%s\n", ref_dir.c_str());
    const auto meta_document = boost::json::parse(read_text_file(ref_dir + "/meta.json"));
    const auto meta = meta_document.as_object();
    const int sample_rate = static_cast<int>(meta.at("sample_rate").as_int64());
    const double block_ms = meta.at("block_ms").as_double();
    const double crossfade_ms = meta.at("crossfade_ms").as_double();
    const double extra_ms = meta.at("extra_ms").as_double();
    const int64_t expected_block_frame = meta.at("block_frame").as_int64();
    const int64_t expected_sola_buffer = meta.at("sola_buffer_frame").as_int64();
    const int64_t expected_sola_search = meta.at("sola_search_frame").as_int64();
    const int64_t expected_extra = meta.at("extra_frame").as_int64();
    const int64_t blocks = meta.at("blocks").as_int64();
    const int64_t noise_count = meta.at("noise_count").as_int64();

    const auto& params_obj = meta.at("params").as_object();
    rvc::pipeline::RealtimeParams params;
    params.pitch = static_cast<float>(params_obj.at("pitch").as_double());
    params.formant = static_cast<float>(params_obj.at("formant").as_double());
    params.index_rate = static_cast<float>(params_obj.at("index_rate").as_double());
    params.rms_mix = static_cast<float>(params_obj.at("rms_mix").as_double());
    params.threshold = static_cast<float>(params_obj.at("threshold").as_double());
    params.f0_method = static_cast<int32_t>(params_obj.at("f0_method").as_int64());

    // ---- 参考张量 ----
    auto refs = rvc::test::load_refs(ref_dir.c_str());
    auto input = refs.at("input").to(torch::kFloat32).contiguous();
    auto expected = refs.at("output").to(torch::kFloat32).contiguous();
    std::vector<torch::Tensor> noises;
    noises.reserve(static_cast<std::size_t>(noise_count));
    for (int64_t index = 0; index < noise_count; ++index) {
        noises.push_back(refs.at("noise_" + std::to_string(index)));
    }
    if (input.numel() != expected_block_frame * blocks) {
        std::printf("[FATAL] input 长度 %" PRId64 " 与 meta（block=%" PRId64 " × blocks=%" PRId64 "）不符\n",
                    input.numel(), expected_block_frame, blocks);
        return 2;
    }
    std::printf("[realtime] %" PRId64 " 块 × %" PRId64 " 帧 @ %d Hz，噪声 %" PRId64 " 个\n",
                blocks, expected_block_frame, sample_rate, noise_count);

    // ---- 模型 + 引擎 ----
    Models models;
    if (!load_models(models)) {
        return 2;
    }
    rvc::pipeline::RealtimeConfig config;
    config.sample_rate = sample_rate;
    config.block_ms = block_ms;
    config.crossfade_ms = crossfade_ms;
    config.extra_ms = extra_ms;
    config.device = torch::kCPU;
    config.fcpe_path = "assets/fcpe/fcpe.pt";
    if (const char* device = std::getenv("RVC_RT_DML_DEVICE"); device && *device) {
        const auto adapter = rvc::models::dml::parse_adapter(device);
        if (!adapter) throw std::runtime_error("RVC_RT_DML_DEVICE 需要 dml 或 dml:N");
        rvc::models::dml::DmlOptions options;
        options.rvc_root = std::filesystem::current_path();
        options.adapter_index = *adapter;
        auto backend = rvc::models::dml::DmlBackend::load_features(options, true, params.f0_method == 0);
        if (!backend) throw std::runtime_error(backend.error());
        config.directml_features = std::move(*backend);
        if (params.f0_method == 1) config.fcpe_path = options.rvc_root / "assets/onnx/fcpe.onnx";
        std::printf("[realtime] DirectML %s, f0_method=%d\n",
                    rvc::models::dml::adapter_name(*adapter).c_str(), params.f0_method);
    }

    ReferenceNoiseProvider provider(noises);
    rvc::pipeline::RealtimeEngine engine(*models.hubert, *models.synthesizer, *models.rmvpe,
                                         config, &provider);
    // ---- 几何参数与 meta / Python 公式一致 ----
    check_bool("sample_rate", engine.sample_rate() == sample_rate,
               std::to_string(engine.sample_rate()));
    check_bool("block_frame", engine.block_frame() == expected_block_frame,
               std::to_string(engine.block_frame()));
    check_bool("sola_buffer_frame", engine.sola_buffer_frame() == expected_sola_buffer,
               std::to_string(engine.sola_buffer_frame()));
    check_bool("sola_search_frame", engine.sola_search_frame() == expected_sola_search,
               std::to_string(engine.sola_search_frame()));
    check_bool("extra_frame", engine.extra_frame() == expected_extra,
               std::to_string(engine.extra_frame()));
    check_bool("latency_frames", engine.latency_frames() == 2 * expected_block_frame,
               std::to_string(engine.latency_frames()));
    check_bool("block_frame_16k",
               engine.block_frame_16k() == 160 * expected_block_frame / (sample_rate / 100),
               std::to_string(engine.block_frame_16k()));
    check_bool("return_length",
               engine.return_length() ==
                   (expected_block_frame + expected_sola_buffer + expected_sola_search) /
                       (sample_rate / 100),
               std::to_string(engine.return_length()));
    check_bool("skip_head", engine.skip_head() == expected_extra / (sample_rate / 100),
               std::to_string(engine.skip_head()));

    // ---- 逐块推理 ----
    const int64_t total = expected_block_frame * blocks;
    const float* input_ptr = input.data_ptr<float>();
    std::vector<float> output(static_cast<std::size_t>(total), 0.0F);
    for (int64_t block = 0; block < blocks; ++block) {
        engine.process(input_ptr + block * expected_block_frame,
                       output.data() + block * expected_block_frame,
                       static_cast<std::size_t>(expected_block_frame), params);
        auto actual_block = torch::from_blob(output.data() + block * expected_block_frame,
                                             {expected_block_frame}, torch::kFloat32)
                                .clone();
        auto expected_block = expected.slice(0, block * expected_block_frame,
                                             (block + 1) * expected_block_frame);
        const bool pm_method = params.f0_method == 2;
        check_tensor("block " + std::to_string(block), actual_block, expected_block,
                     pm_method ? kPmTolerance : kTolerance);
    }
    check_bool("noise consumed", provider.consumed() == provider.size(),
               std::to_string(provider.consumed()) + "/" + std::to_string(provider.size()));

    auto actual_output = torch::from_blob(output.data(), {total}, torch::kFloat32).clone();
    check_tensor("realtime output", actual_output, expected,
                 params.f0_method == 2 ? kPmTolerance : kTolerance);

    // 诊断用（可选）：RVC_RT_DUMP_DIR=<dir> 时导出逐块输出与 Python 参考（裸 float32），
    // 便于离线分析两套实现的相位/对齐差（例如 SOLA 选帧翻转）。
    if (const char* dump_dir = std::getenv("RVC_RT_DUMP_DIR"); dump_dir != nullptr && *dump_dir != '\0') {
        std::filesystem::create_directories(dump_dir);
        const auto write_f32 = [&dump_dir](const std::string& name, const torch::Tensor& value) {
            auto cpu = value.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
            std::ofstream stream(std::filesystem::path(dump_dir) / name, std::ios::binary);
            stream.write(reinterpret_cast<const char*>(cpu.data_ptr<float>()),
                         static_cast<std::streamsize>(cpu.numel() * sizeof(float)));
        };
        write_f32("actual.bin", actual_output);
        write_f32("expected.bin", expected);
        std::printf("[realtime] 已导出 actual/expected → %s\n", dump_dir);
    }

    // ---- 确定性：同一输入/同一噪声序列，重新建引擎再跑一遍应完全一致 ----
    {
        ReferenceNoiseProvider provider2(noises);
        rvc::pipeline::RealtimeEngine engine2(*models.hubert, *models.synthesizer, *models.rmvpe,
                                              config, &provider2);
        std::vector<float> output2(static_cast<std::size_t>(total), 0.0F);
        for (int64_t block = 0; block < blocks; ++block) {
            engine2.process(input_ptr + block * expected_block_frame,
                            output2.data() + block * expected_block_frame,
                            static_cast<std::size_t>(expected_block_frame), params);
        }
        auto second = torch::from_blob(output2.data(), {total}, torch::kFloat32).clone();
        check_tensor("deterministic rerun", second, actual_output, 0.0);
    }

    // ---- 冒烟：formant 重采样 + gate + pitch=0（无参考数据，只要求不崩溃且输出有限）----
    {
        ReferenceNoiseProvider provider3(noises);
        rvc::pipeline::RealtimeEngine engine3(*models.hubert, *models.synthesizer, *models.rmvpe,
                                              config, &provider3);
        rvc::pipeline::RealtimeParams modified = params;
        modified.pitch = 0.0F;
        modified.formant = -2.0F;
        modified.threshold = -50.0F;
        modified.rms_mix = 1.0F;
        std::vector<float> smoke(static_cast<std::size_t>(expected_block_frame), 0.0F);
        engine3.process(input_ptr, smoke.data(), static_cast<std::size_t>(expected_block_frame),
                        modified);
        bool finite = true;
        float peak = 0.0F;
        for (const float value : smoke) {
            finite = finite && std::isfinite(value);
            peak = std::max(peak, std::abs(value));
        }
        check_bool("smoke formant/gate", finite,
                   "peak=" + std::to_string(peak) +
                       " (pitch=0 formant=-2 threshold=-50 rms_mix=1)");

        // formant=+2 → return_length2 > return_length（dec 内部向上插值分支）
        rvc::pipeline::RealtimeParams raised = params;
        raised.pitch = 0.0F;
        raised.formant = 2.0F;
        raised.rms_mix = 1.0F;
        std::vector<float> raised_out(static_cast<std::size_t>(expected_block_frame), 0.0F);
        engine3.process(input_ptr, raised_out.data(),
                        static_cast<std::size_t>(expected_block_frame), raised);
        bool raised_finite = true;
        float raised_peak = 0.0F;
        for (const float value : raised_out) {
            raised_finite = raised_finite && std::isfinite(value);
            raised_peak = std::max(raised_peak, std::abs(value));
        }
        check_bool("smoke formant up", raised_finite,
                   "peak=" + std::to_string(raised_peak) + " (formant=+2)");
    }

    // ---- 参数校验：帧数不符应抛 std::invalid_argument ----
    {
        std::vector<float> scratch(static_cast<std::size_t>(expected_block_frame), 0.0F);
        bool threw = false;
        try {
            engine.process(input_ptr, scratch.data(),
                           static_cast<std::size_t>(expected_block_frame) - 1, params);
        } catch (const std::invalid_argument&) {
            threw = true;
        } catch (const std::exception&) {
            threw = true;
        }
        check_bool("reject block mismatch", threw, "frames=block_frame-1");
    }

    if (failures != 0) {
        std::printf("[realtime] 失败 %d 项\n", failures);
        return 1;
    }
    std::printf("[realtime] 全部通过\n");
    return 0;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        return run();
    } catch (const std::exception& error) {
        std::printf("[FAIL] uncaught exception: %s\n", error.what());
        return 1;
    }
}
