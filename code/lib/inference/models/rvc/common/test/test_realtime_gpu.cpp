// RealtimeEngine fp16 + CUDA Graph 的 GPU 验证与基准（仅 RVC_WITH_CUDA 构建生成）。
//
// 四个引擎：
//   A = fp32 eager（基线）
//   B = fp32 + CUDA Graph
//   C = fp16 eager
//   D = fp16 + CUDA Graph
// 输入：rvc_cpp/out/ref/realtime/input.bin（12 块 × block_frame）；
// 噪声：参考 noise_<i>.bin（按序注入，每块 z 噪声 + 谐波源噪声）。
//
// 验证：
//   B vs A ≤ 1e-6（graph replay 应与 eager 基本逐位一致）
//   C vs A ≤ 5e-2（fp16 量化误差）
//   D vs C ≤ 1e-6
//   所有输出 finite；打印每块耗时与加速比。
//
// 运行（仓库根目录）：.\rvc_cpp\out\bin\rvc_test_realtime_gpu.exe

#include "rvc/io/checkpoint.hpp"
#include "rvc/io/reference_tensor.hpp"
#include "rvc/models/hubert.hpp"
#include "rvc/models/rmvpe.hpp"
#include "rvc/models/synthesizer.hpp"
#include "rvc/pipeline/realtime.hpp"

#include "test_util.hpp"

#include <boost/json.hpp>
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr const char* kReferenceDir = "rvc_cpp/out/ref/realtime";
constexpr double kGraphTolerance = 1e-6;   // graph replay vs eager
constexpr double kHalfTolerance = 5e-2;    // fp16 vs fp32

int failures = 0;

void print_check(const char* name, bool ok, const std::string& detail) {
    if (!ok) {
        ++failures;
    }
    std::printf("[%s] %-30s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
}

std::string read_text_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot open " + path);
    }
    return std::string((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

/// 按序返回参考噪声，使用引擎为每个噪声张量指定的 device/dtype。
class RefNoiseProvider final : public rvc::pipeline::NoiseProvider {
 public:
    explicit RefNoiseProvider(std::vector<torch::Tensor> noises) : noises_(std::move(noises)) {}

    torch::Tensor randn_like(const torch::Tensor& tensor) override {
        if (next_ >= noises_.size()) {
            throw std::runtime_error("参考噪声已用尽");
        }
        auto noise = noises_[next_++];
        if (noise.sizes() != tensor.sizes()) {
            throw std::runtime_error("参考噪声形状与引擎请求不一致");
        }
        return noise.to(tensor.options());
    }

    std::size_t consumed() const { return next_; }

 private:
    std::vector<torch::Tensor> noises_;
    std::size_t next_ = 0;
};

struct ModelSet {
    std::unique_ptr<rvc::models::HubertModel> hubert;
    std::unique_ptr<rvc::models::Synthesizer> synthesizer;

    torch::ScalarType dtype() const { return synthesizer->dtype(); }
};

ModelSet load_models(torch::Device device, torch::ScalarType dtype) {
    ModelSet models;
    auto hubert_checkpoint = rvc::io::load_checkpoint("assets/hubert_base/pytorch_model.bin");
    if (!hubert_checkpoint) {
        throw std::runtime_error("load hubert checkpoint: " + hubert_checkpoint.error());
    }
    auto hubert = rvc::models::HubertModel::load(*hubert_checkpoint,
                                                 "assets/hubert_base/config.json");
    if (!hubert) {
        throw std::runtime_error("HubertModel::load: " + hubert.error());
    }
    auto synthesizer_checkpoint = rvc::io::load_checkpoint("assets/weights/f0G48k_infer.pth");
    if (!synthesizer_checkpoint) {
        throw std::runtime_error("load net_g checkpoint: " + synthesizer_checkpoint.error());
    }
    auto synthesizer = rvc::models::Synthesizer::load(*synthesizer_checkpoint);
    if (!synthesizer) {
        throw std::runtime_error("Synthesizer::load: " + synthesizer.error());
    }
    models.hubert = std::move(*hubert);
    models.synthesizer = std::move(*synthesizer);
    models.hubert->to(device, dtype);
    models.synthesizer->to(device, dtype);
    return models;
}

std::unique_ptr<rvc::models::Rmvpe> load_rmvpe(torch::Device device) {
    auto checkpoint = rvc::io::load_checkpoint("assets/rmvpe/rmvpe.pt");
    if (!checkpoint) {
        throw std::runtime_error("load rmvpe checkpoint: " + checkpoint.error());
    }
    auto rmvpe = rvc::models::Rmvpe::load(*checkpoint);
    if (!rmvpe) {
        throw std::runtime_error("Rmvpe::load: " + rmvpe.error());
    }
    // RMVPE 前端固定 float64 计算，内部会 upcast；这里统一放 CUDA 上（fp32）。
    (*rmvpe)->to(device);
    return std::move(*rmvpe);
}

struct EngineHolder {
    std::unique_ptr<RefNoiseProvider> provider;
    std::unique_ptr<rvc::pipeline::RealtimeEngine> engine;
};

EngineHolder make_engine(const ModelSet& models,
                         const rvc::models::Rmvpe& rmvpe,
                         int sample_rate,
                         double block_ms,
                         double crossfade_ms,
                         double extra_ms,
                         bool use_cuda_graphs,
                         const std::vector<torch::Tensor>& noises,
                         torch::Device device) {
    EngineHolder holder;
    holder.provider = std::make_unique<RefNoiseProvider>(noises);
    rvc::pipeline::RealtimeConfig config;
    config.sample_rate = sample_rate;
    config.block_ms = block_ms;
    config.crossfade_ms = crossfade_ms;
    config.extra_ms = extra_ms;
    config.device = device;
    config.use_cuda_graphs = use_cuda_graphs;
    holder.engine = std::make_unique<rvc::pipeline::RealtimeEngine>(
        *models.hubert, *models.synthesizer, rmvpe, config, holder.provider.get());
    return holder;
}

struct EngineResult {
    std::vector<float> output;
    std::vector<double> block_ms;
};

EngineResult run_engine(rvc::pipeline::RealtimeEngine& engine,
                        const std::vector<float>& input,
                        int64_t block_frame,
                        int64_t blocks,
                        const rvc::pipeline::RealtimeParams& params) {
    EngineResult result;
    result.output.assign(static_cast<std::size_t>(block_frame * blocks), 0.0F);
    result.block_ms.assign(static_cast<std::size_t>(blocks), 0.0);
    for (int64_t block = 0; block < blocks; ++block) {
        torch::cuda::synchronize();
        const auto started = std::chrono::steady_clock::now();
        engine.process(input.data() + block * block_frame,
                       result.output.data() + block * block_frame,
                       static_cast<std::size_t>(block_frame), params);
        torch::cuda::synchronize();
        result.block_ms[static_cast<std::size_t>(block)] =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
                .count();
    }
    return result;
}

double mean_ms(const std::vector<double>& values, std::size_t begin, std::size_t end) {
    double sum = 0.0;
    for (std::size_t index = begin; index < end; ++index) {
        sum += values[index];
    }
    return end > begin ? sum / static_cast<double>(end - begin) : 0.0;
}

void compare_outputs(const char* name,
                     const std::vector<float>& actual,
                     const std::vector<float>& expected,
                     double tolerance) {
    if (actual.size() != expected.size()) {
        ++failures;
        std::printf("[FAIL] %-30s size %zu vs %zu\n", name, actual.size(), expected.size());
        return;
    }
    double max_abs = 0.0;
    double mean_abs = 0.0;
    int64_t worst_index = 0;
    bool finite = true;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const double value = static_cast<double>(actual[index]);
        finite = finite && std::isfinite(value);
        const double diff = std::fabs(value - static_cast<double>(expected[index]));
        mean_abs += diff;
        if (diff > max_abs) {
            max_abs = diff;
            worst_index = static_cast<int64_t>(index);
        }
    }
    mean_abs /= static_cast<double>(actual.size());
    const bool ok = finite && max_abs <= tolerance;
    if (!ok) {
        ++failures;
    }
    std::printf("[%s] %-30s max_abs=%.3e mean_abs=%.3e (tol=%.1e) worst=%" PRId64 " finite=%s\n",
                ok ? "PASS" : "FAIL", name, max_abs, mean_abs, tolerance, worst_index,
                finite ? "yes" : "NO");
    if (!ok) {
        int printed = 0;
        for (std::size_t index = 0; index < actual.size() && printed < 5; ++index) {
            const double diff =
                std::fabs(static_cast<double>(actual[index]) - static_cast<double>(expected[index]));
            if (diff > tolerance) {
                std::printf("    idx=%zu actual=%.6f expected=%.6f diff=%.3e\n", index,
                            static_cast<double>(actual[index]),
                            static_cast<double>(expected[index]), diff);
                ++printed;
            }
        }
    }
}

bool all_finite(const std::vector<float>& values) {
    for (const float value : values) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return true;
}

int run() {
    if (!torch::cuda::is_available()) {
        std::printf("[realtime-gpu] CUDA 不可用，跳过\n");
        return 0;
    }
    torch::NoGradGuard guard;
    const auto device = torch::Device(torch::kCUDA, 0);

    // ---- meta / 参考输入 ----
    const auto meta_document =
        boost::json::parse(read_text_file(std::string(kReferenceDir) + "/meta.json"));
    const auto meta = meta_document.as_object();
    const int sample_rate = static_cast<int>(meta.at("sample_rate").as_int64());
    const double block_ms = meta.at("block_ms").as_double();
    const double crossfade_ms = meta.at("crossfade_ms").as_double();
    const double extra_ms = meta.at("extra_ms").as_double();
    const int64_t expected_block_frame = meta.at("block_frame").as_int64();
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

    auto refs = rvc::test::load_refs(kReferenceDir);
    auto input_tensor = refs.at("input").to(torch::kCPU).to(torch::kFloat32).contiguous();
    const std::vector<float> input(input_tensor.data_ptr<float>(),
                                   input_tensor.data_ptr<float>() + input_tensor.numel());
    std::vector<torch::Tensor> noises;
    noises.reserve(static_cast<std::size_t>(noise_count));
    for (int64_t index = 0; index < noise_count; ++index) {
        noises.push_back(refs.at("noise_" + std::to_string(index)).to(torch::kCPU));
    }
    if (input.size() != static_cast<std::size_t>(expected_block_frame * blocks)) {
        std::printf("[FATAL] 参考输入长度不匹配\n");
        return 2;
    }
    std::printf("[realtime-gpu] %" PRId64 " 块 × %" PRId64 " 帧 @ %d Hz（CUDA 设备数 %" PRId64 "）\n",
                blocks, expected_block_frame, sample_rate,
                static_cast<int64_t>(torch::cuda::device_count()));

    // ---- 模型（fp32 / fp16 各一组；RMVPE 一组 fp32 共享）----
    std::printf("[realtime-gpu] 加载模型（fp32 / fp16）...\n");
    auto fp32_models = load_models(device, torch::kFloat32);
    auto fp16_models = load_models(device, torch::kFloat16);
    auto rmvpe = load_rmvpe(device);

    // ---- 四个引擎 ----
    auto engine_a = make_engine(fp32_models, *rmvpe, sample_rate, block_ms, crossfade_ms, extra_ms,
                                /*use_cuda_graphs=*/false, noises, device);
    auto engine_b = make_engine(fp32_models, *rmvpe, sample_rate, block_ms, crossfade_ms, extra_ms,
                                /*use_cuda_graphs=*/true, noises, device);
    auto engine_c = make_engine(fp16_models, *rmvpe, sample_rate, block_ms, crossfade_ms, extra_ms,
                                /*use_cuda_graphs=*/false, noises, device);
    auto engine_d = make_engine(fp16_models, *rmvpe, sample_rate, block_ms, crossfade_ms, extra_ms,
                                /*use_cuda_graphs=*/true, noises, device);

    print_check("model dtype A(f32)", engine_a.engine->model_dtype() == torch::kFloat32, "kFloat32");
    print_check("model dtype C(f16)", engine_c.engine->model_dtype() == torch::kFloat16, "kFloat16");

    std::printf("[realtime-gpu] 逐块推理（每块含 device synchronize）...\n");
    const auto result_a = run_engine(*engine_a.engine, input, expected_block_frame, blocks, params);
    const auto result_b = run_engine(*engine_b.engine, input, expected_block_frame, blocks, params);
    const auto result_c = run_engine(*engine_c.engine, input, expected_block_frame, blocks, params);
    const auto result_d = run_engine(*engine_d.engine, input, expected_block_frame, blocks, params);

    // ---- 数值对比 ----
    compare_outputs("B(fp32,graph) vs A(fp32,eager)", result_b.output, result_a.output,
                    kGraphTolerance);
    compare_outputs("C(fp16,eager) vs A(fp32,eager)", result_c.output, result_a.output,
                    kHalfTolerance);
    compare_outputs("D(fp16,graph) vs C(fp16,eager)", result_d.output, result_c.output,
                    kGraphTolerance);
    print_check("all outputs finite",
                all_finite(result_a.output) && all_finite(result_b.output) &&
                    all_finite(result_c.output) && all_finite(result_d.output),
                "A/B/C/D");

    // ---- CUDA Graph 是否生效 / 回退 ----
    const bool b_graph = engine_b.engine->using_cuda_graphs();
    const bool d_graph = engine_d.engine->using_cuda_graphs();
    print_check("B fp32 CUDA Graph active", b_graph, b_graph ? "yes" : "FALLBACK/eager");
    print_check("D fp16 CUDA Graph active", d_graph, d_graph ? "yes" : "FALLBACK/eager");

    // ---- 耗时（block 0 含 capture/预热，稳态取 block 1..n-1）----
    const double a_steady = mean_ms(result_a.block_ms, 1, static_cast<std::size_t>(blocks));
    const double b_steady = mean_ms(result_b.block_ms, 1, static_cast<std::size_t>(blocks));
    const double c_steady = mean_ms(result_c.block_ms, 1, static_cast<std::size_t>(blocks));
    const double d_steady = mean_ms(result_d.block_ms, 1, static_cast<std::size_t>(blocks));
    const double a_total = mean_ms(result_a.block_ms, 0, static_cast<std::size_t>(blocks));
    const double b_total = mean_ms(result_b.block_ms, 0, static_cast<std::size_t>(blocks));
    const double c_total = mean_ms(result_c.block_ms, 0, static_cast<std::size_t>(blocks));
    const double d_total = mean_ms(result_d.block_ms, 0, static_cast<std::size_t>(blocks));
    const double budget_ms = block_ms;
    std::printf(
        "\n[realtime-gpu] 耗时（ms/块，预算 %.1f ms）：\n"
        "  engine        dtype  graph   block0    steady    total\n"
        "  A             fp32   no      %8.2f  %8.2f  %8.2f\n"
        "  B             fp32   yes     %8.2f  %8.2f  %8.2f\n"
        "  C             fp16   no      %8.2f  %8.2f  %8.2f\n"
        "  D             fp16   yes     %8.2f  %8.2f  %8.2f\n"
        "\n[realtime-gpu] 加速比（steady）：A/B=%.2fx  A/C=%.2fx  C/D=%.2fx  A/D=%.2fx\n"
        "[realtime-gpu] 实时余量（steady，预算 %.1f ms）：A=%.0f%%  B=%.0f%%  C=%.0f%%  D=%.0f%%\n",
        budget_ms, result_a.block_ms[0], a_steady, a_total, result_b.block_ms[0], b_steady, b_total,
        result_c.block_ms[0], c_steady, c_total, result_d.block_ms[0], d_steady, d_total,
        b_steady > 0.0 ? a_steady / b_steady : 0.0, c_steady > 0.0 ? a_steady / c_steady : 0.0,
        d_steady > 0.0 ? c_steady / d_steady : 0.0, d_steady > 0.0 ? a_steady / d_steady : 0.0,
        budget_ms, 100.0 * (1.0 - a_steady / budget_ms), 100.0 * (1.0 - b_steady / budget_ms),
        100.0 * (1.0 - c_steady / budget_ms), 100.0 * (1.0 - d_steady / budget_ms));

    if (failures != 0) {
        std::printf("[realtime-gpu] 失败 %d 项\n", failures);
        return 1;
    }
    std::printf("[realtime-gpu] 全部通过\n");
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
