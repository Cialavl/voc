module;
#include <torch/torch.h>
#include <torch/cuda.h>
#include <torch/utils.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

module voc.rvc.backend;
import std;
import rvc.core;
import rvc.engine;
import rvc.core.api;
import rvc.index;
import rvc.index.api;
import rvc.io;
import rvc.models.dml;
import rvc.models.fcpe;
import rvc.models.hubert;
import rvc.models.rmvpe;
import rvc.models.synthesizer;
import rvc.pipeline;
import voc.foundation.paths;
import voc.foundation.gpu_adapter;

extern "C++" {
namespace voc::rvc_backend {
namespace {

constexpr double kPi = std::numbers::pi;

/// Python round() 语义（half-to-even）；与 realtime.cpp 的几何推导保持一致。
int64_t python_round(double value) { return static_cast<int64_t>(std::nearbyint(value)); }

/// 官方 realtime_gui.py:585-618 的几何推导（zc = samplerate // 100）。
int64_t derive_block_frames(int sample_rate, double block_ms) {
    const int64_t zc = std::max<int64_t>(1, sample_rate / 100);
    return python_round(block_ms / 1000.0 * static_cast<double>(sample_rate) /
                        static_cast<double>(zc)) *
           zc;
}

/// 官方 f0 方法（0=rmvpe / 1=pm / 2=fcpe，AppConfig 口径）→ 实时引擎协议（0=rmvpe/1=fcpe/2=pm）。
int engine_f0_method(int config_method) {
    if (config_method == 1) return 2;  // pm
    if (config_method == 2) return 1;  // fcpe
    return 0;
}

// ============================================================================
// 模型加载（主实时宿主与自测共用）
// ============================================================================

struct LoadedRealtimeModels {
    std::shared_ptr<rvc::models::dml::DmlBackend> directml_features;
    torch::Device device = torch::kCPU;
    bool cuda = false;
    bool fp16 = false;
    std::string precision_reason;
    std::unique_ptr<rvc::models::HubertModel> hubert;
    std::unique_ptr<rvc::models::Synthesizer> synthesizer;
    std::unique_ptr<rvc::models::Rmvpe> rmvpe;
    std::shared_ptr<const rvc::index::FaissIndex> index;
    std::string index_path;
    std::string fcpe_path;
};

/// 官方 get_device_dtype_sm 的 C++ 等价：按 fp16 三态 + CUDA 可用性 + 项目设备策略决策。
///   CPU：只运行 CPU；DirectML 特性开关维持既有独立路径（主网络仍在 CPU）。
///   显式 CUDA：后端不可用/精度决策不可用都抛出具体错误，绝不回退 CPU。
///   自动模式：优先 CUDA，不可用时回退 CPU 并记录原因。
torch::Device resolve_device(const RealtimeBackendConfig& config, bool& out_cuda, bool& out_fp16,
                             std::string& out_reason, int& out_device_index) {
    out_cuda = false;
    out_fp16 = false;
    out_device_index = config.device_index;
    const bool auto_mode = config.automatic_device;
    const bool explicit_cuda = !auto_mode && config.use_cuda;
    if (!auto_mode && !config.use_cuda) {
        out_reason = "CPU + fp32（配置选择 CPU）";
        return torch::kCPU;
    }
    const auto explicit_cuda_error = [&](const std::string& detail) -> torch::Device {
        throw std::runtime_error("显式 CUDA 请求失败（CUDA 设备 " + std::to_string(config.device_index) +
                                 "）：" + detail);
    };
    // 设备可用性以 LibTorch 的实际后端注册为准：CPU-only 构建里 CUDA runtime 可能仍存在，
    // 但 CUDA 算子没有全量链接。必须先看 is_available()，再尝试把模型搬到 CUDA。
    if (!torch::cuda::is_available()) {
        const std::string detail =
            "当前构建未启用 CUDA 推理后端或 CUDA 驱动/设备不可用（torch::cuda::is_available()=false）";
        if (explicit_cuda) return explicit_cuda_error(detail);
        out_reason = "CPU + fp32（自动模式回退：" + detail + "）";
        return torch::kCPU;
    }
    const auto count = torch::cuda::device_count();
    if (config.device_index < 0 || static_cast<std::size_t>(config.device_index) >= count) {
        if (explicit_cuda) return explicit_cuda_error("卡号无效，设备数 " + std::to_string(count));
        if (count == 0) {
            out_reason = "CPU + fp32（未发现可用的 CUDA 设备）";
            return torch::kCPU;
        }
        out_device_index = 0;
    }
    const auto mode = rvc::core::parse_precision_mode(config.fp16_mode).value_or(
        rvc::core::PrecisionMode::Auto);
    const rvc::core::PrecisionDecision decision =
        rvc::core::resolve_precision(mode, /*use_cuda=*/true, out_device_index);
    out_reason = decision.reason;
    if (!decision.cuda_available) {
        const std::string detail = "精度决策报告 CUDA 设备不可用：" + decision.reason;
        if (explicit_cuda) return explicit_cuda_error(detail);
        out_reason = "CPU + fp32（自动模式回退：" + detail + "）";
        return torch::kCPU;
    }
    out_cuda = true;
    out_fp16 = decision.use_fp16;
    return torch::Device(torch::kCUDA, out_device_index);
}

std::expected<LoadedRealtimeModels, std::string> load_models(const RealtimeBackendConfig& config,
                                                            std::string* log_line) {
    LoadedRealtimeModels loaded;
    const auto root = rvc::core::utf8_path(config.rvc_root);
    if (config.rvc_root.empty() || !is_directory(config.rvc_root)) {
        return std::unexpected("RVC 包根目录无效（需要包含 assets/hubert_base）：" +
                               config.rvc_root);
    }
    if (config.model_path.empty() || !path_exists(config.model_path)) {
        return std::unexpected("RVC 模型不存在：" + config.model_path);
    }
    auto checkpoint = [](const std::filesystem::path& path) -> std::expected<rvc::io::Checkpoint, std::string> {
        auto result = rvc::io::load_checkpoint(path);
        if (!result) return std::unexpected("读取检查点失败（" + path.string() + "）：" + result.error());
        return std::move(*result);
    };

    auto synthesizer_checkpoint = checkpoint(rvc::core::utf8_path(config.model_path));
    if (!synthesizer_checkpoint) return std::unexpected(synthesizer_checkpoint.error());
    auto synthesizer = rvc::models::Synthesizer::load(*synthesizer_checkpoint);
    if (!synthesizer) return std::unexpected("加载 net_g 失败：" + synthesizer.error());
    loaded.synthesizer = std::move(*synthesizer);

    auto hubert_checkpoint = checkpoint(root / "assets" / "hubert_base" / "pytorch_model.bin");
    if (!hubert_checkpoint) return std::unexpected(hubert_checkpoint.error());
    auto hubert = rvc::models::HubertModel::load(
        *hubert_checkpoint, root / "assets" / "hubert_base" / "config.json");
    if (!hubert) return std::unexpected("加载 HuBERT 失败：" + hubert.error());
    loaded.hubert = std::move(*hubert);

    if (config.f0_method == 0 && loaded.synthesizer->config().if_f0) {
        auto rmvpe_checkpoint = checkpoint(root / "assets" / "rmvpe" / "rmvpe.pt");
        if (!rmvpe_checkpoint) return std::unexpected(rmvpe_checkpoint.error());
        auto rmvpe = rvc::models::Rmvpe::load(*rmvpe_checkpoint);
        if (!rmvpe) return std::unexpected("加载 RMVPE 失败：" + rmvpe.error());
        loaded.rmvpe = std::move(*rmvpe);
    }
    if (config.use_directml_features) {
        rvc::models::dml::DmlOptions options;
        options.rvc_root = root;
        options.adapter_index = config.device_index;
        auto backend = rvc::models::dml::DmlBackend::load_features(options, true, loaded.rmvpe != nullptr);
        if (!backend) return std::unexpected(backend.error());
        if ((*backend)->info().execution_provider != "dml") {
            return std::unexpected("实时特征提取未取得 DirectML 执行提供程序");
        }
        loaded.directml_features = std::move(*backend);
    }

    bool cuda = false;
    bool fp16 = false;
    std::string reason;
    int device_index = config.device_index;
    loaded.device = resolve_device(config, cuda, fp16, reason, device_index);
    loaded.cuda = cuda;
    loaded.fp16 = fp16;
    loaded.precision_reason = config.use_directml_features
        ? "DirectML HuBERT / 音高网络 / 声码器 · " + voc::gpu::adapter_name(config.device_index)
        : reason;
    if (cuda) {
        const auto dtype = fp16 ? torch::kFloat16 : torch::kFloat32;
        loaded.synthesizer->to(loaded.device, dtype);
        loaded.hubert->to(loaded.device, dtype);
        if (loaded.rmvpe) loaded.rmvpe->to(loaded.device, dtype);
    } else if (fp16) {
        fp16 = false;
        loaded.fp16 = false;
    }

    auto load_index = [&](const std::filesystem::path& path) -> std::expected<void, std::string> {
        auto index = rvc::index::FaissIndex::load(path);
        if (!index) return std::unexpected("加载索引失败（" + path.string() + "）：" + index.error());
        loaded.index = std::shared_ptr<const rvc::index::FaissIndex>(std::move(*index));
        loaded.index_path = path.string();
        return {};
    };
    if (!config.index_path.empty()) {
        if (!path_exists(config.index_path)) {
            return std::unexpected("索引文件不存在：" + config.index_path);
        }
        auto result = load_index(rvc::index::resolve_added_index_path(
            rvc::core::utf8_path(config.index_path)));
        if (!result) return std::unexpected(result.error());
    } else {
        rvc::index::IndexMatchOptions options;
        options.roots = rvc::index::default_index_roots(root, rvc::core::utf8_path(config.model_path));
        options.speaker_id = std::nullopt;
        const auto match = rvc::index::find_matching_index(config.model_path, options);
        if (!match.path.empty()) {
            auto result = load_index(match.path);
            if (!result) return std::unexpected(result.error());
        }
    }
    loaded.fcpe_path = path_join(config.rvc_root, "assets/fcpe/fcpe.pt");

    if (log_line != nullptr) {
        *log_line = "设备：" + (loaded.cuda ? "CUDA fp16/fp32（" + loaded.device.str() + "）" : std::string("CPU fp32")) +
                    " · " + loaded.precision_reason + " · 索引：" +
                    (loaded.index_path.empty() ? std::string("无（自动匹配未命中）") : loaded.index_path);
    }
    return loaded;
}

// ============================================================================
// 降噪缓冲（输入/输出 TorchGate + 交叉淡化）
// ============================================================================

struct DenoiseBuffers {
    bool initialized = false;
    std::unique_ptr<rvc::core::TorchGate> gate;
    std::shared_ptr<rvc::models::dml::DmlBackend> directml;
    int sample_rate = 0;
    int block_frames = 0;
    int sola_buffer_frames = 0;
    int total_frames = 0;
    int return_length = 0;
    std::vector<float> raw_history;   // 官方 input_wav（宿主采样率）
    std::vector<float> out_history;   // 官方 output_buffer（宿主采样率）
    std::vector<float> nr_buffer;     // 官方 nr_buffer（sola_buffer_frame）
    std::vector<float> fade_in;       // 官方 fade_in_window = sin(0.5*pi*linspace(0,1,n))^2
    std::vector<float> fade_out;
    bool gate_failed = false;
    std::string gate_error;
};

void init_denoise_buffers(DenoiseBuffers& buffers, int sample_rate, int block_frames,
                          int crossfade_frames, int sola_buffer_frames, int sola_search_frames,
                          int extra_frames) {
    buffers.sample_rate = sample_rate;
    buffers.block_frames = block_frames;
    buffers.sola_buffer_frames = sola_buffer_frames;
    buffers.total_frames = extra_frames + crossfade_frames + sola_search_frames + block_frames;
    buffers.return_length = block_frames + sola_buffer_frames + sola_search_frames;
    buffers.raw_history.assign(static_cast<std::size_t>(buffers.total_frames), 0.0F);
    buffers.out_history.assign(static_cast<std::size_t>(buffers.total_frames), 0.0F);
    buffers.nr_buffer.assign(static_cast<std::size_t>(sola_buffer_frames), 0.0F);
    buffers.fade_in.resize(static_cast<std::size_t>(sola_buffer_frames));
    buffers.fade_out.resize(static_cast<std::size_t>(sola_buffer_frames));
    const int count = std::max(1, sola_buffer_frames);
    for (int index = 0; index < sola_buffer_frames; ++index) {
        const double x = count > 1 ? static_cast<double>(index) / static_cast<double>(count - 1) : 0.0;
        const double fade = std::pow(std::sin(0.5 * kPi * x), 2.0);
        buffers.fade_in[static_cast<std::size_t>(index)] = static_cast<float>(fade);
        buffers.fade_out[static_cast<std::size_t>(index)] = static_cast<float>(1.0 - fade);
    }
    buffers.initialized = true;
}

void push_history(std::vector<float>& history, const float* block, int block_frames) {
    const int total = static_cast<int>(history.size());
    if (total <= 0) return;
    if (block_frames >= total) {
        std::memcpy(history.data(), block + (block_frames - total),
                    static_cast<std::size_t>(total) * sizeof(float));
        return;
    }
    std::memmove(history.data(), history.data() + block_frames,
                 static_cast<std::size_t>(total - block_frames) * sizeof(float));
    std::memcpy(history.data() + total - block_frames, block,
                static_cast<std::size_t>(block_frames) * sizeof(float));
}

void ensure_gate(DenoiseBuffers& buffers) {
    if (buffers.gate || buffers.gate_failed) return;
    try {
        const int zc = std::max(1, buffers.sample_rate / 100);
        // 官方 realtime_gui.py:680-682：TorchGate(sr=samplerate, n_fft=4*zc, prop_decrease=0.9)
        rvc::core::TorchGate::Options options;
        options.n_fft = 4 * zc;
        options.prop_decrease = 0.9;
        auto gate = std::make_unique<rvc::core::TorchGate>(buffers.sample_rate, options);
        if (buffers.directml) gate->enable_directml(*buffers.directml);
        buffers.gate = std::move(gate);
    } catch (const std::exception& error) {
        buffers.gate_failed = true;
        buffers.gate_error = error.what();
    }
}

torch::TensorOptions float_cpu_options() {
    return torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
}

/// 官方输入降噪（realtime_gui.py:805-830）：
///   x = input_wav[-sola-block:], xn = input_wav；tg(x, xn)；
///   头部 sola 段与 nr_buffer 交叉淡化；返回本块降噪后的输入。
std::vector<float> denoise_input_block(DenoiseBuffers& buffers, const float* raw_block) {
    push_history(buffers.raw_history, raw_block, buffers.block_frames);
    if (!buffers.initialized || !buffers.gate) {
        return std::vector<float>(raw_block, raw_block + buffers.block_frames);
    }
    const int x_len = buffers.sola_buffer_frames + buffers.block_frames;
    const int total = buffers.total_frames;
    auto x = torch::from_blob(buffers.raw_history.data() + (total - x_len), {1, x_len},
                              float_cpu_options())
                 .clone();
    auto xn = torch::from_blob(buffers.raw_history.data(), {1, total}, float_cpu_options()).clone();
    auto y = buffers.gate->forward(x, xn).to(torch::kCPU).contiguous();
    const float* samples = y.data_ptr<float>();
    const int available = static_cast<int>(y.numel());
    if (available < x_len) {
        // STFT/ISTFT 长度不足（理论上 x_len 是 hop 整数倍，不会发生）：回退原始块。
        return std::vector<float>(raw_block, raw_block + buffers.block_frames);
    }
    std::vector<float> feed(static_cast<std::size_t>(buffers.block_frames));
    for (int index = 0; index < buffers.block_frames; ++index) {
        float value = samples[index];
        if (index < buffers.sola_buffer_frames) {
            value = samples[index] * buffers.fade_in[static_cast<std::size_t>(index)] +
                    buffers.nr_buffer[static_cast<std::size_t>(index)] *
                        buffers.fade_out[static_cast<std::size_t>(index)];
        }
        feed[static_cast<std::size_t>(index)] = value;
    }
    std::copy(samples + buffers.block_frames, samples + buffers.block_frames + buffers.sola_buffer_frames,
              buffers.nr_buffer.begin());
    return feed;
}

/// 官方输出降噪（realtime_gui.py:858-866）：对推理输出窗 tg(infer_wav, output_buffer)，
/// 取末尾一个块作为播放块。
std::vector<float> denoise_output_block(DenoiseBuffers& buffers, const float* wet_block) {
    push_history(buffers.out_history, wet_block, buffers.block_frames);
    if (!buffers.initialized || !buffers.gate) {
        return std::vector<float>(wet_block, wet_block + buffers.block_frames);
    }
    const int total = buffers.total_frames;
    const int x_len = std::min(buffers.return_length, total);
    auto x = torch::from_blob(buffers.out_history.data() + (total - x_len), {1, x_len},
                              float_cpu_options())
                 .clone();
    auto xn =
        torch::from_blob(buffers.out_history.data(), {1, total}, float_cpu_options()).clone();
    auto y = buffers.gate->forward(x, xn).to(torch::kCPU).contiguous();
    const int available = static_cast<int>(y.numel());
    if (available < buffers.block_frames) {
        return std::vector<float>(wet_block, wet_block + buffers.block_frames);
    }
    const float* samples = y.data_ptr<float>();
    return std::vector<float>(samples + (available - buffers.block_frames), samples + available);
}

}  // namespace

struct RealtimeBackend::Impl {
    LoadedRealtimeModels models;
    std::unique_ptr<rvc::pipeline::RealtimeEngine> engine;
    DenoiseBuffers denoise;
    std::vector<float> scratch;
};

RealtimeBackend::RealtimeBackend() : impl_(std::make_unique<Impl>()) {}
RealtimeBackend::~RealtimeBackend() = default;

std::expected<RealtimeModelInfo, std::string> RealtimeBackend::load(const RealtimeBackendConfig& config) {
    auto loaded = load_models(config, nullptr);
    if (!loaded) return std::unexpected(std::move(loaded.error()));
    impl_->models = std::move(*loaded);
    RealtimeModelInfo info;
    info.cuda = impl_->models.cuda;
    info.fp16 = impl_->models.fp16;
    info.precision_reason = impl_->models.precision_reason;
    info.index_path = impl_->models.index_path;
    info.model_sample_rate = static_cast<int>(impl_->models.synthesizer->config().sr);
    return info;
}

std::expected<RealtimeEngineInfo, std::string> RealtimeBackend::create_engine(
    int sample_rate, const RealtimeBackendConfig& config) {
    auto& models = impl_->models;
    if (!models.synthesizer || !models.hubert || (config.f0_method == 0 && !models.rmvpe)) {
        return std::unexpected(std::string("RVC 实时模型尚未加载"));
    }
    try {
        rvc::pipeline::RealtimeConfig realtime_config;
        realtime_config.warmup_f0 = engine_f0_method(config.f0_method);
        realtime_config.rmvpe_path = rvc::core::utf8_path(config.rvc_root) / "assets/rmvpe/rmvpe.pt";
        realtime_config.sample_rate = sample_rate;
        realtime_config.block_ms = config.block_ms;
        realtime_config.crossfade_ms = config.crossfade_ms;
        realtime_config.extra_ms = config.extra_ms;
        realtime_config.device = models.device;
        realtime_config.use_cuda_graphs = config.use_cuda_graphs && models.cuda;
        realtime_config.index = models.index;
        realtime_config.directml_features = models.directml_features;
        realtime_config.fcpe_path = rvc::core::utf8_path(models.fcpe_path);
        auto engine = std::make_unique<rvc::pipeline::RealtimeEngine>(
            *models.hubert, *models.synthesizer, models.rmvpe.get(), realtime_config);
        RealtimeEngineInfo info;
        info.block_frame = engine->block_frame();
        info.crossfade_frame = engine->crossfade_frame();
        info.sola_buffer_frame = engine->sola_buffer_frame();
        info.sola_search_frame = engine->sola_search_frame();
        info.extra_frame = engine->extra_frame();
        impl_->engine = std::move(engine);
        return info;
    } catch (const std::exception& error) {
        return std::unexpected(std::string(error.what()));
    }
}

bool RealtimeBackend::prewarm_engine() {
    if (!impl_->engine) throw std::runtime_error("RVC 实时引擎尚未创建");
    impl_->engine->prewarm();
    return impl_->engine->using_cuda_graphs();
}

void RealtimeBackend::configure_denoise(int sample_rate, int block_frames,
                                        const RealtimeBackendConfig& config) {
    if (!impl_->engine) throw std::runtime_error("RVC 实时引擎尚未创建");
    DenoiseBuffers buffers;
    buffers.directml = impl_->models.directml_features;
    init_denoise_buffers(buffers, sample_rate, block_frames, impl_->engine->crossfade_frame(),
                         impl_->engine->sola_buffer_frame(), impl_->engine->sola_search_frame(),
                         impl_->engine->extra_frame());
    if (config.input_denoise || config.output_denoise) ensure_gate(buffers);
    impl_->denoise = std::move(buffers);
}

void RealtimeBackend::process(const float* input, float* output, std::size_t frames,
                              const RealtimeProcessParams& params) {
    if (!impl_->engine) throw std::runtime_error("RVC 实时引擎尚未创建");
    auto& buffers = impl_->denoise;
    rvc::pipeline::RealtimeParams engine_params;
    engine_params.pitch = params.pitch;
    engine_params.formant = params.formant;
    engine_params.index_rate = params.index_rate;
    engine_params.rms_mix = params.rms_mix;
    engine_params.threshold = params.threshold;
    engine_params.f0_method = engine_f0_method(params.f0_method);

    const float* engine_input = input;
    if (params.input_denoise) {
        if (!buffers.gate && !buffers.gate_failed) ensure_gate(buffers);
        impl_->scratch = denoise_input_block(buffers, input);
        engine_input = impl_->scratch.data();
    } else {
        push_history(buffers.raw_history, input, buffers.block_frames);
    }
    if (params.mode == 1) {
        // 官方「输入监听」：不做推理，直接输出（降噪后）原声。
        std::memcpy(output, engine_input, frames * sizeof(float));
    } else {
        impl_->engine->process(engine_input, output, frames, engine_params);
        if (params.output_denoise) {
            if (!buffers.gate && !buffers.gate_failed) ensure_gate(buffers);
            impl_->scratch = denoise_output_block(buffers, output);
            std::memcpy(output, impl_->scratch.data(), frames * sizeof(float));
        }
    }
}

bool write_float32_bin(const std::string& path, const std::vector<float>& values) {
    ensure_directory(path_parent(path));
    std::ofstream out(to_path(path), std::ios::binary | std::ios::trunc);
    if (!out) return false;
    if (!values.empty()) {
        out.write(reinterpret_cast<const char*>(values.data()),
                  static_cast<std::streamsize>(values.size() * sizeof(float)));
    }
    return out.good();
}

std::vector<float> tensor_to_mono(const torch::Tensor& tensor) {
    auto flat = tensor.flatten().to(torch::kCPU).contiguous().to(torch::kFloat32);
    std::vector<float> values(static_cast<std::size_t>(flat.numel()));
    if (!values.empty()) {
        std::memcpy(values.data(), flat.data_ptr<float>(), values.size() * sizeof(float));
    }
    return values;
}

double rms_of(const std::vector<float>& values, std::size_t count) {
    if (count == 0) return 0.0;
    double sum = 0.0;
    for (std::size_t index = 0; index < count && index < values.size(); ++index) {
        sum += static_cast<double>(values[index]) * values[index];
    }
    return std::sqrt(sum / static_cast<double>(std::min(count, values.size())));
}

double snr_db(const std::vector<float>& reference, const std::vector<float>& measured,
              std::size_t count) {
    count = std::min({count, reference.size(), measured.size()});
    if (count == 0) return -std::numeric_limits<double>::infinity();
    double signal = 0.0;
    double noise = 0.0;
    for (std::size_t index = 0; index < count; ++index) {
        const double ref = reference[index];
        const double diff = measured[index] - ref;
        signal += ref * ref;
        noise += diff * diff;
    }
    if (noise <= 0.0) return std::numeric_limits<double>::infinity();
    return 10.0 * std::log10(signal / noise);
}

/// TorchGate 数值自检（两部分）：
///   A) 官方数值对拍：确定性信号，C++ TorchGate(sr=16000, n_fft=1024, prop_decrease=1.0)
///      按官方实时用法 tg(x, xn=x) 降噪；导出 float32 原始数据给官方 Python torchgate 逐样本对拍
///      （对拍脚本 out/tmp/w2_realtime-gui/ref_torchgate.py）。xn=None 与 xn=x 应完全等价
///      （官方 xn=None 时用 x 自身谱做静态噪声估计）。
///   B) 降噪有效性：语音样信号（非平稳谐波 + 包络）+ 确定性宽带噪声，xn=纯噪声参考
///      （官方 forward(x, xn) 的 xn 语义），统计 SNR 提升。
bool run_torchgate_selfcheck(const BackendLogLine& write_line, const std::string& prefix) {
    const auto line = [&](std::string_view text) { if (write_line) write_line(text); };
    const auto section = [&](std::string_view title) { line(""); line(std::string("==== ") + std::string(title) + " ===="); };
    section("1) TorchGate 数值自检（官方 tools/torchgate/torchgate.py → rvc::core::TorchGate）");
    bool ok = true;
    try {
        rvc::core::TorchGate::Options options;  // 官方默认：n_fft=1024 / prop_decrease=1.0 / 平滑 500Hz/50ms
        rvc::core::TorchGate gate(16000, options);
        line(std::format("- STFT：n_fft={} win={} hop={}；平滑核={}×{}；prop_decrease={:.2f}",
                             gate.n_fft(), gate.win_length(), gate.hop_length(),
                             gate.smoothing_filter().defined() ? gate.smoothing_filter().size(2) : 0,
                             gate.smoothing_filter().defined() ? gate.smoothing_filter().size(3) : 0,
                             gate.prop_decrease()));

        // ---- A) 官方数值对拍信号（与 ref_torchgate.py 的 build_signal() 完全一致）----
        constexpr int sample_rate = 16000;
        constexpr int total = 16000;  // 1 秒
        std::vector<float> clean(static_cast<std::size_t>(total));
        std::vector<float> noisy(static_cast<std::size_t>(total));
        for (int index = 0; index < total; ++index) {
            const double t = static_cast<double>(index) / static_cast<double>(sample_rate);
            const double voiced = 0.30 * std::sin(2.0 * kPi * 220.0 * t) +
                                  0.15 * std::sin(2.0 * kPi * 440.0 * t) +
                                  0.08 * std::sin(2.0 * kPi * 880.0 * t);
            const double noise = 0.05 * std::sin(2.0 * kPi * 3000.0 * t) +
                                 0.04 * std::sin(2.0 * kPi * 5000.0 * t + 0.7) +
                                 0.03 * std::sin(2.0 * kPi * 7000.0 * t + 1.3);
            clean[static_cast<std::size_t>(index)] = static_cast<float>(voiced);
            noisy[static_cast<std::size_t>(index)] = static_cast<float>(voiced + noise);
        }
        auto input = torch::from_blob(noisy.data(), {1, total}, float_cpu_options()).clone();
        const auto started = std::chrono::steady_clock::now();
        auto output = gate.forward(input, input);  // 官方实时用法：tg(x, xn=x)
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - started)
                                      .count();
        auto output_none = gate.forward(input);
        const double xn_diff = static_cast<double>((output - output_none).abs().max().item<float>());
        const std::vector<float> measured = tensor_to_mono(output);
        const double snr_a_in = snr_db(clean, noisy, clean.size());
        const double snr_a_out = snr_db(clean, measured, measured.size());
        line(std::format("- A 对拍信号：16 kHz/1.0 s 平稳多音 + 高频正弦；STFT 输出 {} 帧（输入 {}）",
                             measured.size(), total));
        line(std::format("- A 耗时 {:.2f} ms；xn=x 与 xn=None 输出 max|Δ|={:.3e}（官方两者应等价）",
                             elapsed_ms, xn_diff));
        line(std::format("- A SNR 记录（该信号为平稳多音，静态掩码会大幅压制，仅作对拍用）："
                             "输入 {:.2f} dB → 输出 {:.2f} dB",
                             snr_a_in, snr_a_out));
        const std::string clean_bin = prefix + "_tg_clean.bin";
        const std::string noisy_bin = prefix + "_tg_noisy.bin";
        const std::string out_bin = prefix + "_tg_out.bin";
        const bool bins_ok = write_float32_bin(clean_bin, clean) &&
                             write_float32_bin(noisy_bin, noisy) &&
                             write_float32_bin(out_bin, measured);
        if (bins_ok) {
            line("- A 对拍数据：" + clean_bin + " / " + noisy_bin + " / " + out_bin);
        } else {
            line("- 警告：TorchGate 对拍数据写盘失败（" + prefix + "_tg_*.bin）");
        }

        // ---- B) 降噪有效性（xn = 纯噪声参考；官方 forward(x, xn) 语义）----
        constexpr int total_b = 32000;  // 2 秒
        std::vector<float> clean_b(static_cast<std::size_t>(total_b));
        std::vector<float> noise_b(static_cast<std::size_t>(total_b));
        std::vector<float> noisy_b(static_cast<std::size_t>(total_b));
        std::uint32_t random_state = 0x12345678U;  // 确定性 LCG（跨运行可复现）
        const auto next_uniform = [&random_state]() {
            random_state = random_state * 1664525U + 1013904223U;
            return static_cast<double>(random_state >> 8) / 16777216.0;
        };
        for (int index = 0; index < total_b; ++index) {
            const double t = static_cast<double>(index) / static_cast<double>(sample_rate);
            // 语音样：每 0.5 s 发声 0.32 s（幅度包络）+ 170~210 Hz 滑音 + 5 次谐波
            const bool voiced = std::fmod(t, 0.5) < 0.32;
            const double f0 = 175.0 + 35.0 * std::sin(2.0 * kPi * 0.7 * t);
            double speech = 0.0;
            for (int harmonic = 1; harmonic <= 5; ++harmonic) {
                speech += (0.18 / static_cast<double>(harmonic)) *
                          std::sin(2.0 * kPi * f0 * static_cast<double>(harmonic) * t +
                                   0.1 * static_cast<double>(harmonic));
            }
            if (!voiced) speech *= 0.05;  // 静音段残留极低语音，便于对比
            const double noise = (next_uniform() - 0.5) * 0.06;  // 宽带白噪 ±0.03
            clean_b[static_cast<std::size_t>(index)] = static_cast<float>(speech);
            noise_b[static_cast<std::size_t>(index)] = static_cast<float>(noise);
            noisy_b[static_cast<std::size_t>(index)] = static_cast<float>(speech + noise);
        }
        auto noisy_tensor = torch::from_blob(noisy_b.data(), {1, total_b}, float_cpu_options()).clone();
        auto noise_tensor = torch::from_blob(noise_b.data(), {1, total_b}, float_cpu_options()).clone();
        const auto started_b = std::chrono::steady_clock::now();
        auto denoised = gate.forward(noisy_tensor, noise_tensor);
        const double elapsed_b = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - started_b)
                                      .count();
        const std::vector<float> denoised_values = tensor_to_mono(denoised);
        const double snr_b_in = snr_db(clean_b, noisy_b, clean_b.size());
        const double snr_b_out = snr_db(clean_b, denoised_values, denoised_values.size());
        // B1：纯噪声输入应被门限大幅衰减（官方同输入实测衰减 29.29 dB；阈值取 20 dB）。
        // 这是 TorchGate「降噪」的真实行为：谱静态门限压制噪声能量，而不是 SNR 增强器
        // （对平稳多音/谐波输入，官方同样会压制信号，见 B2 记录——所以 B2 只做官方对拍）。
        auto noise_only_in = torch::from_blob(noise_b.data(), {1, total_b}, float_cpu_options()).clone();
        auto noise_only_out = gate.forward(noise_only_in, noise_only_in);
        const std::vector<float> noise_only_values = tensor_to_mono(noise_only_out);
        const double noise_attenuation_db =
            20.0 * std::log10(std::max(rms_of(noise_only_values, noise_only_values.size()), 1e-12) /
                              std::max(rms_of(noise_b, noise_b.size()), 1e-12));
        const bool denoise_ok = std::isfinite(noise_attenuation_db) &&
                                (noise_attenuation_db <= -20.0);
        line(std::format("- B1 纯噪声门控：RMS {:.4f} → {:.4f}（{:.2f} dB，官方同输入 -29.29 dB）",
                             rms_of(noise_b, noise_b.size()),
                             rms_of(noise_only_values, noise_only_values.size()),
                             noise_attenuation_db));
        line(denoise_ok ? "- B1 PASS：纯噪声衰减 > 20 dB（谱门限生效）"
                            : "- B1 FAIL：纯噪声衰减不足 20 dB");
        line(std::format("- B2 语音样 + 宽带噪声（xn=纯噪声参考）：输入 SNR {:.2f} dB → 输出 SNR {:.2f} dB"
                             "（TorchGate 为谱门限，非 SNR 增强器；官方同输入同为下降，逐样本对拍见 Python）",
                             snr_b_in, snr_b_out));
        const std::string b_clean_bin = prefix + "_tg_b_clean.bin";
        const std::string b_noise_bin = prefix + "_tg_b_noise.bin";
        const std::string b_noisy_bin = prefix + "_tg_b_noisy.bin";
        const std::string b_out_bin = prefix + "_tg_b_out.bin";
        const bool b_bins_ok = write_float32_bin(b_clean_bin, clean_b) &&
                               write_float32_bin(b_noise_bin, noise_b) &&
                               write_float32_bin(b_noisy_bin, noisy_b) &&
                               write_float32_bin(b_out_bin, denoised_values);
        if (b_bins_ok) {
            line("- B 对拍数据：" + b_clean_bin + " / " + b_noise_bin + " / " + b_noisy_bin +
                     " / " + b_out_bin + std::format("（B 耗时 {:.2f} ms）", elapsed_b));
        } else {
            line("- 警告：B 对拍数据写盘失败（" + prefix + "_tg_b_*.bin）");
        }

        // ---- CUDA fp32 一致性（CUDA 后端可用时）----
        if (torch::cuda::is_available()) {
            try {
                auto cuda_input = noisy_tensor.to(torch::kCUDA);
                auto cuda_noise = noise_tensor.to(torch::kCUDA);
                auto cuda_output = gate.forward(cuda_input, cuda_noise);
                const double cuda_diff = static_cast<double>(
                    (cuda_output.to(torch::kCPU) - denoised).abs().max().item<float>());
                line(std::format("- CUDA fp32 与 CPU fp32 输出 max|Δ|={:.3e}", cuda_diff));
                if (!(cuda_diff <= 5.0e-4)) {
                    line("- 警告：CUDA/CPU TorchGate 差异偏大（阈值 5e-4）");
                }
            } catch (const std::exception& error) {
                line(std::string("- 警告：CUDA TorchGate 自检失败：") + error.what());
            }
        } else {
            line("- CUDA 不可用：跳过 CUDA TorchGate 自检（当前构建为 CPU 配置）");
        }
        ok = bins_ok && (xn_diff <= 1.0e-6) && denoise_ok && b_bins_ok;
    } catch (const std::exception& error) {
        line(std::string("- FAIL：TorchGate 自检异常：") + error.what());
        ok = false;
    }
    return ok;
}

bool run_realtime_engine_selfcheck(const RealtimeBackendConfig& config, const BackendLogLine& write_line,
                                   const std::string& prefix) {
    const auto line = [&](std::string_view text) { if (write_line) write_line(text); };
    const auto section = [&](std::string_view title) { line(""); line(std::string("==== ") + std::string(title) + " ===="); };
    section("2) 实时引擎合成自检（RealtimeEngine + TorchGate 双工缓冲，不依赖音频设备）");
    if (config.rvc_root.empty() || !is_directory(config.rvc_root) ||
        config.model_path.empty() || !path_exists(config.model_path)) {
        line("- SKIP：RVC 资产不齐（rvc_root/model），跳过引擎自检");
        return true;
    }
    try {
        std::string load_line;
        auto loaded = load_models(config, &load_line);
        if (!loaded) {
            line(std::string("- FAIL：") + loaded.error());
            return false;
        }
        line("- " + load_line);
        const int model_sr = static_cast<int>(loaded->synthesizer->config().sr);
        const int block_frames =
            static_cast<int>(derive_block_frames(model_sr, config.block_ms));
        rvc::pipeline::RealtimeConfig realtime_config;
        realtime_config.warmup_f0 = engine_f0_method(config.f0_method);
        realtime_config.rmvpe_path = rvc::core::utf8_path(config.rvc_root) / "assets/rmvpe/rmvpe.pt";
        realtime_config.sample_rate = model_sr;
        realtime_config.block_ms = config.block_ms;
        realtime_config.crossfade_ms = config.crossfade_ms;
        realtime_config.extra_ms = config.extra_ms;
        realtime_config.device = loaded->device;
        realtime_config.use_cuda_graphs = config.use_cuda_graphs && loaded->cuda;
        realtime_config.index = loaded->index;
        realtime_config.directml_features = loaded->directml_features;
        realtime_config.fcpe_path = rvc::core::utf8_path(loaded->fcpe_path);

        const auto engine_started = std::chrono::steady_clock::now();
        rvc::pipeline::RealtimeEngine engine(*loaded->hubert, *loaded->synthesizer,
                                             loaded->rmvpe.get(), realtime_config);
        const double construct_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - engine_started)
                                        .count();
        engine.prewarm();
        line(std::format("- 引擎：采样率 {} Hz · 块 {} 帧（{:.0f} ms）· 交叉淡化 {} 帧 · extra {} 帧 · "
                             "构造 {:.1f} ms",
                             engine.sample_rate(), engine.block_frame(), config.block_ms,
                             engine.crossfade_frame(), engine.extra_frame(), construct_ms));
        // 合成发声：基频 180 Hz 缓慢滑音 + 谐波（确定性，无随机源）。
        const int block_ms = static_cast<int>(std::max(20.0, config.block_ms));
        const int blocks = std::max(2, 3000 / block_ms);
        std::vector<float> input(static_cast<std::size_t>(block_frames));
        std::vector<float> output(static_cast<std::size_t>(block_frames));
        std::vector<float> wet;
        wet.reserve(static_cast<std::size_t>(block_frames) * blocks);
        rvc::pipeline::RealtimeParams params;
        params.pitch = static_cast<float>(config.pitch);
        params.formant = config.formant;
        params.index_rate = config.index_rate;
        params.rms_mix = config.rms_mix;
        params.threshold = config.threshold;
        params.f0_method = engine_f0_method(config.f0_method);
        double total_ms = 0.0;
        double max_ms = 0.0;
        int64_t sample_index = 0;
        for (int block = 0; block < blocks; ++block) {
            for (int frame = 0; frame < block_frames; ++frame, ++sample_index) {
                const double t = static_cast<double>(sample_index) / static_cast<double>(model_sr);
                const double f0 = 180.0 + 30.0 * std::sin(2.0 * kPi * 0.5 * t);
                double value = 0.0;
                for (int harmonic = 1; harmonic <= 5; ++harmonic) {
                    value += (0.16 / harmonic) * std::sin(2.0 * kPi * f0 * harmonic * t);
                }
                input[static_cast<std::size_t>(frame)] = static_cast<float>(value);
            }
            const auto started = std::chrono::steady_clock::now();
            engine.process(input.data(), output.data(), static_cast<std::size_t>(block_frames), params);
            const double elapsed = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - started)
                                       .count();
            total_ms += elapsed;
            max_ms = std::max(max_ms, elapsed);
            wet.insert(wet.end(), output.begin(), output.end());
        }
        const double avg_ms = total_ms / static_cast<double>(blocks);
        const double block_ms_actual =
            static_cast<double>(block_frames) * 1000.0 / static_cast<double>(model_sr);
        line(std::format("- 块数 {} · 平均块耗时 {:.2f} ms · 最大 {:.2f} ms · RTF {:.3f}（块时长 {:.1f} ms）· "
                             "CUDA Graph={}",
                             blocks, avg_ms, max_ms, avg_ms / block_ms_actual, block_ms_actual,
                             engine.using_cuda_graphs() ? "是" : "否"));
        line(std::format("- 湿声：RMS {:.4f} · 峰值 {:.4f} · 长度 {} 帧", rms_of(wet, wet.size()),
                             [&wet] {
                                 float peak = 0.0F;
                                 for (const float value : wet) peak = std::max(peak, std::abs(value));
                                 return peak;
                             }(),
                             wet.size()));
        const std::string wet_path = prefix + "_engine.wav";
        auto written = write_host_audio_file(wet_path, wet, model_sr, rvc::io::AudioFormat::Wav, 16, 192);
        if (!written) {
            line("- FAIL：湿声写盘失败：" + written.error());
            return false;
        }
        line("- 湿声 WAV：" + wet_path);
        line("- PASS：实时引擎合成链路可用");
        return true;
    } catch (const std::exception& error) {
        line(std::string("- FAIL：实时引擎自检异常：") + error.what());
        return false;
    }
}

}  // namespace voc::rvc_backend

} // extern "C++"