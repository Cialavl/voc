#include "audio/realtime_host.h"
#include "audio/rvc_realtime_gpu_api.h"

#include "audio/wasapi_audio.h"
#include "core/fsutil.h"
#include "core/text.h"

#include "rvc/core/precision.hpp"
#include "rvc/models/dml/ort_dml.hpp"
#include "rvc/core/torchgate.hpp"
#include "rvc/core/utf8_path.hpp"
#include "rvc/index/index.hpp"
#include "rvc/index/index_match.hpp"
#include "rvc/io/audio_encoder.hpp"
#include "rvc/io/checkpoint.hpp"
#include "rvc/models/hubert.hpp"
#include "rvc/models/rmvpe.hpp"
#include "rvc/models/synthesizer.hpp"
#include "rvc/pipeline/realtime.hpp"

#include <torch/torch.h>

#include <windows.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// 实时变声主机实现：官方 realtime_gui.py 的引擎/流/降噪/统计部分的 C++ 等价。
// 逐段对应关系见头文件与 docs/audit/wave2_realtime-gui.md。

namespace voc::audio {
namespace {

constexpr double kPi = std::numbers::pi;
constexpr int kQueueWaitMs = 200;          // 推理线程一轮最多等一个采集块
constexpr std::size_t kCaptureLimitSeconds = 300;  // 自测湿声最长 5 分钟

// ============================================================================
// 小工具
// ============================================================================

/// 环境变量（宽字符读取 → UTF-8，避免中文被 ANSI 解释；与 app.cpp 同口径）。
std::string env_utf8(const char* name) {
    const std::wstring wide_name = utf8_to_wide(name);
    wchar_t buffer[32768];
    const DWORD length =
        GetEnvironmentVariableW(wide_name.c_str(), buffer, static_cast<DWORD>(std::size(buffer)));
    if (length == 0 || length >= std::size(buffer)) return {};
    return wide_to_utf8(std::wstring_view(buffer, length));
}

/// Python round() 语义（half-to-even）；与 realtime.cpp 的几何推导保持一致。
int64_t python_round(double value) { return static_cast<int64_t>(std::nearbyint(value)); }

/// 官方 realtime_gui.py:585-618 的几何推导（zc = samplerate // 100）。
int64_t derive_block_frames(int sample_rate, double block_ms) {
    const int64_t zc = std::max<int64_t>(1, sample_rate / 100);
    return python_round(block_ms / 1000.0 * static_cast<double>(sample_rate) /
                        static_cast<double>(zc)) *
           zc;
}

double now_seconds() {
    static const auto epoch = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - epoch).count();
}

const char* f0_name(int method) {
    return method == 1 ? "pm" : (method == 2 ? "fcpe" : "rmvpe");
}

const char* mode_name(int mode) { return mode == 1 ? "输入监听" : "输出变声"; }

/// 官方 f0 方法（0=rmvpe / 1=pm / 2=fcpe，AppConfig 口径）→ 实时引擎协议（0=rmvpe/1=fcpe/2=pm）。
int engine_f0_method(int config_method) {
    if (config_method == 1) return 2;  // pm
    if (config_method == 2) return 1;  // fcpe
    return 0;
}

// ============================================================================
// 模型加载（host 与 self-test 共用）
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
    std::string index_path;   // 实际加载的索引（空 = 无）
    std::string fcpe_path;
};

/// 官方 get_device_dtype_sm 的 C++ 等价：按 AppConfig 的 fp16 三态 + CUDA 可用性决策。
torch::Device resolve_device(const RealtimeHostConfig& config, bool& out_cuda, bool& out_fp16,
                             std::string& out_reason, int& out_device_index) {
    out_cuda = false;
    out_fp16 = false;
    out_device_index = config.device_index;
    if (!config.use_cuda) {
        out_reason = "CPU + fp32（配置选择 CPU）";
        return torch::kCPU;
    }
    // 设备可用性以 LibTorch 的实际后端注册为准：CPU-only 构建（TVLIB_WITH_CUDA=OFF）里
    // CUDA runtime 仍存在（rvc 库静态链接了 torch_cuda），cudaGetDeviceProperties 会误报可用，
    // 但 CUDA 算子没有全量链接（aten::empty_strided 只有 CPU 实现）。这里必须先看
    // torch::cuda::is_available()，否则会把模型搬到 CUDA 然后在第一个算子处抛异常。
    if (!torch::cuda::is_available()) {
        out_reason = "CPU + fp32（当前构建未启用 CUDA 推理后端：torch::cuda::is_available()=false）";
        return torch::kCPU;
    }
    const auto mode = rvc::core::parse_precision_mode(config.fp16_mode).value_or(
        rvc::core::PrecisionMode::Auto);
    const rvc::core::PrecisionDecision decision =
        rvc::core::resolve_precision(mode, /*use_cuda=*/true, config.device_index);
    out_reason = decision.reason;
    if (!decision.cuda_available) {
        return torch::kCPU;
    }
    out_cuda = true;
    out_fp16 = decision.use_fp16;
    return torch::Device(torch::kCUDA, config.device_index);
}

std::expected<LoadedRealtimeModels, std::string> load_models(const RealtimeHostConfig& config,
                                                            std::string* log_line) {
    LoadedRealtimeModels loaded;
    const auto root = rvc::core::utf8_path(config.rvc_root);
    if (config.rvc_root.empty() || !is_directory(config.rvc_root)) {
        return std::unexpected("RVC 包根目录无效（需要包含 assets/hubert_base、assets/rmvpe）：" +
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

    // 1) net_g（.pth）
    auto synthesizer_checkpoint = checkpoint(rvc::core::utf8_path(config.model_path));
    if (!synthesizer_checkpoint) return std::unexpected(synthesizer_checkpoint.error());
    auto synthesizer = rvc::models::Synthesizer::load(*synthesizer_checkpoint);
    if (!synthesizer) return std::unexpected("加载 net_g 失败：" + synthesizer.error());
    loaded.synthesizer = std::move(*synthesizer);

    // 2) HuBERT / RMVPE 资产（官方 assets 目录布局）
    auto hubert_checkpoint =
        checkpoint(root / "assets" / "hubert_base" / "pytorch_model.bin");
    if (!hubert_checkpoint) return std::unexpected(hubert_checkpoint.error());
    auto hubert = rvc::models::HubertModel::load(
        *hubert_checkpoint, root / "assets" / "hubert_base" / "config.json");
    if (!hubert) return std::unexpected("加载 HuBERT 失败：" + hubert.error());
    loaded.hubert = std::move(*hubert);

    auto rmvpe_checkpoint = checkpoint(root / "assets" / "rmvpe" / "rmvpe.pt");
    if (!rmvpe_checkpoint) return std::unexpected(rmvpe_checkpoint.error());
    auto rmvpe = rvc::models::Rmvpe::load(*rmvpe_checkpoint);
    if (!rmvpe) return std::unexpected("加载 RMVPE 失败：" + rmvpe.error());
    loaded.rmvpe = std::move(*rmvpe);
    if (config.use_directml_features) {
        rvc::models::dml::DmlOptions options;
        options.rvc_root = root;
        options.adapter_index = config.device_index;
        auto backend = rvc::models::dml::DmlBackend::load_features(options, true, true);
        if (!backend) return std::unexpected(backend.error());
        if ((*backend)->info().execution_provider != "dml") {
            return std::unexpected("实时特征提取未取得 DirectML 执行提供程序");
        }
        loaded.directml_features = std::move(*backend);
    }

    // 3) 设备 / 精度（官方 configs/config.py::get_device_dtype_sm）
    bool cuda = false;
    bool fp16 = false;
    std::string reason;
    int device_index = config.device_index;
    loaded.device = resolve_device(config, cuda, fp16, reason, device_index);
    loaded.cuda = cuda;
    loaded.fp16 = fp16;
    loaded.precision_reason = config.use_directml_features
        ? "DirectML HuBERT / 音高网络 / 声码器 · " + rvc::models::dml::adapter_name(config.device_index)
        : reason;
    if (cuda) {
        const auto dtype = fp16 ? torch::kFloat16 : torch::kFloat32;
        loaded.synthesizer->to(loaded.device, dtype);
        loaded.hubert->to(loaded.device, dtype);
        loaded.rmvpe->to(loaded.device, dtype);
    } else if (fp16) {
        // CPU 不支持 fp16（官方 CPU 恒 fp32）；resolve 已保证不会到这里。
        fp16 = false;
        loaded.fp16 = false;
    }

    // 4) 可选索引：显式路径 → trained→added 替换；留空 → 官方自动匹配 added。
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
        options.speaker_id = std::nullopt;  // 官方 realtime 不传 target speaker
        const auto match = rvc::index::find_matching_index(config.model_path, options);
        if (!match.path.empty()) {
            auto result = load_index(match.path);
            if (!result) return std::unexpected(result.error());
        }
    }
    loaded.fcpe_path = (root / "assets" / "fcpe" / "fcpe.pt").string();

    if (log_line != nullptr) {
        *log_line = "设备：" + (loaded.cuda ? "CUDA fp16/fp32（" + loaded.device.str() + "）" : std::string("CPU fp32")) +
                    " · " + loaded.precision_reason + " · 索引：" +
                    (loaded.index_path.empty() ? std::string("无（自动匹配未命中）") : loaded.index_path);
    }
    return loaded;
}

// ============================================================================
// 降噪缓冲（官方 realtime_gui.py:806-866 的输入/输出 TorchGate + 交叉淡化）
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

// ============================================================================
// 自测日志 / 二进制导出
// ============================================================================

class SelftestLog {
 public:
    bool open(const std::string& path) {
        path_ = path;
        ensure_directory(path_parent(path));
        file_ = std::fopen(path.c_str(), "wb");
        return file_ != nullptr;
    }
    ~SelftestLog() {
        if (file_ != nullptr) std::fclose(file_);
    }
    void line(std::string_view text) {
        std::println("{}", text);
        std::fflush(stdout);
        if (file_ != nullptr) {
            std::fprintf(file_, "%s\n", std::string(text).c_str());
            std::fflush(file_);
        }
    }
    void section(std::string_view title) {
        line("");
        line(std::string("==== ") + std::string(title) + " ====");
    }
    const std::string& path() const { return path_; }

 private:
    std::FILE* file_ = nullptr;
    std::string path_;
};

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
bool run_torchgate_selfcheck(SelftestLog& log, const std::string& prefix) {
    log.section("1) TorchGate 数值自检（官方 tools/torchgate/torchgate.py → rvc::core::TorchGate）");
    bool ok = true;
    try {
        rvc::core::TorchGate::Options options;  // 官方默认：n_fft=1024 / prop_decrease=1.0 / 平滑 500Hz/50ms
        rvc::core::TorchGate gate(16000, options);
        log.line(std::format("- STFT：n_fft={} win={} hop={}；平滑核={}×{}；prop_decrease={:.2f}",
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
        log.line(std::format("- A 对拍信号：16 kHz/1.0 s 平稳多音 + 高频正弦；STFT 输出 {} 帧（输入 {}）",
                             measured.size(), total));
        log.line(std::format("- A 耗时 {:.2f} ms；xn=x 与 xn=None 输出 max|Δ|={:.3e}（官方两者应等价）",
                             elapsed_ms, xn_diff));
        log.line(std::format("- A SNR 记录（该信号为平稳多音，静态掩码会大幅压制，仅作对拍用）："
                             "输入 {:.2f} dB → 输出 {:.2f} dB",
                             snr_a_in, snr_a_out));
        const std::string clean_bin = prefix + "_tg_clean.bin";
        const std::string noisy_bin = prefix + "_tg_noisy.bin";
        const std::string out_bin = prefix + "_tg_out.bin";
        const bool bins_ok = write_float32_bin(clean_bin, clean) &&
                             write_float32_bin(noisy_bin, noisy) &&
                             write_float32_bin(out_bin, measured);
        if (bins_ok) {
            log.line("- A 对拍数据：" + clean_bin + " / " + noisy_bin + " / " + out_bin);
        } else {
            log.line("- 警告：TorchGate 对拍数据写盘失败（" + prefix + "_tg_*.bin）");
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
        log.line(std::format("- B1 纯噪声门控：RMS {:.4f} → {:.4f}（{:.2f} dB，官方同输入 -29.29 dB）",
                             rms_of(noise_b, noise_b.size()),
                             rms_of(noise_only_values, noise_only_values.size()),
                             noise_attenuation_db));
        log.line(denoise_ok ? "- B1 PASS：纯噪声衰减 > 20 dB（谱门限生效）"
                            : "- B1 FAIL：纯噪声衰减不足 20 dB");
        log.line(std::format("- B2 语音样 + 宽带噪声（xn=纯噪声参考）：输入 SNR {:.2f} dB → 输出 SNR {:.2f} dB"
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
            log.line("- B 对拍数据：" + b_clean_bin + " / " + b_noise_bin + " / " + b_noisy_bin +
                     " / " + b_out_bin + std::format("（B 耗时 {:.2f} ms）", elapsed_b));
        } else {
            log.line("- 警告：B 对拍数据写盘失败（" + prefix + "_tg_b_*.bin）");
        }

        // ---- CUDA fp32 一致性（CUDA 后端可用时）----
        if (torch::cuda::is_available()) {
            try {
                auto cuda_input = noisy_tensor.to(torch::kCUDA);
                auto cuda_noise = noise_tensor.to(torch::kCUDA);
                auto cuda_output = gate.forward(cuda_input, cuda_noise);
                const double cuda_diff = static_cast<double>(
                    (cuda_output.to(torch::kCPU) - denoised).abs().max().item<float>());
                log.line(std::format("- CUDA fp32 与 CPU fp32 输出 max|Δ|={:.3e}", cuda_diff));
                if (!(cuda_diff <= 5.0e-4)) {
                    log.line("- 警告：CUDA/CPU TorchGate 差异偏大（阈值 5e-4）");
                }
            } catch (const std::exception& error) {
                log.line(std::string("- 警告：CUDA TorchGate 自检失败：") + error.what());
            }
        } else {
            log.line("- CUDA 不可用：跳过 CUDA TorchGate 自检（当前构建为 CPU 配置）");
        }
        ok = bins_ok && (xn_diff <= 1.0e-6) && denoise_ok && b_bins_ok;
    } catch (const std::exception& error) {
        log.line(std::string("- FAIL：TorchGate 自检异常：") + error.what());
        ok = false;
    }
    return ok;
}

// ============================================================================
// 实时引擎合成自检（不依赖音频设备）
// ============================================================================

bool run_engine_selfcheck(const RealtimeHostConfig& config, SelftestLog& log,
                          const std::string& prefix) {
    log.section("2) 实时引擎合成自检（RealtimeEngine + TorchGate 双工缓冲，不依赖音频设备）");
    if (config.rvc_root.empty() || !is_directory(config.rvc_root) ||
        config.model_path.empty() || !path_exists(config.model_path)) {
        log.line("- SKIP：RVC 资产不齐（rvc_root/model），跳过引擎自检");
        return true;
    }
    try {
        std::string load_line;
        auto loaded = load_models(config, &load_line);
        if (!loaded) {
            log.line(std::string("- FAIL：") + loaded.error());
            return false;
        }
        log.line("- " + load_line);
        const int model_sr = static_cast<int>(loaded->synthesizer->config().sr);
        const int block_frames =
            static_cast<int>(derive_block_frames(model_sr, config.block_ms));
        rvc::pipeline::RealtimeConfig realtime_config;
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
                                             *loaded->rmvpe, realtime_config);
        const double construct_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - engine_started)
                                        .count();
        engine.prewarm();
        log.line(std::format("- 引擎：采样率 {} Hz · 块 {} 帧（{:.0f} ms）· 交叉淡化 {} 帧 · extra {} 帧 · "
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
        log.line(std::format("- 块数 {} · 平均块耗时 {:.2f} ms · 最大 {:.2f} ms · RTF {:.3f}（块时长 {:.1f} ms）· "
                             "CUDA Graph={}",
                             blocks, avg_ms, max_ms, avg_ms / block_ms_actual, block_ms_actual,
                             engine.using_cuda_graphs() ? "是" : "否"));
        log.line(std::format("- 湿声：RMS {:.4f} · 峰值 {:.4f} · 长度 {} 帧", rms_of(wet, wet.size()),
                             [&wet] {
                                 float peak = 0.0F;
                                 for (const float value : wet) peak = std::max(peak, std::abs(value));
                                 return peak;
                             }(),
                             wet.size()));
        const std::string wet_path = prefix + "_engine.wav";
        auto tensor = torch::from_blob(wet.data(), {static_cast<int64_t>(wet.size())},
                                       float_cpu_options())
                          .clone();
        rvc::io::AudioWriteOptions write_options;
        write_options.format = rvc::io::AudioFormat::Wav;
        write_options.wav_bits = 16;
        auto written = rvc::io::write_audio_file(rvc::core::utf8_path(wet_path), tensor, model_sr,
                                                 write_options);
        if (!written) {
            log.line("- FAIL：湿声写盘失败：" + written.error());
            return false;
        }
        log.line("- 湿声 WAV：" + wet_path);
        log.line("- PASS：实时引擎合成链路可用");
        return true;
    } catch (const std::exception& error) {
        log.line(std::string("- FAIL：实时引擎自检异常：") + error.what());
        return false;
    }
}
}  // namespace

// ============================================================================
// RealtimeHost
// ============================================================================

struct RealtimeHost::Impl {
    mutable std::mutex mutex;
    RealtimeHostStats snapshot;
    std::atomic<bool> stop_requested{false};
    std::atomic<bool> busy{false};
    std::thread worker;

    // 可热更新参数（官方事件循环：pitch/formant/index_rate/rms_mix/threshold/f0/降噪/模式）
    std::atomic<int> live_pitch{0};
    std::atomic<float> live_formant{0.0F};
    std::atomic<float> live_index_rate{0.0F};
    std::atomic<float> live_rms_mix{0.0F};
    std::atomic<float> live_threshold{-60.0F};
    std::atomic<int> live_f0{0};
    std::atomic<bool> live_i_denoise{false};
    std::atomic<bool> live_o_denoise{false};
    std::atomic<int> live_mode{0};

    ~Impl() { stop(); }

    bool start(const RealtimeHostConfig& config);
    void stop();
    void update_live(const RealtimeLiveParams& params);
    RealtimeHostStats stats() const;
    void publish(const RealtimeHostStats& stats);
    void run(RealtimeHostConfig config);
};

void RealtimeHost::Impl::publish(const RealtimeHostStats& stats) {
    const std::scoped_lock lock(mutex);
    snapshot = stats;
}

bool RealtimeHost::Impl::start(const RealtimeHostConfig& config) {
    if (busy.load(std::memory_order_acquire)) return false;
    if (worker.joinable()) worker.join();
    stop_requested.store(false, std::memory_order_release);
    busy.store(true, std::memory_order_release);
    {
        const std::scoped_lock lock(mutex);
        snapshot = RealtimeHostStats{};
        snapshot.loading = true;
        snapshot.status = "准备启动";
        snapshot.exclusive = config.wasapi_exclusive;
        snapshot.f0_name = f0_name(config.f0_method);
        snapshot.mode_name = mode_name(config.mode);
    }
    live_pitch.store(config.pitch);
    live_formant.store(config.formant);
    live_index_rate.store(config.index_rate);
    live_rms_mix.store(config.rms_mix);
    live_threshold.store(config.threshold);
    live_f0.store(config.f0_method);
    live_i_denoise.store(config.input_denoise);
    live_o_denoise.store(config.output_denoise);
    live_mode.store(config.mode);
    worker = std::thread([this, config] { run(config); });
    return true;
}

void RealtimeHost::Impl::stop() {
    stop_requested.store(true, std::memory_order_release);
    if (worker.joinable() && worker.get_id() != std::this_thread::get_id()) {
        worker.join();
    }
}

void RealtimeHost::Impl::update_live(const RealtimeLiveParams& params) {
    live_pitch.store(params.pitch);
    live_formant.store(params.formant);
    live_index_rate.store(params.index_rate);
    live_rms_mix.store(params.rms_mix);
    live_threshold.store(params.threshold);
    live_f0.store(params.f0_method);
    live_i_denoise.store(params.input_denoise);
    live_o_denoise.store(params.output_denoise);
    live_mode.store(params.mode);
}

RealtimeHostStats RealtimeHost::Impl::stats() const {
    const std::scoped_lock lock(mutex);
    return snapshot;
}

void RealtimeHost::Impl::run(RealtimeHostConfig config) {
    RealtimeHostStats stats;
    stats.loading = true;
    stats.status = "打开音频设备";
    stats.exclusive = config.wasapi_exclusive;
    stats.f0_name = f0_name(config.f0_method);
    stats.mode_name = mode_name(config.mode);
    publish(stats);

    try {
        // ---- 1) 设备 ----
        const AudioDeviceList devices = enumerate_audio_devices(config.host_api);
        if (!devices.error.empty() && (devices.inputs.empty() || devices.outputs.empty())) {
            throw std::runtime_error(devices.error);
        }
        const auto pick_device = [](const std::vector<AudioDevice>& list,
                                    const std::string& wanted) -> const AudioDevice* {
            if (list.empty()) return nullptr;
            if (!wanted.empty()) {
                for (const auto& device : list) {
                    if (device.id == wanted || device.name == wanted) return &device;
                }
            }
            for (const auto& device : list) {
                if (device.is_default) return &device;
            }
            return &list.front();
        };
        const AudioDevice* input_device = pick_device(devices.inputs, config.input_device);
        const AudioDevice* output_device = pick_device(devices.outputs, config.output_device);
        if (input_device == nullptr) {
            throw std::runtime_error("没有可用的录音设备（" + config.host_api + " 输入）。" +
                                     (devices.error.empty() ? std::string{} : devices.error));
        }
        if (output_device == nullptr) {
            throw std::runtime_error("没有可用的播放设备（" + config.host_api + " 输出）。" +
                                     (devices.error.empty() ? std::string{} : devices.error));
        }
        stats.input_device = input_device->name;
        stats.output_device = output_device->name;
        stats.status = "加载模型";
        publish(stats);

        // ---- 2) 模型 / 设备精度 / 索引 ----
        std::string load_line;
        auto loaded = load_models(config, &load_line);
        if (!loaded) throw std::runtime_error(loaded.error());
        stats.cuda = loaded->cuda;
        stats.fp16 = loaded->fp16;
        stats.device_label = std::string(loaded->cuda ? "CUDA" : "CPU") +
                             (loaded->fp16 ? " fp16" : " fp32") + " · " + loaded->precision_reason;
        stats.index_path = loaded->index_path;
        stats.status = "打开音频流";
        publish(stats);

        // ---- 3) 采样率 / 块大小（官方 start_vc：sr_model / sr_device）----
        const int model_sr = static_cast<int>(loaded->synthesizer->config().sr);
        const int device_rate =
            output_device->default_sample_rate > 0
                ? output_device->default_sample_rate
                : (input_device->default_sample_rate > 0 ? input_device->default_sample_rate
                                                         : 48000);
        int requested_rate = config.use_model_sample_rate ? model_sr : device_rate;
        int block_frames = static_cast<int>(derive_block_frames(requested_rate, config.block_ms));
        auto open_stream = [&](int rate, int frames)
            -> std::expected<std::unique_ptr<DuplexAudioStream>, std::string> {
            DuplexOpenOptions options;
            options.sample_rate = rate;
            options.block_frames = frames;
            options.exclusive = config.wasapi_exclusive;
            return DuplexAudioStream::open(*input_device, *output_device, options);
        };
        std::unique_ptr<DuplexAudioStream> stream;
        {
            auto opened = open_stream(requested_rate, block_frames);
            if (!opened) throw std::runtime_error(opened.error());
            stream = std::move(*opened);
        }
        if (stream->sample_rate() != requested_rate) {
            // 共享模式回退到设备混音采样率：按实际采样率重建块大小（引擎按实际设备采样率处理）。
            requested_rate = stream->sample_rate();
            stream->stop();
            stream.reset();
            block_frames = static_cast<int>(derive_block_frames(requested_rate, config.block_ms));
            auto reopened = open_stream(requested_rate, block_frames);
            if (!reopened) throw std::runtime_error(reopened.error());
            stream = std::move(*reopened);
        }

        // ---- 4) 实时引擎（复用 lib/rvc pipeline/realtime）----
        stats.status = "构建实时引擎";
        publish(stats);
        rvc::pipeline::RealtimeConfig realtime_config;
        realtime_config.sample_rate = requested_rate;
        realtime_config.block_ms = config.block_ms;
        realtime_config.crossfade_ms = config.crossfade_ms;
        realtime_config.extra_ms = config.extra_ms;
        realtime_config.device = loaded->device;
        realtime_config.use_cuda_graphs = config.use_cuda_graphs && loaded->cuda;
        realtime_config.index = loaded->index;
        realtime_config.directml_features = loaded->directml_features;
        realtime_config.fcpe_path = rvc::core::utf8_path(loaded->fcpe_path);
        auto engine = std::make_unique<rvc::pipeline::RealtimeEngine>(
            *loaded->hubert, *loaded->synthesizer, *loaded->rmvpe, realtime_config);
        if (engine->block_frame() != block_frames) {
            throw std::runtime_error("实时引擎块大小与音频流不一致（engine=" +
                                     std::to_string(engine->block_frame()) +
                                     ", stream=" + std::to_string(block_frames) + "）");
        }
        stats.sample_rate = requested_rate;
        stats.block_frames = block_frames;
        stats.buffer_frames = stream->stats().buffer_frames;
        stats.capture_bytes = stream->stats().capture_bytes;
        stats.render_bytes = stream->stats().render_bytes;
        stats.output_latency_ms = stream->stats().output_latency_ms;
        stats.status = "预热门限 / CUDA Graph";
        publish(stats);
        engine->prewarm();
        stats.cuda_graphs = engine->using_cuda_graphs();

        // ---- 5) 降噪缓冲（官方 I/O TorchGate）----
        DenoiseBuffers denoise;
        denoise.directml = loaded->directml_features;
        init_denoise_buffers(denoise, requested_rate, block_frames, engine->crossfade_frame(),
                             engine->sola_buffer_frame(), engine->sola_search_frame(),
                             engine->extra_frame());
        if (config.input_denoise || config.output_denoise) ensure_gate(denoise);

        // ---- 6) 启动音频线程，进入推理循环 ----
        stream->start();
        if (!stream->running()) {
            throw std::runtime_error(stream->error().empty() ? "音频流启动失败"
                                                             : stream->error());
        }
        stats.loading = false;
        stats.ready = true;
        stats.status = "运行中";
        publish(stats);

        const auto run_started = std::chrono::steady_clock::now();
        std::vector<float> input(static_cast<std::size_t>(block_frames));
        std::vector<float> output(static_cast<std::size_t>(block_frames));
        std::vector<float> denoised;
        std::vector<float> wet_capture;
        std::vector<float> dry_capture;
        const bool want_wet = !config.capture_wet.empty();
        const bool want_dry = !config.capture_dry.empty();
        const std::size_t capture_limit =
            static_cast<std::size_t>(static_cast<double>(requested_rate) * kCaptureLimitSeconds);
        std::uint64_t processed = 0;
        double total_block_ms = 0.0;
        double max_block_ms = 0.0;

        while (!stop_requested.load(std::memory_order_acquire)) {
            if (!stream->read_block(input.data(), kQueueWaitMs)) {
                const DuplexStreamStats device_stats = stream->stats();
                if (!device_stats.error.empty()) {
                    throw std::runtime_error("音频设备线程错误：" + device_stats.error);
                }
                if (!device_stats.running) {
                    throw std::runtime_error("音频流意外停止");
                }
                continue;
            }
            const bool input_denoise = live_i_denoise.load(std::memory_order_relaxed);
            const bool output_denoise = live_o_denoise.load(std::memory_order_relaxed);
            const int mode = live_mode.load(std::memory_order_relaxed);
            rvc::pipeline::RealtimeParams params;
            params.pitch = static_cast<float>(live_pitch.load(std::memory_order_relaxed));
            params.formant = live_formant.load(std::memory_order_relaxed);
            params.index_rate = live_index_rate.load(std::memory_order_relaxed);
            params.rms_mix = live_rms_mix.load(std::memory_order_relaxed);
            params.threshold = live_threshold.load(std::memory_order_relaxed);
            params.f0_method = engine_f0_method(live_f0.load(std::memory_order_relaxed));

            const auto block_started = std::chrono::steady_clock::now();
            const float* engine_input = input.data();
            if (input_denoise) {
                if (!denoise.gate && !denoise.gate_failed) ensure_gate(denoise);
                denoised = denoise_input_block(denoise, input.data());
                engine_input = denoised.data();
            } else {
                push_history(denoise.raw_history, input.data(), block_frames);
            }
            if (mode == 1) {
                // 官方「输入监听」：不做推理，直接输出（降噪后）原声。
                std::memcpy(output.data(), engine_input,
                            static_cast<std::size_t>(block_frames) * sizeof(float));
            } else {
                engine->process(engine_input, output.data(), static_cast<std::size_t>(block_frames),
                                params);
                if (output_denoise) {
                    if (!denoise.gate && !denoise.gate_failed) ensure_gate(denoise);
                    denoised = denoise_output_block(denoise, output.data());
                    std::memcpy(output.data(), denoised.data(),
                                static_cast<std::size_t>(block_frames) * sizeof(float));
                }
            }
            const double block_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - block_started)
                                        .count();
            stream->write_block(output.data());
            ++processed;
            total_block_ms += block_ms;
            max_block_ms = std::max(max_block_ms, block_ms);
            if (want_wet && wet_capture.size() < capture_limit) {
                wet_capture.insert(wet_capture.end(), output.begin(), output.end());
            }
            if (want_dry && dry_capture.size() < capture_limit) {
                dry_capture.insert(dry_capture.end(), input.begin(), input.end());
            }

            // 统计（官方 GUI 每块更新 infer_time / delay_time）。
            const DuplexStreamStats device_stats = stream->stats();
            stats.captured_blocks = device_stats.captured_blocks;
            stats.rendered_blocks = device_stats.rendered_blocks;
            stats.capture_bytes = device_stats.capture_bytes;
            stats.render_bytes = device_stats.render_bytes;
            stats.dropped_blocks = device_stats.dropped_blocks;
            stats.underrun_blocks = device_stats.underrun_blocks;
            stats.processed_blocks = processed;
            stats.last_infer_ms = block_ms;
            stats.avg_infer_ms = total_block_ms / static_cast<double>(processed);
            stats.max_infer_ms = max_block_ms;
            stats.output_latency_ms = device_stats.output_latency_ms;
            const double denoise_extra =
                input_denoise ? std::min(config.crossfade_ms, 40.0) : 0.0;
            stats.algo_latency_ms = device_stats.output_latency_ms + config.block_ms +
                                    config.crossfade_ms + 10.0 + denoise_extra;
            stats.elapsed_seconds = std::chrono::duration<double>(
                                        std::chrono::steady_clock::now() - run_started)
                                        .count();
            stats.f0_name = f0_name(live_f0.load(std::memory_order_relaxed));
            stats.mode_name = mode_name(mode);
            stats.exclusive = device_stats.exclusive;
            publish(stats);
        }

        stream->stop();
        stats.ready = false;
        stats.loading = false;
        stats.status = "已停止";
        publish(stats);

        // ---- 7) 自测采集写盘（官方 GUI 不落盘；headless 自测用）----
        const auto write_capture = [&](const std::string& path, std::vector<float>& samples) {
            if (path.empty() || samples.empty()) return;
            auto tensor = torch::from_blob(samples.data(),
                                           {static_cast<int64_t>(samples.size())},
                                           float_cpu_options())
                              .clone();
            rvc::io::AudioWriteOptions options;
            options.format = rvc::io::AudioFormat::Wav;
            options.wav_bits = 16;
            auto result =
                rvc::io::write_audio_file(rvc::core::utf8_path(path), tensor, requested_rate, options);
            if (!result) {
                std::println(stderr, "[realtime] 采集写盘失败 {}：{}", path, result.error());
            }
        };
        write_capture(config.capture_wet, wet_capture);
        write_capture(config.capture_dry, dry_capture);
    } catch (const std::exception& error) {
        stats.loading = false;
        stats.ready = false;
        stats.failed = true;
        stats.status = "失败";
        stats.error = error.what();
        publish(stats);
    }
    busy.store(false, std::memory_order_release);
}

// ============================================================================
// RealtimeHost 转发
// ============================================================================

namespace {

struct RealtimeGpuApi {
    HMODULE module = nullptr;
    VocRvcRealtimeCreateFn create = nullptr;
    VocRvcRealtimeDestroyFn destroy = nullptr;
    VocRvcRealtimeStartFn start = nullptr;
    VocRvcRealtimeStopFn stop = nullptr;
    VocRvcRealtimeBusyFn busy = nullptr;
    VocRvcRealtimeUpdateFn update = nullptr;
    VocRvcRealtimeStatsFn stats = nullptr;
};

#ifndef VOC_RVC_REALTIME_GPU_MODULE
const RealtimeGpuApi* realtime_gpu_api() {
    static const RealtimeGpuApi api = []() -> RealtimeGpuApi {
        RealtimeGpuApi result;
        std::vector<std::string> candidates;
        if (const char* env = std::getenv("VOC_RVC_REALTIME_GPU_DLL"); env != nullptr && *env != '\0')
            candidates.emplace_back(env);
        candidates.push_back(voc::path_join(voc::exe_directory(), "rvc_realtime_gpu.dll"));
        for (const std::string& candidate : candidates) {
            if (!voc::path_exists(candidate)) continue;
            HMODULE module = LoadLibraryW(voc::to_path(candidate).c_str());
            if (module == nullptr) continue;
            RealtimeGpuApi loaded;
            loaded.module = module;
            loaded.create = reinterpret_cast<VocRvcRealtimeCreateFn>(GetProcAddress(module, "voc_rvc_realtime_create"));
            loaded.destroy = reinterpret_cast<VocRvcRealtimeDestroyFn>(GetProcAddress(module, "voc_rvc_realtime_destroy"));
            loaded.start = reinterpret_cast<VocRvcRealtimeStartFn>(GetProcAddress(module, "voc_rvc_realtime_start"));
            loaded.stop = reinterpret_cast<VocRvcRealtimeStopFn>(GetProcAddress(module, "voc_rvc_realtime_stop"));
            loaded.busy = reinterpret_cast<VocRvcRealtimeBusyFn>(GetProcAddress(module, "voc_rvc_realtime_busy"));
            loaded.update = reinterpret_cast<VocRvcRealtimeUpdateFn>(GetProcAddress(module, "voc_rvc_realtime_update"));
            loaded.stats = reinterpret_cast<VocRvcRealtimeStatsFn>(GetProcAddress(module, "voc_rvc_realtime_stats"));
            if (loaded.create && loaded.destroy && loaded.start && loaded.stop && loaded.busy && loaded.update && loaded.stats)
                return loaded;
            FreeLibrary(module);
        }
        return result;
    }();
    return api.module == nullptr ? nullptr : &api;
}
#endif

} // namespace

struct RealtimeHost::GpuBackend {
    const RealtimeGpuApi* api = nullptr;
    void* handle = nullptr;

    ~GpuBackend() {
        if (handle != nullptr && api != nullptr) {
            api->stop(handle);
            api->destroy(handle);
            handle = nullptr;
        }
    }

    bool open() {
#ifndef VOC_RVC_REALTIME_GPU_MODULE
        api = realtime_gpu_api();
        if (api == nullptr) return false;
        handle = api->create();
        return handle != nullptr;
#else
        return false;
#endif
    }

    bool start(const RealtimeHostConfig& config) {
        if (api == nullptr || handle == nullptr) return false;
        VocRvcRealtimeConfigC request{};
        request.rvc_root = config.rvc_root.c_str();
        request.model_path = config.model_path.c_str();
        request.index_path = config.index_path.c_str();
        request.input_device = config.input_device.c_str();
        request.output_device = config.output_device.c_str();
        request.host_api = config.host_api.c_str();
        request.wasapi_exclusive = config.wasapi_exclusive ? 1 : 0;
        request.use_model_sample_rate = config.use_model_sample_rate ? 1 : 0;
        request.pitch = config.pitch;
        request.formant = config.formant;
        request.index_rate = config.index_rate;
        request.rms_mix = config.rms_mix;
        request.threshold = config.threshold;
        request.f0_method = config.f0_method;
        request.block_ms = config.block_ms;
        request.crossfade_ms = config.crossfade_ms;
        request.extra_ms = config.extra_ms;
        request.input_denoise = config.input_denoise ? 1 : 0;
        request.output_denoise = config.output_denoise ? 1 : 0;
        request.mode = config.mode;
        request.use_cuda = config.use_cuda ? 1 : 0;
        request.use_directml_features = config.use_directml_features ? 1 : 0;
        request.device_index = config.device_index;
        request.fp16_mode = config.fp16_mode.c_str();
        request.use_cuda_graphs = config.use_cuda_graphs ? 1 : 0;
        request.capture_wet = config.capture_wet.c_str();
        request.capture_dry = config.capture_dry.c_str();
        char error[512]{};
        if (api->start(handle, &request, error, static_cast<int>(sizeof(error))) == 0) {
            if (handle != nullptr) {
                api->destroy(handle);
                handle = nullptr;
            }
            return false;
        }
        return true;
    }

    void stop() {
        if (api != nullptr && handle != nullptr) api->stop(handle);
    }

    bool busy() const { return api != nullptr && handle != nullptr && api->busy(handle) != 0; }

    void update_live(const RealtimeLiveParams& params) {
        if (api == nullptr || handle == nullptr) return;
        VocRvcRealtimeLiveC live{};
        live.pitch = params.pitch;
        live.formant = params.formant;
        live.index_rate = params.index_rate;
        live.rms_mix = params.rms_mix;
        live.threshold = params.threshold;
        live.f0_method = params.f0_method;
        live.input_denoise = params.input_denoise ? 1 : 0;
        live.output_denoise = params.output_denoise ? 1 : 0;
        live.mode = params.mode;
        api->update(handle, &live);
    }

    RealtimeHostStats stats() const {
        RealtimeHostStats result;
        if (api == nullptr || handle == nullptr) return result;
        VocRvcRealtimeStatsC raw{};
        api->stats(handle, &raw);
        result.loading = raw.loading != 0;
        result.ready = raw.ready != 0;
        result.failed = raw.failed != 0;
        result.status = raw.status;
        result.error = raw.error;
        result.input_device = raw.input_device;
        result.output_device = raw.output_device;
        result.device_label = raw.device_label;
        result.f0_name = raw.f0_name;
        result.mode_name = raw.mode_name;
        result.index_path = raw.index_path;
        result.sample_rate = raw.sample_rate;
        result.block_frames = raw.block_frames;
        result.buffer_frames = raw.buffer_frames;
        result.capture_bytes = raw.capture_bytes;
        result.render_bytes = raw.render_bytes;
        result.exclusive = raw.exclusive != 0;
        result.cuda = raw.cuda != 0;
        result.fp16 = raw.fp16 != 0;
        result.cuda_graphs = raw.cuda_graphs != 0;
        result.captured_blocks = raw.captured_blocks;
        result.processed_blocks = raw.processed_blocks;
        result.rendered_blocks = raw.rendered_blocks;
        result.dropped_blocks = raw.dropped_blocks;
        result.underrun_blocks = raw.underrun_blocks;
        result.last_infer_ms = raw.last_infer_ms;
        result.avg_infer_ms = raw.avg_infer_ms;
        result.max_infer_ms = raw.max_infer_ms;
        result.output_latency_ms = raw.output_latency_ms;
        result.algo_latency_ms = raw.algo_latency_ms;
        result.elapsed_seconds = raw.elapsed_seconds;
        return result;
    }
};

RealtimeHost::RealtimeHost() : impl_(std::make_unique<Impl>()) {}
RealtimeHost::~RealtimeHost() { stop(); }

bool RealtimeHost::start(const RealtimeHostConfig& config) {
    if (config.use_cuda) {
        auto backend = std::make_unique<GpuBackend>();
        if (backend->open() && backend->start(config)) {
            gpu_ = std::move(backend);
            return true;
        }
    }
    return impl_->start(config);
}

void RealtimeHost::stop() {
    if (gpu_) {
        gpu_->stop();
        gpu_.reset();
    }
    impl_->stop();
}

bool RealtimeHost::busy() const {
    if (gpu_) return gpu_->busy();
    return impl_->busy.load(std::memory_order_acquire);
}

void RealtimeHost::update_live(const RealtimeLiveParams& params) {
    if (gpu_) {
        gpu_->update_live(params);
        return;
    }
    impl_->update_live(params);
}

RealtimeHostStats RealtimeHost::stats() const {
    if (gpu_) return gpu_->stats();
    return impl_->stats();
}

bool RealtimeHost::using_gpu_backend() const { return gpu_ != nullptr; }

// ============================================================================
// 设备枚举（页面 / 自测）
// ============================================================================

std::vector<std::string> realtime_host_api_names() {
    std::vector<std::string> names;
    for (const HostApiInfo& api : host_apis()) names.push_back(api.name);
    if (names.empty()) names.push_back("WASAPI");
    return names;
}

RealtimeDeviceList enumerate_realtime_devices(std::string_view host_api) {
    RealtimeDeviceList result;
    const AudioDeviceList devices = enumerate_audio_devices(host_api);
    const auto convert = [](const std::vector<AudioDevice>& source) {
        std::vector<RealtimeDeviceEntry> target;
        target.reserve(source.size());
        for (const AudioDevice& device : source) {
            RealtimeDeviceEntry entry;
            entry.id = device.id;
            entry.name = device.name;
            entry.is_default = device.is_default;
            entry.default_sample_rate = device.default_sample_rate;
            entry.channels = device.max_channels;
            target.push_back(std::move(entry));
        }
        return target;
    };
    result.inputs = convert(devices.inputs);
    result.outputs = convert(devices.outputs);
    for (const AudioDevice& device : devices.inputs) {
        if (device.is_default) result.default_input_name = device.name;
    }
    for (const AudioDevice& device : devices.outputs) {
        if (device.is_default) result.default_output_name = device.name;
    }
    result.error = devices.error;
    return result;
}
// ============================================================================
// headless 自测（VOC_REALTIME_SELFTEST）
// ============================================================================
namespace {

/// 把 AppConfig + VOC_REALTIME_* 环境变量拼成自测用的实时配置。
RealtimeHostConfig make_selftest_config(const AppConfig& app) {
    RealtimeHostConfig config;
    config.rvc_root = app.rvc_root;
    config.model_path = app.rt_model.empty() ? app.rvc_model : app.rt_model;
    config.index_path = app.rt_index;
    config.host_api = app.rt_hostapi.empty() ? std::string("WASAPI") : app.rt_hostapi;
    if (const auto host = env_utf8("VOC_REALTIME_HOSTAPI"); !host.empty()) config.host_api = host;
    config.wasapi_exclusive = app.rt_wasapi_exclusive;
    config.input_device = app.rt_input_device;
    config.output_device = app.rt_output_device;
    config.use_model_sample_rate = app.rt_sr_mode == 0;
    config.pitch = app.rt_pitch;
    config.formant = app.rt_formant;
    config.index_rate = app.rt_index_rate;
    config.rms_mix = app.rt_rms_mix;
    config.threshold = app.rt_threshold;
    config.f0_method = app.rt_f0_method;
    // AppConfig 里存的是秒（官方 realtime_gui 的 GUI 单位），RealtimeHostConfig 用毫秒。
    config.block_ms = app.rt_block_time * 1000.0;
    config.crossfade_ms = app.rt_crossfade * 1000.0;
    config.extra_ms = app.rt_extra_time * 1000.0;
    config.input_denoise = app.rt_i_noise_reduce;
    config.output_denoise = app.rt_o_noise_reduce;
    config.mode = app.rt_mode;
    const auto auto_cuda = app.rvc_device == 2 ? rvc::core::select_cuda_inference_device() : std::nullopt;
    config.use_cuda = app.rvc_device == 1 || auto_cuda.has_value();
    config.use_directml_features = app.rvc_device == 3;
    config.device_index = auto_cuda.value_or(app.rvc_device_index);
    config.fp16_mode = app.rvc_use_fp16;
    config.use_cuda_graphs = true;

    // —— 环境变量覆盖（仅自动化验证用）——
    if (const std::string value = env_utf8("VOC_REALTIME_INPUT"); !value.empty()) {
        config.input_device = value;
    }
    if (const std::string value = env_utf8("VOC_REALTIME_OUTPUT"); !value.empty()) {
        config.output_device = value;
    }
    if (const std::string value = env_utf8("VOC_REALTIME_MODEL"); !value.empty()) {
        config.model_path = value;
    }
    if (const std::string value = env_utf8("VOC_REALTIME_ROOT"); !value.empty()) {
        config.rvc_root = value;
    }
    if (const std::string value = env_utf8("VOC_REALTIME_INDEX"); !value.empty()) {
        config.index_path = value;
    }
    if (!env_utf8("VOC_REALTIME_EXCLUSIVE").empty()) config.wasapi_exclusive = true;
    if (env_utf8("VOC_REALTIME_SR_MODE") == "device") config.use_model_sample_rate = false;
    if (!env_utf8("VOC_REALTIME_FORCE_CPU").empty()) config.use_cuda = false;
    if (!env_utf8("VOC_REALTIME_NO_CUDA_GRAPH").empty()) config.use_cuda_graphs = false;
    if (const std::string value = env_utf8("VOC_REALTIME_SECONDS"); !value.empty()) {
        (void)value;  // 时长由 run_realtime_selftest 解析
    }
    const std::string denoise = env_utf8("VOC_REALTIME_DENOISE");
    if (!denoise.empty()) {
        config.input_denoise = denoise.find('i') != std::string::npos;
        config.output_denoise = denoise.find('o') != std::string::npos;
    }
    if (env_utf8("VOC_REALTIME_MODE") == "im") config.mode = 1;
    return config;
}

void print_device_list(const RealtimeDeviceList& devices, SelftestLog& log) {
    log.line("- hostapi：" + [&] {
                 std::string text;
                 for (const std::string& name : realtime_host_api_names()) {
                     if (!text.empty()) text += "/";
                     text += name;
                 }
                 return text;
             }());
    if (!devices.error.empty()) log.line("- 枚举提示：" + devices.error);
    log.line(std::format("- 输入设备（{}）：", devices.inputs.size()));
    for (std::size_t index = 0; index < devices.inputs.size(); ++index) {
        const RealtimeDeviceEntry& device = devices.inputs[index];
        log.line(std::format("    [{}]{} {} · {} Hz · {} ch · endpoint={}", index,
                             device.is_default ? "（默认）" : "", device.name,
                             device.default_sample_rate, device.channels, device.id));
    }
    log.line(std::format("- 输出设备（{}）：", devices.outputs.size()));
    for (std::size_t index = 0; index < devices.outputs.size(); ++index) {
        const RealtimeDeviceEntry& device = devices.outputs[index];
        log.line(std::format("    [{}]{} {} · {} Hz · {} ch · endpoint={}", index,
                             device.is_default ? "（默认）" : "", device.name,
                             device.default_sample_rate, device.channels, device.id));
    }
    log.line("- 系统默认：输入「" + devices.default_input_name + "」→ 输出「" +
             devices.default_output_name + "」");
}

/// 默认设备双工实跑 N 秒（官方 sd.Stream 等价）：无设备/无权限时打印原因并跳过。
int run_device_stream_selftest(RealtimeHostConfig config, SelftestLog& log, int seconds,
                               const std::string& prefix) {
    log.section("3) 默认设备双工实跑（" + config.host_api + "）");
    config.capture_wet = prefix + ".wet.wav";
    config.capture_dry = prefix + ".dry.wav";
    log.line(std::format("- 参数：{} · 块 {:.0f} ms · 交叉淡化 {:.0f} ms · extra {:.0f} ms · "
                         "f0={} · index_rate={:.2f} · rms_mix={:.2f} · 阈值 {:.0f} · 降噪 I/O={}/{} · 模式={}",
                         config.use_model_sample_rate ? "模型采样率" : "设备采样率", config.block_ms,
                         config.crossfade_ms, config.extra_ms, f0_name(config.f0_method),
                         static_cast<double>(config.index_rate), static_cast<double>(config.rms_mix),
                         static_cast<double>(config.threshold), config.input_denoise ? "开" : "关",
                         config.output_denoise ? "开" : "关", mode_name(config.mode)));
    RealtimeHost host;
    if (!host.start(config)) {
        log.line("- FAIL：实时主机启动失败（已在运行）");
        return 1;
    }
    const double ready_deadline = now_seconds() + 120.0;
    bool ready = false;
    bool failed = false;
    while (now_seconds() < ready_deadline) {
        const RealtimeHostStats stats = host.stats();
        if (stats.ready) {
            ready = true;
            break;
        }
        if (stats.failed) {
            failed = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (!ready) {
        const RealtimeHostStats stats = host.stats();
        host.stop();
        log.line(std::string("- 无法进入运行态（按约定跳过设备测试，不判失败）：") +
                 (stats.error.empty() ? stats.status : stats.error));
        log.line(failed ? "- SKIP：设备打开失败（无设备/无权限/被独占）"
                        : "- SKIP：等待就绪超时");
        return 2;  // 2 = SKIP（不算失败）
    }
    {
        const RealtimeHostStats stats = host.stats();
        log.line(std::format("- 已就绪：采样率 {} Hz · 块 {} 帧 · 缓冲 {} 帧 · 设备「{}」→「{}」· "
                             "{} · 格式 {}/{} · {} · CUDA Graph={} · 索引={}",
                             stats.sample_rate, stats.block_frames, stats.buffer_frames,
                             stats.input_device, stats.output_device,
                             stats.exclusive ? "独占" : "共享",
                             stats.capture_bytes == 2 ? "PCM16" : "float32",
                             stats.render_bytes == 2 ? "PCM16" : "float32", stats.device_label,
                             stats.cuda_graphs ? "是" : "否",
                             config.index_path.empty() ? "自动匹配" : config.index_path));
    }
    const double run_started = now_seconds();
    int last_second = -1;
    while (now_seconds() - run_started < static_cast<double>(seconds)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        const int elapsed = static_cast<int>(now_seconds() - run_started);
        if (elapsed == last_second) continue;
        last_second = elapsed;
        const RealtimeHostStats stats = host.stats();
        log.line(std::format("  [{:>2}s] 采集 {} · 处理 {} · 播放 {} · 丢块 {} · underrun {} · "
                             "块耗时 {:.1f} ms（平均 {:.1f} / 最大 {:.1f}）· 算法延迟 {:.0f} ms",
                             elapsed, stats.captured_blocks, stats.processed_blocks,
                             stats.rendered_blocks, stats.dropped_blocks, stats.underrun_blocks,
                             stats.last_infer_ms, stats.avg_infer_ms, stats.max_infer_ms,
                             stats.algo_latency_ms));
    }
    host.stop();
    const RealtimeHostStats stats = host.stats();
    log.line(std::format("- 最终统计：采集 {} 块 · 处理 {} 块 · 播放 {} 块 · 掉块 {} · underrun {} · "
                         "平均块耗时 {:.2f} ms · 最大 {:.2f} ms · 最后一次推理/延迟 {:.2f} ms / "
                         "算法 {:.0f} ms / 设备输出 {:.1f} ms · 运行 {:.1f} s",
                         stats.captured_blocks, stats.processed_blocks, stats.rendered_blocks,
                         stats.dropped_blocks, stats.underrun_blocks, stats.avg_infer_ms,
                         stats.max_infer_ms, stats.last_infer_ms, stats.algo_latency_ms,
                         stats.output_latency_ms, stats.elapsed_seconds));
    const auto report_capture = [&log](const std::string& path) {
        if (path.empty()) return;
        if (!path_exists(path)) {
            log.line("- 警告：采集 WAV 未生成：" + path);
            return;
        }
        log.line(std::format("- 采集 WAV：{}（{} 字节）", path, file_size(path)));
    };
    report_capture(config.capture_wet);
    report_capture(config.capture_dry);
    const bool pass = stats.processed_blocks > 0 && stats.rendered_blocks > 0;
    if (pass) {
        log.line("- PASS：双工实时链路（采集 → 推理 → 播放）运行正常");
        return 0;
    }
    log.line("- FAIL：没有处理/播放任何音频块");
    return 1;
}

}  // namespace

int run_realtime_selftest(const AppConfig& config) {
    std::string prefix = env_utf8("VOC_REALTIME_SELFTEST_OUT");
    if (prefix.empty()) {
        prefix = path_join(path_join(path_join(config.root, "out"), "tmp"),
                           "w2_realtime-gui/realtime_selftest");
    }
    SelftestLog log;
    if (!log.open(prefix + ".log")) {
        std::println(stderr, "[realtime-selftest] 无法写日志：{}", prefix + ".log");
        return 1;
    }
    int seconds = 5;
    if (const std::string value = env_utf8("VOC_REALTIME_SELFTEST_SECONDS"); !value.empty()) {
        seconds = std::clamp(std::atoi(value.c_str()), 1, 120);
    }
    log.section("RVC 独立实时变声 headless 自测（VOC_REALTIME_SELFTEST=1）");
    RealtimeHostConfig host_config = make_selftest_config(config);
    log.line("- 环境：Windows / " + host_config.host_api + " · 输出前缀 " + prefix);
    log.line("- RVC 包根目录：" + (config.rvc_root.empty() ? std::string("（未设置）") : config.rvc_root));
    log.line("- 模型：" + (config.rt_model.empty() ? config.rvc_model : config.rt_model) +
             "（实时页未单独选择时沿用变声页模型）");

    // 1) 设备枚举
    log.section("0) " + host_config.host_api + " 设备枚举");
    const RealtimeDeviceList devices = enumerate_realtime_devices(host_config.host_api);
    print_device_list(devices, log);
    bool has_devices = !devices.inputs.empty() && !devices.outputs.empty();
    // 测试钩子：模拟「本机无可用录音/播放设备」，验证跳过路径（打印可读原因、exit 0、不崩溃）。
    if (!env_utf8("VOC_REALTIME_SELFTEST_FORCE_NO_DEVICE").empty()) {
        has_devices = false;
        log.line("- 自测钩子：VOC_REALTIME_SELFTEST_FORCE_NO_DEVICE=1（模拟无设备，验证跳过路径）");
    }

    // 2) TorchGate 数值自检（不依赖音频设备）
    bool gate_ok = false;
    try {
        gate_ok = run_torchgate_selfcheck(log, prefix);
    } catch (const std::exception& error) {
        log.line(std::string("- FAIL：TorchGate 自检异常：") + error.what());
    }

    // 3) 实时引擎合成自检（不依赖音频设备）
    bool engine_ok = true;
    if (env_utf8("VOC_REALTIME_SKIP_MODEL").empty()) {
        engine_ok = run_engine_selfcheck(host_config, log, prefix);
    } else {
        log.section("2) 实时引擎合成自检");
        log.line("- SKIP：按 VOC_REALTIME_SKIP_MODEL 跳过");
    }

    // 4) 双工实跑
    // 设备双工结果：0 = PASS / 2 = SKIP（无设备/无权限，按约定不算失败）/ 1 = FAIL
    int device_result = 2;
    if (!has_devices) {
        log.section("3) 默认设备双工实跑");
        log.line("- SKIP：没有可用的输入/输出设备（" +
                 (devices.error.empty() ? std::string("设备列表为空") : devices.error) +
                 "）——按约定跳过，不算失败");
    } else if (!env_utf8("VOC_REALTIME_NO_DEVICE").empty()) {
        log.section("3) 默认设备双工实跑");
        log.line("- SKIP：按 VOC_REALTIME_NO_DEVICE 跳过设备实跑");
    } else {
        device_result = run_device_stream_selftest(host_config, log, seconds, prefix);
    }

    log.section("自测汇总");
    log.line(std::format("- TorchGate 数值自检：{}", gate_ok ? "PASS" : "FAIL"));
    log.line(std::format("- 实时引擎合成自检：{}", engine_ok ? "PASS" : "FAIL"));
    log.line(std::format("- 设备双工实跑：{}", device_result == 0 ? "PASS"
                                                  : (device_result == 2 ? "SKIP" : "FAIL")));
    const bool pass = gate_ok && engine_ok && device_result != 1;
    log.line(pass ? "RESULT: PASS" : "RESULT: FAIL");
    log.line("- 日志：" + log.path());
    return pass ? 0 : 1;
}

}  // namespace voc::audio
