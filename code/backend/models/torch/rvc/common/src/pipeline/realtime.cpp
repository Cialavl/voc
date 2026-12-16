module;
#include <torch/torch.h>

#include <torch/nn/functional.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

module rvc.pipeline;
import std;
import rvc.core.api;
import rvc.io;
import rvc.models;
import rvc.models.dml;
import rvc.models.fcpe;

extern "C++" {
namespace rvc::pipeline {
namespace {

constexpr int64_t kSourceRate = 16000;  // HuBERT / RMVPE 采样率
constexpr int64_t kWindow = 160;        // 16 kHz 下 100 Hz 帧移
constexpr int64_t kFlowContext = 24;    // net_g.infer 的 flow_head = max(head - 24, 0)
constexpr int64_t kCacheFrames = 1024;  // Python RVC.cache_pitch / cache_pitchf 长度
constexpr double kPi = std::numbers::pi;
// torchaudio.transforms.Resample 的默认参数（installed torchaudio 2.4.x）
constexpr double kLowpassWidth = 6.0;
constexpr double kRolloff = 0.99;

void warn_once(const char* key, const std::string& message) {
    static std::set<std::string> warned_keys;
    if (warned_keys.insert(key).second) {
        std::fprintf(stderr, "[realtime] %s\n", message.c_str());
    }
}

/// Python round() 语义（half-to-even）；std::nearbyint 在默认舍入模式下一致。
int64_t python_round(double value) {
    return static_cast<int64_t>(std::nearbyint(value));
}

torch::TensorOptions float_options(torch::Device device) {
    return torch::TensorOptions().dtype(torch::kFloat32).device(device);
}

/// 宿主内存 → 设备张量（拷贝；不 alias 调用方 buffer）。
torch::Tensor host_to_device(const float* data, int64_t count, torch::Device device) {
    auto host = torch::from_blob(const_cast<float*>(data), {count},
                                 torch::TensorOptions().dtype(torch::kFloat32));
    return host.to(device).clone();
}

/// 等价 librosa.feature.rms(y, frame_length, hop_length)：
/// center=True / pad_mode="constant" / 每帧平方取均值再开方（float32）。
torch::Tensor rms_envelope(const torch::Tensor& y, int64_t frame_length, int64_t hop_length) {
    auto padded = torch::constant_pad_nd(y, {frame_length / 2, frame_length / 2}, 0.0);
    auto frames = padded.unfold(0, frame_length, hop_length);
    return frames.pow(2).mean(-1).sqrt();
}

/// F.interpolate([1,1,N] → size, mode="linear", align_corners) → [size]。
torch::Tensor interpolate_1d(const torch::Tensor& values, int64_t size, bool align_corners) {
    auto input = values.reshape({1, 1, -1});
    auto output = torch::nn::functional::interpolate(
        input, torch::nn::functional::InterpolateFuncOptions()
                   .size(std::vector<int64_t>{size})
                   .mode(torch::kLinear)
                   .align_corners(align_corners));
    return output.reshape({-1});
}

/// torchaudio.transforms.Resample 的 C++ 复刻。
///
/// 对齐 torchaudio 2.4.x 的 torchaudio.functional.resample / _get_sinc_resample_kernel：
///   lowpass_filter_width=6、rolloff=0.99、resampling_method="sinc_interp_hann"，
///   先按 gcd 约分，再生成多相 sinc kernel，用 stride=orig_reduced 的 conv1d 实现。
/// 注意：旧版 torchaudio（< 2.0）默认 sinc_interp_kaiser（beta=14.769656459379492），
/// 本工程参考数据由 torchaudio 2.4.1 生成，因此固定用 hann 窗。
class SincResampler {
 public:
    SincResampler(int64_t orig_freq, int64_t new_freq, torch::Device device)
        : orig_freq_(orig_freq), new_freq_(new_freq), device_(device) {
        if (orig_freq <= 0 || new_freq <= 0) {
            throw std::invalid_argument("SincResampler: frequencies must be positive");
        }
        if (orig_freq == new_freq) {
            identity_ = true;
            return;
        }
        const int64_t gcd = std::gcd(orig_freq, new_freq);
        orig_reduced_ = orig_freq / gcd;
        new_reduced_ = new_freq / gcd;

        const double base_freq =
            static_cast<double>(std::min(orig_reduced_, new_reduced_)) * kRolloff;
        width_ = static_cast<int64_t>(std::ceil(
            kLowpassWidth * static_cast<double>(orig_reduced_) / base_freq));
        // 与 torchaudio 在 dtype=float32 时的计算顺序保持一致（全程 float32）。
        const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
        auto idx = torch::arange(-width_, width_ + orig_reduced_, options) /
                   static_cast<double>(orig_reduced_);  // [K]
        auto t = torch::arange(0, -new_reduced_, -1, options).view({-1, 1, 1}) /
                     static_cast<double>(new_reduced_) +
                 idx.view({1, 1, -1});  // [new_reduced, 1, K]
        t = t * base_freq;
        t = t.clamp(-kLowpassWidth, kLowpassWidth);
        // window = torch.cos(t * pi / lowpass / 2) ** 2
        auto window = torch::pow(torch::cos(t * kPi / kLowpassWidth / 2.0), 2.0);
        t = t * kPi;
        auto kernels = torch::where(t.eq(0), torch::ones_like(t), torch::sin(t) / t);
        kernels = kernels * (window * (base_freq / static_cast<double>(orig_reduced_)));
        kernel_ = kernels.to(device);
    }

    /// waveform [..., N] float32 → [..., ceil(new_freq * N / orig_freq)]。
    torch::Tensor operator()(const torch::Tensor& waveform) const {
        if (identity_) {
            return waveform;
        }
        const auto sizes = waveform.sizes().vec();
        const int64_t length = sizes.back();
        auto flat = waveform.reshape({-1, length});
        auto padded =
            torch::constant_pad_nd(flat, {width_, width_ + orig_reduced_}, 0.0);
        auto conv = torch::nn::functional::conv1d(
            padded.unsqueeze(1), kernel_,
            torch::nn::functional::Conv1dFuncOptions().stride(
                std::vector<int64_t>{orig_reduced_}));
        auto resampled = conv.transpose(1, 2).reshape({flat.size(0), -1});
        const int64_t target = static_cast<int64_t>(
            std::ceil(static_cast<double>(new_freq_) * static_cast<double>(length) /
                      static_cast<double>(orig_freq_)));
        resampled = resampled.slice(1, 0, target);
        std::vector<int64_t> output_sizes = sizes;
        output_sizes.back() = resampled.size(1);
        return resampled.reshape(output_sizes);
    }

 private:
    int64_t orig_freq_ = 0;
    int64_t new_freq_ = 0;
    int64_t orig_reduced_ = 1;
    int64_t new_reduced_ = 1;
    int64_t width_ = 0;
    bool identity_ = false;
    torch::Device device_ = torch::kCPU;
    torch::Tensor kernel_;
};

/// 默认噪声源：生产环境等价于 torch.randn_like。
class DefaultNoiseProvider final : public NoiseProvider {
 public:
    torch::Tensor randn_like(const torch::Tensor& tensor) override {
        return torch::randn_like(tensor);
    }
};

/// 清音帧（f0 == 0）按相邻浊音帧线性插值（np.interp 语义：两端取端点值）。
void interpolate_unvoiced(std::vector<float>& f0) {
    const std::size_t count = f0.size();
    std::vector<std::size_t> voiced;
    voiced.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        if (f0[index] != 0.0F) {
            voiced.push_back(index);
        }
    }
    if (voiced.empty() || voiced.size() == count) {
        return;
    }
    for (std::size_t index = 0; index < count; ++index) {
        if (f0[index] != 0.0F) {
            continue;
        }
        auto it = std::lower_bound(voiced.begin(), voiced.end(), index);
        if (it == voiced.begin()) {
            f0[index] = f0[voiced.front()];
        } else if (it == voiced.end()) {
            f0[index] = f0[voiced.back()];
        } else {
            const std::size_t right = *it;
            const std::size_t left = *(it - 1);
            const double ratio =
                static_cast<double>(index - left) / static_cast<double>(right - left);
            f0[index] = static_cast<float>(f0[left] + (f0[right] - f0[left]) * ratio);
        }
    }
}

}  // namespace

// ============================================================================
// 实时 pm（Praat AC）f0 —— 对应 infer/rtrvc.py::RVC.get_f0 的 pm 分支
// ============================================================================
RealtimeF0 realtime_pm_f0(const std::vector<float>& audio_16k, double key_shift) {
    // 官方参数（rtrvc.py:169-188）：f0_min = 65，time_step = 0.01，pad 1.5/f0_min 秒。
    constexpr double kPitchFloor = 65.0;
    constexpr double kPitchCeiling = 1100.0;
    constexpr double kTimeStep = 0.01;
    constexpr double kVoicingThreshold = 0.6;
    if (audio_16k.empty()) {
        throw std::runtime_error("realtime pm: 输入缓冲为空");
    }
    const int64_t count = static_cast<int64_t>(audio_16k.size());
    // p_len = len(x) // 160 + 1（rtrvc.py:170）
    const int64_t p_len = count / kWindow + 1;
    // l_pad = ceil(1.5 / f0_min * 16000) = 370；r_pad = l_pad + 1 = 371（rtrvc.py:171-172）
    const int64_t l_pad =
        static_cast<int64_t>(std::ceil(1.5 / kPitchFloor * static_cast<double>(kSourceRate)));
    const int64_t r_pad = l_pad + 1;
    std::vector<float> padded(static_cast<std::size_t>(count + l_pad + r_pad), 0.0F);
    std::copy(audio_16k.begin(), audio_16k.end(),
              padded.begin() + static_cast<std::ptrdiff_t>(l_pad));

    models::pm::Options options;
    options.time_step = kTimeStep;
    options.pitch_floor = kPitchFloor;
    options.pitch_ceiling = kPitchCeiling;
    options.voicing_threshold = kVoicingThreshold;
    std::vector<float> f0 = models::pm::pitch_ac(padded, options);

    // f0 = np.pad(f0, (0, p_len - len(f0)))[:p_len]（rtrvc.py:174-177）
    f0.resize(static_cast<std::size_t>(p_len), 0.0F);
    // uv 插值（rtrvc.py:178-183；np.interp 端点钳制）
    interpolate_unvoiced(f0);
    // f0 *= pow(2, key_shift / 12)（rtrvc.py:187）
    const double factor = std::pow(2.0, key_shift / 12.0);
    std::vector<float> shifted(static_cast<std::size_t>(p_len), 0.0F);
    for (int64_t i = 0; i < p_len; ++i) {
        shifted[static_cast<std::size_t>(i)] =
            static_cast<float>(static_cast<double>(f0[static_cast<std::size_t>(i)]) * factor);
    }

    // get_f0_post（rtrvc.py:148-159）：torch float32 逐 op 复刻（coarse = round(mel)）
    const auto fine_tensor =
        torch::from_blob(shifted.data(), {p_len}, torch::TensorOptions().dtype(torch::kFloat32))
            .clone();
    const double f0_mel_min = 1127.0 * std::log(1.0 + 50.0 / 700.0);
    const double f0_mel_max = 1127.0 * std::log(1.0 + 1100.0 / 700.0);
    auto f0_mel = 1127.0 * torch::log(1.0 + fine_tensor / 700.0);
    const auto positive = f0_mel > 0.0;
    const auto scaled_mel = (f0_mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0;
    f0_mel = torch::where(positive, scaled_mel, f0_mel);
    f0_mel = torch::where(f0_mel <= 1.0, torch::ones_like(f0_mel), f0_mel);
    f0_mel = torch::where(f0_mel > 255.0, torch::full_like(f0_mel, 255.0), f0_mel);
    const auto coarse_tensor = torch::round(f0_mel).to(torch::kLong).to(torch::kCPU).contiguous();

    RealtimeF0 result;
    result.fine.assign(shifted.begin(), shifted.end());
    result.coarse.resize(static_cast<std::size_t>(p_len));
    const auto* coarse_ptr = coarse_tensor.data_ptr<int64_t>();
    for (int64_t i = 0; i < p_len; ++i) {
        result.coarse[static_cast<std::size_t>(i)] = coarse_ptr[i];
    }
    return result;
}

struct RealtimeEngine::Impl {
    Impl(const models::HubertModel& hubert_model,
         const models::Synthesizer& synthesizer_model,
         const models::Rmvpe* rmvpe_model,
         RealtimeConfig engine_config,
         NoiseProvider* noise);

    void prewarm();
    void process(const float* input, float* output, std::size_t frames, const RealtimeParams& params);

    torch::Tensor gate(const torch::Tensor& indata, double threshold) const;
    std::pair<torch::Tensor, torch::Tensor> get_f0(const torch::Tensor& audio, double key_shift,
                                                 int32_t method);
    torch::Tensor infer(const torch::Tensor& input_wav_res, const RealtimeParams& params);
    void reset_state();

    const models::HubertModel& hubert;
    const models::Synthesizer& synthesizer;
    std::optional<models::dml::SynthNetworks> directml_networks;
    const models::Rmvpe* rmvpe;
    std::unique_ptr<models::Rmvpe> switched_rmvpe;
    std::unique_ptr<models::Fcpe> fcpe;
    RealtimeConfig config;
    NoiseProvider* noise_provider = nullptr;
    std::unique_ptr<NoiseProvider> default_noise;

    // ---- dtype / CUDA Graph ----
    /// 模型 dtype（synthesizer.dtype()）；噪声与模型输入按它适配，其余内部缓冲保持 fp32。
    torch::ScalarType model_dtype = torch::kFloat32;
    /// CUDA Graph 开关：config.use_cuda_graphs && device 为 CUDA（CPU 构建/CPU 设备下忽略）。
    bool graph_enabled = false;
    bool hubert_graph_captured = false;
    bool netg_graph_captured = false;
    bool hubert_graph_failed = false;
    bool netg_graph_failed = false;
    std::unique_ptr<rvc::core::CudaGraphCache> graph_cache;

    // ---- 几何参数（全部与 RVCStreamEngine 的推导一致）----
    int64_t zc = 0;
    int64_t block_frame = 0;
    int64_t block_frame_16k = 0;
    int64_t crossfade_frame = 0;
    int64_t sola_buffer_frame = 0;
    int64_t sola_search_frame = 0;
    int64_t extra_frame = 0;
    int64_t total_frames = 0;
    int64_t input_res_frames = 0;
    int64_t skip_head = 0;
    int64_t return_length = 0;
    bool if_f0 = true;
    int64_t target_sr = 0;
    int64_t inter_channels = 0;
    int64_t upp = 1;  // prod(upsample_rates)

    // ---- 流式状态（都在 config.device 上）----
    torch::Tensor input_wav;
    torch::Tensor input_wav_res;
    torch::Tensor rms_buffer;
    torch::Tensor sola_buffer;
    torch::Tensor sola_den_kernel;
    torch::Tensor fade_in_window;
    torch::Tensor fade_out_window;
    torch::Tensor cache_pitch;
    torch::Tensor cache_pitchf;
    torch::Tensor index_vectors;  // FaissIndex::vectors() 缓存

    std::optional<SincResampler> resampler;         // 宿主采样率 → 16 kHz
    std::optional<SincResampler> output_resampler;  // target_sr → 宿主采样率
    std::map<int64_t, SincResampler> formant_resamplers;

    // ---- 每块参数（等价 Python 的 change_key/change_formant/change_index_rate）----
    double f0_up_key = 12.0;
    double formant_shift = 0.0;
    double index_rate = 0.0;
};

// ============================================================================
// 构造 / 状态
// ============================================================================

RealtimeEngine::Impl::Impl(const models::HubertModel& hubert_model,
                           const models::Synthesizer& synthesizer_model,
                           const models::Rmvpe* rmvpe_model,
                           RealtimeConfig engine_config,
                           NoiseProvider* noise)
    : hubert(hubert_model),
      synthesizer(synthesizer_model),
      rmvpe(rmvpe_model),
      config(std::move(engine_config)),
      noise_provider(noise) {
    if (config.directml_features && !config.device.is_cpu()) {
        throw std::invalid_argument("DirectML 实时特征需要 CPU 上的原生合成器");
    }
    if (config.sample_rate <= 0) {
        throw std::invalid_argument("RealtimeConfig.sample_rate 必须为正");
    }
    if (config.directml_features) directml_networks = synthesizer.directml_networks(*config.directml_features);
    if (config.block_ms <= 0.0) {
        throw std::invalid_argument("RealtimeConfig.block_ms 必须为正");
    }
    if (config.crossfade_ms < 0.0 || config.extra_ms < 0.0) {
        throw std::invalid_argument("RealtimeConfig.crossfade_ms / extra_ms 不能为负");
    }

    // ---- 与 RVCStreamEngine.__init__ 完全相同的几何推导 ----
    zc = std::max<int64_t>(1, config.sample_rate / 100);
    const auto scaled = [this](double milliseconds) {
        return python_round(milliseconds / 1000.0 * static_cast<double>(config.sample_rate) /
                            static_cast<double>(zc)) *
               zc;
    };
    block_frame = scaled(config.block_ms);
    block_frame_16k = 160 * block_frame / zc;
    crossfade_frame = scaled(config.crossfade_ms);
    // 参考实现：SOLA 重叠最多 40 ms，与音频回调块长无关。
    sola_buffer_frame = std::min<int64_t>(crossfade_frame, 4 * zc);
    sola_search_frame = zc;
    extra_frame = scaled(config.extra_ms);
    total_frames = extra_frame + crossfade_frame + sola_search_frame + block_frame;
    input_res_frames = 160 * total_frames / zc;
    skip_head = extra_frame / zc;
    return_length = (block_frame + sola_buffer_frame + sola_search_frame) / zc;
    if (block_frame <= 0 || block_frame_16k <= 0 || sola_buffer_frame <= 0 ||
        input_res_frames < kWindow) {
        throw std::invalid_argument("RealtimeConfig 推导出的缓冲尺寸非法");
    }

    if_f0 = synthesizer.config().if_f0 != 0;
    target_sr = synthesizer.config().sr;
    inter_channels = synthesizer.config().inter_channels;
    upp = 1;
    for (const int64_t rate : synthesizer.config().upsample_rates) {
        upp *= rate;
    }
    if (target_sr <= 0 || inter_channels <= 0 || upp <= 0) {
        throw std::invalid_argument("Synthesizer 的 config 非法（sr/inter_channels/upsample_rates）");
    }

    if (noise_provider == nullptr) {
        default_noise = std::make_unique<DefaultNoiseProvider>();
        noise_provider = default_noise.get();
    }

    // ---- dtype / CUDA Graph ----
    model_dtype = synthesizer.dtype();
    if (model_dtype != torch::kFloat32 && model_dtype != torch::kFloat16) {
        throw std::invalid_argument(
            "RealtimeEngine 只支持 float32/float16 模型（synthesizer.dtype() 非法）");
    }
    if (model_dtype == torch::kFloat16 && !config.device.is_cuda()) {
        throw std::invalid_argument(
            "RealtimeEngine 的 fp16 模型只支持 CUDA 设备（CPU 上 half 内核不可用）；"
            "请用 to(device) 以 float32 加载或把模型放到 CUDA");
    }
    graph_enabled = config.use_cuda_graphs && config.device.is_cuda();
    if (graph_enabled) {
        graph_cache = std::make_unique<rvc::core::CudaGraphCache>();
    }

    // ---- 流式缓冲（config.device）----
    const auto options = float_options(config.device);
    input_wav = torch::zeros({total_frames}, options);
    input_wav_res = torch::zeros({input_res_frames}, options);
    rms_buffer = torch::zeros({4 * zc}, options);
    sola_buffer = torch::zeros({sola_buffer_frame}, options);
    sola_den_kernel = torch::ones({1, 1, sola_buffer_frame}, options);
    fade_in_window = torch::pow(
        torch::sin(0.5 * kPi * torch::linspace(0.0, 1.0, sola_buffer_frame, options)), 2.0);
    fade_out_window = 1.0 - fade_in_window;
    cache_pitch = torch::zeros({kCacheFrames}, options.dtype(torch::kLong));
    cache_pitchf = torch::zeros({kCacheFrames}, options);

    resampler.emplace(config.sample_rate, kSourceRate, config.device);
    if (target_sr != config.sample_rate) {
        output_resampler.emplace(target_sr, config.sample_rate, config.device);
    }
}

void RealtimeEngine::Impl::reset_state() {
    input_wav.zero_();
    input_wav_res.zero_();
    rms_buffer.zero_();
    sola_buffer.zero_();
    cache_pitch.zero_();
    cache_pitchf.zero_();
}

void RealtimeEngine::Impl::prewarm() {
    // 参考实现：先跑一个 220 Hz 探测块预热算子/显存，随后把全部流式状态清零。
    const auto options = float_options(config.device);
    auto phase = torch::arange(block_frame, options);
    auto probe = 0.05 * torch::sin(2.0 * kPi * 220.0 * phase /
                                   static_cast<double>(config.sample_rate));
    auto probe_host = probe.to(torch::kCPU).contiguous();
    std::vector<float> scratch(static_cast<std::size_t>(block_frame), 0.0F);
    RealtimeParams params;
    params.f0_method = config.warmup_f0;
    process(probe_host.data_ptr<float>(), scratch.data(), static_cast<std::size_t>(block_frame),
            params);
    reset_state();
}

// ============================================================================
// gate（RVCStreamEngine.process 的 threshold > -60 分支）
// ============================================================================

torch::Tensor RealtimeEngine::Impl::gate(const torch::Tensor& indata, double threshold) const {
    // gated = append(rms_buffer, indata)（长度 4*zc + block_frame）
    auto gated = torch::cat({rms_buffer, indata});
    // librosa rms(frame_length=4*zc, hop_length=zc) → [1, frames]，参考实现取 [:, 2:]
    auto rms = rms_envelope(gated, 4 * zc, zc).slice(0, 2);
    // 滚动 rms_buffer 在静音之前更新（与参考实现顺序一致）
    auto updated_buffer = gated.slice(0, gated.numel() - 4 * zc).clone();

    // librosa.amplitude_to_db(ref=1.0, amin=1e-5, top_db=80)：ref=1 → 偏移 0
    auto db = 20.0 * torch::log10(torch::clamp_min(rms, 1e-5));
    db = torch::maximum(db, db.max() - 80.0);
    auto muted = (db < threshold).to(torch::kCPU);

    // 逐帧静音（帧数 ~13）：gated 是临时张量，可以原地改。
    const int64_t frame_count = muted.numel();
    for (int64_t index = 0; index < frame_count; ++index) {
        if (!muted[index].item<bool>()) {
            continue;
        }
        const int64_t begin = index * zc;
        const int64_t end = std::min<int64_t>((index + 1) * zc, gated.numel());
        if (begin >= end) {
            break;
        }
        gated.slice(0, begin, end).zero_();
    }
    rms_buffer.copy_(updated_buffer);

    // 参考实现写的是 gated[2*zc - zc//2:][zc//2:]，长度 = block_frame + 2*zc > block_frame
    // （该分支在 Python 里会因 shape mismatch 抛错，实际未被使用）。这里取最新的
    // block_frame 个样本（= 本块样本按门限静音），保持可用的流式语义。
    return gated.slice(0, gated.numel() - block_frame, gated.numel()).clone();
}

// ============================================================================
// f0（infer/rtrvc.py::get_f0 + get_f0_post）
// ============================================================================

std::pair<torch::Tensor, torch::Tensor> RealtimeEngine::Impl::get_f0(const torch::Tensor& audio,
                                                                     double key_shift,
                                                                     int32_t method) {
    // —— pm（2）：官方 rtrvc.py::get_f0 的 pm 分支；实时参数（floor 65 / 逐块 pad 370+371），
    //    计算在 CPU（Praat 同款 double ACF），返回时已是 get_f0_post（coarse + 移调后 Hz）。——
    if (method == 2) {
        const auto host = audio.to(torch::kCPU).to(torch::kFloat32).contiguous();
        std::vector<float> samples(static_cast<std::size_t>(host.numel()));
        if (!samples.empty()) {
            std::memcpy(samples.data(), host.data_ptr<float>(), samples.size() * sizeof(float));
        }
        const RealtimeF0 result = realtime_pm_f0(samples, key_shift);
        const int64_t count = static_cast<int64_t>(result.coarse.size());
        auto coarse = torch::from_blob(const_cast<int64_t*>(result.coarse.data()), {count},
                                       torch::TensorOptions().dtype(torch::kLong))
                          .clone()
                          .to(config.device);
        auto fine = torch::from_blob(const_cast<float*>(result.fine.data()), {count},
                                     torch::TensorOptions().dtype(torch::kFloat32))
                        .clone()
                        .to(config.device);
        return {coarse, fine};
    }

    std::vector<float> f0;
    if (method == 1) {
        if (!fcpe) {
            if (config.fcpe_path.empty()) {
                throw std::runtime_error("实时 FCPE 需要设置 RealtimeConfig.fcpe_path（assets/fcpe/fcpe.pt）");
            }
            auto loaded = models::Fcpe::load(config.fcpe_path, config.directml_features, config.device);
            if (!loaded) {
                throw std::runtime_error(loaded.error());
            }
            fcpe = std::move(*loaded);
        }
        // 图固定使用 16 kHz / float32 / local_argmax / threshold=0.006。
        f0 = fcpe->infer_from_audio(audio);
    } else {
        if (!rmvpe) {
            // PM/FCPE 启动时未创建 RMVPE 图，切换后在推理线程首次按需加载。
            auto checkpoint = io::load_checkpoint(config.rmvpe_path);
            if (!checkpoint) throw std::runtime_error("读取 RMVPE 失败：" + checkpoint.error());
            auto model = models::Rmvpe::load(*checkpoint);
            if (!model) throw std::runtime_error("加载 RMVPE 失败：" + model.error());
            (*model)->to(config.device, model_dtype);
            switched_rmvpe = std::move(*model);
            rmvpe = switched_rmvpe.get();
        }
        if (config.directml_features)
            f0 = rmvpe->decode(config.directml_features->rmvpe_salience(rmvpe->extract_mel(audio)), 0.03F);
        else
            f0 = rmvpe->infer_from_audio(audio, 0.03F);
    }
    const std::size_t count = f0.size();
    if (count == 0) {
        throw std::runtime_error(method == 1 ? "FCPE 没有返回任何 f0 帧" : "RMVPE 没有返回任何 f0 帧");
    }
    // uv 帧用线性插值补齐（np.interp 语义：两端取端点值）
    interpolate_unvoiced(f0);
    const double factor = std::pow(2.0, key_shift / 12.0);
    std::vector<float> shifted(count);
    for (std::size_t index = 0; index < count; ++index) {
        shifted[index] = static_cast<float>(static_cast<double>(f0[index]) * factor);
    }

    // get_f0_post：float32 逐 op 复刻（f0_mel 的 mask/缩放/round）
    auto f0_tensor = torch::from_blob(shifted.data(), {static_cast<int64_t>(count)},
                                      torch::TensorOptions().dtype(torch::kFloat32))
                         .clone()
                         .to(config.device)
                         .squeeze();
    const double f0_mel_min = 1127.0 * std::log(1.0 + 50.0 / 700.0);
    const double f0_mel_max = 1127.0 * std::log(1.0 + 1100.0 / 700.0);
    auto f0_mel = 1127.0 * torch::log(1.0 + f0_tensor / 700.0);
    auto positive = f0_mel > 0.0;
    auto scaled_mel = (f0_mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0;
    f0_mel = torch::where(positive, scaled_mel, f0_mel);
    f0_mel = torch::where(f0_mel <= 1.0, torch::ones_like(f0_mel), f0_mel);
    f0_mel = torch::where(f0_mel > 255.0, torch::full_like(f0_mel, 255.0), f0_mel);
    auto coarse = torch::round(f0_mel).to(torch::kLong);
    return {coarse, f0_tensor};
}

// ============================================================================
// 模型推理（infer/rtrvc.py::RVC.infer）
// ============================================================================

torch::Tensor RealtimeEngine::Impl::infer(const torch::Tensor& input_wav_res,
                                          const RealtimeParams& params) {
    // f0 方法与插件/协议一致：0=rmvpe, 1=fcpe, 2=pm。
    if (params.f0_method < 0 || params.f0_method > 2) {
        throw std::runtime_error(
            "f0_method=" + std::to_string(params.f0_method) +
            " 不支持：实时路径支持 rmvpe(0) / fcpe(1) / pm(2)");
    }

    // ---- 1) HuBERT 特征（v1: hidden_states[9]+final_proj / v2: last_hidden_state）----
    // 保留 HuBERT 输出精度，供索引混合及合成器使用。
    const bool version_v2 = synthesizer.config().version == "v2";
    const auto hubert_input = input_wav_res.unsqueeze(0);
    torch::Tensor feats;
    if (config.directml_features) {
        feats = config.directml_features->hubert_features(hubert_input, !version_v2);
    } else if (graph_enabled && !hubert_graph_failed) {
        try {
            feats = graph_cache->run(
                "realtime-hubert-extract", {hubert_input},
                [this, version_v2](const std::vector<torch::Tensor>& inputs) {
                    return hubert.extract(inputs[0], /*v1=*/!version_v2);
                });
            hubert_graph_captured = true;
        } catch (const std::exception& error) {
            hubert_graph_failed = true;
            warn_once("realtime-hubert-graph-fallback",
                      std::string("HuBERT CUDA Graph capture 失败，回退 eager：") + error.what());
        }
    }
    if (!feats.defined()) {
        feats = hubert.extract(hubert_input, /*v1=*/!version_v2);
    }
    // rtrvc.py: torch.cat((feats, feats[:, -1:, :]), 1)
    feats = torch::cat({feats, feats.slice(1, feats.size(1) - 1, feats.size(1))}, 1);

    // ---- 2) 可选索引检索（其余帧保持原样；仅 skip_head//2 之后的帧参与）----
    if (config.index && index_rate != 0.0) {
        if (!index_vectors.defined()) {
            index_vectors = config.index->vectors();  // [ntotal, d] 缓存
        }
        const int64_t start = skip_head / 2;
        if (start < feats.size(1)) {
            auto queries = feats[0].slice(0, start).to(torch::kCPU).to(torch::kFloat32).contiguous();
            auto [scores, ids] = config.index->search(queries, 8);
            if ((ids >= 0).all().item<bool>()) {
                // weight = np.square(1 / score)，按行归一
                auto weight = torch::pow(1.0 / scores, 2.0);
                weight = weight / weight.sum(1, /*keepdim=*/true);
                const int64_t rows = ids.size(0);
                const int64_t k = ids.size(1);
                const int64_t dim = index_vectors.size(1);
                auto gathered = index_vectors.index_select(0, ids.reshape({-1}))
                                    .reshape({rows, k, dim});
                auto mixed = (gathered * weight.unsqueeze(-1)).sum(1);  // [rows, dim] CPU
                auto mixed_device = mixed.to(feats.options()).unsqueeze(0);
                auto original = feats.slice(1, start);
                feats.slice(1, start)
                    .copy_(mixed_device * index_rate + (1.0 - index_rate) * original);
            } else {
                warn_once("index-invalid", "索引无效：必须使用 added_xxxx.index（检索已跳过）");
            }
        }
    } else if (index_rate != 0.0) {
        warn_once("index-missing", "index_rate != 0 但没有提供索引（检索已跳过）");
    }

    // ---- 3) f0 + pitch 缓存 ----
    const int64_t p_len = input_wav_res.numel() / kWindow;  // 特征帧数（100 Hz）
    const double factor = std::pow(2.0, formant_shift / 12.0);
    const int64_t return_length2 =
        static_cast<int64_t>(std::ceil(static_cast<double>(return_length) * factor));
    torch::Tensor pitch_coarse;
    torch::Tensor pitch_fine;
    if (if_f0) {
        // f0 提取窗（rtrvc.py:281-289）：
        //   rmvpe：5120 的整数倍对齐再减 160（官方 rm 分支的额外对齐）；
        //   fcpe / pm：block_frame_16k + 800（不额外对齐）。
        // 注意：Python RVC.infer 的 input_wav 就是 16 kHz 的 input_wav_res，所以窗口从 16 kHz 信号上取。
        const int64_t f0_extractor_frame =
            (params.f0_method == 0)
                ? (5120 * ((block_frame_16k + 800 - 1) / 5120 + 1) - 160)
                : (block_frame_16k + 800);
        auto segment = input_wav_res.slice(0, input_wav_res.numel() - f0_extractor_frame,
                                           input_wav_res.numel());
        auto [pitch, pitchf] = get_f0(segment, f0_up_key - formant_shift, params.f0_method);

        // cache_pitch[:-shift] = cache_pitch[shift:]
        const int64_t shift = block_frame_16k / kWindow;
        if (shift > 0 && shift < kCacheFrames) {
            auto moved_pitch = cache_pitch.slice(0, shift).clone();
            cache_pitch.slice(0, 0, kCacheFrames - shift).copy_(moved_pitch);
            auto moved_pitchf = cache_pitchf.slice(0, shift).clone();
            cache_pitchf.slice(0, 0, kCacheFrames - shift).copy_(moved_pitchf);
        }
        // cache_pitch[4 - n:] = pitch[3:-1]（Python 负索引）
        const int64_t pitch_count = pitch.size(0);
        const int64_t write_count = pitch_count - 4;
        int64_t write_start = 4 - pitch_count;
        if (write_start < 0) {
            write_start += kCacheFrames;
        }
        if (write_count > 0 && write_start >= 0 && write_start + write_count <= kCacheFrames) {
            cache_pitch.slice(0, write_start, write_start + write_count)
                .copy_(pitch.slice(0, 3, pitch_count - 1));
            cache_pitchf.slice(0, write_start, write_start + write_count)
                .copy_(pitchf.slice(0, 3, pitch_count - 1));
        }
        // cache_pitch[None, -p_len:] / cache_pitchf * return_length2 / return_length
        pitch_coarse = cache_pitch.slice(0, kCacheFrames - p_len, kCacheFrames).unsqueeze(0);
        pitch_fine = cache_pitchf.slice(0, kCacheFrames - p_len, kCacheFrames).unsqueeze(0) *
                     return_length2 / return_length;
    }

    // ---- 4) feats ×2 最近邻插值并截到 p_len ----
    auto feats_x2 = torch::nn::functional::interpolate(
                        feats.permute({0, 2, 1}),
                        torch::nn::functional::InterpolateFuncOptions()
                            .scale_factor(std::vector<double>{2.0})
                            .mode(torch::kNearest))
                        .permute({0, 2, 1});
    feats_x2 = feats_x2.slice(1, 0, std::min<int64_t>(p_len, feats_x2.size(1))).contiguous();
    // 说明：这里显式 contiguous。CUDA Graph 的输入会被 clone 成连续张量，若 eager 路径传
    // 的是 permute+slice 得到的非连续视图，同一个 linear/conv 会走不同的内核路径，graph
    // replay 与 eager 会出现 ~1e-6 量级差异并逐层放大。统一成连续布局后两者逐位一致。

    // ---- 5) net_g.infer(skip_head / return_length / return_length2)，噪声按序注入 ----
    // 噪声形状与 Python 的 randn_like 调用点一致：
    //   z 噪声：enc_p 输出 [1, inter_channels, p_len - flow_head]
    //   谐波源：SineGen 的 [1, f0_len * upp, 1]
    const int64_t flow_head = std::max<int64_t>(skip_head - kFlowContext, 0);
    const int64_t enc_len = p_len - flow_head;
    const int64_t f0_available = std::max<int64_t>(p_len - skip_head, 0);
    const int64_t f0_len = std::min<int64_t>(return_length, f0_available);
    if (enc_len <= 0 || f0_len <= 0) {
        throw std::runtime_error("realtime: skip_head/return_length 与 p_len 不匹配");
    }
    // z 噪声跟随模型精度。SineGen 在 float32 生成并混合谐波源噪声。
    const auto model_options = torch::TensorOptions().dtype(model_dtype).device(config.device);
    auto noise_dummy = torch::empty({1, inter_channels, enc_len}, model_options);

    models::Synthesizer::InferOptions infer_options;
    infer_options.skip_head = skip_head;
    infer_options.return_length = return_length;
    infer_options.return_length2 = return_length2;
    infer_options.noise = noise_provider->randn_like(noise_dummy);
    if (infer_options.noise.sizes() != noise_dummy.sizes()) {
        throw std::runtime_error("NoiseProvider 返回的 z 噪声形状与引擎请求不符");
    }
    infer_options.noise = infer_options.noise.to(config.device, model_dtype);
    if (if_f0) {
        // nono（if_f0=0）模型没有 SineGen，Python 侧也不会再调用 randn_like。
        auto source_dummy = torch::empty({1, f0_len * upp, 1}, model_options.dtype(torch::kFloat32));
        infer_options.source_noise = noise_provider->randn_like(source_dummy);
        if (infer_options.source_noise.sizes() != source_dummy.sizes()) {
            throw std::runtime_error("NoiseProvider 返回的谐波源噪声形状与引擎请求不符");
        }
        infer_options.source_noise = infer_options.source_noise.to(source_dummy.options());
    }

    const auto long_options = torch::TensorOptions().dtype(torch::kLong).device(config.device);
    auto lengths = torch::tensor({p_len}, long_options);
    auto sid = torch::tensor({0}, long_options);

    // net_g 实时推理。CUDA Graph 模式下噪声必须先由引擎生成并作为 graph 输入
    //（capture 内不能有随机算子，否则每块噪声被固化）。
    const auto run_netg = [&](const std::vector<torch::Tensor>& inputs) {
        models::Synthesizer::InferOptions opts;
        opts.skip_head = skip_head;
        opts.return_length = return_length;
        opts.return_length2 = return_length2;
        if (directml_networks) opts.directml = &*directml_networks;
        if (if_f0) {
            opts.noise = inputs[5];
            opts.source_noise = inputs[6];
            return synthesizer.infer(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], opts);
        }
        opts.noise = inputs[3];
        return synthesizer.infer(inputs[0], inputs[1], torch::Tensor(), torch::Tensor(),
                                 inputs[2], opts);
    };
    std::vector<torch::Tensor> netg_inputs;
    if (if_f0) {
        netg_inputs = {feats_x2, lengths, pitch_coarse, pitch_fine, sid,
                       infer_options.noise, infer_options.source_noise};
    } else {
        netg_inputs = {feats_x2, lengths, sid, infer_options.noise};
    }
    torch::Tensor synthesized;
    if (graph_enabled && !netg_graph_failed) {
        try {
            // return_length2 是捕获时固定的输出帧数，变化时输入张量形状可能相同。
            synthesized = graph_cache->run("realtime-netg-" + std::to_string(return_length2),
                                           netg_inputs, run_netg);
            netg_graph_captured = true;
        } catch (const std::exception& error) {
            netg_graph_failed = true;
            warn_once("realtime-netg-graph-fallback",
                      std::string("net_g CUDA Graph capture 失败，回退 eager：") + error.what());
        }
    }
    if (!synthesized.defined()) {
        synthesized = run_netg(netg_inputs);
    }
    auto audio = synthesized.squeeze(1).to(torch::kFloat);  // [1, N] @ target_sr（引擎内部 fp32）

    // ---- 6) formant 后处理（Resample(upp_res → target_sr/100)）----
    const int64_t base_res = target_sr / 100;
    const int64_t upp_res =
        static_cast<int64_t>(std::floor(factor * static_cast<double>(target_sr) / 100.0));
    if (upp_res != base_res) {
        if (upp_res <= 0) {
            throw std::runtime_error("realtime: formant 因子的重采样率非法");
        }
        auto it = formant_resamplers.find(upp_res);
        if (it == formant_resamplers.end()) {
            it = formant_resamplers
                     .emplace(upp_res, SincResampler(upp_res, base_res, config.device))
                     .first;
        }
        const int64_t limit = return_length * upp_res;
        auto sliced = audio.slice(1, 0, std::min<int64_t>(limit, audio.size(1)));
        audio = it->second(sliced);
    }
    return audio.squeeze(0);  // [N]
}

// ============================================================================
// 单块处理（RVCStreamEngine.process）
// ============================================================================

void RealtimeEngine::Impl::process(const float* input,
                                   float* output,
                                   std::size_t frames,
                                   const RealtimeParams& params) {
    if (frames != static_cast<std::size_t>(block_frame)) {
        throw std::invalid_argument("block mismatch: worker=" + std::to_string(block_frame) +
                                    ", request=" + std::to_string(frames));
    }
    if (input == nullptr || output == nullptr) {
        throw std::invalid_argument("RealtimeEngine::process 收到空缓冲");
    }
    torch::NoGradGuard no_grad;

    // Python 的 change_key / change_formant / change_index_rate（每块可不同）
    f0_up_key = static_cast<double>(params.pitch);
    formant_shift = static_cast<double>(params.formant);
    index_rate = static_cast<double>(params.index_rate);

    // ---- 1) 输入缓冲 + gate ----
    auto indata = host_to_device(input, block_frame, config.device);
    if (static_cast<double>(params.threshold) > -60.0) {
        indata = gate(indata, static_cast<double>(params.threshold));
    }
    // input_wav 左移一个块后追加本块
    auto shifted_wav = input_wav.slice(0, block_frame).clone();
    input_wav.slice(0, 0, total_frames - block_frame).copy_(shifted_wav);
    input_wav.slice(0, total_frames - block_frame, total_frames).copy_(indata);
    // input_wav_res 左移 block_frame_16k 后补新重采样结果
    auto shifted_res = input_wav_res.slice(0, block_frame_16k).clone();
    input_wav_res.slice(0, 0, input_res_frames - block_frame_16k).copy_(shifted_res);
    auto resample_input = input_wav.slice(0, total_frames - block_frame - 2 * zc, total_frames);
    auto resampled = (*resampler)(resample_input);
    resampled = resampled.slice(0, 160);  // 参考实现：16 kHz 的 10 ms 上下文
    input_wav_res
        .slice(0, input_res_frames - block_frame_16k, input_res_frames)
        .copy_(resampled.slice(0, resampled.numel() - block_frame_16k, resampled.numel()));

    // ---- 2) 模型推理（target_sr）----
    auto infer_wav = infer(input_wav_res, params);

    // ---- 3) 输出重采样（target_sr → 宿主采样率）----
    if (output_resampler.has_value()) {
        infer_wav = (*output_resampler)(infer_wav);
    }

    // ---- 4) rms mix（rvc_worker.py 的 librosa rms + F.interpolate(align_corners=True)）----
    if (static_cast<double>(params.rms_mix) < 1.0) {
        const int64_t length = infer_wav.numel();
        auto input_tail = input_wav.slice(0, extra_frame, total_frames);
        auto rms1 = rms_envelope(input_tail.slice(0, 0, std::min(length, input_tail.numel())),
                                 4 * zc, zc);
        rms1 = interpolate_1d(rms1, length + 1, /*align_corners=*/true).slice(0, 0, length);
        auto rms2 = rms_envelope(infer_wav, 4 * zc, zc);
        rms2 = interpolate_1d(rms2, length + 1, /*align_corners=*/true).slice(0, 0, length);
        rms2 = torch::maximum(rms2, torch::full_like(rms2, 1e-3));
        infer_wav =
            infer_wav * torch::pow(rms1 / rms2, 1.0 - static_cast<double>(params.rms_mix));
    }

    // ---- 5) SOLA ----
    auto conv_input =
        infer_wav.slice(0, 0, sola_buffer_frame + sola_search_frame).reshape({1, 1, -1});
    auto buffer_kernel = sola_buffer.reshape({1, 1, -1});
    auto cor_nom = torch::nn::functional::conv1d(conv_input, buffer_kernel);
    auto cor_den = torch::sqrt(
        torch::nn::functional::conv1d(conv_input.pow(2), sola_den_kernel) + 1e-8);
    const int64_t sola_offset =
        torch::argmax(cor_nom[0][0] / cor_den[0][0]).item<int64_t>();
    auto aligned = infer_wav.slice(0, sola_offset);
    if (aligned.numel() < block_frame + sola_buffer_frame) {
        throw std::runtime_error("realtime: SOLA 对齐后长度不足（infer_len=" +
                                 std::to_string(aligned.numel()) + "）");
    }
    auto fade_head = aligned.slice(0, 0, sola_buffer_frame);
    aligned.slice(0, 0, sola_buffer_frame)
        .copy_(fade_head * fade_in_window + sola_buffer * fade_out_window);
    sola_buffer.copy_(aligned.slice(0, block_frame, block_frame + sola_buffer_frame));

    // ---- 6) 输出（宿主内存 float32）----
    auto block_output = aligned.slice(0, 0, block_frame).to(torch::kCPU).contiguous();
    std::memcpy(output, block_output.data_ptr<float>(),
                static_cast<std::size_t>(block_frame) * sizeof(float));
}

// ============================================================================
// RealtimeEngine 转发
// ============================================================================

RealtimeEngine::RealtimeEngine(const models::HubertModel& hubert,
                               const models::Synthesizer& synthesizer,
                               const models::Rmvpe* rmvpe,
                               RealtimeConfig config,
                               NoiseProvider* noise)
    : impl_(std::make_unique<Impl>(hubert, synthesizer, rmvpe, std::move(config), noise)) {}

RealtimeEngine::~RealtimeEngine() = default;

RealtimeEngine::RealtimeEngine(RealtimeEngine&&) noexcept = default;

RealtimeEngine& RealtimeEngine::operator=(RealtimeEngine&&) noexcept = default;

void RealtimeEngine::prewarm() {
    impl_->prewarm();
}

void RealtimeEngine::process(const float* input,
                             float* output,
                             std::size_t frames,
                             const RealtimeParams& params) {
    impl_->process(input, output, frames, params);
}

int RealtimeEngine::sample_rate() const {
    return impl_->config.sample_rate;
}

int RealtimeEngine::block_frame() const {
    return static_cast<int>(impl_->block_frame);
}

torch::ScalarType RealtimeEngine::model_dtype() const {
    return impl_->model_dtype;
}

bool RealtimeEngine::using_cuda_graphs() const {
    return impl_->graph_enabled && impl_->hubert_graph_captured && impl_->netg_graph_captured &&
           !impl_->hubert_graph_failed && !impl_->netg_graph_failed;
}

int RealtimeEngine::latency_frames() const {
    // 与 RVCRealtimeVST 的 WorkerClient 一致：上报插件的时延 = 2 × block
    return static_cast<int>(2 * impl_->block_frame);
}

int RealtimeEngine::sola_buffer_frame() const {
    return static_cast<int>(impl_->sola_buffer_frame);
}

int RealtimeEngine::crossfade_frame() const {
    return static_cast<int>(impl_->crossfade_frame);
}

int RealtimeEngine::sola_search_frame() const {
    return static_cast<int>(impl_->sola_search_frame);
}

int RealtimeEngine::extra_frame() const {
    return static_cast<int>(impl_->extra_frame);
}

int RealtimeEngine::block_frame_16k() const {
    return static_cast<int>(impl_->block_frame_16k);
}

int RealtimeEngine::return_length() const {
    return static_cast<int>(impl_->return_length);
}

int RealtimeEngine::skip_head() const {
    return static_cast<int>(impl_->skip_head);
}

}  // namespace rvc::pipeline
} // extern "C++"
