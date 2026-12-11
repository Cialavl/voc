module;
#include <torch/torch.h>
#include <torch/types.h>

#include <cmath>
#include <cstdlib>
#include <cstdint>

#ifdef RVC_WITH_CUDA
#include <cuda_runtime_api.h>
#endif

module rvc.pipeline;
import std;
import rvc.core.api;
import rvc.models;
import rvc.models.dml;
import rvc.pipeline.pitch;

extern "C++" {
namespace rvc::pipeline {
namespace {

constexpr int64_t kWindow = 160;       // 16 kHz / 100 Hz
constexpr int64_t kSourceRate = 16000;

/// 设备比较：任意一侧未指定 index（如 torch::kCUDA）时只比较设备类型，语义等价于 cuda:0。
bool same_device(const torch::Device& lhs, const torch::Device& rhs) {
    if (lhs.type() != rhs.type()) {
        return false;
    }
    if (!lhs.has_index() || !rhs.has_index()) {
        return true;
    }
    return lhs.index() == rhs.index();
}

std::string dtype_name(torch::ScalarType dtype) {
    if (dtype == torch::kFloat32) {
        return "float32";
    }
    if (dtype == torch::kFloat16) {
        return "float16";
    }
    return "dtype#" + std::to_string(static_cast<int>(dtype));
}

torch::Tensor reflect_pad(const torch::Tensor& x, int64_t pad) {
    const auto samples = x.numel();
    if (pad <= 0 || samples == 0) return x;
    if (samples == 1) return x.repeat({1 + 2 * pad});
    if (samples <= pad) {
        // NumPy reflect repeats the reflection when the signal is shorter than the pad.
        const auto period = 2 * (samples - 1);
        const auto positions = torch::arange(-pad, samples + pad,
            torch::TensorOptions().dtype(torch::kLong).device(x.device()));
        const auto wrapped = torch::remainder(positions, period);
        return x.index_select(0, torch::minimum(wrapped, period - wrapped));
    }
    auto left = x.slice(0, 1, pad + 1).flip({0});
    auto right = x.slice(0, x.size(0) - pad - 1, x.size(0) - 1).flip({0});
    return torch::cat({left, x, right});
}

/// librosa.feature.rms(y, frame_length, hop_length) 的等价实现（center=True, pad_mode=constant）。
torch::Tensor rms_envelope(const torch::Tensor& y, int64_t frame_length, int64_t hop_length) {
    auto padded = torch::constant_pad_nd(y, {frame_length / 2, frame_length / 2}, 0.0);
    auto frames = padded.unfold(0, frame_length, hop_length);
    return frames.pow(2).mean(-1).sqrt();
}

torch::Tensor interpolate_to_length(const torch::Tensor& values, int64_t length) {
    auto input = values.reshape({1, 1, -1});
    auto out = torch::nn::functional::interpolate(
        input, torch::nn::functional::InterpolateFuncOptions()
                   .size(std::vector<int64_t>{length})
                   .mode(torch::kLinear)
                   .align_corners(false));
    return out.reshape({-1});
}

/// Python 的整数除法（向下取整）语义，用于 np.pad 的 pad_size 计算。
int64_t floor_div(int64_t numerator, int64_t denominator) {
    if (denominator <= 0) {
        throw std::invalid_argument("floor_div: denominator must be positive");
    }
    return (numerator >= 0) ? (numerator / denominator)
                            : -((-numerator + denominator - 1) / denominator);
}

/// 官方 infer/vc/pipeline.py::get_f0 的「按 p_len 居中补零 / 截断」：
///   pad_size = (p_len - len(f0) + 1) // 2
///   if pad_size > 0 or p_len - len(f0) - pad_size > 0:
///       f0 = np.pad(f0, [[pad_size, p_len - len(f0) - pad_size]], mode="constant")
/// # 之后 pipeline() 里的 pitch = pitch[:p_len] 负责截断（len(f0) >= p_len 时）。
/// 逐帧语义：pm 的帧数恒为 p_len-5（10 ms 帧率 + 0.06 s 窗），官方会左补 3、右补 2；
/// rmvpe 帧数通常 >= p_len，因此不补零、直接截断（与旧的 resize 行为一致）。
std::vector<float> pad_f0_to_p_len(std::vector<float> f0, int64_t p_len) {
    if (p_len <= 0) {
        throw std::invalid_argument("pad_f0_to_p_len: p_len must be positive");
    }
    const int64_t count = static_cast<int64_t>(f0.size());
    const int64_t pad_size = floor_div(p_len - count + 1, 2);
    const int64_t right_pad = p_len - count - pad_size;
    if (pad_size > 0 || right_pad > 0) {
        std::vector<float> padded(static_cast<size_t>(p_len), 0.0F);
        for (int64_t i = 0; i < count; ++i) {
            const int64_t target = i + pad_size;
            if (target >= 0 && target < p_len) {
                padded[static_cast<size_t>(target)] = f0[static_cast<size_t>(i)];
            }
        }
        return padded;
    }
    f0.resize(static_cast<size_t>(p_len));  // len(f0) > p_len：等价于后续 pitch[:p_len]
    return f0;
}

torch::Tensor make_pitch_tensor(const std::vector<int64_t>& coarse, torch::Device device) {
    return torch::from_blob(const_cast<int64_t*>(coarse.data()),
                            {1, static_cast<int64_t>(coarse.size())}, torch::kInt64)
        .clone()
        .to(device);
}

torch::Tensor make_pitchf_tensor(const std::vector<float>& fine, torch::Device device) {
    return torch::from_blob(const_cast<float*>(fine.data()),
                            {1, static_cast<int64_t>(fine.size())}, torch::kFloat32)
        .clone()
        .to(device);
}

/// prod(config.upsample_rates)：NSF 激励上采样乘积（48k 模型通常 12*10*2*2=480）。
int64_t upsample_product(const models::SynthesizerConfig& config) {
    int64_t product = 1;
    for (const int64_t rate : config.upsample_rates) {
        product *= rate;
    }
    return product;
}

}  // namespace

OfflineChunkProfile select_offline_chunk_profile(torch::ScalarType dtype,
                                                  std::optional<std::uint64_t> cuda_memory_bytes) {
    constexpr double bytes_per_gib = 1024.0 * 1024.0 * 1024.0;
    // configs/config.py: int(total_memory / GiB + 0.4) <= 4。
    if (cuda_memory_bytes && static_cast<double>(*cuda_memory_bytes) / bytes_per_gib + 0.4 < 5.0) {
        return {1, 5, 30, 32};
    }
    return dtype == torch::kHalf ? OfflineChunkProfile{3, 10, 60, 65}
                                : OfflineChunkProfile{1, 6, 38, 41};
}

void apply_device_chunk_profile(OfflineOptions& options) {
    std::optional<std::uint64_t> cuda_memory_bytes;
#ifdef RVC_WITH_CUDA
    if (options.device.is_cuda()) {
        cudaDeviceProp properties{};
        const int device_index = options.device.has_index() ? options.device.index() : 0;
        if (cudaGetDeviceProperties(&properties, device_index) == cudaSuccess) {
            cuda_memory_bytes = properties.totalGlobalMem;
        }
    }
#endif
    const auto profile = select_offline_chunk_profile(options.dtype, cuda_memory_bytes);
    options.x_pad = profile.pad;
    options.x_query = profile.query;
    options.x_center = profile.center;
    options.x_max = profile.max;
}

OfflinePipeline::OfflinePipeline(const models::HubertModel& hubert,
                                 const models::Synthesizer& synthesizer,
                                 const models::Rmvpe& rmvpe,
                                 OfflineOptions options,
                                 const models::Fcpe* fcpe)
    : OfflinePipeline(hubert, synthesizer, &rmvpe, std::move(options), fcpe) {}

OfflinePipeline::OfflinePipeline(const models::HubertModel& hubert,
                                 const models::Synthesizer& synthesizer,
                                 const models::Rmvpe* rmvpe,
                                 OfflineOptions options,
                                 const models::Fcpe* fcpe)
    : hubert_(&hubert),
      synthesizer_(&synthesizer),
      rmvpe_(rmvpe),
      fcpe_(fcpe),
      config_(synthesizer.config()),
      options_(std::move(options)),
      if_f0_(synthesizer.config().if_f0 != 0),
      nsf_upsample_(upsample_product(synthesizer.config())) {
    if (options_.backend == OfflineOptions::Backend::Dml) {
        throw std::invalid_argument(
            "OfflineOptions.backend=Dml 必须用 OfflinePipeline(DmlBackend, config, ...) 构造"
            "（DML 前向不使用 torch 模型对象）");
    }
    const char* graph_flag = std::getenv("RVC_OFFLINE_CUDA_GRAPH");
    if (options_.device.is_cuda() && graph_flag && std::string_view(graph_flag) == "1") {
        graph_cache_ = std::make_unique<core::CudaGraphCache>(8);
    }
    // —— 设备/精度一致性校验：模型必须由调用方先 to(device, dtype) ——
    // 精度只允许 float32/float16；fp16 在 CPU 上没有可用的 half 内核（模型类本身也会拒绝），
    // 因此在 pipeline 层提前给出带原因的 std::invalid_argument。
    if (options_.dtype != torch::kFloat32 && options_.dtype != torch::kHalf) {
        throw std::invalid_argument("OfflinePipeline 只支持 float32/float16 精度，收到 " +
                                    dtype_name(options_.dtype));
    }
    if (options_.dtype == torch::kHalf && !options_.device.is_cuda()) {
        throw std::invalid_argument(
            "OfflinePipeline 的 fp16 推理只支持 CUDA 设备（CPU 上 half 的卷积/矩阵乘内核不可用或"
            "极慢）；CPU 请用 dtype=float32，或把设备与三个模型都切到 CUDA");
    }
    if (!same_device(options_.device, synthesizer_->device())) {
        throw std::invalid_argument("OfflineOptions.device（" + options_.device.str() +
                                    "）与 Synthesizer 实际设备（" +
                                    synthesizer_->device().str() + "）不一致；请先 model->to(device, dtype)");
    }
    if (options_.dtype != synthesizer_->dtype()) {
        throw std::invalid_argument("OfflineOptions.dtype（" + dtype_name(options_.dtype) +
                                    "）与 Synthesizer 实际精度（" +
                                    dtype_name(synthesizer_->dtype()) +
                                    "）不一致；请先 model->to(device, dtype)");
    }
    if (!same_device(synthesizer_->device(), hubert_->device()) ||
        synthesizer_->dtype() != hubert_->dtype()) {
        throw std::invalid_argument("HuBERT 与 Synthesizer 的 device/dtype 不一致（HuBERT " +
                                    hubert_->device().str() + "/" + dtype_name(hubert_->dtype()) +
                                    "，Synthesizer " + synthesizer_->device().str() + "/" +
                                    dtype_name(synthesizer_->dtype()) +
                                    "）；请对三个模型统一调用 to(device, dtype)");
    }
    if (if_f0_ && options_.f0_method == "rmvpe" && !rmvpe_) {
        throw std::invalid_argument("当前音高提取方法需要加载 RMVPE");
    }
    if (rmvpe_ && (!same_device(synthesizer_->device(), rmvpe_->device()) ||
                   synthesizer_->dtype() != rmvpe_->dtype())) {
        throw std::invalid_argument("RMVPE 与 Synthesizer 的 device/dtype 不一致（RMVPE " +
                                    rmvpe_->device().str() + "/" + dtype_name(rmvpe_->dtype()) +
                                    "，Synthesizer " + synthesizer_->device().str() + "/" +
                                    dtype_name(synthesizer_->dtype()) +
                                    "）；请对三个模型统一调用 to(device, dtype)");
    }
}

OfflinePipeline::OfflinePipeline(std::shared_ptr<models::dml::DmlBackend> dml,
                                 models::SynthesizerConfig config,
                                 OfflineOptions options,
                                 const models::Rmvpe* rmvpe,
                                 const models::Fcpe* fcpe)
    : rmvpe_(rmvpe),
      fcpe_(fcpe),
      dml_(std::move(dml)),
      config_(std::move(config)),
      options_(std::move(options)),
      if_f0_(config_.if_f0 != 0),
      nsf_upsample_(upsample_product(config_)) {
    if (!dml_) {
        throw std::invalid_argument("DML 构造需要非空的 DmlBackend（先 models::dml::DmlBackend::load）");
    }
    options_.backend = OfflineOptions::Backend::Dml;
    options_.dml = dml_;
    if (options_.device.type() != torch::kCPU || options_.dtype != torch::kFloat32) {
        throw std::invalid_argument(
            "DML 后端只支持 torch CPU + float32（其余阶段仍是 CPU 上的 torch 实现；fp16/CUDA 请用 Torch 路径）");
    }
    if (if_f0_ && options_.f0_method == "rmvpe" && rmvpe_ == nullptr) {
        throw std::invalid_argument(
            "DML + f0_method=rmvpe 需要传入已加载的 Rmvpe（mel 前端与 decode 复用 C++ Rmvpe，"
            "网络前向走 ORT）");
    }
    if (if_f0_ && options_.f0_method == "fcpe" && fcpe_ == nullptr) {
        throw std::invalid_argument(
            "f0_method=fcpe 需要传入已加载的 Fcpe 模型（DML 模式下 FCPE 仍走 TorchScript CPU）");
    }
}

int OfflinePipeline::target_sample_rate() const {
    return static_cast<int>(config_.sr);
}

torch::Tensor OfflinePipeline::change_rms(const torch::Tensor& input_16k,
                                          const torch::Tensor& output,
                                          int target_sample_rate) const {
    const auto rate = options_.rms_mix_rate;
    auto rms1 = rms_envelope(input_16k, kSourceRate, kSourceRate / 2);
    auto rms2 = rms_envelope(output, target_sample_rate, target_sample_rate / 2);
    rms1 = interpolate_to_length(rms1, output.numel());
    rms2 = interpolate_to_length(rms2, output.numel());
    rms2 = torch::maximum(rms2, torch::full_like(rms2, 1e-6));
    auto scale = torch::pow(rms1, 1.0 - rate) * torch::pow(rms2, rate - 1.0);
    return output * scale;
}

torch::Tensor OfflinePipeline::vc(const torch::Tensor& audio0,
                                  const std::optional<torch::Tensor>& pitch,
                                  const std::optional<torch::Tensor>& pitchf,
                                  size_t chunk_index) const {
    const bool version_v2 = config_.version == "v2";
    // HubertModel::extract 的第二个参数是 v1（true = 256 维），与 config.version 相反；
    // DML 后端用 ORT 会话做同一前向（[N] 音频 → [1,T,C]）。
    auto feats = dml_ != nullptr
                     ? dml_->hubert_features(audio0, /*v1=*/!version_v2)
                     : hubert_->extract(audio0.unsqueeze(0), /*v1=*/!version_v2);  // [1,T,C]
    std::optional<torch::Tensor> feats0;
    if (if_f0_ && options_.protect < 0.5F && pitch.has_value() && pitchf.has_value()) {
        feats0 = feats.clone();
    }
    // 索引检索（infer/vc/pipeline.py::vc）：对每帧特征做 kNN 混合后再送生成器
    if (options_.index && options_.index_rate != 0.0F) {
        if (!index_vectors_.defined()) {
            index_vectors_ = options_.index->vectors();  // [ntotal, d] 缓存
        }
        auto queries = feats[0].to(torch::kCPU).to(torch::kFloat32).contiguous();  // [T, d]
        auto [scores, ids] = options_.index->search(queries, 8);
        // Python 直接做 index_vectors[ix]（numpy 负索引 -1 → 最后一行），且不检查 -1；
        // 这里保持同样语义：-1 映射到 ntotal-1，距离 FLT_MAX 的权重可忽略。
        auto wrapped = torch::where(ids < 0, ids + index_vectors_.size(0), ids);
        auto weight = torch::pow(1.0 / scores, 2.0);
        weight = weight / weight.sum(1, /*keepdim=*/true);
        const int64_t frames = ids.size(0);
        const int64_t k = ids.size(1);
        auto gathered = index_vectors_.index_select(0, wrapped.reshape({-1}))
                            .reshape({frames, k, index_vectors_.size(1)});
        auto mixed = (gathered * weight.unsqueeze(-1)).sum(1);  // [T, d]（CPU 侧检索）
        feats = mixed.unsqueeze(0).to(feats.device()) * options_.index_rate +
                (1.0 - options_.index_rate) * feats;
    }
    // Python：feats 与 feats0 都做 ×2 最近邻插值（F.interpolate(scale_factor=2, mode="nearest")）
    auto interpolate_x2 = [](const torch::Tensor& input) {
        return torch::nn::functional::interpolate(input.permute({0, 2, 1}),
                                                  torch::nn::functional::InterpolateFuncOptions()
                                                      .scale_factor(std::vector<double>{2.0})
                                                      .mode(torch::kNearest))
            .permute({0, 2, 1});
    };
    feats = interpolate_x2(feats);
    if (feats0.has_value()) {
        feats0 = interpolate_x2(*feats0);
    }
    int64_t p_len = audio0.numel() / kWindow;
    auto pitch_slice = pitch;
    auto pitchf_slice = pitchf;
    if (feats.size(1) < p_len) {
        p_len = feats.size(1);
        if (pitch_slice.has_value()) {
            pitch_slice = pitch_slice->slice(1, 0, p_len);
            pitchf_slice = pitchf_slice->slice(1, 0, p_len);
        }
    }
    if (feats0.has_value() && pitchf_slice.has_value()) {
        // 与 Python 一致：两个条件都基于原始 pitchf（原地两次赋值）
        const auto& fine = *pitchf_slice;
        auto pitchff = fine.clone();
        pitchff = torch::where(fine > 0.0, torch::ones_like(pitchff), pitchff);
        pitchff = torch::where(fine < 1.0, torch::full_like(pitchff, options_.protect), pitchff);
        pitchff = pitchff.unsqueeze(-1);
        feats = feats * pitchff + (*feats0) * (1.0 - pitchff);
        feats = feats.to(feats0->scalar_type());
    }
    const auto index_tensor_options =
        torch::TensorOptions().dtype(torch::kInt64).device(feats.device());
    auto lengths = torch::tensor({p_len}, index_tensor_options);
    auto sid = torch::tensor({options_.sid}, index_tensor_options);

    // 返回值形状 [1, 1, N]（torch 路径的 Synthesizer::infer / DML 路径的 ORT 会话一致），
    // 这里压成一维波形，后续按样本切片。
    torch::Tensor synthesized;
    if (dml_ != nullptr) {
        // 噪声由 pipeline 统一生成（与 torch 路径同 RNG 顺序/形状：先 z_noise 再 NSF 激励噪声），
        // 同一 seed 下与 torch CPU 路径逐样本一致，便于 DML vs CPU 端到端对拍。
        const auto float_cpu = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
        torch::Tensor z_noise;
        if (chunk_index < options_.z_noises.size()) {
            z_noise = options_.z_noises[chunk_index];
        } else {
            z_noise = torch::randn({1, config_.inter_channels, p_len}, float_cpu);
        }
        torch::Tensor source_noise;
        if (chunk_index < options_.source_noises.size()) {
            source_noise = options_.source_noises[chunk_index];
        } else {
            source_noise = torch::randn({1, p_len * nsf_upsample_, 1}, float_cpu);
        }
        synthesized =
            if_f0_ ? dml_->synthesize(feats, lengths, *pitch_slice, *pitchf_slice, sid, z_noise,
                                      source_noise)
                   : dml_->synthesize(feats, lengths, torch::Tensor(), torch::Tensor(), sid,
                                      z_noise, source_noise);
    } else {
        models::Synthesizer::InferOptions infer_options;
        if (chunk_index < options_.z_noises.size()) {
            infer_options.noise = options_.z_noises[chunk_index];
        }
        if (chunk_index < options_.source_noises.size()) {
            infer_options.source_noise = options_.source_noises[chunk_index];
        }
        if (graph_cache_) {
            // Generate noise once per chunk outside capture. Warmup and fallback
            // must consume the same inputs without advancing the RNG again.
            const auto frames = feats.size(1);
            if (!infer_options.noise.defined())
                infer_options.noise = torch::randn({1, config_.inter_channels, frames},
                    feats.options().dtype(options_.dtype));
            std::vector<torch::Tensor> inputs{feats, lengths, sid, infer_options.noise};
            if (if_f0_) {
                if (!infer_options.source_noise.defined())
                    infer_options.source_noise = torch::randn({1, pitchf_slice->size(1) * nsf_upsample_, 1},
                        feats.options().dtype(torch::kFloat32));
                inputs.insert(inputs.end(), {*pitch_slice, *pitchf_slice, infer_options.source_noise});
            }
            const std::string key = std::format("net_g-{}-{}", frames, p_len);
            const bool replay = graph_cache_->contains(key);
            try {
                synthesized = graph_cache_->run(key, inputs, [this](const auto& tensors) {
                    models::Synthesizer::InferOptions opts;
                    opts.noise = tensors[3];
                    if (if_f0_) opts.source_noise = tensors[6];
                    return synthesizer_->infer(tensors[0], tensors[1],
                        if_f0_ ? tensors[4] : torch::Tensor{}, if_f0_ ? tensors[5] : torch::Tensor{},
                        tensors[2], opts);
                });
                std::println("[offline] CUDA Graph {} {}", replay ? "replay" : "capture", key);
            } catch (const std::exception& error) {
                graph_cache_.reset();
                std::println(stderr, "[offline] CUDA Graph fallback: {}", error.what());
            }
        }
        if (!synthesized.defined())
            synthesized = synthesizer_->infer(feats, lengths, pitch_slice.value_or(torch::Tensor{}),
                pitchf_slice.value_or(torch::Tensor{}), sid, infer_options);
    }
    return synthesized.reshape({-1});
}

std::expected<torch::Tensor, std::string> OfflinePipeline::process(const torch::Tensor& audio_16k) const {
    try {
        // 说话人 ID 范围校验（n_spk > 0 的模型）：越界直接返回错误，避免在生成器内部报晦涩错误。
        const int64_t n_spk = config_.spk_embed_dim;
        if (n_spk > 0 && (options_.sid < 0 || options_.sid >= n_spk)) {
            return std::unexpected("sid " + std::to_string(options_.sid) +
                                   " 超出模型说话人范围 0.." + std::to_string(n_spk - 1));
        }
        // 官方 infer/vc/pipeline.py:177-181：未提供索引时静默跳过检索（index_rate 不生效），
        // 与实时管线 realtime.cpp:638-639（warn_once 后跳过）语义一致。
        // 显式提供但不存在/自动匹配失败的索引由 CLI（官方 infer/cli.py::resolve_index 同语义）、
        // GUI 与 rvc_api 入口负责提示或报错，不在库层阻断。
        const int64_t target_sr = config_.sr;
        const int64_t t_pad = kSourceRate * options_.x_pad;
        const int64_t t_pad2 = 2 * t_pad;
        const int64_t t_pad_tgt = target_sr * options_.x_pad;
        const int64_t t_query = kSourceRate * options_.x_query;
        const int64_t t_center = kSourceRate * options_.x_center;
        const int64_t t_max = kSourceRate * options_.x_max;

        const auto audio = core::highpass_48hz(audio_16k).to(options_.device);
        const auto energy_pad = reflect_pad(audio, kWindow / 2);
        std::vector<int64_t> opt_ts;
        if (audio.numel() > t_max) {
            // audio_sum[t] = sum_{i=0}^{kWindow-1} |energy_pad[t+i]|（与 Python 的循环等价）
            const auto absolute = energy_pad.abs();
            const auto cumulative = torch::cumsum(absolute, 0);
            auto audio_sum = cumulative.slice(0, kWindow, cumulative.numel()) -
                             cumulative.slice(0, 0, cumulative.numel() - kWindow);
            for (int64_t t = t_center; t < audio.numel(); t += t_center) {
                const int64_t begin = t - t_query;
                const int64_t end = t + t_query;
                if (begin < 0 || end > audio_sum.numel()) {
                    continue;
                }
                auto window = audio_sum.slice(0, begin, end);
                const int64_t argmin = window.argmin().item<int64_t>();
                opt_ts.push_back(t - t_query + argmin);
            }
        }

        const auto audio_pad = reflect_pad(audio, t_pad);
        const int64_t p_len = audio_pad.numel() / kWindow;
        std::optional<torch::Tensor> pitch;
        std::optional<torch::Tensor> pitchf;
        if (if_f0_) {
            // f0 方法分派：rmvpe（默认）/ pm（Praat AC 移植）/ fcpe（torchfcpe 导出图），
            // 官方 infer/vc/pipeline.py:78-123 的三种方法。
            std::vector<float> f0;
            if (options_.f0_method == "rmvpe") {
                if (dml_ != nullptr) {
                    // DML 分工（官方 infer/rmvpe.py DML 分支）：mel 前端在 CPU（复用 C++ Rmvpe 的
                    // float64 mel 实现），网络前向走 ORT，decode（cents→Hz）仍在 CPU。
                    const auto mel = rmvpe_->extract_mel(audio_pad);
                    const auto salience = dml_->rmvpe_salience(mel);
                    f0 = rmvpe_->decode(salience);
                } else {
                    f0 = rmvpe_->infer_from_audio(audio_pad);
                }
            } else if (options_.f0_method == "pm") {
                f0 = models::pm::pitch_ac(core::to_vector(audio_pad));
            } else if (options_.f0_method == "fcpe") {
                if (fcpe_ == nullptr) {
                    return std::unexpected(
                        "f0_method \"fcpe\" 需要加载 FCPE 模型（<rvc_root>/assets/fcpe/fcpe.pt）；"
                        "请先用 --fcpe 指定或确认 assets/fcpe/fcpe.pt 存在");
                }
                f0 = fcpe_->infer_from_audio(audio_pad);
            } else {
                return std::unexpected("f0_method \"" + options_.f0_method +
                                       "\" 不支持：仅支持 rmvpe / pm / fcpe");
            }
            // 官方 get_f0 的 p_len 居中补零/截断（pm 帧数比 p_len 少 5）。
            f0 = pad_f0_to_p_len(std::move(f0), p_len);
            auto [coarse, fine] = f0_to_pitch(std::move(f0), options_.f0_up_key);
            pitch = make_pitch_tensor(coarse, options_.device);
            pitchf = make_pitchf_tensor(fine, options_.device);
        }

        std::vector<torch::Tensor> pieces;
        int64_t s = 0;
        size_t chunk_index = 0;
        for (int64_t t_raw : opt_ts) {
            const int64_t t = t_raw / kWindow * kWindow;
            const auto audio0 = audio_pad.slice(0, s, t + t_pad2 + kWindow);
            std::optional<torch::Tensor> chunk_pitch;
            std::optional<torch::Tensor> chunk_pitchf;
            if (if_f0_) {
                chunk_pitch = pitch->slice(1, s / kWindow, (t + t_pad2) / kWindow);
                chunk_pitchf = pitchf->slice(1, s / kWindow, (t + t_pad2) / kWindow);
            }
            const auto out = vc(audio0, chunk_pitch, chunk_pitchf, chunk_index++);
            pieces.push_back(out.slice(0, t_pad_tgt, out.numel() - t_pad_tgt));
            s = t;
        }
        {
            const auto audio0 = audio_pad.slice(0, s, audio_pad.numel());
            std::optional<torch::Tensor> chunk_pitch;
            std::optional<torch::Tensor> chunk_pitchf;
            if (if_f0_) {
                const int64_t start = s / kWindow;
                chunk_pitch = pitch->slice(1, start, pitch->size(1));
                chunk_pitchf = pitchf->slice(1, start, pitchf->size(1));
            }
            const auto out = vc(audio0, chunk_pitch, chunk_pitchf, chunk_index++);
            pieces.push_back(out.slice(0, t_pad_tgt, out.numel() - t_pad_tgt));
        }
        auto converted = torch::cat(pieces, 0);
        if (converted.numel() == 0) return std::unexpected("RVC 推理未生成音频帧");
        if (options_.rms_mix_rate != 1.0F) {
            converted = change_rms(audio, converted, static_cast<int>(target_sr));
        }
        if (target_sr != options_.resample_sr && options_.resample_sr >= kSourceRate) {
            core::Audio tmp{static_cast<int>(target_sr), converted};
            auto resampled = core::resample(tmp, options_.resample_sr);
            if (!resampled) {
                return std::unexpected(resampled.error());
            }
            converted = resampled->samples;
        }
        return converted;
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"offline pipeline failed: "} + error.what());
    }
}

}  // namespace rvc::pipeline
} // extern "C++"
