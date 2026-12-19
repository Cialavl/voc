module;
#include <torch/torch.h>
#include <torch/cuda.h>
#include <torch/utils.h>
#include <ATen/DeviceAccelerator.h>
#include <cstring>

// R02/R21 纯规则（头文件实现，不依赖 voc_rvc_service_modules；见该头文件说明）。
#include "backend/compute/rvc/contracts/rvc_offline_rules.h"

module voc.rvc.backend;
import std;
import rvc.core.api;
import rvc.engine;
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
import rvc.runtime;

#include "backend/models/torch/rvc/common/src/models/detail/torch_mapping.h"

extern "C++" {
namespace voc::rvc_backend {
namespace {

template<class T>
T unwrap(std::expected<T, std::string> value, const std::string& what) {
    if (!value) throw std::runtime_error(what + "：" + value.error());
    return std::move(*value);
}

std::string join_path(const std::string& a, const std::string& b) { return path_join(a, b); }

// 按 rvc_offline_rules.h 的资源列表返回第一条缺失的必需资源提示（与资产目录同一列表/提示）；
// 全部存在返回空串。
std::string first_missing_required_asset(const std::string& rvc_root, bool model_has_f0,
                                         const std::string& f0_method, bool directml) {
    voc::RvcAssetSelection selection;
    selection.model_has_f0 = model_has_f0;
    selection.f0_method = f0_method;
    selection.directml = directml;
    for (const auto& spec : voc::rvc_required_assets(selection)) {
        if (!spec.required) continue;
        const std::string full = path_join(rvc_root, spec.relative_path);
        if (!path_exists(full)) return voc::rvc_missing_asset_message(spec, full);
    }
    return {};
}

torch::Tensor cpu_tensor(std::span<const float> samples) {
    auto tensor = torch::empty({static_cast<std::int64_t>(samples.size())},
                               torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
    if (!samples.empty()) {
        std::memcpy(tensor.data_ptr<float>(), samples.data(), samples.size() * sizeof(float));
    }
    return tensor;
}

HostAudio to_host_audio(const rvc::core::Audio& audio) {
    auto values = audio.samples.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
    HostAudio result;
    result.sample_rate = audio.sample_rate;
    const auto* data = values.data_ptr<float>();
    result.samples.assign(data, data + values.numel());
    return result;
}

}  // namespace

std::expected<OfflineDevicePlan, std::string> resolve_offline_device(
    OfflineBackendRequest& request, const std::function<void(const std::string&, int)>& log) {
    const auto note = [&](const std::string& message, int level) {
        if (log) log(message, level);
    };
    bool use_cuda = request.use_cuda;
    bool use_directml = request.use_directml;
    if (request.automatic_device) {
        const auto cuda = rvc::core::select_cuda_inference_device();
        use_cuda = cuda.has_value();
        use_directml = !cuda;
        request.device_index = cuda.value_or(0);
    }
    if (use_cuda) {
        try {
            auto probe = torch::zeros({1}, torch::TensorOptions().dtype(torch::kFloat32)
                                                  .device(torch::Device(torch::kCUDA, request.device_index)));
            (void)probe;
        } catch (const std::exception& error) {
            const std::string detail = std::string(error.what());
            note("CUDA 不可用：" + detail, 3);
            if (!request.automatic_device) {
                return std::unexpected("显式 CUDA 请求失败：" + detail);
            }
            use_cuda = false;
            use_directml = request.automatic_device;
            if (use_directml) request.device_index = 0;
        }
    }
    request.use_cuda = use_cuda;

    // 精度三态与官方设备规则（既有策略原样迁移；只看本次请求）。
    std::string mode_text = request.fp16_mode;
    const bool legacy_requested = request.use_fp16;
    if (mode_text.empty()) {
        mode_text = legacy_requested ? "on" : "off";
    } else if (legacy_requested) {
        mode_text = "on";
    }
    const auto precision_mode =
        rvc::core::parse_precision_mode(mode_text).value_or(rvc::core::PrecisionMode::Auto);
    const auto precision = rvc::core::resolve_precision(precision_mode, use_cuda, request.device_index);
    const bool use_fp16 = use_cuda && precision.use_fp16;

    OfflineDevicePlan plan;
    plan.use_cuda = use_cuda;
    plan.use_directml = use_directml;
    plan.use_fp16 = use_fp16;
    plan.device_index = request.device_index;
    plan.device = use_cuda
        ? rvc::Device::cuda(static_cast<rvc::DeviceIndex>(request.device_index))
        : rvc::Device::cpu();
    plan.dtype = use_fp16 ? rvc::DataType::Float16 : rvc::DataType::Float32;
    plan.precision_mode_name = std::string(rvc::core::precision_mode_name(precision_mode));
    plan.precision_reason = precision.reason;
    return plan;
}

struct OfflineBackend::Impl {
    struct State {
        rvc::Device project_device = rvc::Device::cpu();
        rvc::DataType project_dtype = rvc::DataType::Float32;
        torch::Device device{torch::kCPU};
        torch::ScalarType dtype = torch::kFloat32;
        bool cuda_model = false;
        std::shared_ptr<rvc::models::dml::DmlBackend> dml;
        std::unique_ptr<rvc::models::HubertModel> hubert;
        std::unique_ptr<rvc::models::Rmvpe> rmvpe;
        std::unique_ptr<rvc::models::Fcpe> fcpe;   // 仅本次请求有效 f0_method=="fcpe" 时惰性加载
        std::shared_ptr<rvc::models::Synthesizer> synthesizer;
        std::shared_ptr<const rvc::index::FaissIndex> index;
        int target_sample_rate = 48000;
        int speaker_count = 0;
        bool model_has_f0 = true;
        // R02：只保存设备档默认切段参数（load 时 apply_device_chunk_profile 的结果）；
        // 其余管线选项（音高/索引率/保护/RMS/重采样/sid/f0 方法/x_* 覆盖/seed）由 convert 按当前请求重建。
        int x_pad = 1;
        int x_query = 6;
        int x_center = 38;
        int x_max = 41;
    };
    std::unique_ptr<State> state;

    ~Impl() { release(); }
    void release() {
        const bool had_cuda_model = state && state->cuda_model;
        state.reset();
        if (had_cuda_model) at::accelerator::emptyCache();
    }
};

OfflineBackend::OfflineBackend() : impl_(std::make_unique<Impl>()) {}
OfflineBackend::~OfflineBackend() = default;

std::expected<OfflineModelInfo, std::string> OfflineBackend::load(
    const OfflineBackendRequest& request, const OfflineDevicePlan& plan,
    const std::string& resolved_index_path,
    const std::function<void(const std::string&, int)>& log,
    const std::function<void(float, const std::string&)>& progress) {
    const auto note = [&](const std::string& message, int level) {
        if (log) log(message, level);
    };
    const auto report = [&](float fraction, const std::string& stage) {
        if (progress) progress(fraction, stage);
    };
    try {
        impl_->release();
        auto state = std::make_unique<Impl::State>();
        state->project_device = plan.device;
        state->project_dtype = plan.dtype;
        state->device = rvc::detail::to_torch(plan.device);
        state->dtype = rvc::detail::to_torch(plan.dtype);
        state->cuda_model = plan.use_cuda;

        // R21：特征阶段资源（HuBERT 权重 + 配置）与模型权重存在性预检，与资产目录同一列表/提示。
        // 此时尚未解析权重，不知道 if_f0，先只查特征阶段；音高阶段在 if_f0 确定后按请求算法再查。
        if (const std::string missing = first_missing_required_asset(request.rvc_root, false, "none", false);
            !missing.empty()) {
            throw std::runtime_error(missing);
        }
        if (!path_exists(request.model_path)) {
            throw std::runtime_error("模型不存在：" + request.model_path);
        }
        const std::string hubert_bin = join_path(request.rvc_root, std::string(voc::kRvcHubertWeightsPath));
        const std::string hubert_cfg = join_path(request.rvc_root, std::string(voc::kRvcHubertConfigPath));

        note("加载 HuBERT：" + hubert_bin, 1);
        report(0.10F, "加载 HuBERT");
        auto hubert_ckpt = unwrap(rvc::io::load_checkpoint(to_path(hubert_bin)), "读取 HuBERT 权重");
        state->hubert = unwrap(rvc::models::HubertModel::load(hubert_ckpt, to_path(hubert_cfg)),
                               "初始化 HuBERT");
        state->hubert->to(state->device, state->dtype);

        note("加载 net_g：" + request.model_path, 1);
        report(0.45F, "加载 net_g");
        auto model_ckpt = unwrap(rvc::io::load_checkpoint(to_path(request.model_path)), "读取模型");
        state->synthesizer = unwrap(rvc::models::Synthesizer::load(model_ckpt), "初始化模型");
        state->synthesizer->to(state->device, state->dtype);
        if (plan.use_directml) {
            rvc::models::dml::DmlOptions dml_options;
            dml_options.rvc_root = to_path(request.rvc_root);
            dml_options.model_path = to_path(request.model_path);
            dml_options.adapter_index = request.device_index;
            dml_options.require_rmvpe = state->synthesizer->config().if_f0 && request.f0_method == "rmvpe";
            if (request.automatic_device) {
                dml_options.allow_cpu_fallback = [&](std::string_view failure) {
                    note("DirectML 不可用，回退原生 CPU：" + std::string(failure), 3);
                    return true;
                };
            }
            auto backend = rvc::models::dml::DmlBackend::load(dml_options, state->synthesizer);
            if (backend && (*backend)->info().execution_provider == "dml") {
                state->dml = std::move(*backend);
                note("DirectML · " + voc::gpu::adapter_name(request.device_index) +
                         (state->dml->info().generated_net_g ? " · 从检查点生成 net_g"
                                                            : " · 使用配套 net_g"),
                     1);
            } else {
                const std::string error =
                    backend ? "没有可用的 DirectML 执行提供程序" : backend.error();
                if (!request.automatic_device) throw std::runtime_error(error);
                if (!backend) note("DirectML 不可用，回退原生 CPU：" + error, 3);
            }
        }
        state->target_sample_rate = static_cast<int>(state->synthesizer->config().sr);
        if (state->target_sample_rate <= 0) throw std::runtime_error("模型采样率无效");
        state->speaker_count = state->synthesizer->config().spk_embed_dim;
        const auto speakers = rvc::io::parse_speaker_info(model_ckpt, state->speaker_count);
        state->model_has_f0 = state->synthesizer->config().if_f0 != 0;
        note("说话人数 " + std::to_string(state->speaker_count) + "（speaker_info 声明 " +
                 std::to_string(speakers.size()) + " 个）",
             0);

        // R21：模型 if_f0 已确定，按本次请求的 f0 算法/设备预检音高资源（FCPE 需 fcpe.pt，RMVPE 固定 rmvpe.pt）。
        if (const std::string missing = first_missing_required_asset(request.rvc_root, state->model_has_f0,
                                                                     request.f0_method, plan.use_directml);
            !missing.empty()) {
            throw std::runtime_error(missing);
        }

        if (!resolved_index_path.empty()) {
            note("加载索引：" + resolved_index_path, 1);
            report(0.55F, "加载索引");
            state->index = unwrap(rvc::index::FaissIndex::load(to_path(resolved_index_path)),
                                  "读取 faiss 索引");
        }

        // R02：只记录设备档默认切段参数（供 convert 在请求 x_* 为自动时使用），不固化任何请求级控制参数。
        rvc::pipeline::OfflineOptions profile_options;
        profile_options.device = state->device;
        profile_options.dtype = state->dtype;
        if (state->dml) {
            profile_options.backend = rvc::pipeline::OfflineOptions::Backend::Dml;
            profile_options.dml = state->dml;
        }
        rvc::pipeline::apply_device_chunk_profile(profile_options);
        state->x_pad = static_cast<int>(profile_options.x_pad);
        state->x_query = static_cast<int>(profile_options.x_query);
        state->x_center = static_cast<int>(profile_options.x_center);
        state->x_max = static_cast<int>(profile_options.x_max);

        OfflineModelInfo info;
        info.target_sample_rate = state->target_sample_rate;
        info.speaker_count = state->speaker_count;
        info.model_has_f0 = state->model_has_f0;
        info.dml_active = state->dml != nullptr;
        info.cuda = plan.use_cuda;
        info.fp16 = plan.use_fp16;
        info.index_loaded = state->index != nullptr;
        for (const auto& entry : speakers) info.speakers.push_back({entry.id, entry.name});
        // 设备档默认切段参数（不含任何请求级 x_* 覆盖；覆盖在 convert 中逐次应用）。
        info.x_pad = state->x_pad;
        info.x_query = state->x_query;
        info.x_center = state->x_center;
        info.x_max = state->x_max;
        impl_->state = std::move(state);
        return info;
    } catch (const std::exception& error) {
        return std::unexpected(std::string(error.what()));
    }
}

std::expected<HostAudio, std::string> OfflineBackend::load_audio(const std::string& input_path) const {
    auto audio = rvc::core::load_audio(to_path(input_path));
    if (!audio) return std::unexpected(std::move(audio.error()));
    return to_host_audio(*audio);
}

std::expected<HostAudio, std::string> OfflineBackend::resample_input(const HostAudio& audio) const {
    rvc::core::Audio input{audio.sample_rate, cpu_tensor(audio.samples)};
    auto resampled = rvc::core::resample_inference_input(input);
    if (!resampled) return std::unexpected(std::move(resampled.error()));
    return to_host_audio(*resampled);
}

NormalizedAudio OfflineBackend::normalize_input_peak(const HostAudio& audio, double ceiling) const {
    auto tensor = cpu_tensor(audio.samples);
    NormalizedAudio result;
    result.peak_before = tensor.abs().max().item<double>();
    tensor = rvc::core::normalize_input_peak(tensor, ceiling);
    result.audio.sample_rate = audio.sample_rate;
    const auto cpu = tensor.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
    const auto* data = cpu.data_ptr<float>();
    result.audio.samples.assign(data, data + cpu.numel());
    return result;
}

std::expected<OfflineResult, std::string> OfflineBackend::convert(
    const HostAudio& audio, const OfflineBackendRequest& request,
    const std::function<void(const std::string&, int)>& log) {
    auto* state = impl_->state.get();
    if (state == nullptr) return std::unexpected(std::string("RVC 模型尚未加载"));
    const auto note = [&](const std::string& message, int level) {
        if (log) log(message, level);
    };
    try {
        // R02：每次转换都按“本次请求 + 设备档默认切段 + 模型 if_f0”重建有效管线选项；
        // 不复用上一次请求的任何控制参数（缓存只复用模型/索引/设备/精度资源）。
        const voc::RvcChunkProfile chunk_defaults{state->x_pad, state->x_query, state->x_center, state->x_max};
        const voc::RvcEffectivePipelineOptions effective =
            voc::rvc_effective_pipeline_options(request, state->model_has_f0, chunk_defaults);

        // R21：加载/推理前按本次有效 f0 方法与设备检查所需资源，提示文本与资产目录同源。
        if (const std::string missing = first_missing_required_asset(request.rvc_root, state->model_has_f0,
                                                                     effective.f0_method, state->dml != nullptr);
            !missing.empty()) {
            throw std::runtime_error(missing);
        }

        // 复现性：--seed >= 0 时每个文件推理前重置 RNG（与 CLI 批处理一致）。
        if (request.seed >= 0) torch::manual_seed(static_cast<std::uint64_t>(request.seed));

        // RMVPE/FCPE 惰性加载按“本次有效 f0 方法”（同一缓存会话后续请求换成 fcpe/rmvpe 也能正确加载）。
        if (effective.f0_method == "rmvpe" && !state->rmvpe) {
            const std::string rmvpe_pt = join_path(request.rvc_root, std::string(voc::kRvcRmvpePath));
            note("加载 RMVPE：" + rmvpe_pt, 1);
            auto checkpoint = unwrap(rvc::io::load_checkpoint(to_path(rmvpe_pt)), "读取 RMVPE 权重");
            auto rmvpe = unwrap(rvc::models::Rmvpe::load(checkpoint), "初始化 RMVPE");
            rmvpe->to(state->device, state->dtype);
            state->rmvpe = std::move(rmvpe);
        }
        if (effective.f0_method == "fcpe" && !state->fcpe) {
            const std::string fcpe_pt = join_path(request.rvc_root, std::string(voc::kRvcFcpePath));
            note("加载 FCPE：" + fcpe_pt, 1);
            state->fcpe = unwrap(rvc::models::Fcpe::load(to_path(fcpe_pt), state->dml, state->device),
                                 "初始化 FCPE");
            note(state->fcpe->uses_directml() ? "FCPE 后端：DirectML"
                                             : state->fcpe->uses_cuda() ? "FCPE 后端：Torch CUDA"
                                                                        : "FCPE 后端：Torch CPU",
                 1);
        }

        // 每个文件都新建 OfflineOptions 与 OfflinePipeline（OfflinePipeline 按值持有 options，无跨次状态）；
        // index/device/dtype/dml 来自已加载资源，其余全部来自本次有效选项。
        rvc::pipeline::OfflineOptions pipeline_options;
        pipeline_options.f0_up_key = effective.f0_up_key;
        pipeline_options.index_rate = effective.index_rate;
        pipeline_options.protect = effective.protect;
        pipeline_options.rms_mix_rate = effective.rms_mix_rate;
        pipeline_options.resample_sr = effective.resample_sr;
        pipeline_options.sid = effective.sid;
        pipeline_options.f0_method = effective.f0_method;
        pipeline_options.x_pad = effective.x_pad;
        pipeline_options.x_query = effective.x_query;
        pipeline_options.x_center = effective.x_center;
        pipeline_options.x_max = effective.x_max;
        pipeline_options.index = state->index;
        pipeline_options.device = state->device;
        pipeline_options.dtype = state->dtype;
        if (state->dml) {
            pipeline_options.backend = rvc::pipeline::OfflineOptions::Backend::Dml;
            pipeline_options.dml = state->dml;
        }
        const auto input = cpu_tensor(audio.samples);
        const auto run = [&] {
            if (state->dml) {
                rvc::pipeline::OfflinePipeline pipeline(state->dml, state->synthesizer->config(),
                                                        pipeline_options, state->rmvpe.get(),
                                                        state->fcpe.get());
                return pipeline.process(input);
            }
            rvc::pipeline::OfflinePipeline pipeline(*state->hubert, *state->synthesizer,
                                                    state->rmvpe.get(), pipeline_options,
                                                    state->fcpe.get());
            return pipeline.process(input);
        };
        auto converted = run();
        if (!converted) return std::unexpected("RVC 推理：" + converted.error());
        auto host = converted->detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
        OfflineResult result;
        // 结果采样率 = 管线实际产出的采样率（只有 resample_sr>=16000 且不等于模型采样率才重采样），
        // 与写文件的 WAV/编码头一致；不再从可能过期的旧选项推导。
        result.sample_rate = voc::rvc_effective_output_sample_rate(state->target_sample_rate, effective.resample_sr);
        result.samples.assign(host.data_ptr<float>(), host.data_ptr<float>() + host.numel());
        result.audio_seconds = result.sample_rate > 0
            ? static_cast<float>(host.numel()) / static_cast<float>(result.sample_rate)
            : 0.0F;
        return result;
    } catch (const std::exception& error) {
        return std::unexpected(std::string(error.what()));
    }
}

std::expected<void, std::string> write_host_audio_file(
    const std::string& output_path, std::span<const float> samples, int sample_rate,
    rvc::io::AudioFormat format, int wav_bits, int bitrate_kbps) {
    rvc::io::AudioWriteOptions options;
    options.format = format;
    options.wav_bits = wav_bits;
    options.bitrate_kbps = bitrate_kbps;
    return rvc::io::write_audio_file(to_path(output_path), cpu_tensor(samples), sample_rate, options);
}

}  // namespace voc::rvc_backend

} // extern "C++"