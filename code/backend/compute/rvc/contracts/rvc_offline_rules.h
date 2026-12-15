#pragma once

// RVC 离线推理的纯规则（无 Torch / GPU / 模块依赖，真实单测见 rvc_service_checks.cpp）。
//
// 为什么是头文件而不是 voc.inference.service.rvc.rules 模块：
//   * offline_backend.cpp 编译进 voc_rvc_torch_backend，该目标不链接 voc_rvc_service_modules；
//   * model_catalog.cpp 编译进 voc_assets（workflows 层），架构门禁只允许它 import 白名单内的
//     服务模块，规则模块不在白名单里；
//   * 因此把这两处（模型加载前检查 / 资产目录清单）与单测共用的纯规则放在此头文件内联实现，
//     保证“资源需求列表”与“有效管线参数”各只有一份定义，不引入新的 CMake 依赖。

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace voc {

// ============================================================================
// R02：单次离线转换的有效管线参数（不固化在持久后端状态里）
// ============================================================================

/// 设备档默认切段参数（后端 load() 时对空 OfflineOptions 调 apply_device_chunk_profile 的结果）。
struct RvcChunkProfile {
    int x_pad = 1;
    int x_query = 6;
    int x_center = 38;
    int x_max = 41;
};

/// 本次请求的有效管线选项（与 torch 无关的纯值；offline_backend::convert 逐次映射为
/// rvc::pipeline::OfflineOptions 并新建 OfflinePipeline，因此同一缓存会话连续 A/B 请求互不影响）。
struct RvcEffectivePipelineOptions {
    int f0_up_key = 0;
    float index_rate = 0.75F;
    float protect = 0.33F;
    float rms_mix_rate = 1.0F;
    int resample_sr = 0;
    int sid = 0;
    std::string f0_method;
    int x_pad = 1;
    int x_query = 6;
    int x_center = 38;
    int x_max = 41;
};

/// 以本次请求 + 设备档默认切段参数 + 模型是否带 f0 计算有效管线参数。
///   * pitch/index_rate/protect/rms_mix/resample_sr/sid/f0_method 一律取本次 request；
///   * 不带 f0 的模型有效 f0 固定为 "none"（不加载音高模型）；
///   * x_*：request >= 1 覆盖，否则用设备档默认（fp16/显存档位由后端 load 时决定）。
/// Request 允许是 voc::RvcOptions 或 voc_rvc_backend::OfflineBackendRequest（字段同名同义）。
template <class Request>
inline RvcEffectivePipelineOptions rvc_effective_pipeline_options(const Request& request,
                                                                  bool model_has_f0,
                                                                  const RvcChunkProfile& defaults) {
    RvcEffectivePipelineOptions options;
    options.f0_up_key = static_cast<int>(request.pitch);
    options.index_rate = request.index_rate;
    options.protect = request.protect;
    options.rms_mix_rate = request.rms_mix;
    options.resample_sr = request.resample_sr;
    options.sid = static_cast<int>(request.sid);
    options.f0_method = model_has_f0 ? std::string(request.f0_method) : std::string("none");
    options.x_pad = request.x_pad >= 1 ? request.x_pad : defaults.x_pad;
    options.x_query = request.x_query >= 1 ? request.x_query : defaults.x_query;
    options.x_center = request.x_center >= 1 ? request.x_center : defaults.x_center;
    options.x_max = request.x_max >= 1 ? request.x_max : defaults.x_max;
    return options;
}

/// 本次输出音频的真实采样率：与 rvc::pipeline::OfflinePipeline::process 的重采样条件一致
/// （仅当 resample_sr >= 16000 且不等于模型采样率时才真正重采样）。
inline int rvc_effective_output_sample_rate(int target_sample_rate, int resample_sr) noexcept {
    return (resample_sr >= 16000 && resample_sr != target_sample_rate) ? resample_sr : target_sample_rate;
}

// ============================================================================
// R21：RVC 资源清单 / 加载前检查的单一真源
// ============================================================================

/// 相对 rvc_root 的固定资源路径（与 assets/ 布局一致；不再扫描目录取任意首个 .pt/.onnx）。
inline constexpr std::string_view kRvcHubertWeightsPath = "assets/hubert_base/pytorch_model.bin";
inline constexpr std::string_view kRvcHubertConfigPath = "assets/hubert_base/config.json";
inline constexpr std::string_view kRvcRmvpePath = "assets/rmvpe/rmvpe.pt";
inline constexpr std::string_view kRvcFcpePath = "assets/fcpe/fcpe.pt";
/// 仅 DirectML 且已随 fcpe.pt 提供时才会被 Fcpe::load 选用的可选图（缺失回退 fcpe.pt）。
inline constexpr std::string_view kRvcFcpeDmlGraphPath = "assets/fcpe/fcpe.onnx";

/// 一条资源需求：清单展示名、缺失提示与加载前检查共用同一份标签/提示。
struct RvcAssetSpec {
    std::string relative_path;   // 相对 rvc_root（固定路径）
    std::string label;           // 缺失提示用短名（错误文本："缺少 " + label + "：" + 完整路径 + hint）
    std::string display_name;    // 资产目录/设置页展示名
    std::string hint;            // 缺失提示后缀（可为空）
    bool required = true;
};

/// 资源选择条件：模型是否带 f0、本次有效 f0 算法、是否可能走 DirectML（仅决定可选 ONNX 图是否列出）。
struct RvcAssetSelection {
    bool model_has_f0 = true;
    std::string f0_method = "rmvpe";   // "rmvpe" / "pm" / "fcpe"；其他/空值不追加音高资源
    bool directml = false;
};

/// 按模型是否带 f0、选定算法与设备列出本次推理需要的 rvc_root 内资源（有序、无重复）。
///   * HuBERT 特征阶段：pytorch_model.bin 与 config.json 始终同时必需；
///   * 不带 f0 的模型：不列音高模型；
///   * rmvpe：仅固定 assets/rmvpe/rmvpe.pt（任意首个 .pt/.onnx 不再视为有效）；
///   * fcpe：固定 assets/fcpe/fcpe.pt 必需（即使 DirectML 也先要求它）；DirectML 下另有可选
///     assets/fcpe/fcpe.onnx（存在时 Fcpe::load 才用 ORT-DML 图，缺失回退 fcpe.pt）；
///   * pm：纯 Praat AC 移植，不需要模型文件。
inline std::vector<RvcAssetSpec> rvc_required_assets(const RvcAssetSelection& selection) {
    std::vector<RvcAssetSpec> assets;
    {
        RvcAssetSpec spec;
        spec.relative_path = std::string(kRvcHubertWeightsPath);
        spec.label = "HuBERT 权重";
        spec.display_name = "HuBERT 权重 · assets/hubert_base/pytorch_model.bin";
        assets.push_back(std::move(spec));
    }
    {
        RvcAssetSpec spec;
        spec.relative_path = std::string(kRvcHubertConfigPath);
        spec.label = "HuBERT 配置";
        spec.display_name = "HuBERT 配置 · assets/hubert_base/config.json";
        assets.push_back(std::move(spec));
    }
    if (selection.model_has_f0) {
        if (selection.f0_method == "rmvpe") {
            RvcAssetSpec spec;
            spec.relative_path = std::string(kRvcRmvpePath);
            spec.label = "RMVPE 权重";
            spec.display_name = "RMVPE 权重 · assets/rmvpe/rmvpe.pt";
            assets.push_back(std::move(spec));
        } else if (selection.f0_method == "fcpe") {
            RvcAssetSpec spec;
            spec.relative_path = std::string(kRvcFcpePath);
            spec.label = "FCPE 模型";
            spec.display_name = "FCPE 模型 · assets/fcpe/fcpe.pt";
            spec.hint = "（用 code/backend/models/torch/rvc/common/tools/ref/export_fcpe.py 导出）";
            assets.push_back(std::move(spec));
            if (selection.directml) {
                RvcAssetSpec optional;
                optional.relative_path = std::string(kRvcFcpeDmlGraphPath);
                optional.label = "FCPE DirectML 图（可选）";
                optional.display_name = "FCPE DirectML 图（可选） · assets/fcpe/fcpe.onnx";
                optional.hint = "（存在时 DirectML 下优先使用；缺失回退 fcpe.pt）";
                optional.required = false;
                assets.push_back(std::move(optional));
            }
        }
    }
    return assets;
}

/// 缺失单项资源的统一提示（加载前检查抛出、日志与资产目录共用）。full_path 由调用方用
/// path_join(rvc_root, spec.relative_path) 生成，保留平台分隔符。
inline std::string rvc_missing_asset_message(const RvcAssetSpec& spec, const std::string& full_path) {
    return "缺少 " + spec.label + "：" + full_path + spec.hint;
}

/// 配置 rvc_f0_method（0=rmvpe / 1=pm / 2=fcpe）→ 规则/管线算法名；其他值按默认 rmvpe。
inline std::string rvc_f0_method_name(int config_f0_method) {
    switch (config_f0_method) {
    case 0: return "rmvpe";
    case 1: return "pm";
    case 2: return "fcpe";
    default: return "rmvpe";
    }
}

} // namespace voc
