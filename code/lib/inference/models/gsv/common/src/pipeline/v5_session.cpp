#include "lib/inference/models/gsv/v5dev/cfm_schedule.h"
#include "lib/inference/models/gsv/v5turbo/cfm_schedule.h"
#include "pipeline/v5_session.hpp"
#include "model/gpt_checkpoint.hpp"
#include "model/sovits_checkpoint.hpp"
#include "pipeline/cache_dit.hpp"
#include "model/encoder_source.hpp"
#include "model/hubert_cuda.hpp"
#include "model/acoustic_cuda.hpp"
#include "pipeline/t2s_attention.hpp"
#include "pipeline/t2s_cuda_graph.hpp"
#include "pipeline/semantic_decoder.hpp"
#include "gsv/semantic_streaming.h"
#include "pipeline/audio_resample.hpp"

#include <ATen/CPUGeneratorImpl.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "core/log.hpp"
#include "core/time.hpp"
#include "core/utf8.hpp"
#include "model/compare.hpp"
#include "model/model_set.hpp"
#include "model/script_module.hpp"
#include "model/torch_env.hpp"

#ifdef GSV_WITH_CUDA
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>
#include <torch/cuda.h>
#include <torch/csrc/jit/passes/tensorexpr_fuser.h>
#include <torch/csrc/jit/python/update_graph_executor_opt.h>
#endif

namespace gsv::pipeline {
namespace {

using torch::Tensor;

// TTS.py:133-142 的归一化区间
constexpr double kSpecMin = -12.0;
constexpr double kSpecMax = 2.0;
constexpr std::int64_t kMelBins = 100;
constexpr std::int64_t kFeatureChannels = 512;

std::string module_size_text(const std::filesystem::path& path) {
    const double megabytes = static_cast<double>(gsv::model::ModelFiles::file_size(path)) / (1024.0 * 1024.0);
    return std::format("{:.1f} MB", megabytes);
}

Tensor normalize_wave(const Tensor& wav, const char* name) {
    Tensor result = wav.to(torch::kFloat32).contiguous();
    if (result.dim() == 1) {
        result = result.unsqueeze(0);
    }
    if (result.dim() != 2 || result.size(0) != 1) {
        throw std::runtime_error(std::string(name) + " 期望 [1,N]，实际 " + gsv::model::shape_string(result));
    }
    return result;
}

Tensor normalize_codes_1d(const Tensor& codes) {
    Tensor result = codes.to(torch::kLong).contiguous();
    if (result.dim() == 1) {
        return result;
    }
    if (result.dim() == 2 && result.size(0) == 1) {
        return result[0];
    }
    if (result.dim() == 3 && result.size(0) == 1 && result.size(1) == 1) {
        return result[0][0];
    }
    throw std::runtime_error("语义 token 形状不支持: " + gsv::model::shape_string(result));
}

Tensor normalize_codes_3d(const Tensor& codes) {
    Tensor result = codes.to(torch::kLong).contiguous();
    if (result.dim() == 3) {
        return result;
    }
    if (result.dim() == 1) {
        return result.reshape({1, 1, -1});
    }
    if (result.dim() == 2 && result.size(0) == 1) {
        return result.unsqueeze(0);
    }
    throw std::runtime_error("encp 输入 codes 形状不支持: " + gsv::model::shape_string(result));
}

Tensor denormalize_spec(const Tensor& normalized) {
    return (normalized + 1.0) / 2.0 * (kSpecMax - kSpecMin) + kSpecMin;
}

void use_runtime_convolution_policy(torch::jit::Block* block) {
    for (auto it = block->nodes().begin(); it != block->nodes().end();) {
        auto* node = *it++;
        for (auto* child : node->blocks()) use_runtime_convolution_policy(child);
        if (node->kind() != at::aten::_convolution || node->inputs().size() != 13) continue;
        // CPU tracing captures four exporter-side cuDNN flags, including allow_tf32.
        // The source uses ordinary convolution with the current CUDA inference settings.
        auto* conv = node->owningGraph()->create(at::aten::convolution,node->inputs().slice(0,9),1);
        conv->copyMetadata(node);
        conv->output()->setType(node->output()->type());
        conv->insertBefore(node);
        node->replaceAllUsesWith(conv);
        node->destroy();
    }
}

void require_mel_shape(const Tensor& mel, const char* who) {
    if (mel.dim() != 3 || mel.size(0) != 1 || mel.size(1) != kMelBins) {
        throw std::runtime_error(std::string(who) + " 输出应为 [1,100,T]，实际 " + gsv::model::shape_string(mel));
    }
}

void require_feature(const Tensor& feature, const char* who) {
    if (feature.dim() != 3 || feature.size(0) != 1 || feature.size(1) != kFeatureChannels) {
        throw std::runtime_error(std::string(who) + " 输出应为 [1,512,T]，实际 " + gsv::model::shape_string(feature));
    }
}

torch::Tensor feature_tensor(const torch::Tensor& value) { return value.to(torch::kFloat32).contiguous(); }

}  // namespace

struct V5Session::Impl {
    V5SessionOptions options;
    gsv::model::ModelFiles files;
    torch::Device device{torch::kCPU};
    bool cuda = false;
    bool cfm_gpu = false;
    // GPU 作用域实验开关：GSV_GPU_SCOPE=cfm 时只有 cfm/vocoder 上 GPU，ssl/vq/encp 留 CPU
    // （用于排查「多个模块同时驻留 GPU 时 cfm 变慢」这一现象）
    bool gpu_encoder = false;
    // ---------------- fp16（离线推理） ----------------
    // requested = 调用方解析后的开关；实际生效的模块由 enable_fp16_modules() 白名单决定：
    //   ssl / vq / encp_bridge / encp_s2 / vocoder → half（均已在 probe 上验证 half 可跑）
    //   encp_s1 / cfm_cuda                         → half 仅当目录里有 half-safe 图
    //       （encp_s1_half.pt / cfm_cuda_half.pt；tools/py/export_*_split|cfm_cuda.py --half-safe），
    //       否则保持 fp32 并 warn（原图 trace 时烘死了 float32 常量）
    //   refprep                                    → CUDA fp32（仅当目录有 device-safe 变体
    //        refprep_gpu.pt；否则 CPU fp32 + warn）
    //   bert（由 Engine/infer 持有）               → 见 infer_support::load_bert_module：
    //        bert_gpu.pt 存在时 CUDA fp32，fp16 会话再尝试 half（失败回退 fp32）
    //   t2s 默认图                                 → CPU fp32（可用 t2s_gpu_half.pt 走 GPU/half）
    bool fp16_requested = false;
    bool half_ssl = false;
    std::unique_ptr<gsv::model::HubertCuda> source_cuda_ssl;
    bool source_cuda_vq = false;
    std::unique_ptr<gsv::model::AcousticCuda> native_acoustic;
    bool half_vq = false;
    bool half_s1 = false;
    bool half_bridge = false;
    bool half_s2 = false;
    bool half_cfm = false;
    bool half_vocoder = false;
    // 是否实际加载了 half-safe 图（用于提示「缺图/用 --half-safe 导出」）
    bool s1_half_graph = false;
    bool cfm_half_graph = false;
    // The buffered T2S graph supports both CUDA precisions.
    bool t2s_gpu_graph = false;
    bool t2s_batch_graph = false;
    gsv::model::ScriptModule exported_serial_t2s;
    bool half_t2s = false;

    gsv::model::ScriptModule ssl;
    gsv::model::ScriptModule vq;
    gsv::model::ScriptModule refprep;  // 默认 CPU；CUDA 会话 + refprep_gpu.pt 时搬 GPU fp32
    bool refprep_on_gpu = false;
    gsv::model::ScriptModule encp_all;  // split 缺失时的回退
    gsv::model::ScriptModule s1;
    gsv::model::ScriptModule bridge;
    gsv::model::ScriptModule s2;
    gsv::model::ScriptModule t2s;      // CPU
    T2SCudaGraphCache t2s_graph_cache;
    // 阶段 1 batch T2S（惰性加载 <models_dir>/t2s_batch.pt；CPU fp32）
    std::unique_ptr<BatchT2S> batch_t2s;
    gsv::model::ScriptModule vocoder;
    bool split_encp = false;
    bool loaded = false;

    // ---------------- CFM 变体缓存（惰性加载） ----------------
    // 默认图也为未导出的采样组合提供 DiT 权重和单步前向。
    // 缓存上限 2 个：cache[0] 恒为默认变体（cfm.pt / cfm_cuda.pt），不会被淘汰；
    // cache[1] 是最近请求的非默认变体（再切换时先释放旧的再加载新的）。
    // CPU 图每个约 1.29GB，最多多驻留 1 个，避免 4 个变体同时常驻（~5GB）。
    struct CfmCacheEntry {
        std::filesystem::path path;
        std::string file;
        gsv::model::ScriptModule module;
        std::unique_ptr<CachedCfm> cached_sampler;
        bool on_gpu = false;
        std::int64_t steps = 0;
        double cfg_rate = 0.0;
        double megabytes = 0.0;
    };
    static constexpr std::size_t kMaxCfmCache = 2;
    std::vector<CfmCacheEntry> cfm_cache;
    std::size_t active_cfm_index = 0;
    std::shared_ptr<const gsv::model::GptCheckpoint> gpt_checkpoint;
    std::optional<gsv::model::SovitsCheckpoint> sovits_checkpoint;

    explicit Impl(V5SessionOptions session_options)
        : options(std::move(session_options)), files(gsv::model::ModelFiles::resolve(options.models_dir)) {
        if (!options.gpt_models_dir.empty()) {
            auto source = options.gpt_models_dir;
            if (source.extension() == ".ckpt") {
                if (!std::filesystem::is_regular_file(source)) {
                    throw std::runtime_error("missing GPT checkpoint: " + gsv::utf8::to_utf8(source));
                }
                gpt_checkpoint = std::make_shared<const gsv::model::GptCheckpoint>(source);
            } else {
                if (source.filename() != "t2s.pt") source /= "t2s.pt";
                if (!std::filesystem::is_regular_file(source)) {
                    throw std::runtime_error("missing GPT graph: " + gsv::utf8::to_utf8(source));
                }
                files.t2s = std::move(source);
            }
        }
        cuda = options.device == ComputeDevice::Cuda;
        if (cuda) {
#ifdef GSV_WITH_CUDA
            if (!torch::cuda::is_available()) {
                throw std::runtime_error("请求 CUDA，但当前驱动/显卡不可用（用 nvidia-smi 检查）");
            }
            device = torch::Device(torch::kCUDA, options.device_index);
            const char* scope = std::getenv("GSV_GPU_SCOPE");
            gpu_encoder = !(scope != nullptr && std::string(scope) == "cfm");
            // TF32 口径：官方 TTS_infer_pack/TTS.py::set_seed（:288-289）在 CUDA 下显式关闭
            // torch.backends.cuda.matmul.allow_tf32 与 torch.backends.cudnn.allow_tf32。
            // 这里默认与官方一致（off）；需要吞吐时用环境变量 GSV_ALLOW_TF32=1/true/on 显式 opt-in。
            // 注意：TF32 开关是进程级全局设置，会影响本进程内所有 CUDA 模块。
            const char* tf32_env = std::getenv("GSV_ALLOW_TF32");
            const std::string tf32_value = tf32_env != nullptr ? std::string(tf32_env) : std::string();
            const bool allow_tf32 = tf32_value == "1" || tf32_value == "true" || tf32_value == "on";
            at::globalContext().setAllowTF32CuBLAS(allow_tf32);
            at::globalContext().setAllowTF32CuDNN(allow_tf32);
            gsv::log::info("TF32: {}（官方 TTS.py::set_seed 关闭 TF32；需要吞吐可用 GSV_ALLOW_TF32=1 打开）",
                           allow_tf32 ? "on (GSV_ALLOW_TF32)" : "off (与官方一致)");
            // 关键修复：TorchScript TensorExpr fuser 在 CUDA 上会为「每个新形状」做 NNC 代码生成，
            // 首次命中该形状的第 2 次调用固定卡 13~20s（干净探针实测 14~16s，关闭后 0.2~0.35s）。
            // 关闭后 cfm 稳态 0.2s 级，且不再有形状相关的卡顿。
            torch::jit::setTensorExprFuserEnabled(false);
            // 关键修复 2：v5dev 的 CFM 图是 32 步 × 2(cfg) 展开的大图，TorchScript 的
            // graph executor 优化（常量传播/peephole 等）在首次执行时会把整张图跑一遍，
            // 实测要 40~60s ×2（干净探针：628 帧 call#1 41.9s / call#2 57.9s，之后 3.3s）。
            // 关闭图优化后首次调用就只要 3.7s，稳态不变（3.4s）。
            torch::jit::setGraphExecutorOptimize(false);
            // 注意：不要打开 setBenchmarkCuDNN(true)。本程序每个 chunk 形状只出现一次，
            // cuDNN autotune 要为每个新形状现场测算法（实测 816 帧会多花 ~8s），得不偿失。
#else
            throw std::runtime_error(
                "当前 exe 是 CPU-only 构建（GSV_WITH_CUDA=OFF），不支持 --device cuda；"
                "请使用 GPU 版 gsv_infer_gpu.exe");
#endif
        }
        fp16_requested = cuda && options.fp16;
        if (options.fp16 && !cuda) {
            gsv::log::warn("FP16: CPU 会话强制 fp32（官方 TTS_Config 对 CPU 设置 is_half=false）");
        }
        if (fp16_requested) {
            gsv::log::info("FP16: 会话请求 half（白名单 see docs/api.md §9；"
                            "encp_s1/cfm 在存在 half-safe 图时启用 half，否则回退 fp32）");
        }
    }

    void move_to_device(gsv::model::ScriptModule& module, const torch::Device& target) {
        if (!module.loaded()) {
            // 防御：对空 ScriptModule 调 torch::jit::Module::to() 会在
            // torch/csrc/jit/api/object.h:38 触发 "_ivalue() INTERNAL ASSERT FAILED" 崩溃。
            // 可选模块（encp 三段拆分）缺失时其 ScriptModule 是空的 —— 这里跳过并告警。
            gsv::log::warn("move_to_device: 模块未加载，跳过设备迁移（内部保护；检查可选模块加载分支）");
            return;
        }
        if (target.is_cuda()) {
            for (const auto& child : module.module().modules())
                for (const auto& method : child.get_methods()) use_runtime_convolution_policy(method.graph()->block());
        }
        module.module().to(target);
    }

    // 模块参数 dtype（无参数/非浮点时按 fp32；日志/mask dtype 用）
    static torch::ScalarType dtype_of(const gsv::model::ScriptModule& module) {
        return module.dtype() == torch::kHalf ? torch::kHalf : torch::kFloat32;
    }

    // 环境开关：未设置用默认；"0"/"false"/"off" 视为关（A/B 隔离用）
    static bool env_flag(const char* name, bool default_value) {
        const char* value = std::getenv(name);
        if (value == nullptr || *value == '\0') {
            return default_value;
        }
        const std::string text(value);
        return !(text == "0" || text == "false" || text == "off" || text == "OFF");
    }

    // GSV_FP16_SKIP=ssl,vq... 时强制这些模块保持 fp32（A/B 时用于隔离 half 影响）
    static bool fp16_env_skips(std::string_view name) {
        const char* env = std::getenv("GSV_FP16_SKIP");
        if (env == nullptr || *env == '\0') {
            return false;
        }
        const std::string_view list(env);
        std::size_t pos = 0;
        while (pos <= list.size()) {
            const std::size_t comma = list.find(',', pos);
            std::string_view token = list.substr(pos, comma == std::string_view::npos ? std::string_view::npos
                                                                                    : comma - pos);
            while (!token.empty() && (token.front() == ' ' || token.front() == '\t')) token.remove_prefix(1);
            while (!token.empty() && (token.back() == ' ' || token.back() == '\t')) token.remove_suffix(1);
            if (token == name) {
                return true;
            }
            if (comma == std::string_view::npos) {
                break;
            }
            pos = comma + 1;
        }
        return false;
    }

    // 把一个模块转为 half（仅当它确实在 GPU 上且未被 GSV_FP16_SKIP 排除）。
    // 白名单写在 enable_fp16_modules()，不在这里做图内探测（探测结论见 docs/api.md）。
    bool try_half_module(const char* name, gsv::model::ScriptModule& module, bool on_gpu) {
        if (!on_gpu) {
            gsv::log::warn("FP16: {} 在 CPU 上，保持 fp32（CPU half 算子不完整）", name);
            return false;
        }
        if (!module.loaded()) {
            gsv::log::warn("FP16: {} 模块未加载，跳过", name);
            return false;
        }
        if (fp16_env_skips(name)) {
            gsv::log::info("FP16: {} 被 GSV_FP16_SKIP 指定为 fp32", name);
            return false;
        }
        try {
            module.to_half();
            gsv::log::info("FP16: {} -> torch.float16（CUDA）", name);
            return true;
        } catch (const std::exception& error) {
            gsv::log::warn("FP16: {} 转 half 失败，保持 fp32：{}", name, error.what());
            return false;
        }
    }

    // fp16 模块白名单（实测结论，详见 docs/api.md §9）：
    //   * 支持 half：ssl / vq / encp_bridge / encp_s2 / vocoder（原图即可 half）
    //   * 支持 half（需 half-safe 图）：encp_s1（encp_s1_half.pt）、cfm_cuda（cfm_cuda_half.pt）——
    //     没有 half-safe 图时保持 fp32 并 warn（原图 trace 时烘死了 float32 常量）
    //   * 恒 fp32：refprep（CPU STFT）、t2s（CPU 图）、bert（引擎固定 CPU）
    void enable_fp16_modules() {
        if (!fp16_requested) {
            return;
        }
        const bool encoder_on_gpu = cuda && gpu_encoder;
        half_ssl = try_half_module("ssl", ssl, encoder_on_gpu);
        half_vq = try_half_module("vq", vq, encoder_on_gpu);
        if (split_encp) {
            // 只有加载了 half-safe 图才允许 encp_s1 half（原图 .to(kHalf) 能成功，但前向 dtype 不匹配）。
            if (s1_half_graph) {
                half_s1 = try_half_module("encp_s1", s1, encoder_on_gpu);
            } else {
                gsv::log::warn("FP16: encp_s1 保持 fp32（缺 encp_s1_half.pt；原图 attentions 收 fp32 mask "
                               "常量，half 前向 dtype 不匹配）；可用 tools/py/export_encp_split.py --half-safe 导出");
            }
            half_bridge = try_half_module("encp_bridge", bridge, encoder_on_gpu);
            half_s2 = try_half_module("encp_s2", s2, encoder_on_gpu);
        } else {
            gsv::log::warn("FP16: encp（未拆分单图）保持 fp32（无 half-safe 图）");
        }
        if (cfm_gpu && !cfm_cache.empty()) {
            // 同理：原 cfm_cuda.pt 图内 dtype 常量不兼容 half，只有 half-safe 图才转 half。
            if (cfm_half_graph) {
                half_cfm = try_half_module("cfm", cfm_cache[0].module, /*on_gpu=*/true);
            } else {
                gsv::log::warn("FP16: cfm 保持 fp32（缺 cfm_cuda_half.pt；原图 DiT time_embed 内 "
                               "to(float32) + half Linear 不兼容）；可用 tools/py/export_cfm_cuda.py --half-safe 导出");
            }
        }
        if (t2s_gpu_graph) {
            half_t2s = try_half_module("t2s", t2s, /*on_gpu=*/true);
            if (!half_t2s) {
                // 理论上不会发生（buffered 图 dtype 动态）；防御性回退 CPU fp32 原图。
                gsv::log::warn("FP16: t2s 转 half 失败，回退 CPU fp32 图");
                t2s = gsv::model::ScriptModule::load(files.t2s);
                if (gpt_checkpoint) gpt_checkpoint->apply(t2s.module());
                t2s_gpu_graph = false;
                t2s_batch_graph = false;
            }
        }
        half_vocoder = try_half_module("vocoder", vocoder, cuda);
        gsv::log::info("FP16 模块表: {}", fp16_summary());
    }

    std::string fp16_summary() const {
        auto name_of = [](bool half) { return half ? "half" : "float"; };
        return std::format("ssl={} vq={} encp_s1={} bridge={} encp_s2={} cfm={} vocoder={} t2s={} "
                           "refprep={}；bert 由调用方加载（infer_support::load_bert_module）",
                           name_of(half_ssl), name_of(half_vq), name_of(half_s1), name_of(half_bridge),
                           name_of(half_s2), name_of(half_cfm), name_of(half_vocoder),
                           half_t2s ? "half(GPU)" : (t2s_gpu_graph ? "CUDA-fp32" : "CPU-fp32"),
                           refprep_on_gpu ? "CUDA-fp32" : "CPU-fp32");
    }

    void reset_gpu_peak() const {
#ifdef GSV_WITH_CUDA
        if (cuda) {
            // Engine/DLL 可以在首次 CUDA 张量或设种子之前加载模型。
            at::globalContext().lazyInitDevice(at::kCUDA);
            c10::cuda::CUDACachingAllocator::resetPeakStats(options.device_index);
        }
#endif
    }

    // 显存日志：① 整卡 used/total（受桌面/其它进程影响，只作参考）；② 本进程 torch CUDA
    // 分配器峰值 max_allocated / max_reserved（fp16 收益对比用，进程内确定、不受外部占用干扰）。
    void log_gpu_memory(const char* stage) const {
#ifdef GSV_WITH_CUDA
        if (!cuda) {
            return;
        }
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && total_bytes > 0) {
            gsv::log::info("GPU 显存（{}）: used={:.2f} GiB / total={:.2f} GiB", stage,
                           (static_cast<double>(total_bytes - free_bytes)) / kGiB,
                           static_cast<double>(total_bytes) / kGiB);
        }
        constexpr auto kAggregate =
            static_cast<std::size_t>(c10::CachingAllocator::StatType::AGGREGATE);
        const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(options.device_index);
        const double max_allocated = static_cast<double>(stats.allocated_bytes[kAggregate].peak) / kGiB;
        const double max_reserved = static_cast<double>(stats.reserved_bytes[kAggregate].peak) / kGiB;
        gsv::log::info("GPU 显存（{}）: torch max_allocated={:.2f} GiB max_reserved={:.2f} GiB", stage,
                       max_allocated, max_reserved);
#else
        (void)stage;
#endif
    }

    // 加载一张 CFM 图到缓存（会记录文件名/大小/spec/加载耗时；on_gpu 时搬到 CUDA device）
    gsv::model::ScriptModule load_sovits_graph(const std::filesystem::path& path) {
        auto graph = gsv::model::ScriptModule::load(path);
        if (sovits_checkpoint) sovits_checkpoint->apply(graph.module());
        return graph;
    }

    void load_cfm_entry(CfmCacheEntry& entry, const std::filesystem::path& path, bool on_gpu,
                        std::int64_t steps, double cfg_rate) {
        core::Stopwatch timer;
        entry = CfmCacheEntry{};
        entry.path = path;
        entry.file = gsv::utf8::to_utf8(path.filename());
        entry.megabytes = static_cast<double>(gsv::model::ModelFiles::file_size(path)) / (1024.0 * 1024.0);
        entry.on_gpu = on_gpu;
        entry.steps = steps;
        entry.cfg_rate = cfg_rate;
        entry.module = load_sovits_graph(path);
        if (on_gpu) {
            move_to_device(entry.module, device);
        }
        gsv::log::plain("[load] cfm {:<20} ({:.1f} MB, {:.2f} s)", entry.file, entry.megabytes, timer.elapsed());
    }

    std::pair<std::int64_t, double> cfm_schedule(const CfmCacheEntry& entry, const PipelineInputs& inputs) const {
        auto steps = inputs.sample_steps > 0 ? inputs.sample_steps : entry.steps;
        auto cfg = std::isnan(inputs.cfg_rate) ? entry.cfg_rate : inputs.cfg_rate;
        if (entry.steps == 0 && (inputs.sample_steps > 0 || !std::isnan(inputs.cfg_rate))) {
            if (files.version == "v5turbo" || files.version == "v5dev") {
                if (steps == 0) steps = files.version == "v5turbo" ? model::v5turbo::sample_steps : model::v5dev::sample_steps;
                if (std::isnan(inputs.cfg_rate)) cfg = files.version == "v5turbo" ? model::v5turbo::cfg_rate : model::v5dev::cfg_rate;
            } else if (steps == 0 || std::isnan(inputs.cfg_rate)) {
                throw std::invalid_argument("CFM model metadata has no default schedule; specify both sample_steps and cfg_rate");
            }
        }
        return {steps, cfg};
    }

    Tensor sample_cfm(CfmCacheEntry& entry, const PipelineInputs& inputs, const Tensor& mu,
                      const Tensor& lengths, const Tensor& prompt, const Tensor& noise) {
        const auto [steps, cfg] = cfm_schedule(entry, inputs);
        const auto front_blocks = cache_dit_front_blocks(inputs.cache_dit, steps, files.version);
        const bool matches_export = steps == entry.steps &&
            std::abs(cfg - entry.cfg_rate) <= gsv::model::kCfmCfgTolerance;
        if (native_acoustic && &entry == &cfm_cache.front() && front_blocks == 0 && matches_export &&
            use_static_cfm_conditioning(inputs.cache_dit)) {
            return native_acoustic->run(gsv::model::AcousticStage::flow,{mu,lengths,prompt,noise}).at(0).to(mu.device());
        }
        if (front_blocks == 0 && matches_export && !use_static_cfm_conditioning(inputs.cache_dit))
            return entry.module.forward({mu, lengths, prompt, noise});
        if (!entry.cached_sampler) {
            entry.cached_sampler = std::make_unique<CachedCfm>(
                entry.module.module(), entry.steps, entry.cfg_rate, files.cfm_temperature);
        }
        return entry.cached_sampler->run(mu, lengths, prompt, noise, inputs.cache_dit, front_blocks, steps, cfg);
    }

    // 按请求选 CFM 图（必要时惰性加载），返回 cfm_cache 下标。
    // 规则：
    //   * 未显式请求（steps<=0 且 cfg 为 NaN）→ 默认变体；
    //   * 没有匹配的导出变体时，使用默认模块的估计器按请求采样；
    //   * 非默认变体使用导出的 CPU 图；CUDA 会话中的其他模块维持原设备。
    //   * 命中 cache[1] 或 cache[0] → 不重新加载；否则释放 cache[1] 再加载新变体。
    std::size_t ensure_cfm(const PipelineInputs& inputs) {
        if (cfm_cache.empty()) {
            throw std::runtime_error("CFM 模块尚未加载（内部错误）");
        }
        const bool explicit_request = inputs.sample_steps > 0 || !std::isnan(inputs.cfg_rate);
        if (!explicit_request) {
            if (active_cfm_index != 0 && cfm_cache.size() > 1) {
                gsv::log::info("[cfm] 切回默认变体 {}（缓存命中，无需重新加载）", cfm_cache[0].file);
            }
            active_cfm_index = 0;
            return 0;
        }
        const auto [want_steps, want_cfg] = cfm_schedule(cfm_cache[0], inputs);
        if (!files.cfm_default_known) {
            gsv::log::info("CFM runtime sampling: steps={} cfg_rate={}", want_steps, want_cfg);
            active_cfm_index = 0;
            return 0;
        }
        const bool default_spec = want_steps == files.cfm_default_steps &&
                                  std::abs(want_cfg - files.cfm_default_cfg_rate) <= gsv::model::kCfmCfgTolerance;
        if (default_spec) {
            if (active_cfm_index != 0 && cfm_cache.size() > 1) {
                gsv::log::info("[cfm] 切回默认变体 {}（缓存命中，无需重新加载）", cfm_cache[0].file);
            }
            active_cfm_index = 0;
            return 0;
        }
        // CUDA 会话：官方在 GPU 上跑运行时 Euler 采样（没有「导出变体」概念）。C++ 的 cfm_s*.pt
        // 变体是 CPU trace 的图（trace 期权重烘成常量，.to(cuda) 无效），因此 CUDA 会话不加载
        // CPU 变体图，而是回默认 cfm_cuda.pt，由 sample_cfm 的 CachedCfm 做 GPU 原生 Euler 采样
        // （与官方 TTS.py:1787-1818 同口径，留在 GPU）。CPU 会话保持原行为（优先命中已导出变体）。
        if (cuda && cfm_gpu) {
            gsv::log::info("[cfm] CUDA 会话：steps={} cfg_rate={} 用 GPU 原生 Euler 采样（不加载 CPU 变体图；"
                           "官方 TTS.py 亦为运行时采样）",
                           want_steps, want_cfg);
            active_cfm_index = 0;
            return 0;
        }
        if (const gsv::model::CfmVariant* variant = files.find_cfm_variant(want_steps, want_cfg)) {
            if (cfm_cache.size() > 1 && cfm_cache[1].path == variant->path) {
                gsv::log::info("[cfm] 变体缓存命中: {}（steps={} cfg={:.3f}）", cfm_cache[1].file, variant->steps,
                               variant->cfg_rate);
                active_cfm_index = 1;
                return 1;
            }
            if (cfm_cache.size() > 1) {
                gsv::log::info("[cfm] 释放上一个变体 {}（缓存上限 {} 个，释放 {:.1f} MB）", cfm_cache[1].file,
                               kMaxCfmCache, cfm_cache[1].megabytes);
                cfm_cache.pop_back();
            }
            gsv::log::info("[cfm] 惰性加载变体 {}（steps={} cfg={:.3f}）", gsv::utf8::to_utf8(variant->path.filename()),
                           variant->steps, variant->cfg_rate);
            CfmCacheEntry entry;
            load_cfm_entry(entry, variant->path, /*on_gpu=*/false, variant->steps, variant->cfg_rate);
            cfm_cache.push_back(std::move(entry));
            active_cfm_index = cfm_cache.size() - 1;
            return active_cfm_index;
        }
        gsv::log::info("CFM runtime sampling: steps={} cfg_rate={}", want_steps, want_cfg);
        active_cfm_index = 0;
        return 0;
    }

    void ensure_loaded() {
        if (loaded) {
            return;
        }
        gsv::model::initialize();
        gsv::log::info("模型目录 = {} / 设备 = {}", gsv::utf8::to_utf8(files.dir),
                       cuda ? "cuda:" + std::to_string(options.device_index) : "cpu");
        // FP16 显存收益对比：从进程加载前开始统计本进程 torch CUDA 分配峰值
        reset_gpu_peak();
        core::Stopwatch timer;
        if (!options.sovits_base.empty() && options.sovits_checkpoint.empty()) {
            throw std::invalid_argument("A SoVITS base requires a V5 LoRA checkpoint");
        }
        if (!options.sovits_checkpoint.empty()) {
            sovits_checkpoint.emplace(options.sovits_checkpoint, options.sovits_base, files.version);
            gsv::log::info("SoVITS 原版 S2 权重已读取：{}", gsv::utf8::to_utf8(options.sovits_checkpoint));
        }

        ssl = gsv::model::ScriptModule::load(files.ssl);
        const bool source_ssl_available = cuda && options.fp16 &&
            std::filesystem::is_regular_file(gsv::model::HubertCuda::executable());
        bool ssl_weights_changed = false;
        if (!options.hubert_source.empty())
            gsv::model::EncoderWeights(options.hubert_source).apply(ssl, "hubert.",
                source_ssl_available ? &ssl_weights_changed : nullptr);
        vq = load_sovits_graph(files.vq);
        // refprep：CUDA 会话优先 device-safe 变体（refprep_gpu.pt，window/mel 基为 buffer），
        // 保持 fp32（STFT/half 不稳定）；缺图则沿用原 CPU 图并 warn。
        const bool refprep_gpu_enabled = env_flag("GSV_REFPREP_GPU", true);
        if (cuda && !files.refprep_gpu.empty() && refprep_gpu_enabled) {
            refprep = load_sovits_graph(files.refprep_gpu);
            move_to_device(refprep, device);
            refprep_on_gpu = true;
            gsv::log::info("[dev] refprep -> CUDA fp32（{}）", gsv::utf8::to_utf8(files.refprep_gpu.filename()));
        } else {
            refprep = load_sovits_graph(files.refprep);
            if (cuda && !refprep_gpu_enabled) {
                gsv::log::info("refprep: GSV_REFPREP_GPU=0 -> 强制 CPU fp32（A/B 用）");
            } else if (cuda) {
                gsv::log::warn("refprep: CUDA 会话但缺 refprep_gpu.pt（export_v5.py --device-safe），回退 CPU fp32");
            }
        }
        split_encp = files.has_encp_split();
        if (split_encp) {
            // fp16 请求且存在 half-safe 图时优先加载（图是 dtype 动态的，fp32 前向也正确）；
            // 默认（fp32 会话 / 无 half 图）仍加载原 encp_s1.pt，行为不变。
            const std::filesystem::path s1_half_path = files.encp_s1.parent_path() / "encp_s1_half.pt";
            std::error_code s1_ec;
            s1_half_graph = fp16_requested && std::filesystem::is_regular_file(s1_half_path, s1_ec);
            s1 = load_sovits_graph(s1_half_graph ? s1_half_path : files.encp_s1);
            if (s1_half_graph) {
                gsv::log::info("[fp16] encp_s1 使用 half-safe 图：{}", gsv::utf8::to_utf8(s1_half_path.filename()));
            }
            bridge = load_sovits_graph(files.encp_bridge);
            s2 = load_sovits_graph(files.encp_s2);
        } else {
            encp_all = load_sovits_graph(files.encp);
        }
        auto buffered_t2s = files.t2s.parent_path() / "t2s_gpu_half.pt";
        const bool request_gpu_t2s = cuda && !(fp16_requested && fp16_env_skips("t2s"));
        if (request_gpu_t2s && !std::filesystem::is_regular_file(buffered_t2s)) {
            // Dev bundles may supply the same model's portable transformer only
            // through the batch export. A single active row still uses serial sampling.
            const auto batch = files.t2s.parent_path() / "t2s_batch_gpu_half.pt";
            if (std::filesystem::is_regular_file(batch)) {
                buffered_t2s = batch;
                t2s_batch_graph = true;
            }
        }
        t2s_gpu_graph = request_gpu_t2s && std::filesystem::is_regular_file(buffered_t2s);
        t2s = gsv::model::ScriptModule::load(t2s_gpu_graph ? buffered_t2s : files.t2s);
        if (t2s_gpu_graph) gsv::log::info("[dev] t2s 使用 CUDA 可迁移图：{}", gsv::utf8::to_utf8(buffered_t2s.filename()));
        else if (request_gpu_t2s) gsv::log::warn("缺少 t2s_gpu_half.pt，t2s 使用 CPU fp32");
        if (gpt_checkpoint) gpt_checkpoint->apply(t2s.module());
        if (t2s_gpu_graph) move_to_device(t2s, device);
        vocoder = gsv::model::ScriptModule::load(files.vocoder);

        if (cuda) {
            const auto cfm_cuda_path = files.cfm_cuda.empty() ? (files.dir / gsv::model::kCfmCudaFile) : files.cfm_cuda;
            std::error_code ec;
            cfm_gpu = std::filesystem::is_regular_file(cfm_cuda_path, ec);
            CfmCacheEntry entry;
            if (cfm_gpu) {
                // fp16 请求且存在 half-safe 图时加载 cfm_cuda_half.pt（dtype 动态图）；
                // 默认路径仍加载 cfm_cuda.pt，行为不变。
                const std::filesystem::path cfm_half_path = cfm_cuda_path.parent_path() / "cfm_cuda_half.pt";
                std::error_code cfm_ec;
                cfm_half_graph = fp16_requested && std::filesystem::is_regular_file(cfm_half_path, cfm_ec);
                load_cfm_entry(entry, cfm_half_graph ? cfm_half_path : cfm_cuda_path, /*on_gpu=*/true,
                               files.cfm_default_steps, files.cfm_default_cfg_rate);
                if (cfm_half_graph) {
                    gsv::log::info("[fp16] cfm 使用 half-safe 图：{}",
                                   gsv::utf8::to_utf8(cfm_half_path.filename()));
                }
            } else {
                if (!options.allow_cpu_cfm_fallback) {
                    throw std::runtime_error("CUDA 模式需要 " + gsv::utf8::to_utf8(cfm_cuda_path) +
                                             "（请先跑 tools/py/export_cfm_cuda.py）");
                }
                gsv::log::warn("缺少 cfm_cuda.pt，回退 CPU cfm（正确但慢约 10 倍；可用 tools/py/export_cfm_cuda.py "
                               "--out <模型目录> 导出 GPU 图）：{}", gsv::utf8::to_utf8(cfm_cuda_path));
                load_cfm_entry(entry, files.cfm, /*on_gpu=*/false, files.cfm_default_steps,
                               files.cfm_default_cfg_rate);
            }
            cfm_cache.push_back(std::move(entry));
            if (gpu_encoder) {
                move_to_device(ssl, device);
                move_to_device(vq, device);
                if (split_encp) {
                    // 只有 split 三段存在时才搬。没有 encp_s1/bridge/s2 的目录（例如只用
                    // export_v5.py 导出的目录）里这三个 ScriptModule 为空，搬空模块会崩。
                    move_to_device(s1, device);
                    move_to_device(bridge, device);
                    move_to_device(s2, device);
                }
            }
            move_to_device(vocoder, device);
            if (!split_encp && gpu_encoder) {
                move_to_device(encp_all, device);
            }
        } else {
            CfmCacheEntry entry;
            load_cfm_entry(entry, files.cfm, /*on_gpu=*/false, files.cfm_default_steps,
                           files.cfm_default_cfg_rate);
            cfm_cache.push_back(std::move(entry));
        }
        active_cfm_index = 0;

        enable_fp16_modules();
        if (half_ssl && source_ssl_available && !ssl_weights_changed) {
            source_cuda_vq = half_vq && !sovits_checkpoint;
            source_cuda_ssl = std::make_unique<gsv::model::HubertCuda>(files.ssl, device.has_index() ? device.index() : 0,
                true, source_cuda_vq ? files.vq : std::filesystem::path{});
            ssl = {};
            if (source_cuda_vq) vq = {};
            gsv::log::info("FP16 参考音频使用原生 LibTorch 2.7.1/cu128 HuBERT");
        }
        if (half_s1 && half_bridge && half_s2 && half_cfm && half_vocoder && refprep_on_gpu &&
            !sovits_checkpoint && gsv::model::AcousticCuda::available(options.models_dir)) {
            native_acoustic = std::make_unique<gsv::model::AcousticCuda>(options.models_dir,options.device_index);
            gsv::log::info("FP16 声学推理使用原生 LibTorch 2.7.1/cu128");
        }
        if (t2s_gpu_graph) configure_t2s_attention(t2s.module());
        log_gpu_memory("模块加载后");
        // 加载/转 half 过程会有瞬时峰值（fp32 权重搬到 GPU 再 to(kHalf)），这里把 allocator 峰值
        // 重置为当前值：之后 log_gpu_memory("合成后") 得到的就是「合成阶段」的峰值，用于比
        // fp32 vs fp16 的显存收益（否则两侧都被加载时 ~1.9GB 的转换尖峰淹没）。
        reset_gpu_peak();
        log_gpu_memory("合成前");

        loaded = true;
        gsv::log::info("常驻模块加载完成（{:.2f} s，cfm={}）", timer.elapsed(), cfm_gpu ? "gpu" : "cpu");
        if (files.has_cfm_variants() && files.cfm_default_known) {
            gsv::log::info("CFM 运行时变体: {} 个可选（默认 steps={} cfg={:.3f}；惰性加载，最多缓存 {} 个）",
                           files.cfm_variants.size(), files.cfm_default_steps, files.cfm_default_cfg_rate,
                           kMaxCfmCache);
        } else {
            gsv::log::info("CFM 运行时变体: 模型目录未提供 meta.json 变体信息（steps/cfg 请求将回退默认图）");
        }
    }

    torch::Device encp_device() const {
        return (cuda && gpu_encoder) ? device : torch::Device(torch::kCPU);
    }
    torch::Device cfm_device() const {
        if (cfm_cache.empty()) {
            return torch::Device(torch::kCPU);
        }
        return (cuda && cfm_cache[active_cfm_index].on_gpu) ? device : torch::Device(torch::kCPU);
    }
    torch::Device vocoder_device() const { return cuda ? device : torch::Device(torch::kCPU); }

    // Python 等价：enc_p -> (speed!=1 ? linear interp on 192-d y) -> bridge -> interp2 -> wns1(mask)
    std::vector<Tensor> reference_features(const Tensor& wave) {
        if (native_acoustic) return native_acoustic->run(gsv::model::AcousticStage::reference,{wave});
        return refprep.forward_multi({wave});
    }
    Tensor vocode(const Tensor& mel) {
        if (native_acoustic) return native_acoustic->run(gsv::model::AcousticStage::vocoder,{mel}).at(0);
        return vocoder.forward({mel});
    }
    Tensor compute_fea(const Tensor& codes, const Tensor& phones, const Tensor& ge, double speed) {
        if (native_acoustic) return native_acoustic->run(gsv::model::AcousticStage::condition,{codes,phones,ge},speed).at(0).to(encp_device());
        if (!split_encp) {
            if (speed != 1.0) {
                throw std::runtime_error("模型目录缺少 encp_s1/encp_bridge/encp_s2，无法支持 speed != 1");
            }
            const auto dtype = dtype_of(encp_all);
            return encp_all.forward({codes, phones, ge.to(dtype)});
        }
        // encp_s1 保持 fp32（图内 attentions conv 不兼容 half）；bridge/s2 可能为 half，
        // 因此在每一层边界按目标模块 dtype 显式转换（不假设整条链 dtype 一致）。
        const auto s1_dtype = dtype_of(s1);
        Tensor y = s1.forward({codes, phones, ge.to(s1_dtype)});  // [1,192,T=codes*2]
        if (speed != 1.0) {
            const auto target = static_cast<std::int64_t>(static_cast<double>(y.size(2)) / speed) + 1;
            y = torch::nn::functional::interpolate(
                y, torch::nn::functional::InterpolateFuncOptions()
                       .size(std::vector<std::int64_t>{target})
                       .mode(torch::kLinear));
        }
        const auto bridge_dtype = dtype_of(bridge);
        Tensor bridge_in = y.scalar_type() == bridge_dtype ? y : y.to(bridge_dtype);
        const Tensor fea50 = bridge.forward({bridge_in});
        const int64_t codes_len = codes.size(2);
        const int64_t valid = (speed == 1.0)
                                  ? codes_len * 4
                                  : static_cast<std::int64_t>(static_cast<double>(codes_len * 4) / speed) + 1;
        const auto s2_dtype = dtype_of(s2);
        Tensor fea50_in = fea50.scalar_type() == s2_dtype ? fea50 : fea50.to(s2_dtype);
        const int64_t total = fea50_in.size(2) * 2;
        const Tensor mask =
            (torch::arange(total, torch::TensorOptions().dtype(fea50_in.dtype()).device(fea50_in.device())) <
             static_cast<double>(valid))
                .to(fea50_in.dtype())
                .reshape({1, 1, total});
        return s2.forward({fea50_in, mask, ge.to(s2_dtype)});
    }

    // 只种一次种子：CPU 生成器 +（CUDA 时）所有 CUDA 生成器
    void seed_devices(std::int64_t seed) {
        gsv::model::set_seed(seed);
#ifdef GSV_WITH_CUDA
        if (cuda) {
            torch::cuda::manual_seed_all(static_cast<std::uint64_t>(seed));
        }
#endif
    }
};

V5Session::V5Session(std::filesystem::path models_dir) {
    V5SessionOptions options;
    options.models_dir = std::move(models_dir);
    impl_ = std::make_unique<Impl>(std::move(options));
}

V5Session::V5Session(V5SessionOptions options) : impl_(std::make_unique<Impl>(std::move(options))) {}
V5Session::~V5Session() = default;
V5Session::V5Session(V5Session&&) noexcept = default;
V5Session& V5Session::operator=(V5Session&&) noexcept = default;

const std::filesystem::path& V5Session::models_dir() const { return impl_->files.dir; }
ComputeDevice V5Session::device() const { return impl_->cuda ? ComputeDevice::Cuda : ComputeDevice::Cpu; }
bool V5Session::is_cuda() const { return impl_->cuda; }
bool V5Session::cfm_on_gpu() const { return impl_->cfm_gpu; }

std::vector<gsv::model::CfmVariant> V5Session::cfm_variants() const { return impl_->files.cfm_variants; }

std::string V5Session::active_cfm_variant() const {
    if (impl_->cfm_cache.empty()) {
        return {};
    }
    return impl_->cfm_cache[impl_->active_cfm_index].file;
}

void V5Session::seed(std::int64_t seed, bool fresh_reference) {
    impl_->seed_devices(seed);
    if (fresh_reference) {
        // The V5 Chinese HuBERT encoder draws one CPU LayerDrop probability in each
        // of its 12 layers even in eval mode. Tracing prunes those unused draws.
        static_cast<void>(torch::rand({12}, torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32)));
    }
}

void V5Session::warm_up() {
    gsv::model::initialize();
    impl_->ensure_loaded();
    // CUDA refprep 预热：STFT（cuFFT plan）首次调用约 0.3~0.5 s，属于一次性开销；
    // 在加载阶段用 3 s 静音跑一次，把它从「每句参考音预处理」里挪走。
    // 失败不影响正确性（真正调用 refprep 时会再报），只记 warn。
    if (impl_->cuda && impl_->refprep_on_gpu) {
        try {
            const core::Stopwatch timer;
            const Tensor dummy =
                torch::zeros({1, 96000}, torch::TensorOptions().dtype(torch::kFloat32).device(impl_->device));
            const std::vector<Tensor> outs = impl_->refprep.forward_multi({dummy});
            if (outs.size() != 2) {
                throw std::runtime_error("refprep warm-up 输出个数异常");
            }
            gsv::log::info("[dev] refprep CUDA warm-up {:.3f}s（cuFFT plan 等一次性开销挪到加载阶段）",
                           timer.elapsed());
        } catch (const std::exception& error) {
            gsv::log::warn("refprep CUDA warm-up 失败（不影响正确性）：{}", error.what());
        }
    }
}

double V5Session::resident_megabytes() const {
    double bytes = 0.0;
    for (const auto& path : {impl_->files.ssl, impl_->files.vq, impl_->files.refprep, impl_->files.t2s,
                             impl_->files.vocoder, impl_->files.encp_s1, impl_->files.encp_s2, impl_->files.encp,
                             impl_->files.encp_bridge}) {
        bytes += static_cast<double>(gsv::model::ModelFiles::file_size(path));
    }
    // CFM 变体缓存（默认 + 至多 1 个额外变体；都按实际加载的图计）
    for (const auto& entry : impl_->cfm_cache) {
        bytes += entry.megabytes * 1024.0 * 1024.0;
    }
    return bytes / (1024.0 * 1024.0);
}

ReferenceCache V5Session::prepare_reference(const Tensor& ref16k, const Tensor& ref32k, const Tensor& phones0,
                                            std::int64_t ssl_silence_samples) {
    impl_->ensure_loaded();
    core::Stopwatch timer;
    ReferenceCache cache;

    const Tensor wav16k = normalize_wave(ref16k, "ref16k");
    // ---- 官方参考音 3~10 秒校验（TTS.py:907-918 _set_prompt_semantic）----
    //   if wav16k.shape[-1] > 160000 or wav16k.shape[-1] < 48000:
    //       raise OSError("参考音频在3~10秒范围外，请更换！")
    validate_reference_length(wav16k.size(1));
    const Tensor silence = torch::zeros({1, ssl_silence_samples}, wav16k.options());
    const Tensor wav_in = torch::cat({wav16k, silence}, -1);
    gsv::log::info("[ref] ssl 输入 = {}（末尾补 {} 个零，TTS.py:908 quirk）", gsv::model::shape_string(wav_in),
                   ssl_silence_samples);
    {
        // ssl 可能为 half（CUDA fp16）：按模块 dtype 显式转输入，不依赖隐式转换
        if (impl_->source_cuda_ssl) {
            cache.ssl = impl_->source_cuda_ssl->forward(wav_in, false, impl_->source_cuda_vq ? &cache.codes : nullptr)
                            .to(impl_->encp_device());
            if (impl_->source_cuda_vq) cache.codes = cache.codes.to(impl_->encp_device());
        } else {
            const auto ssl_dtype = Impl::dtype_of(impl_->ssl);
            cache.ssl = impl_->ssl.forward({wav_in.to(impl_->encp_device(), ssl_dtype)});
        }
    }
    gsv::log::info("[ref] ssl = {}  ({:.2f} s)", gsv::model::shape_string(cache.ssl), timer.restart());

    if (!cache.codes.defined()) {
        // vq 可能为 half（ssl 为 half 时输出也是 half；skip 组合时需转换）
        const auto vq_dtype = Impl::dtype_of(impl_->vq);
        Tensor vq_in = cache.ssl.scalar_type() == vq_dtype ? cache.ssl : cache.ssl.to(vq_dtype);
        cache.codes = normalize_codes_1d(impl_->vq.forward({vq_in}));
    }
    gsv::log::info("[ref] codes = {}  ({:.2f} s)", gsv::model::shape_string(cache.codes), timer.restart());

    // ---- 官方参考音 32k 双口径（TTS.py:870-905 + 1797-1808）----
    //   ge（ref_enc 频谱路径）: 参考音峰值>1 时先除以 min(2, maxx)（TTS.py:886-888 _get_ref_spec）
    //   mel2（v5 CFM 的 prompt mel）: 官方用 prompt_cache["raw_audio"] 重采样到 32k 后**不归一化**
    //     （TTS.py:1797-1808：ref_audio = raw_audio -> resample -> mel_fn_v4 -> norm_spec）
    // 两者的共同点：16k(SSL) 路径官方都不归一化。refprep.pt 一次前向同时输出 ge/mel2，
    // 因此峰值>1 时需要调用两次（归一化输入取 ge，原始输入取 mel2）；峰值<=1 时只调用一次。
    // refprep：默认 CPU fp32；CUDA 会话 + refprep_gpu.pt 时模块在 GPU fp32。
    // 输入按模块 device/dtype 搬；ge 回 encp 设备，mel2 回 CPU（分块规划用）。
    const torch::Device refprep_device = impl_->refprep.device();
    const torch::ScalarType refprep_dtype = impl_->refprep.dtype();
    const auto refprep_input = [&](const Tensor& value) {
        return value.to(refprep_device).to(refprep_dtype);
    };
    Tensor ref32k_raw = normalize_wave(ref32k, "ref32k");
    const double ref32k_peak = ref32k_raw.abs().max().item<double>();
    Tensor ref32k_norm = ref32k_raw;
    double ref32k_divisor = 1.0;
    if (ref32k_peak > 1.0) {
        ref32k_divisor = std::min(2.0, ref32k_peak);
        ref32k_norm = ref32k_raw / ref32k_divisor;
        gsv::log::info("[ref] 32k 参考音峰值 {:.4f} > 1：ge 路径除以 min(2, maxx) = {:.4f}（官方 TTS.py:886-888）；"
                       "mel2 路径按官方用未归一化音频（TTS.py:1797-1808）",
                       ref32k_peak, ref32k_divisor);
    }
    const core::Stopwatch refprep_timer;
    std::vector<Tensor> result = impl_->reference_features(refprep_input(ref32k_norm));
    gsv::log::info("[ref] refprep({}) 耗时 {:.3f}s", impl_->refprep_on_gpu ? "cuda" : "cpu", refprep_timer.elapsed());
    if (result.size() != 2) {
        throw std::runtime_error("refprep 期望返回 (ge, mel2) 两个张量，实际 " + std::to_string(result.size()));
    }
    cache.ge = result[0].to(impl_->encp_device());
    cache.mel2 = result[1].to(torch::kFloat32).to(torch::kCPU);  // 保持 CPU（分块规划/切片用）
    if (ref32k_divisor != 1.0) {
        cache.mel2 = prepare_vocoder_mel(ref32k_raw);
    }
    require_mel_shape(cache.mel2, "refprep.mel2");
    gsv::log::info("[ref] ge = {} mel2 = {}  ({:.2f} s)", gsv::model::shape_string(cache.ge),
                   gsv::model::shape_string(cache.mel2), timer.restart());

    const Tensor codes_3d = normalize_codes_3d(cache.codes);
    cache.fea_ref = impl_->compute_fea(codes_3d, phones0.to(torch::kLong).to(impl_->encp_device()), cache.ge, 1.0);
    require_feature(cache.fea_ref, "encp(fea_ref)");
    gsv::log::info("[ref] fea_ref = {}（参考音预处理合计 {:.2f} s）", gsv::model::shape_string(cache.fea_ref),
                   timer.elapsed());
    return cache;
}

Tensor V5Session::prepare_vocoder_mel(const Tensor& ref32k) {
    const auto input = normalize_wave(ref32k, "ref32k").to(impl_->refprep.device(), impl_->refprep.dtype());
    const auto features = impl_->reference_features(input);
    if (features.size() != 2) throw std::runtime_error("refprep 需要返回 ge 和 mel2");
    auto mel = features[1].to(torch::kCPU, torch::kFloat32);
    require_mel_shape(mel, "refprep.mel2");
    return mel;
}

PipelineOutput V5Session::synthesize(const ReferenceCache& reference, const PipelineInputs& inputs,
                                     const PipelineOptions& options) {
    return synthesize_impl(reference, inputs, options, nullptr);
}

void V5Session::synthesize_semantic_stream(const ReferenceCache& reference, const PipelineInputs& inputs,
                                          const SemanticStreamingOptions& settings, const PipelineOptions& options,
                                          std::stop_token stop) {
    using Clock = std::chrono::steady_clock;
    impl_->ensure_loaded();
    constexpr std::int64_t samples_per_frame = 480;
    constexpr std::int64_t context_limit = 1000;
    const auto in_range = [](double value, double low, double high) { return value >= low && value <= high; };
    if (!in_range(settings.chunk_seconds, 0.2, 5.0) ||
        !in_range(settings.lookahead_seconds, 0.0, 0.5) ||
        !in_range(settings.overlap_seconds, 0.0, 0.2) ||
        !in_range(settings.gpt_lookahead_seconds, 0.16, 2.0) ||
        settings.token_interval < 1 || !in_range(inputs.speed, 0.1, 4.0)) {
        throw std::invalid_argument("Invalid semantic streaming window settings");
    }
    const auto frames = [](double seconds) { return static_cast<std::int64_t>(std::llround(seconds * 100)); };
    const auto initial = frames(settings.chunk_seconds);
    const auto lookahead = frames(settings.lookahead_seconds);
    const auto holdback = frames(settings.gpt_lookahead_seconds);
    const auto overlap_frames = std::min(frames(settings.overlap_seconds), initial - 1);
    const auto fade = overlap_frames * samples_per_frame;
    const auto available = std::min(reference.mel2.size(-1), reference.fea_ref.size(-1));
    const auto count = std::min<std::int64_t>(500, available);
    if (count <= 0 || count + initial + lookahead > context_limit) {
        throw std::invalid_argument("Reference plus streaming window exceeds V5 acoustic context");
    }
    auto& cfm = impl_->cfm_cache[impl_->ensure_cfm(inputs)];
    const auto cfm_device = impl_->cfm_device();
    const auto cfm_dtype = Impl::dtype_of(cfm.module);
    const auto vocoder_device = impl_->vocoder_device();
    const auto vocoder_dtype = Impl::dtype_of(impl_->vocoder);
    const auto tail = [](const Tensor& data, std::int64_t n) {
        n = std::min(n, data.size(-1));
        return data.narrow(-1, data.size(-1) - n, n);
    };
    const auto ref_mel = reference.mel2.narrow(-1, available - count, count).to(cfm_device, cfm_dtype);
    const auto ref_fea = reference.fea_ref.narrow(-1, available - count, count).to(cfm_device, cfm_dtype);
    auto history = ref_mel.narrow(-1, 0, 0);
    auto feature_history = ref_fea.narrow(-1, 0, 0);
    const auto alpha = torch::linspace(0.0, 1.0, fade, torch::kFloat32);
    const auto phones = inputs.phones1.to(impl_->encp_device(), torch::kLong);
    Tensor pending;
    std::int64_t cursor = 0;
    std::int64_t index = 0;
    const auto started = Clock::now();
    auto first_pcm_at = started;
    auto last_emission = started;
    auto last_core = initial;
    double audio_seconds = 0.0;
    double seconds_per_frame = 0.0;
    const auto choose_core = [&] {
        if (!settings.hybrid || index == 0) return initial;
        const auto slack = audio_seconds - std::chrono::duration<double>(Clock::now() - first_pcm_at).count();
        const auto growth_limit = std::min({last_core * 3 / 2, context_limit - count, std::int64_t{640}});
        const auto affordable = std::clamp((slack - 0.1) / (seconds_per_frame * 1.25),
                                           static_cast<double>(initial), static_cast<double>(growth_limit));
        return static_cast<std::int64_t>(affordable);
    };
    auto rng = at::detail::createCPUGenerator(static_cast<std::uint64_t>(inputs.seed));
#ifdef GSV_WITH_CUDA
    if (cfm_device.is_cuda()) {
        rng = at::cuda::detail::createCUDAGenerator(cfm_device.index());
        rng.set_current_seed(static_cast<std::uint64_t>(inputs.seed));
    }
#endif
    decode_semantic_prefixes(impl_->t2s.module(), normalize_codes_1d(reference.codes), impl_->t2s_graph_cache, inputs,
        impl_->t2s_gpu_graph ? impl_->device : torch::Device(torch::kCPU),
        std::min<std::int64_t>(16, settings.token_interval), stop, [&](const Tensor& tokens, bool finished) {
            auto core = choose_core();
            const auto future = settings.hybrid && cursor != 0 ? 0 : lookahead;
            const auto required = static_cast<std::int64_t>(std::ceil(
                (cursor + core + future + holdback) * inputs.speed / 4.0));
            if (!finished && tokens.size(-1) < required) return;
            auto target = impl_->compute_fea(tokens.to(impl_->encp_device()), phones, reference.ge, inputs.speed)
                              .to(cfm_device, cfm_dtype);
            const auto total = target.size(-1);
            const auto safe_end = finished ? total : total - future - holdback;
            while (!stop.stop_requested() && cursor < total && (finished || cursor + core <= safe_end)) {
                const auto end = std::min(cursor + core, total);
                const auto window_future = settings.hybrid && cursor != 0 ? 0 : lookahead;
                const auto rolling = std::min({std::int64_t{32}, count, history.size(-1)});
                const auto prefix = count - rolling;
                const auto prompt = torch::cat({ref_mel.narrow(-1, 0, prefix), tail(history, rolling)}, -1);
                const auto context_features = settings.hybrid ? tail(feature_history, rolling)
                    : target.narrow(-1, cursor - rolling, rolling);
                const auto features = torch::cat({ref_fea.narrow(-1, 0, prefix),
                    context_features, target.narrow(-1, cursor, std::min(end + window_future, total) - cursor)}, -1);
                const auto mu = features.transpose(2, 1);
                const auto lens = torch::full({1}, mu.size(1), mu.options().dtype(torch::kLong));
                const auto noise = at::randn({1, kMelBins, mu.size(1)}, rng, mu.options());
                const auto generated = impl_->sample_cfm(cfm, inputs, mu, lens, prompt, noise).slice(-1, count);
                const auto accepted = generated.narrow(-1, 0, end - cursor);
                const auto left = tail(history, std::max<std::int64_t>(24, overlap_frames));
                const auto vocoder_input = denormalize_spec(torch::cat({left, generated}, -1)
                    .to(vocoder_device, vocoder_dtype)).contiguous();
                const auto audio = impl_->vocode(vocoder_input).reshape({-1}).to(torch::kCPU, torch::kFloat32);
                const auto offset = left.size(-1) * samples_per_frame;
                auto current = audio.narrow(0, offset, (end - cursor) * samples_per_frame);
                const auto blend = pending.defined()
                    ? pending * (1 - alpha) + audio.narrow(0, offset - fade, fade) * alpha
                    : current.narrow(0, 0, 0);
                if (fade && (!finished || end != total)) {
                    pending = tail(current, fade);
                    current = current.narrow(0, 0, current.size(0) - fade);
                } else {
                    pending = Tensor{};
                }
                const auto emitted = torch::cat({blend, current}, 0);
                if (!torch::isfinite(emitted).all().item<bool>()) throw std::runtime_error("Non-finite semantic stream audio");
                history = tail(torch::cat({history, accepted}, -1), 32);
                feature_history = tail(torch::cat({feature_history, target.narrow(-1, cursor, end - cursor)}, -1), 32);
                const auto now = Clock::now();
                if (index == 0) {
                    first_pcm_at = now;
                    gsv::log::info("Semantic first PCM from {} GPT prefix ({} tokens)",
                                   finished ? "complete" : "partial", tokens.size(-1));
                }
                const auto cost = std::chrono::duration<double>(now - last_emission).count() / (end - cursor);
                seconds_per_frame = std::max(cost, seconds_per_frame * 0.8);
                audio_seconds += static_cast<double>(emitted.numel()) / 48000;
                last_emission = now;
                last_core = core;
                cursor = end;
                options.chunk_wav_callback(index++, emitted);
                core = choose_core();
            }
            if (finished && !stop.stop_requested() && pending.defined()) {
                options.chunk_wav_callback(index, pending);
            }
        });
}

PipelineOutput V5Session::synthesize_from_semantic(const ReferenceCache& reference, const PipelineInputs& inputs,
                                                    const torch::Tensor& pred_semantic,
                                                    const PipelineOptions& options) {
    torch::Tensor semantic = pred_semantic.to(torch::kLong).to(torch::kCPU).contiguous();
    if (semantic.dim() != 3 || semantic.size(0) != 1 || semantic.size(1) != 1 || semantic.size(2) <= 0) {
        throw std::runtime_error("synthesize_from_semantic: pred_semantic 期望 [1,1,T]，实际 " +
                                 gsv::model::shape_string(pred_semantic));
    }
    return synthesize_impl(reference, inputs, options, &semantic);
}

bool V5Session::batch_t2s_available() const {
    std::error_code ec;
    return std::filesystem::is_regular_file(impl_->files.t2s.parent_path() / "t2s_batch.pt", ec);
}

BatchT2SResult V5Session::run_batch_t2s(const ReferenceCache& reference, const BatchT2SRequest& request) {
    impl_->ensure_loaded();
    if (!impl_->batch_t2s) {
        BatchT2SOptions batch_options;
        batch_options.models_dir = impl_->files.t2s.parent_path();
        batch_options.gpt_checkpoint = impl_->gpt_checkpoint;
        batch_options.use_cuda = impl_->cuda;                       // task-34：CUDA 会话把批图搬 GPU
        batch_options.half = impl_->cuda && impl_->fp16_requested;   // fp16 会话用 half 权重（图 dtype 动态）
        batch_options.device_index = impl_->options.device_index;
        impl_->batch_t2s = std::make_unique<BatchT2S>(batch_options);
    }
    BatchT2SRequest effective = request;
    // 与 synthesize 里串行路径完全相同的 prompt_semantic 口径（codes -> [1,T]）
    effective.prompt_semantic = normalize_codes_1d(reference.codes).unsqueeze(0).to(torch::kCPU).contiguous();
    BatchT2SResult result = impl_->batch_t2s->run(effective);
    gsv::log::plain("[stage 5b] t2s_batch          ({}, {})",
                    gsv::utf8::to_utf8(impl_->batch_t2s->module_path().filename()),
                    impl_->batch_t2s->device_note());
    gsv::log::info("batch T2S: B={} max_len={} token_counts=[{}] 耗时 {:.2f}s", result.pred_semantic.size(),
                   result.max_len, [&]() {
                       std::string text;
                       for (std::size_t i = 0; i < result.token_counts.size(); ++i) {
                           if (i > 0) text += ",";
                           text += std::to_string(result.token_counts[i]);
                       }
                       return text;
                   }(),
                   result.seconds);
    if (result.unpruned_decode_rows > 0) {
        gsv::log::info("batch T2S 剪枝：计算 {} / {} 行步", result.decode_rows, result.unpruned_decode_rows);
    }
    return result;
}

Tensor V5Session::predict_semantic(const ReferenceCache& reference, const PipelineInputs& inputs,
                                   const PipelineOptions& options) {
    const torch::NoGradGuard guard;
    impl_->ensure_loaded();
    const Tensor phones0 = inputs.phones0.to(torch::kLong).contiguous();
    const Tensor phones1 = inputs.phones1.to(torch::kLong).contiguous();
    const Tensor bert0 = feature_tensor(inputs.bert0);
    const Tensor bert1 = feature_tensor(inputs.bert1);

    core::Stopwatch t2s_timer;
    const std::string t2s_graph_name =
        impl_->t2s_batch_graph ? "t2s_batch_gpu_half.pt" :
        impl_->t2s_gpu_graph ? "t2s_gpu_half.pt" : gsv::utf8::to_utf8(impl_->files.t2s.filename());
    gsv::log::plain("[stage 5/7] t2s                 ({})", t2s_graph_name);
    const Tensor prompt_semantic = normalize_codes_1d(reference.codes).unsqueeze(0).to(torch::kCPU);
    const int64_t top_k_value = inputs.top_k.reshape({-1})[0].item<int64_t>();
    gsv::log::info("t2s 采样: seed={} top_k={} top_p={} temperature={} repetition_penalty={} -> "
                   "prompt_semantic={} phones0={} phones1={}（图={}）",
                   inputs.seed, top_k_value, inputs.top_p, inputs.temperature, inputs.repetition_penalty,
                   gsv::model::shape_string(prompt_semantic), gsv::model::shape_string(phones0),
                   gsv::model::shape_string(phones1), t2s_graph_name);
    if (options.reseed) {
        impl_->seed_devices(inputs.seed);
    }
    // GPU/half 图：张量搬到 CUDA（bert 保持 float32，图内按权重 dtype 转换）；token 输出再回 CPU。
    const bool t2s_on_gpu = impl_->t2s_gpu_graph;
    Tensor t2s_prompt = prompt_semantic;
    Tensor t2s_phones0 = phones0;
    Tensor t2s_phones1 = phones1;
    Tensor t2s_bert0 = bert0;
    Tensor t2s_bert1 = bert1;
    if (t2s_on_gpu) {
        const auto dev = impl_->device;
        t2s_prompt = prompt_semantic.to(dev);
        t2s_phones0 = phones0.to(dev);
        t2s_phones1 = phones1.to(dev);
        t2s_bert0 = bert0.to(dev);
        t2s_bert1 = bert1.to(dev);
    }
    const std::vector<torch::jit::IValue> t2s_args{t2s_prompt, t2s_phones0, t2s_phones1, t2s_bert0, t2s_bert1,
                                                  top_k_value, inputs.top_p, inputs.temperature,
                                                  inputs.repetition_penalty};
    const T2SAttentionScope attention(inputs.use_flash_attention);
    Tensor semantic;
    if (!options.use_exported_t2s) {
        const auto device = t2s_on_gpu ? impl_->device : torch::Device(torch::kCPU);
        semantic = decode_semantic_eager(impl_->t2s.module(), t2s_prompt,
            impl_->t2s_graph_cache, inputs, device);
    }
    if (!semantic.defined() && impl_->t2s_batch_graph) {
        if (!impl_->exported_serial_t2s.loaded()) {
            impl_->exported_serial_t2s = gsv::model::ScriptModule::load(impl_->files.t2s);
            if (impl_->gpt_checkpoint) impl_->gpt_checkpoint->apply(impl_->exported_serial_t2s.module());
        }
        semantic = impl_->exported_serial_t2s.forward_ivalues({prompt_semantic, phones0.cpu(), phones1.cpu(),
            bert0.cpu(), bert1.cpu(), top_k_value, inputs.top_p, inputs.temperature, inputs.repetition_penalty});
    } else if (!semantic.defined()) {
        semantic = impl_->t2s.forward_ivalues(t2s_args);
    }
    semantic = semantic.to(torch::kCPU);
    gsv::log::info("pred_semantic = {}  ({:.2f} s)", gsv::model::shape_string(semantic),
                   t2s_timer.restart());
    return semantic;
}

PipelineOutput V5Session::synthesize_impl(const ReferenceCache& reference, const PipelineInputs& inputs,
                                          const PipelineOptions& options,
                                          const torch::Tensor* pred_semantic_override) {
    impl_->ensure_loaded();
    PipelineOutput out;
    out.ssl = reference.ssl.to(torch::kCPU);
    out.codes = reference.codes.to(torch::kCPU);
    out.ge = reference.ge.to(torch::kCPU);
    out.mel2 = reference.mel2;
    out.fea_ref = reference.fea_ref.to(torch::kCPU);

    core::Stopwatch total_timer;
    const Tensor phones1 = inputs.phones1.to(torch::kLong).contiguous();

    // ---------------- 5) T2S：AR 采样（随机；默认 CPU fp32，fp16+CUDA 用 GPU/half 图） ----------------
    // batch 路径（pred_semantic_override 非空）跳过本段：T2S 已在 batch 图里一次性算好。
    if (pred_semantic_override != nullptr) {
        out.pred_semantic = pred_semantic_override->to(torch::kCPU).contiguous();
        gsv::log::plain("[stage 5/7] t2s                 跳过（batch 路径已预取 pred_semantic）");
        gsv::log::info("pred_semantic = {}（batch 路径注入，{} token）",
                       gsv::model::shape_string(out.pred_semantic), out.pred_semantic.size(2));
    } else {
        out.pred_semantic = predict_semantic(reference,inputs,options);
    }

    // ---------------- 4b) encp（fea_todo，含 speed；encp 在 GPU 时整个张量链在 GPU） ----------------
    {
        core::Stopwatch timer;
        const Tensor pred_3d = normalize_codes_3d(out.pred_semantic).to(impl_->encp_device());
        out.fea_todo = impl_->compute_fea(pred_3d, phones1.to(impl_->encp_device()), reference.ge, inputs.speed);
        require_feature(out.fea_todo, "encp(fea_todo)");
        gsv::log::info("fea_todo = {}（speed={}）({:.2f} s)", gsv::model::shape_string(out.fea_todo), inputs.speed,
                       timer.elapsed());
    }

    // ---------------- 6) CFM：分块 + 滚动尾 ----------------
    out.plan = plan_v5_chunks(out.mel2.size(-1), out.fea_ref.size(-1), out.fea_todo.size(-1), options.chunk);
    Tensor final_mel_norm;
    {
        const std::size_t cfm_slot = impl_->ensure_cfm(inputs);
        Impl::CfmCacheEntry& cfm_module = impl_->cfm_cache[cfm_slot];  // 非 const：module.forward() 需要非 const
        const torch::Device cfm_device = impl_->cfm_device();
        gsv::log::plain("[stage 6/7] cfm                 ({})", module_size_text(cfm_module.path));
        const auto [steps, cfg] = impl_->cfm_schedule(cfm_module, inputs);
        if (steps > 0) {
            gsv::log::info("cfm 变体 = {}  steps={} cfg_rate={:.3f}（请求 sample_steps={} cfg_rate={}）", cfm_module.file,
                           steps, cfg, inputs.sample_steps, inputs.cfg_rate);
        } else {
            gsv::log::info("cfm 图 = {}（目录未提供变体信息，steps/cfg 为导出期常量）", cfm_module.file);
        }
        gsv::log::info("分块: min_reference_frames={} reference_frames={} chunk_frames={} chunks={} cfm_device={}",
                       out.plan.min_reference_frames, out.plan.reference_frames, out.plan.chunk_frames,
                       out.plan.chunks.size(), cfm_module.on_gpu ? "cuda" : "cpu");

        // CFM dtype 跟随加载的图：默认 cfm_cuda.pt 是 fp32；fp16 会话若加载 cfm_cuda_half.pt
        // （--half-safe 导出）则 module 被转为 half。encp 阶段可能是 half，这里统一转成 CFM
        // 模块 dtype，避免 cat/forward dtype 不一致。
        const auto cfm_dtype = Impl::dtype_of(cfm_module.module);
        const std::int64_t slice_start = out.plan.min_reference_frames - out.plan.reference_frames;
        const Tensor ref_mel = out.mel2.narrow(-1, slice_start, out.plan.reference_frames).to(cfm_device).to(cfm_dtype);
        const Tensor ref_fea = out.fea_ref.narrow(-1, slice_start, out.plan.reference_frames)
                                   .to(cfm_device)
                                   .to(cfm_dtype);
        const Tensor fea_todo_dev = out.fea_todo.to(cfm_device).to(cfm_dtype);
        Tensor rolling_mel = ref_mel;
        Tensor rolling_fea = ref_fea;

        std::vector<Tensor> results;
        results.reserve(out.plan.chunks.size());
        if (options.keep_chunks) {
            out.chunks.reserve(out.plan.chunks.size());
        }
        for (const ChunkSpec& spec : out.plan.chunks) {
            const core::Stopwatch chunk_timer;
            const Tensor target = fea_todo_dev.narrow(-1, spec.target_start, spec.target_frames());

            Tensor prompt;
            Tensor features;
            if (spec.index == 0) {
                prompt = ref_mel;
                features = ref_fea;
            } else {
                const std::int64_t tail = spec.prompt_tail_frames;
                const std::int64_t prefix = spec.prompt_prefix_frames;
                if (tail > 0) {
                    prompt = torch::cat(
                        {ref_mel.narrow(-1, 0, prefix), rolling_mel.narrow(-1, rolling_mel.size(-1) - tail, tail)}, -1);
                    features = torch::cat(
                        {ref_fea.narrow(-1, 0, prefix), rolling_fea.narrow(-1, rolling_fea.size(-1) - tail, tail)}, -1);
                } else {
                    throw std::runtime_error("分块滚动尾为 0（参考帧或上一块长度退化），无法按 v5 语义构造 prompt");
                }
            }

            const Tensor mu = torch::cat({features, target}, -1).transpose(2, 1);
            const Tensor x_lens = torch::full({1}, static_cast<std::int64_t>(mu.size(1)),
                                              torch::TensorOptions().dtype(torch::kLong).device(cfm_device));
            Tensor x0;
            if (options.x0_provider) {
                // 固定 x0 的调试/对拍路径：统一到 CFM 设备与 dtype（fp16 时 CFM 图按 half 前向）
                x0 = options.x0_provider(spec.index, mu.size(1)).to(cfm_device).to(cfm_dtype);
            } else {
                x0 = torch::randn({1, kMelBins, mu.size(1)},
                                  torch::TensorOptions().dtype(cfm_dtype).device(cfm_device));
            }
            const Tensor mel_full = impl_->sample_cfm(cfm_module, inputs, mu, x_lens, prompt, x0);
            require_mel_shape(mel_full, "cfm.mel_full");
            const Tensor generated = mel_full.narrow(-1, prompt.size(-1), mel_full.size(-1) - prompt.size(-1));
            results.push_back(generated);

            if (options.keep_chunks) {
                ChunkRecord record;
                record.index = spec.index;
                record.target_start = spec.target_start;
                record.target_end = spec.target_end;
                record.mu = mu.to(torch::kCPU);
                record.x_lens = x_lens.to(torch::kCPU);
                record.prompt = prompt.to(torch::kCPU);
                record.x0 = x0.to(torch::kCPU);
                record.mel_full = mel_full.to(torch::kCPU);
                record.generated = generated.to(torch::kCPU);
                out.chunks.push_back(std::move(record));
            }

            if (options.chunk_wav_callback) {
                const core::Stopwatch voc_timer;
                const torch::Device voc_device = impl_->vocoder_device();
                const auto voc_dtype = Impl::dtype_of(impl_->vocoder);
                const Tensor chunk_mel = denormalize_spec(generated.to(voc_device)).to(voc_dtype).contiguous();
                const Tensor chunk_wav = impl_->vocode(chunk_mel).to(torch::kFloat32).to(torch::kCPU);
                options.chunk_wav_callback(spec.index, chunk_wav);
                gsv::log::info("chunk {}: 流式 vocoder -> wav={} ({:.2f} s)", spec.index,
                               gsv::model::shape_string(chunk_wav), voc_timer.elapsed());
            }

            const std::int64_t rolling_frames = std::min(out.plan.reference_frames, generated.size(-1));
            rolling_mel = generated.narrow(-1, generated.size(-1) - rolling_frames, rolling_frames);
            rolling_fea = target.narrow(-1, target.size(-1) - rolling_frames, rolling_frames);

            gsv::log::info("chunk {}: target=[{}, {}) mu={} prompt={} -> mel={}  ({:.2f} s)", spec.index,
                           spec.target_start, spec.target_end, gsv::model::shape_string(mu),
                           gsv::model::shape_string(prompt), gsv::model::shape_string(mel_full),
                           chunk_timer.elapsed());
        }
        final_mel_norm = torch::cat(results, -1);
        out.final_mel_norm = final_mel_norm.to(torch::kCPU);
        gsv::log::info("final_mel_norm = {}", gsv::model::shape_string(out.final_mel_norm));
    }

    // ---------------- 7) denorm + vocoder ----------------
    if (options.chunk_wav_callback) {
        gsv::log::info("流式模式：{} 块已逐块输出，跳过整体 vocoder（合成耗时 {:.2f} s）", out.plan.chunks.size(),
                       total_timer.elapsed());
        return out;
    }
    {
        core::Stopwatch timer;
        const torch::Device voc_device = impl_->vocoder_device();
        const auto voc_dtype = Impl::dtype_of(impl_->vocoder);
        out.final_mel_denorm = denormalize_spec(final_mel_norm.to(voc_device)).to(torch::kFloat32).to(torch::kCPU).contiguous();
        gsv::log::plain("[stage 7/7] vocoder             ({})", module_size_text(impl_->files.vocoder));
        const Tensor wav = impl_->vocode(out.final_mel_denorm.to(voc_device).to(voc_dtype));
        // 对外输出始终 fp32/CPU：下游 wav 写出与 A/B 工具不关心内部 half。
        out.wav = wav.to(torch::kFloat32).to(torch::kCPU);
        if (out.wav.dim() != 3 || out.wav.size(0) != 1 || out.wav.size(1) != 1) {
            throw std::runtime_error("vocoder 输出应为 [1,1,N]，实际 " + gsv::model::shape_string(out.wav));
        }
        gsv::log::info("wav      = {}  ({:.2f} s, {:.2f} 秒音频 @48k)", gsv::model::shape_string(out.wav),
                       timer.restart(), static_cast<double>(out.wav.size(-1)) / 48000.0);
    }

    impl_->log_gpu_memory("合成后");
    gsv::log::info("合成耗时 {:.2f} s（设备 {}，fp16={}）", total_timer.elapsed(),
                   impl_->cfm_gpu ? "cuda" : "cpu", impl_->fp16_requested ? "on" : "off");
    return out;
}

bool V5Session::fp16_active() const {
    return impl_->half_ssl || impl_->half_vq || impl_->half_s1 || impl_->half_bridge || impl_->half_s2 ||
           impl_->half_cfm || impl_->half_vocoder || impl_->half_t2s;
}

std::string V5Session::fp16_summary() const { return impl_->fp16_summary(); }

}  // namespace gsv::pipeline
