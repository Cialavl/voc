#include "pipeline/t2s_attention.hpp"

#include <ATen/ops/_scaled_dot_product_attention_math.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <ATen/ops/zeros_like.h>
#include <ATen/ops/constant_pad_nd.h>
#if defined(_WIN32) && defined(GSV_WITH_CUDA)
#include <ATen/native/transformers/cuda/sdp_utils.h>
#include <ATen/ops/_scaled_dot_product_efficient_attention.h>
#endif
#include <torch/csrc/jit/api/module.h>
#include <torch/library.h>

#include <limits>
#include <optional>
#include <tuple>

namespace gsv::pipeline {
namespace {

thread_local bool allow_flash_attention = true;

std::optional<at::Tensor> additive_mask(const std::optional<at::Tensor>& mask, const at::Tensor& query) {
    if (!mask || mask->scalar_type()!=at::kBool) return mask;
    return at::zeros_like(*mask, query.options()).masked_fill_(mask->logical_not(),
                                                              -std::numeric_limits<double>::infinity());
}
}

at::Tensor t2s_attention(const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
                         const std::optional<at::Tensor>& mask, double dropout, bool causal,
                         std::optional<double> scale, bool grouped_query) {
    if (allow_flash_attention || !query.is_cuda()) {
#if defined(_WIN32) && defined(GSV_WITH_CUDA)
        // The reference Windows runtime selects memory-efficient SDPA for both
        // padded prefill and single-token decoding. Its bias rows are aligned.
        if (query.is_cuda() && !grouped_query && query.scalar_type()==at::kHalf) {
            auto bias=additive_mask(mask,query);
            if (bias) {
                const auto width=bias->size(-1);
                if (width%8) *bias=at::constant_pad_nd(*bias,{0,8-width%8}).narrow(-1,0,width);
                *bias=bias->expand({query.size(0),query.size(1),query.size(2),key.size(2)});
            }
            if (sdp::can_use_mem_efficient_attention({query,key,value,bias,dropout,causal,false},false)) {
                return std::get<0>(at::_scaled_dot_product_efficient_attention(
                    query,key,value,bias,false,dropout,causal,scale));
            }
        }
#endif
        return at::scaled_dot_product_attention(query, key, value, mask, dropout, causal, scale, grouped_query);
    }
    // SDPA accepts boolean masks; its math kernel receives an additive bias.
    const auto bias=additive_mask(mask,query);
    return std::get<0>(at::_scaled_dot_product_attention_math(query, key, value, bias, dropout,
                                                             causal, {}, scale, grouped_query));
}

namespace {
TORCH_LIBRARY_FRAGMENT(gsv, library) {
    library.def("t2s_attention(Tensor query, Tensor key, Tensor value, Tensor? attn_mask=None, "
                "float dropout_p=0.0, bool is_causal=False, *, float? scale=None, bool enable_gqa=False) -> Tensor",
                &t2s_attention);
}

void replace_attention(torch::jit::Block* block) {
    const auto sdpa = c10::Symbol::fromQualString("aten::scaled_dot_product_attention");
    const auto controlled = c10::Symbol::fromQualString("gsv::t2s_attention");
    for (auto it = block->nodes().begin(); it != block->nodes().end();) {
        auto* node = *it++;
        for (auto* child : node->blocks()) replace_attention(child);
        if (node->kind() != sdpa) continue;
        auto* replacement = block->owningGraph()->create(controlled, node->inputs(), 1);
        replacement->copyMetadata(node);
        replacement->output()->setType(node->output()->type());
        replacement->insertBefore(node);
        node->replaceAllUsesWith(replacement);
        node->destroy();
    }
}

}

void configure_t2s_attention(torch::jit::Module& module) {
    for (const auto& child : module.modules()) {
        for (const auto& method : child.get_methods()) replace_attention(method.graph()->block());
    }
}

T2SAttentionScope::T2SAttentionScope(bool use_flash_attention) : previous_(allow_flash_attention) {
    allow_flash_attention = use_flash_attention;
}

T2SAttentionScope::~T2SAttentionScope() { allow_flash_attention = previous_; }

}  // namespace gsv::pipeline

// ---- SDPA 后端开关 + --sdpa-probe（FlashAttention 差异评估，需 torch；与上面 attention 替换同文件）----
#include "pipeline/sdpa_config.hpp"
#include "pipeline/sdpa_probe.hpp"

#include <ATen/Context.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <torch/torch.h>

#include <chrono>
#include <cmath>
#include <format>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/log.hpp"

namespace gsv::pipeline {
namespace {

struct SdpaState {
    bool flash = true;
    bool mem_efficient = true;
    bool math = true;
    bool cudnn = true;
};

SdpaState capture_sdpa_state() {
    const at::Context& context = at::globalContext();
    SdpaState state;
    state.flash = context.userEnabledFlashSDP();
    state.mem_efficient = context.userEnabledMemEfficientSDP();
    state.math = context.userEnabledMathSDP();
    state.cudnn = context.userEnabledCuDNNSDP();
    return state;
}

void apply_sdpa_state(const SdpaState& state) {
    at::Context& context = at::globalContext();
    context.setSDPUseFlash(state.flash);
    context.setSDPUseMemEfficient(state.mem_efficient);
    context.setSDPUseMath(state.math);
    context.setSDPUseCuDNN(state.cudnn);
}

SdpaState only_backend(std::string_view name) {
    SdpaState state;
    state.flash = name == "flash";
    state.mem_efficient = name == "mem-efficient";
    state.math = name == "math";
    state.cudnn = name == "cudnn";
    return state;
}

}  // namespace

bool set_sdpa_backend(std::string_view name, std::string* error) {
    if (name.empty() || name == "auto") {
        apply_sdpa_state(SdpaState{});
        return true;
    }
    if (name != "flash" && name != "mem-efficient" && name != "math" && name != "cudnn") {
        if (error != nullptr) {
            *error = std::format("--sdpa-backend 只支持 auto|flash|mem-efficient|math|cudnn（当前: {}）", name);
        }
        return false;
    }
    apply_sdpa_state(only_backend(name));
    return true;
}

std::string sdpa_backend_summary() {
    const SdpaState state = capture_sdpa_state();
    return std::format("flash={} mem_efficient={} math={} cudnn={}", state.flash ? "on" : "off",
                       state.mem_efficient ? "on" : "off", state.math ? "on" : "off",
                       state.cudnn ? "on" : "off");
}

int run_sdpa_probe(int device_index) {
    std::println("== LibTorch SDPA 后端探测（FlashAttention 差异评估）==");
    std::println("默认后端状态: {}", sdpa_backend_summary());
    const SdpaState saved = capture_sdpa_state();
    const auto restore = [&saved] { apply_sdpa_state(saved); };
#ifdef GSV_WITH_CUDA
    if (!torch::cuda::is_available()) {
        std::println("CUDA 不可用：本机无法探测 CUDA SDPA 后端（CPU 构建或驱动不可用）");
        return 0;
    }
    struct Case {
        const char* name;
        std::int64_t query_length;
    };
    // T2S decode 实际是 q_len=1 + 长度 T 的 KV cache（官方用 flash_attn_with_kvcache）
    const Case cases[] = {{"prefill q=256 / kv=256", 256}, {"decode  q=1   / kv=256（KV cache 形态）", 1}};
    for (const Case& probe : cases) {
        std::println("");
        std::println("---- {} ----", probe.name);
        const auto options = torch::TensorOptions().dtype(torch::kFloat16)
                                 .device(torch::kCUDA, device_index);
        const auto query = torch::randn({1, 16, probe.query_length, 64}, options);
        const auto key = torch::randn({1, 16, 256, 64}, options);
        const auto value = torch::randn({1, 16, 256, 64}, options);
        apply_sdpa_state(only_backend("math"));
        const at::Tensor baseline = at::scaled_dot_product_attention(query, key, value, std::nullopt, 0.0,
                                                                     false, std::nullopt, false)
                                        .to(torch::kFloat32).cpu();
        std::println("  {:<14} {:>10} {:>14} {:>12}", "backend", "ms/iter", "max|Δ| vs math", "结果");
        for (const char* backend : {"math", "flash", "mem-efficient", "cudnn", "auto"}) {
            try {
                if (!set_sdpa_backend(backend, nullptr)) continue;
                // warm-up（触发 kernel 选择/autotune）
                for (int i = 0; i < 5; ++i) {
                    at::scaled_dot_product_attention(query, key, value, std::nullopt, 0.0, false, std::nullopt, false);
                }
                constexpr int kIterations = 30;
                const auto start = std::chrono::steady_clock::now();
                at::Tensor output;
                for (int i = 0; i < kIterations; ++i) {
                    output = at::scaled_dot_product_attention(query, key, value, std::nullopt, 0.0, false,
                                                              std::nullopt, false);
                }
                const double checksum = output.to(torch::kFloat32).sum().item<double>();  // 强制同步
                const auto stop = std::chrono::steady_clock::now();
                const double milliseconds =
                    std::chrono::duration<double, std::milli>(stop - start).count() / kIterations;
                const double max_diff =
                    (output.to(torch::kFloat32).cpu() - baseline).abs().max().item<double>();
                std::println("  {:<14} {:>10.3f} {:>14.3e} {:>12} (checksum {:.4f})", backend, milliseconds,
                             max_diff, "ok", checksum);
            } catch (const std::exception& error) {
                std::println("  {:<14} {:>10} {:>14} {:>12} {}", backend, "-", "-", "fail", error.what());
            }
        }
    }
    restore();
    std::println("");
    std::println("结论提示：若 flash 行 ok 且 ms/iter 明显低于 math，说明 LibTorch SDPA 已命中 CUDA flash kernel；");
    std::println("decode(q=1) 行反映官方 flash_attn_with_kvcache 场景的实际后端（LibTorch 走 SDPA 自动选择）。");
#else
    std::println("CPU 构建（GSV_WITH_CUDA=OFF）：无法探测 CUDA SDPA 后端；用 gsv_infer_gpu.exe --sdpa-probe 运行");
#endif
    (void)restore;
    return 0;
}

}  // namespace gsv::pipeline

