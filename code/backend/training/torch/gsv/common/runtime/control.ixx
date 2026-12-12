export module gsv.training.control;
import std;
import gsv.training.job;

export extern "C++" {

// ============================================================================
// gsv_cpp —— src/train/amp.hpp
//
// 训练混合精度（AMP）口径，对齐官方：
//   * S2（LoRA 与全参两条路径）：GPT-SoVITS/GPT_SoVITS/configs/s2.json:14 "fp16_run": true，
//     s2_train_v3_lora.py:234,316-334 用 autocast(enabled=fp16_run) + GradScaler；
//   * S1：GPT-SoVITS/configs/s1longer-v2.yaml train.precision="16-mixed"，
//     s1_train.py:123 把它交给 Lightning（CUDA 上等价 autocast fp16 + GradScaler）。
// 本头文件不暴露 torch 类型（main.cpp 会 include s1/s2 的 options 头）。
// 实际的 autocast / GradScaler 实现在 amp_ops.hpp + amp.cpp（仅 .cpp 层 include torch）。
//
// Wave2（2026-11-26）新增「训练图选择」：TorchScript 训练图是在 fp32 下 trace 出来的静态图，
// 直通 CUDA autocast 时可能出现两类问题（见 docs/train_loop_alignment.md §8）：
//   ① 图内 fp32 常量转 half 溢出（v5 S2 图 ref_enc 的 masked_fill(-1e30)）；
//   ② 掩码 dtype 与 autocast 下的 q/k/v dtype 不一致（S1 图 SDPA 的 fp32 additive mask）。
// 因此导出脚本额外产出一份「half-safe 图」（<stem>_half.pt，常量改为 fp16 可表示值、
// 掩码 dtype 动态），训练器在 CUDA+AMP 时优先加载它；缺失时回退原 fp32 图并 warn。
// ============================================================================

namespace gsv::train {

// Auto = 与官方一致：CUDA 会话开 AMP，CPU 自动回退 fp32 并告警（官方 CPU 走 fp32）；
// On   = 强制开（CPU 上不支持，回退 fp32 并告警）；Off = 强制 fp32（A/B 用）。
std::optional<AmpMode> parse_amp_mode(std::string_view text);
const char* amp_mode_name(AmpMode mode);

struct AmpResolution {
    bool enabled = false;
    std::string reason;
};

// 训练循环实际是否启用 AMP（只做决策，不碰 torch 状态；调用方负责打日志）
AmpResolution resolve_train_amp(AmpMode mode, bool cuda);

// 训练图选择结果：
//   path       实际加载的 TorchScript 训练图；
//   half_safe  true = 加载的是 <stem>_half.pt（half-safe 图，fp32 数值与原图逐位一致）；
//   requested  true = 调用方要求优先 half 图（CUDA+AMP）；
//   missing    true = 要求 half 图但文件不存在，已回退 <stem>.pt（调用方应 warn）。
struct TrainGraphResolution {
    std::filesystem::path path;
    bool half_safe = false;
    bool requested = false;
    bool missing = false;
};

// CUDA+AMP 时优先 <models_dir>/<stem>_half.pt，缺失/非 AMP 时用 <models_dir>/<stem>.pt。
// 只做文件存在性判断，不加载图（调用方负责 ScriptModule::load 与日志）。
TrainGraphResolution resolve_train_graph(const std::filesystem::path& models_dir, std::string_view stem,
                                         bool prefer_half);

}  // namespace gsv::train

namespace gsv::train {

inline constexpr int kTrainingCancelled = 3;

struct TrainingControl {
    std::stop_token stop;
    TrainingProgressFn progress;

    void notify(const TrainingProgress& update) const {
        if (progress) progress(update);
    }
};

} // namespace gsv::train

}
