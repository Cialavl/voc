export module voc.workflows.synthesis.longcat.plan;
import std;

export namespace voc::workflows::longcat {

// LongCat 生成的纯进度/ETA 规则。只依赖标准库与 foundation 文本计数，
// 不依赖推理服务、tvlib 或 GUI；LongCat 与 CLI 测试共用同一份实现。

inline constexpr float kProgressPlan = 0.06f;       // 分段计划就绪（6%）
inline constexpr float kProgressSamplingEnd = 0.96f; // 采样结束（96%）

enum class Phase {
    Idle,
    Starting,
    Loading,
    Encoding,
    LoadingDit,
    Sampling,
    Decoding,
    Saving,
    Done,
    Failed,
    Cancelled,
};

inline bool phase_active(Phase phase) noexcept {
    return phase != Phase::Idle && phase != Phase::Done && phase != Phase::Failed && phase != Phase::Cancelled;
}

// 总进度 = 6% + 90% × (已完成段数 + 本段步进/本段总步数) / 总段数。
// chunk 从 1 起（0 = 尚未进入任何段）；chunks <= 0 时返回 0。
float sampling_progress(int chunk, int chunks, int step, int steps) noexcept;

struct EtaInput {
    Phase phase = Phase::Idle;
    int step = 0;
    int steps = 0;
    int chunk = 0;        // 当前段（1 起）
    int chunks = 0;       // 总段数
    float step_seconds = 0.0f;
};

// 非活动状态返回 -1；采样期按剩余步数/剩余段数估算（每段另加约 1s 解码），
// 载入 DiT 固定 12s、加载模型固定 18s。
double eta_seconds(const EtaInput& input) noexcept;

// 不加载模型时的粗略段数估算：按模型包上下文（model_lt）与「参考音最多 88 帧」估算单段容量。
int estimate_chunks(std::string_view text, int model_lt) noexcept;

} // namespace voc::workflows::longcat
