module voc.workflows.synthesis.longcat.plan;
import std;
import voc.foundation.text;

namespace voc::workflows::longcat {

float sampling_progress(int chunk, int chunks, int step, int steps) noexcept {
    if (chunks <= 0)
        return 0.0f;
    const int done_chunks = std::clamp(chunk > 0 ? chunk - 1 : 0, 0, chunks);
    const float in_chunk =
        steps > 0 ? std::clamp(static_cast<float>(step) / static_cast<float>(steps), 0.0f, 1.0f) : 0.0f;
    const float overall =
        std::clamp((static_cast<float>(done_chunks) + in_chunk) / static_cast<float>(chunks), 0.0f, 1.0f);
    return kProgressPlan + (kProgressSamplingEnd - kProgressPlan) * overall;
}

double eta_seconds(const EtaInput& input) noexcept {
    if (!phase_active(input.phase))
        return -1.0;
    if (input.phase == Phase::Sampling && input.steps > 0 && input.step_seconds > 0.0f) {
        const double step = input.step_seconds;
        const double decode = 1.0; // 每段 VAE 解码约 0.8~1.2s
        // step == 0 表示刚切到新一段（还没跑第一步）→ 本段按满步数算
        const int steps_left = input.step > 0 ? std::max(0, input.steps - input.step) : input.steps;
        const int chunks_left = std::max(0, input.chunks - input.chunk);
        // 剩余 = 本段剩余步 + 本段解码 + 之后每段（全部步 + 解码）
        return steps_left * step + decode + chunks_left * (input.steps * step + decode);
    }
    if (input.phase == Phase::LoadingDit)
        return 12.0;
    if (input.phase == Phase::Loading)
        return 18.0;
    return -1.0;
}

int estimate_chunks(std::string_view text, int model_lt) noexcept {
    const int chars = static_cast<int>(utf8_count(text));
    if (chars <= 0)
        return 1;
    const int lt = model_lt > 0 ? model_lt : 256;
    const int prompt_frames = std::clamp(88, 0, std::max(0, lt - 24));
    const double capacity = static_cast<double>(lt - prompt_frames) * (2048.0 / 24000.0) * 0.95;
    const int per = std::max(1, static_cast<int>(capacity / 0.21));
    return std::max(1, (chars + per - 1) / per);
}

} // namespace voc::workflows::longcat
