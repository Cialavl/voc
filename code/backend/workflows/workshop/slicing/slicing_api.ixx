export module voc.workflows.workshop.slicing;
import std;
export import voc.audio.analysis.speech_islands;
export import voc.audio.analysis.energy;
export import voc.workflows.workshop.project.slice_project;

export extern "C++" {

namespace voc::vocsp {
using audio::SpeechIsland;
using audio::VadOptions;
using audio::islands_from_energy;
using audio::islands_from_probs;
}

// 全局单调对齐：把已知台词块与 ASR 的 token 时间轴做一次整体对齐（Needleman-Wunsch），
// 而不是逐块贪心。输出每段的 (start, end) 与置信度（该段字符被成功对上的比例）。
//
//   台词全文（115 段，块边界已知）  ──┐
//                                     ├─ 全局 DP（匹配 +2 / 不匹配 -1 / 空位 -1）
//   ASR 字符流（每个字符带 t0,t1）   ──┘
//                                     ↓
//              块边界落在 ASR 时间轴上的位置 → 秒

namespace voc::whisper { struct AsrResult; }

namespace voc::vocsp {

struct AlignedSegment {
    int index = 0;
    double start = 0.0;
    double end = 0.0;
    double confidence = 0.0;   // 0..1：该段字符被对上 ASR 的比例
    std::string text;
};

struct AlignOptions {
    double min_confidence = 0.30;   // 低于此值的段判为"台词与音频不符"
};

// islands 由调用方提供（Silero VAD 或能量法），切点因此总是落在停顿处
std::vector<AlignedSegment> align_blocks(const std::vector<std::string>& blocks, const whisper::AsrResult& asr,
                                         const std::vector<SpeechIsland>& islands, const AlignOptions& options);

} // namespace voc::vocsp

namespace voc::vocsp {
using audio::EnergyParams;
using audio::EnergyTrace;
using audio::analyze_energy;
using audio::mean_abs_between;
}

// 切片决策使用解码后的波形、能量、Silero VAD 和 Whisper 结果。
//
//   - 边界候选：语音岛边缘 + 能量/静音/VAD 特征（不再由能量谷直接决定切点）
//   - 全局 DP：match / miss（台词缺失）/ extra（音频多出），不再强迫一一对应
//   - 代价函数：文本 + 时长 + 声学边界 + VAD + 位置连续性（各项归一化后加权）
//   - 置信度：多维向量 + 分档决策（accepted / review / rejected）
//
// 内部时间单位统一为 24kHz 采样（整数），只有展示层才换算成秒。

namespace voc::whisper { struct AsrResult; }

namespace voc::vocsp {

enum class Decision { Accepted, Review, Rejected };

struct SegmentQuality {
    float alignment = 0.0f;   // DP 匹配代价映射
    float text = 0.0f;        // 台词与 ASR 文本相似度
    float duration = 0.0f;    // 时长贴合度
    float boundary = 0.0f;    // 切点声学质量（是否落在自然语音边缘）
    float vad = 0.0f;         // 区间内语音占比
    bool  ctc_available = false;   // 未接入 CTC 时为 false，不伪造分数
    float ctc = 0.0f;
    std::vector<std::string> flags;
    Decision decision = Decision::Review;
};

struct AlignedSegmentV5 {
    int index = 0;
    std::int64_t start = 0;   // 24kHz 采样
    std::int64_t end = 0;
    std::string text;
    int island_first = -1;
    int island_last = -1;
    float cost = 0.0f;
    SegmentQuality quality;
    std::string recognized_text; // 该区间的独立转写，仅供核对
};

struct AlignV5Options {
    int sample_rate = 24000;
    // 代价权重（各项已归一化到 0..1，权重才可比）
    float w_text = 1.0f;
    float w_duration = 1.6f;
    float w_acoustic = 0.8f;
    float w_vad = 0.6f;
    float w_position = 0.4f;
    // 允许"不匹配"的代价
    // 罚分需与"正常匹配代价"同量级：实测良好匹配 cost ≈ 0.7–1.1（权重和 4.4）
    float miss_penalty = 1.30f;    // 某条台词找不到可靠对应
    float extra_penalty = 0.30f;   // 音频里多出、对不上台词的语音岛
    // 分档阈值：anything 低于 reject 直接拒绝；低于 review 进复核档
    float accept_threshold = 0.60f;   // alignment 达到此值且 text 达标才算 accepted
    float review_threshold = 0.40f;   // alignment 低于此值直接 rejected
    float reject_text = 0.45f;        // 文本相似度低于此值直接 rejected
    float review_text = 0.62f;        // 文本相似度低于此值进 review
    int max_islands_per_block = 4;
};

struct AlignV5Result {
    std::vector<AlignedSegmentV5> segments;   // 只含 matched 的段（按台词顺序）
    std::vector<int> unmatched_blocks;        // 没找到对应的台词下标
    int extra_islands = 0;
    float mean_alignment = 0.0f;
};

// vad_probs 可为空（没有 VAD 时退化为能量特征）。
// island_texts：逐语音岛独立转写（与 islands 同长）。给了就用它做文本证据——
// 全档转写按 token 中点切给岛的做法会把邻句的字混进来（实测文本中位数 0.52 vs 逐岛 0.9+）。
AlignV5Result align_blocks_v5(const std::vector<std::string>& blocks, const whisper::AsrResult& asr,
                              const std::vector<SpeechIsland>& islands, const EnergyTrace& trace,
                              const std::vector<float>* vad_probs, const AlignV5Options& options,
                              const std::vector<std::string>* island_texts = nullptr);

// CTC 精修后重算质量向量与决策：精修改变了 start/end，
// duration_fit / boundary / vad / alignment 都必须按新边界重算，否则决策还是旧信息。
void rescore_alignment(AlignV5Result& result, const std::vector<std::string>& blocks,
                       const std::vector<SpeechIsland>& islands, const EnergyTrace& trace,
                       const std::vector<float>* vad_probs, const AlignV5Options& options);

// 诊断输出：每段的边界、代价、各维置信度与决策（可直接落盘做回归对比）
std::string describe_alignment(const AlignV5Result& result);

} // namespace voc::vocsp

// 顺序反馈分割：连续边界 + 能量谷候选 + 逐块打分（有 ASR 时用转写相似度，没有时用
// 「时长贴合度 + 静音程度」启发式）。算法结构与原 Python 脚本一致。

namespace voc::vocsp {

struct Segment {
    int index = 0;
    double start = 0.0;
    double end = 0.0;
    std::string text;
    double score = 0.0;   // 边界置信度 0..1
};

// 可选 ASR 校验后端（保持接口，便于以后接 Whisper）
struct AsrVerifier {
    virtual ~AsrVerifier() = default;
    // [start, end) 段落的转写结果与 expected_text 的相似度 0..1
    virtual double similarity(double start, double end, const std::string& expected_text) = 0;
};

struct SegmentOptions {
    int sample_rate = 24000;
    AsrVerifier* verifier = nullptr;
};

std::vector<Segment> segment_blocks(const std::vector<float>& mono, const std::vector<std::string>& blocks,
                                    const EnergyTrace& trace, const SegmentOptions& options);

// 没有 ASR 时的兜底：按"有效字数占比"把台词段分配到语音岛序列上，边界落在岛边缘
std::vector<Segment> segments_from_islands(const std::vector<std::string>& blocks,
                                           const std::vector<SpeechIsland>& islands);

} // namespace voc::vocsp

namespace voc::slice_analysis {
using Progress = std::function<void(std::string)>;
// 默认优先同名台词，再找角色名或目录内唯一的 TXT。多个候选时返回错误，避免用错原文。
std::string find_transcript(const std::string& dir, const std::string& media, const std::string& role,
                            std::string& error);
struct PreprocessRequest {
    std::string media, role, output_root, denoise_weights;
    bool do_uvr, do_denoise;
    std::string uvr_weight, uvr_name, uvr_device_value, denoise_device_value;
};
// R18：后台准备/分析结果按请求代次应用——expected 为页面当前代次，submitted 为结果携带代次；
// 不相等（或为 0）时结果已过期（目录/角色/请求已切换），必须丢弃，不能把旧状态写回界面。
inline bool accept_analysis_generation(std::uint64_t expected, std::uint64_t submitted) {
    return expected != 0 && expected == submitted;
}
std::string preprocess(const PreprocessRequest &request, std::stop_token token, const Progress &set_phase);
std::vector<SliceCut> segment_transcript(const SliceSamples& pcm, const whisper::AsrResult& result,
                                         std::span<const float> speech_probabilities);
std::vector<SliceCut> transcribe(const SliceSamples &pcm, const std::string &model, bool use_gpu,
                                 std::stop_token token, const Progress &set_phase,
                                 const std::string& vad_model = {}, const std::string& cache_dir = {});
} // namespace voc::slice_analysis

}
