export module tvlib.detail;
import std;
export import tvlib.runtime;

export extern "C++" {

// 音频输出：WAV 写出与尾部静音裁剪（24 kHz 单声道 PCM16）。

namespace tvlib::detail::audio {

inline constexpr int kSampleRate = 24000;   // 模型输出采样率（VAE hop = 2048）

// 裁掉尾部静音：按 10ms 帧 RMS 找到最后一个有声帧，保留 300ms 余量。
// 返回有效采样数（<= count）。
std::int64_t trim_tail(const float* samples, std::int64_t count, int sample_rate);

// 写 16-bit 单声道 WAV；路径为 UTF-8，内部走宽字符文件 API。
void write_wav(const std::string& path, const float* samples, std::int64_t count, int sample_rate);

} // namespace tvlib::detail::audio

// 长文本切分（纯文本，不依赖 torch / sentencepiece）。
//
// 目标：给「单次生成只能容纳固定时长」的模型准备分段文本——
//   * 优先整句；句子装不下才在子句标点处拆；再不行才按空白词、最后按字符平衡硬切；
//   * 任何情况下都不丢字、不重排、不把一个词从中间劈开（字符硬切是最后手段）；
//   * 返回的每个单元都是完整语义片段，调用方（text_plan）负责把它们装箱到容量上限。

namespace tvlib::detail::text {

// 切分统计：供上层日志说明「为什么拆了句子」
struct Segmentation {
    std::vector<std::string> units;   // 按原文顺序的语义单元（已去掉首尾空白）
    int sentences     = 0;            // 原句数
    int oversized     = 0;            // 超过时长上限、触发降级的句数
    int clause_splits = 0;            // 在子句标点处拆开的次数
    int hard_splits   = 0;            // 无标点可依、按字符硬切的次数
};

// 句末标点处切句：。！？；! ? ; ~ … 与换行；句末收尾引号/括号跟随前句。
std::vector<std::string> split_sentences(std::string_view text);

// 子句标点处切分：，、：, : —— 等（用于超长句降级）。
std::vector<std::string> split_clauses(std::string_view text);

// 切成语义单元：
//   * max_seconds <= 0 时只按句切，不做长度约束；
//   * 否则保证 approx_seconds(unit) <= max_seconds（可能把超长句拆成多个单元）。
Segmentation segment(std::string_view text, double max_seconds);

} // namespace tvlib::detail::text

// 长文本分段规划（纯文本，不依赖 torch / sentencepiece）。
//
// 背景：DiT 单次生成的上下文 = LT 帧（含参考音 Tp 帧），能生成的语音时长固定；
// 一段文本若超过这个容量，模型会静默裁掉尾部 → 句子被「吃掉」半句。
// 这里把「容量」变成显式约束：
//   * 先按句切；句子超过单段容量时逐级降级（子句 → 词 → 字符），保证不丢字；
//   * 再把语义单元贪心装箱：每段
//       - 预计语音时长 × 语速系数 × 1.05 + 尾帧 <= 单段容量（语音不会被裁尾）
//       - token(参考台词 + 段文本) + EOS <= TL（文字不会被截断）
// 规划与采样器共用 planned_frames()，不会各算一套。

namespace tvlib::detail::text {

// 与模型尺寸共用的常量
inline constexpr double kFrameSeconds = 2048.0 / 24000.0;   // VAE hop / 采样率（≈85.3ms）
inline constexpr double kCapacitySafety = 0.92;             // 规划容量系数（给生成余量留出空间）
inline constexpr double kGenLengthSafety = 1.05;            // 生成时长余量：估价 × 1.05，防止语速偏慢时段尾被裁
inline constexpr std::int64_t kFrameTailMargin = 4;         // 额外尾帧（≈0.34s），VAE 解码后再裁掉尾部静音

// 单段生成帧数：预计语音秒数 × 余量 + 尾帧，夹到 [1, max_frames]。
// 规划与 LongCat 采样共用同一帧数估计。
inline std::int64_t planned_frames(double audio_seconds, std::int64_t max_frames) {
    if (max_frames <= 0) return 0;
    const double max_seconds = static_cast<double>(max_frames) * kFrameSeconds;
    const double spoken = std::min(audio_seconds * kGenLengthSafety, max_seconds);
    const auto frames = static_cast<std::int64_t>(std::llround(spoken / kFrameSeconds)) + kFrameTailMargin;
    return std::clamp<std::int64_t>(frames, 1, max_frames);
}

// 预计时长（含余量）是否能完整落在单段容量内（规划装箱用，避免生成时被 clamp 掉余量）。
inline bool fits_generation(double audio_seconds, std::int64_t max_frames) {
    if (max_frames <= 0) return false;
    const double needed = audio_seconds * kGenLengthSafety + static_cast<double>(kFrameTailMargin) * kFrameSeconds;
    return needed <= static_cast<double>(max_frames) * kFrameSeconds;
}

struct PlanLimits {
    std::int64_t max_latent_frames = 256;   // DiT 上下文帧数 LT
    std::int64_t prompt_frames     = 0;     // 参考音占用的帧数 Tp
    std::int64_t max_text_tokens   = 256;   // 文本 token 上限 TL
    double       speed_ratio       = 1.0;   // 参考音语速系数（相对 0.21s/字）；由调用方按 prompt 实测
};

struct PlannedChunk {
    std::string  text;                  // 该段的台词（UTF-8，保序、不丢字）
    double       seconds = 0.0;         // 预计语音时长（已乘语速系数）
    std::int64_t frames  = 0;           // 交给 DiT 的生成帧数（与采样器同一算法）
};

struct TextPlan {
    std::vector<PlannedChunk> chunks;
    double total_seconds      = 0.0;    // 预计音频总时长（秒）
    double speed_ratio        = 1.0;
    double max_chunk_seconds  = 0.0;    // 单段容量（秒，已乘安全系数）
    int    sentences          = 0;      // 原句数
    int    oversized_sentences = 0;     // 超过单段容量、被拆开的句数
    int    clause_splits      = 0;      // 在子句标点（逗号等）处拆开的次数
    int    hard_splits        = 0;      // 无标点可依、按字符硬切的次数（最后手段）
    int    token_splits       = 0;      // 因 token 超限而对半拆的次数
};

// token 计数器：返回 Encode(参考台词 + " " + text) 的 token 数（含跨边界合并的影响）。
// 由调用方注入 sentencepiece 实现；纯文本测试可传假实现。
using TokenCounter = std::function<std::int64_t(std::string_view text)>;

// 规划分段。保证：
//   * 覆盖全部非空白文本（保序、不丢字）；
//   * 每段都装得下：预计时长（含语速系数）<= 单段容量，token + EOS <= TL；
//   * 尽量整句成段，只在装不下时才拆句（拆点优先标点）。
// 参考音过长（Tp 吃掉几乎全部 LT）时抛 std::runtime_error。
TextPlan make_plan(const PlanLimits& limits, std::string_view gen_text, const TokenCounter& count_tokens);

} // namespace tvlib::detail::text

// 引擎后端接口：编排层（tts.cpp）只见纯 C++ 类型，torch 实现藏在 torch_backend*.cpp。

namespace tvlib::detail {

struct GenParams {
    int   steps    = 32;
    float guidance = 4.0f;
    bool  use_apg  = true;
};

// 音色包里的参考信息（profile.pt + source.txt）
struct VoicePrompt {
    std::string  text;          // 参考台词（UTF-8）
    std::int64_t frames = 0;    // 参考音隐含帧数
    double       seconds = 0.0;
};

class Backend {
public:
    virtual ~Backend() = default;

    // 加载模型：text encoder / VAE / AOT DiT / sentencepiece。
    // 可按需单独调用（常驻引擎复用同一次加载）。阶段上报：[1] 模型 → [3] DiT（DiT 后台并行加载）。
    virtual void load_models(const std::string& models_dir, const std::string& encoder,
                             const Events& events, std::stop_token stop) = 0;

    // 读取音色包并编码参考音。换音色只需重跑这一步（毫秒级），不必重载模型。
    // 前提：load_models() 已成功（需要 max_latent_frames_ 等尺寸信息）。
    virtual VoicePrompt load_voice(const std::string& voice_dir, const Events& events,
                                   std::stop_token stop) = 0;

    // 一次性冷启动 = load_models + load_voice（旧行为，供一次性 synthesize 使用）
    virtual VoicePrompt initialize(const std::string& models_dir, const std::string& encoder,
                                   const std::string& voice_dir, const Events& events,
                                   std::stop_token stop) = 0;

    // 每次生成前的复位（随机种子等）。常驻引擎复用后端时保证输出可复现。
    virtual void prepare_run() {}

    // 长文本分段规划：按「单段可容纳时长 + token 预算」切块，每块带预计时长/帧数。
    // 采样器用同一套 frames 计算，保证规划与生成一致（不会出现半句被裁掉）。
    virtual text::TextPlan plan_text(std::string_view gen_text, const Events& events) = 0;

    // 生成单块：ODE 采样 + VAE 解码，返回 24 kHz 单声道采样（取消时返回空）
    virtual std::vector<float> generate(const std::string& chunk, const GenParams& params,
                                        const Events& events, std::stop_token stop) = 0;
};

std::unique_ptr<Backend> make_backend();

// 供启动横幅展示（TORCH_VERSION）
std::string torch_version();

// —— 事件小工具：回调可能为空，统一在这里判空 ——
inline void report(const Events& events, Level level, std::string text) {
    if (events.log) events.log(level, text);
}

inline void report_stage(const Events& events, Stage stage) {
    if (events.stage) events.stage(stage);
}

} // namespace tvlib::detail

// 台词规范化与时长估计：清洗引号/空白/大小写，按字符数估算语音时长。

namespace tvlib::detail::text {

// 读一个 UTF-8 码点并前进 i（调用方保证 i < s.size()；非法序列按 1 字节吞掉）
std::uint32_t next_code_point(std::string_view s, std::size_t& i);

// 台词清洗：弯引号/省略号/全角括号 → 空格，连续空白压成一个空格，ASCII 大写转小写。
// 模型训练语料是小写 + 空格分隔，规范化能显著减少异常停顿。
std::string normalize(std::string_view in);

// 估算语音时长（秒）：中文 0.21s/字、英文 0.082s/字符，超出 max_seconds 时截断。
double approx_seconds(std::string_view text, double max_seconds);

} // namespace tvlib::detail::text

}
