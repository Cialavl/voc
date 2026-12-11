export module voc.workflows.workshop.annotation;
import std;
export import voc.workflows.workshop.voice_export;

export extern "C++" {

// 音色包质量评估：把每个 source.wav 送 ASR 转写，与 source.txt 比对字符相似度。
// 这是"对齐得好不好"的可量化指标，用来对比不同分割算法的效果。

namespace voc::vocsp {

struct EvalItem {
    std::string name;
    double seconds = 0.0;   // 音频时长
    double ratio = 0.0;     // 字符相似度 0..1
    std::string expected;   // source.txt
    std::string actual;     // ASR 转写
};

struct EvalSummary {
    int count = 0;
    double mean = 0.0;
    double median = 0.0;
    double p25 = 0.0;
    int low = 0;            // ratio < 0.6 的条数
    double mean_seconds = 0.0;
    int failed = 0;
};

std::expected<EvalSummary, std::string> evaluate_voices(const std::string& voices_dir, const std::string& whisper_model,
    const Events& events, std::vector<EvalItem>* items = nullptr, int limit = 0);

} // namespace voc::vocsp

// 人工标注（gold）工作流。两代接口并存：
//
// 旧（按音色包，保留兼容，逐步废弃）：
//   review —— 把音色库导出成 TSV 模板（name/start/end/text/gold_start/gold_end/verdict）
//   score  —— 用旧模板算每段 start/end 的边界误差（keep 记 0，结果虚高，仅兼容用）
//
// 新（按切点，推荐）：
//   gold   —— 从一次管线运行的 diagnostics 生成「切点标注表」（全量 + 抽样标记 pick）
//   score  —— 表里有 gold_cut_s 就走切点口径：|gold_cut - cut| 的 median/P95、
//             有符号偏差（正 = 管线切晚了）、分层统计；
//             --run <另一版 diagnostics.tsv> 可把任意版本对到同一份 gold 上（按 idx 对齐）。
//
// 为什么按切点：当前音色库是「首尾相接」的连续切分，一行台词只有一个切点，
// 它同时是上一句的 end 和下一句的 start。按切点标，工作量减半，且不受「入库时裁不裁静音」影响。

namespace voc::vocsp {

// `voc.exe gold` 生成的探针里，管线切点固定落在这个位置（秒）。
// 标注时直接填「探针里听到的位置」即可，score 会自动按 cut_s + (p - 1.6) 换算。
inline constexpr double kGoldProbeCenter = 1.6;

// ---------------------------------------------------------------- 管线诊断

// align_v5.cpp describe_alignment() 输出的 TSV 一行
struct DiagnosticsRow {
    int idx = -1;          // 台词块下标（稳定，换一版管线也能对齐）
    double start = 0.0;
    double end = 0.0;
    double alignment = 0.0;
    double text = 0.0;
    double duration = 0.0;
    double boundary = 0.0;
    double vad = 0.0;
    std::string decision;  // accepted / review / rejected
    std::string flags;
};

// 解析诊断 TSV。诊断是追加写的，同一 idx 出现多次时以最后一次为准。
bool read_diagnostics(const std::string& path, std::vector<DiagnosticsRow>& out, std::string& error);

struct AnnotationSource {
    std::string media;
    std::string script;
};

AnnotationSource find_annotation_source(AnnotationSource source, const std::string& raw,
                                        const std::string& character);

struct CutRefineOptions {
    std::string model_path;
    std::string vocab_path;
    double window = 5.0;
    double snap_radius = 0.20;
    int tail_chars = 8;
    int head_chars = 8;
};

struct RefinedCut {
    int idx;
    double original;
    double raw;
    double snapped;
    bool snapped_edge;
    bool fallback;
};

struct CutRefinementStats {
    int fallback_count;
    double median_ms;
    double mean_ms;
    double max_ms;
};

struct CutRefinement {
    std::string model_description;
    std::size_t row_count;
    std::size_t block_count;
    double audio_seconds;
    std::vector<RefinedCut> refined;
    std::string diagnostics_tsv;
    std::optional<CutRefinementStats> stats;
};

std::expected<CutRefinement, std::string> refine_cuts(const AnnotationSource& source,
    const std::string& diagnostics, const CutRefineOptions& options);

struct GoldAudio {
    double seconds;
    int probes;
};

std::expected<GoldAudio, std::string> export_gold_audio(const std::string& media,
    const std::vector<DiagnosticsRow>& rows, std::span<const int> picked,
    const std::string& work_wav, const std::string& probes_dir);

// ---------------------------------------------------------------- 切点标注表

struct GoldCutRow {
    int idx = -1;
    bool pick = false;        // 是否在本次抽样里（先标这类）
    double cut = 0.0;         // 当前比对目标的切点（--run 时会被替换成那一版的 end）
    double sheet_cut = 0.0;   // 生成标注表时的原始切点：探针内时间必须按它换算，不能用新切点
    double gold_cut = -1.0;   // 人工标注；<0 表示未标
    std::string stratum;      // A 长静音 / B 短停顿 / C 连读 / D 叠BGM / E 气声
    std::string note;         // masked / other_speaker / breath ...
    double duration = 0.0;
    std::string decision;
    double start = 0.0;
    double end = 0.0;
    std::string text;
};

// 抽样：按时长分桶、按总体比例分配名额（种子固定，可复现）。
// include_failures > 0 时额外强制带上 K 条 decision=rejected 的行，避免只标到好切的。
std::vector<int> pick_cuts(const std::vector<DiagnosticsRow>& rows, int sample, unsigned seed,
                           int include_failures);

// 生成切点标注表（TSV + UTF-8 BOM，Excel 可直接打开）
std::string build_cut_sheet(const std::vector<DiagnosticsRow>& rows, const std::vector<std::string>& blocks,
                            const std::vector<int>& picked);

// 读标注表（接受 BOM；gold_cut_s 为空 = 未标）
bool read_cut_sheet(const std::string& path, std::vector<GoldCutRow>& out, std::string& error);

// ---------------------------------------------------------------- 切点打分

struct CutScore {
    int rows = 0;
    int annotated = 0;       // 有 gold_cut 的行
    int masked = 0;          // note 含 masked，被排除的行
    double median_ms = 0.0;
    double p95_ms = 0.0;
    double mean_signed_ms = 0.0;   // 正 = 管线比 gold 切晚了
    int within_50 = 0;
    int within_100 = 0;
    int within_300 = 0;
    int sampled_rows = 0;          // pick=1 的子集
    int sampled_annotated = 0;
    int converted = 0;             // 按「探针内时间」自动换算的行数
    int suspicious = 0;            // 换算后仍离谱（|gold-cut| > 1.7s）的行数
    std::vector<int> suspicious_idx;
    struct Stratum {
        std::string name;
        int n = 0;
        double median_ms = 0.0;
        double signed_ms = 0.0;
    };
    std::vector<Stratum> strata;
    // 按 v5 决策分组（accepted/review/rejected）：入库质量的误差看 accepted+review，
    // 对齐质量看全部。混在一起会把"被拒的烂段"和"入库的好段"平均成没意义的数。
    std::vector<Stratum> decisions;
};

CutScore score_cuts(const std::vector<GoldCutRow>& rows);

// ---------------------------------------------------------------- 旧接口（兼容）

struct GoldRow {
    std::string name;
    double start = 0.0;
    double end = 0.0;
    double gold_start = -1.0;
    double gold_end = -1.0;
    std::string verdict;
    std::string text;
};

struct GoldScore {
    int rows = 0;
    int scored = 0;
    int rejected_marked = 0;
    double median_ms = 0.0;
    double p95_ms = 0.0;
    int within_50 = 0;
    int within_100 = 0;
    int within_300 = 0;
};

std::string build_gold_template(const std::string& voices_dir);
std::vector<GoldRow> read_gold(const std::string& path);
GoldScore score_gold(const std::vector<GoldRow>& rows);

// ---------------------------------------------------------------- 小工具

// 读文件首行（用于识别 TSV 口径）；失败返回空串
std::string read_first_line(const std::string& path);

} // namespace voc::vocsp

}
