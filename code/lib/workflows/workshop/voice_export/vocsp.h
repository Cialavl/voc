#pragma once
// 音色库生成（原 tools/vocsp/generate_voices.py 的 C++ 版）
//
//   raw/{角色}/{角色}.mp4 + {角色}.txt
//     → Media Foundation 解码为 24k 单声道
//     → 空行分段 + 能量谷顺序分割
//     → voices/{角色}_{情绪}_{场景}/{source.wav, source.txt, profile.pt, from.txt}
//
// 与 Python 版的差别：Whisper 逐块校验（本机只有 CTranslate2 格式权重、没有 C++ 运行时）
// 替换为「时长贴合 + 静音程度」启发式打分；情绪/场景标签由 Qwen2 换成关键词规则。
// 两者都留了接口（AsrVerifier），补上后端即可恢复原行为。
#include <functional>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace voc::vocsp {

struct Options {
    std::string raw_dir;        // 原始素材目录（每个角色一个子目录）
    std::string voices_dir;     // 输出音色库目录
    std::string character;      // 只处理指定角色；空 = 全部
    bool use_cuda = false;      // 能量分析跑 GPU（不可用时自动回退 CPU）
    bool dry_run = false;       // 只算边界，不写文件
    bool slice_only = false;    // 只输出切片（wav + txt 到 voices_dir/<角色>/），不生成音色包
    double min_seconds = 1.2;   // 短于此的片段丢弃
    int hop = 2048;             // VAE hop（24k 下 85.3ms）
    int offset = 3;             // 参考音尾部补帧数

    // 非空时启用「一次 ASR + 全局单调对齐」（方案 B）；空则退回能量谷启发式
    std::string whisper_model;
    bool asr_gpu = true;            // ASR 优先走 GPU 模块（voc_gpu.dll，不可用时自动回退 CPU）
    double min_confidence = 0.30;   // 对齐置信度低于此值的段不入库

    // 对齐器：v5 = 多特征 DP（miss/extra + 多维置信度）；v4 = 旧的语音岛全局指派（A/B 对照）
    std::string aligner = "v5";
    double v5_miss_penalty = 1.30;    // v5：台词未匹配的代价
    double v5_extra_penalty = 0.30;   // v5：语音岛多余的代价
    bool strict_quality = false;      // v5：连 "review" 档也不入库（只保留 accepted）
    double v5_reject_text = 0.45;     // v5：文本相似度低于此值直接拒绝
    double v5_review_text = 0.62;     // v5：文本相似度低于此值进复核档
    std::string asr_cache_dir;      // ASR 结果缓存目录（空 = 不缓存）
    std::string diagnostics_path;   // 每段的边界/代价/置信度诊断（空 = 不写）

    // 逐岛转写：DP 的文本证据改用「每个语音岛独立转写」，而不是全档转写按时间切片
    bool island_asr = true;

    // 未匹配行回收：DP 判为 miss 的台词，用 CTC 贴到相邻空档，段级转写验证通过才补回
    bool recover_missed = true;
    double recover_missed_text = 0.50;   // 回收要求的文本覆盖率下限

    // 段级转写：精修后对每一段单独转写，作为文本证据（比"全档一次 + 时间戳切片"可靠得多）
    bool segment_asr = true;   // 默认开：逐段转写的文本证据远好于全档切片（median 0.92 vs 0.52）
    double segment_asr_pad = 0.15;  // 段两端各带多少上下文（秒）

    // CTC 强制对齐精修（空 = 不精修）：v5 给粗切点，这里把每一刀移到两行之间的静音中点
    std::string ctc_model;          // wav2vec2_zh_traced.pt（TorchScript，固定 10s 输入）
    std::string ctc_vocab;          // vocab.json

    std::string vad_model;          // Silero VAD（silero_vad.jit）；空则退回能量法
    double vad_padding = 0.02;      // 语音岛两端外扩（秒）
    double vad_min_gap = 0.10;      // 小于此间隔的静音合并（秒）
    double vad_min_speech = 0.25;   // 短于此的语音岛丢弃（秒）
    bool normalize = true;          // 入库前做去直流 + 响度归一 + 淡化
    double min_snr_db = 10.0;       // 质量闸门：信噪比下限
};

enum class Level { Info, Stage, Warning, Error, Success };

// 流式展示事件：分析过程中已确定的区间/文本（最终切点仍由 generate 的返回结果覆盖）
struct PartialCut {
    double start = 0.0;
    double end = 0.0;
    std::string text;
    int done = 0;
    int total = 0;
    int stage = 0;   // 1 = 全档 ASR 粗句，2 = CTC 后段级转写；新 stage 会替换上一轮草稿
};

struct Events {
    std::function<void(Level, std::string_view)> log;
    std::function<void(int done, int total, std::string_view character)> progress;
    std::function<void(const PartialCut&)> partial;
};

struct Summary {
    int characters = 0;
    int blocks = 0;
    int voices = 0;
    int skipped_short = 0;
    int skipped_low_confidence = 0;
    int skipped_quality = 0;
    int islands = 0;
    int unmatched_blocks = 0;   // v5：找不到对应音频的台词
    int extra_islands = 0;      // v5：对不上台词的语音岛
    bool used_vad = false;
    int failed = 0;
    double mean_confidence = 0.0;
    double median_confidence = 0.0;
    std::vector<std::string> errors;
};

Summary generate(const Options& options, const Events& events, std::stop_token stop = {});

// 自检：返回失败项数量，逐项写日志。
// media_probe 给一个真实媒体文件可额外验证解码；whisper_model 给 ggml 模型可验证 ASR 后端。
int self_test(const Events& events, std::string_view media_probe = {}, std::string_view whisper_model = {});

} // namespace voc::vocsp
