export module voc.inference.service.wav2vec2.ctc_align;
import std;

export extern "C++" {

// 方案 C'：已知台词的 CTC 强制对齐（wav2vec2 中文，TorchScript 导出）+ 能量谷吸附。
//
// 只做「边界精修」，不负责文本归属：粗切点由 v5 的岛级 DP 给出，
// 这里把每一刀移到两行之间真正的静音中点。
//
// 实测（13 条人工 gold）：v5 median 60ms / P95 2640ms → 精修后 median 20ms / P95 306ms，
// 且把两条「整句错位」的行（1.96s / 3.66s）修到 170ms / 0ms。
//
// 模型是 TorchScript（固定输入 10s，16000Hz），与工程 libtorch 2.15.0 同版本导出，logits 与 eager 逐位一致。

namespace voc::vocsp {

struct CtcAlignOptions {
    std::string model_path;    // wav2vec2_zh_traced.pt（TorchScript，固定 10s 输入）
    std::string vocab_path;    // HF vocab.json（token → id）
    double window = 5.0;       // 窗口半径（秒）：模型固定吃 10s
    double snap_radius = 0.20; // 吸附到能量谷的搜索半径（秒）
    int tail_chars = 8;        // 上一行取末尾几个字
    int head_chars = 8;        // 下一行取开头几个字
    // R20：是否允许先尝试 GPU 插件。--cpu（全流程 CPU）时置 false，直接加载 CPU TorchScript，
    // 不在 GPU 入口上浪费一次失败；默认 true 保持既有行为。
    bool allow_gpu = true;
};

struct CtcBoundary {
    bool ok = false;
    double raw = 0.0;       // CTC blank 段中点（秒）
    double snapped = 0.0;   // 吸附到能量谷后（秒）
    bool snapped_edge = false;   // 吸附幅度过大（> 120ms），仅作提示
    bool fallback = false;  // 切点附近没有静音（落进语音）→ 回退到 v5 粗切点
    double noise_floor_db = 0.0;
    double cut_db = 0.0;
    double silence_width = 0.0;   // 找到的静音段宽度（秒）
    int tail_labels = 0;
    int head_labels = 0;
};

// 单段对齐结果：把整段台词贴到 10s 窗口上，返回首字起点 / 末字终点
struct CtcSpan {
    bool ok = false;
    double begin = 0.0;
    double end = 0.0;
    int labels = 0;
    int supported = 0;   // 字符所在帧的最高概率标签与原文相同
};

class CtcAligner {
public:
    ~CtcAligner();
    CtcAligner(const CtcAligner&) = delete;
    CtcAligner& operator=(const CtcAligner&) = delete;

    static std::unique_ptr<CtcAligner> load(const CtcAlignOptions& options, std::string& error);

    // tail/head：台词文本（内部会清洗标点/空白）；audio16k：整轨 16kHz 单声道；cut：粗切点（秒）
    CtcBoundary refine_boundary(std::string_view tail, std::string_view head, const std::vector<float>& audio16k,
                                double cut) const;

    // 把一段台词（最多 40 字）对齐到从 window_begin 开始的 10s 窗口
    CtcSpan align_span(std::string_view text, const std::vector<float>& audio16k, double window_begin) const;

    // 以相邻可信段为界，整段原文共享一条单调路径。返回各句首末标签的时间，不直接作为切点。
    std::vector<CtcSpan> align_sequence(std::span<const std::string> lines, std::span<const float> audio16k,
                                        double begin, double end, std::stop_token stop = {}) const;

    std::string describe() const;
    bool using_gpu() const;

private:
    CtcAligner();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// 按 Unicode 码点取前/后 n 个字（UTF-8 安全）
std::string take_first_chars(std::string_view text, int count);
std::string take_last_chars(std::string_view text, int count);

} // namespace voc::vocsp

}
