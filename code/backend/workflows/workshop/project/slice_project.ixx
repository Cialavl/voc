export module voc.workflows.workshop.project.slice_project;
import std;

export extern "C++" {

// 切片工作台工程模型：音频 + 切点/文本 + 检查结果 + JSON 读写 + 两种导出格式。
//   - 编辑统一在 24 kHz 单声道 float 上（与 vocsp 切片引擎一致）；
//   - 导出 GSV 时按需 sinc 重采样到 32 kHz；
//   - 切点文件为 JSON（带 version），可完整恢复工程。

namespace voc {

struct SliceIssue {
    std::string code;     // too_short / too_long / empty_text / overlap / low_confidence / boundary_voice
    std::string message;  // 中文提示
    int severity = 1;     // 1 = 提醒（黄），2 = 错误（红）
};

struct SliceCut {
    int id = 0;
    double start = 0.0;
    double end = 0.0;
    std::string text;
    std::string language = "zh";
    double confidence = 1.0;
    std::vector<SliceIssue> issues;
    bool approximate = false;  // 由旧版秒数还原，无法推断原始采样位置
    bool confirmed = false;
    std::string review_reason;
    int source_block = 0;  // 原台词段号，从 1 起，0 表示无原文或合并了不同段
    std::string recognized_text;  // 分析时的转写，导出仍使用可编辑的 text

    double duration() const { return end > start ? end - start : 0.0; }
};

struct SliceAudioInfo {
    std::string source_path;
    int source_sample_rate = 0;
    int source_channels = 0;
    int source_bits = 0;
    double source_seconds = 0.0;
};

struct SliceSamples {
    std::vector<float> mono;
    double speech_rms = 0.02;
    static std::shared_ptr<const SliceSamples> analyze(std::vector<float> mono);
};

enum class SliceAction { Adjust, Split, Remove, MergePrevious };

struct SliceEdit {
    SliceAction action = SliceAction::Adjust;
    int row = -1;
    std::int64_t first = 0, last = 0;  // 调整范围 [first, last)，切分时 first 为播放头
    std::string text, right_text;
    bool link_shared = false;
};

struct SliceProject {
    static constexpr int kVersion = 2;
    static constexpr int kEditRate = 24000;

    static std::int64_t sample(double seconds) { return std::llround(seconds * kEditRate); }
    static double seconds(std::int64_t index) { return static_cast<double>(index) / kEditRate; }

    int version = kVersion;
    std::string name;
    std::string character;
    std::string raw_dir;
    SliceAudioInfo audio;
    std::string language = "zh";
    std::vector<SliceCut> cuts;
    std::vector<std::string> excluded;  // 疑似漏句及未通过质量检查的台词，不参与导出
    std::shared_ptr<const SliceSamples> pcm;
    std::span<const float> samples() const {
        return pcm ? std::span<const float>(pcm->mono) : std::span<const float>{};
    }
    std::string notes;

    // —— 加载/分析 ——
    bool load_audio(const std::string& media_path, const std::string& character, const std::string& raw_root,
        std::string& error);
    // 从 vocsp 切片输出目录导入一个角色的切片（读取 source.txt / from.txt）。
    // min_mtime：只导入此时间之后写入的切片目录，避免上一次分析残留的旧切片混入工程。
    bool import_slice_output(const std::string& output_root, const std::string& character,
        std::string& error,
        std::filesystem::file_time_type min_mtime = std::filesystem::file_time_type::min());
    // 仅导入切点 JSON（不重载音频）。
    bool load_json(const std::string& path, std::string& error);
    bool save_json(const std::string& path, std::string& error) const;

    // 成功时更新选中行，失败时工程不变。
    bool apply(const SliceEdit& edit, int& selection, std::string& error);
    void recheck();
    std::vector<int> review_rows;
    std::vector<double> max_ends; // 起点有序时的终点前缀最大值，定位可见区间（含嵌套）
    int first_visible(double time) const;
    bool validate_export(std::string& error) const;

private:
    void update_checks(int first, int last);
public:

    // —— 导出 ——
    // 龙猫：<root>/<character>/<切片名>/{source.wav, source.txt, from.txt}
    bool export_longcat(const std::string& root, const std::string& character, std::string& error) const;
    // GSV 训练：32 kHz wav + .list（音频路径|说话人|语种|文本）
    bool export_gsv(const std::string& root, const std::string& speaker, const std::string& language,
        std::string& error) const;
    // 音色工坊：把当前切点直接生成龙猫音色包（含 profile.pt），并写入音色库根目录。
    bool export_voice_pack(const std::string& voices_root, const std::string& character, int& written,
        std::string& error) const;

    double duration() const { return samples().empty() ? 0.0 : static_cast<double>(samples().size()) / kEditRate; }
    bool valid() const { return !samples().empty(); }
};

} // namespace voc

}
