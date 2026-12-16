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
    std::string recognized_text;  // 识别展示文本：分析时的转写；人工修订后与导出 text 同步

    double duration() const { return end > start ? end - start : 0.0; }
};

struct SliceAudioInfo {
    std::string source_path;
    int source_sample_rate = 0;
    int source_channels = 0;
    int source_bits = 0;
    double source_seconds = 0.0;
};

// —— 快照导出的结构化结果 ——
// 旧接口只返回 bool：部分失败会被掩盖（见审查 R08）。导出实现仍在内部用 bool 兼容旧调用方，
// 这里补成功/失败计数与具体路径/原因，GUI 与 CLI 可显示逐项失败。
struct SliceExportFailure {
    std::string path;    // 工作项标识（正式输出路径或“第 N 段”）
    std::string reason;  // 具体失败原因
};

// 一次快照导出的结果。语义：所有工作项先写入临时文件并通过打开/写入/关闭检查，
// 最后整批替换正式文件；失败时尝试恢复整批，无法恢复的文件及备份路径写入错误信息。
struct SliceExportReport {
    int total = 0;                  // 计划导出的工作项数（切片包/切片）
    int staged = 0;                 // 已完成暂存并通过检查的工作项数
    int failed = 0;                 // 失败工作项数（首项失败即整批放弃）
    bool committed = false;         // 是否已把新快照整批替换到位
    bool manifest_written = false;  // 清单/工程快照是否随同写出
    std::vector<SliceExportFailure> failures;
    std::vector<std::string> warnings;

    bool ok() const { return failed == 0 && committed; }
};

// 快照暂存写入：先写“正式文件同目录”的临时文件，全部写完并检查通过后再整批替换正式文件。
// 替换前把已有正式文件改名为同目录备份，替换失败时按备份恢复；成功后删除备份。
// 只支持同卷（临时文件与正式文件同目录），不提供跨卷支持。
class StagedOutput {
public:
    StagedOutput();
    ~StagedOutput();
    StagedOutput(StagedOutput&&) noexcept;
    StagedOutput& operator=(StagedOutput&&) noexcept;
    StagedOutput(const StagedOutput&) = delete;
    StagedOutput& operator=(const StagedOutput&) = delete;

    // 登记一个待替换文件并返回其临时路径（用于 write_wav / profile.pt 这类由外部写出的文件）。
    std::string staged_path(const std::string& final_path, std::string& error);
    // 由本类写入文本/字节：打开、写入、flush、close 全部检查。
    bool stage_text(const std::string& final_path, std::string_view utf8, std::string& error);
    bool stage_bytes(const std::string& final_path, std::span<const std::byte> bytes, std::string& error);
    // 检查外部写出的临时文件存在且非空。
    bool verify_staged(const std::string& final_path, std::string& error);
    // 撤下的文件只做备份，参与同一轮回滚。
    void retire(const std::string& path) {
        if (!find(path)) items_.push_back(Item{.final_path = path, .retire = true});
    }
    bool commit(std::string& error, std::vector<std::string>* warnings = nullptr);
    // 放弃本批次：删除全部临时文件（析构也会调用）。
    void abandon() noexcept;
    bool empty() const noexcept { return items_.empty(); }

private:
    struct Item {
        std::string final_path;
        std::string staged_path;
        std::string backup_path;
        bool had_original = false;
        bool replaced = false;
        bool retire = false;
    };

    static std::filesystem::path path_of(const std::string& utf8);
    static std::string read_error(const std::error_code& code);
    Item* find(std::string_view final_path);
    const Item* find(std::string_view final_path) const;
    void remove_staged(std::string_view staged);
    void restore_all(std::string& error);

    std::vector<Item> items_;
    std::string token_;   // 本次暂存的唯一后缀（临时/备份文件名）
};

inline std::filesystem::path StagedOutput::path_of(const std::string& utf8) {
    // 与 voc::to_path 等价（UTF-8 → 宽字符路径）；本模块只依赖 std，避免给调用方增加 foundation 模块依赖。
    std::u8string text;
    text.reserve(utf8.size());
    for (const char ch : utf8) text.push_back(static_cast<char8_t>(ch));
    return std::filesystem::path(std::move(text));
}

inline std::string StagedOutput::read_error(const std::error_code& code) {
    return code ? code.message() : std::string("未知文件系统错误");
}

inline StagedOutput::StagedOutput() {
    const auto ticks = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    token_ = std::format("{:x}-{:x}", ticks, reinterpret_cast<std::uintptr_t>(this));
}

inline StagedOutput::StagedOutput(StagedOutput&&) noexcept = default;
inline StagedOutput& StagedOutput::operator=(StagedOutput&&) noexcept = default;
inline StagedOutput::~StagedOutput() { abandon(); }

inline StagedOutput::Item* StagedOutput::find(std::string_view final_path) {
    for (auto& item : items_)
        if (std::string_view(item.final_path) == final_path) return &item;
    return nullptr;
}

inline const StagedOutput::Item* StagedOutput::find(std::string_view final_path) const {
    for (const auto& item : items_)
        if (std::string_view(item.final_path) == final_path) return &item;
    return nullptr;
}

inline std::string StagedOutput::staged_path(const std::string& final_path, std::string& error) {
    if (final_path.empty()) {
        error = "输出路径为空";
        return {};
    }
    if (const Item* existing = find(final_path)) return existing->staged_path;
    Item item;
    item.final_path = final_path;
    item.staged_path = std::format("{}.{}-{}.tmp", final_path, token_, items_.size());
    items_.push_back(std::move(item));
    return items_.back().staged_path;
}

inline bool StagedOutput::stage_text(const std::string& final_path, std::string_view utf8, std::string& error) {
    const std::string staged = staged_path(final_path, error);
    if (staged.empty()) return false;
    std::ofstream out(path_of(staged), std::ios::binary | std::ios::trunc);
    if (!out) {
        error = "无法创建临时文件：" + staged;
        remove_staged(staged);
        return false;
    }
    if (!utf8.empty()) out.write(utf8.data(), static_cast<std::streamsize>(utf8.size()));
    out.flush();
    const bool flushed = static_cast<bool>(out);
    out.close();
    if (!flushed || !out) {
        error = "写入临时文件失败（磁盘空间或权限不足）：" + staged;
        remove_staged(staged);
        return false;
    }
    return true;
}

inline bool StagedOutput::stage_bytes(const std::string& final_path, std::span<const std::byte> bytes,
    std::string& error) {
    const std::string staged = staged_path(final_path, error);
    if (staged.empty()) return false;
    std::ofstream out(path_of(staged), std::ios::binary | std::ios::trunc);
    if (!out) {
        error = "无法创建临时文件：" + staged;
        remove_staged(staged);
        return false;
    }
    if (!bytes.empty()) out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.flush();
    const bool flushed = static_cast<bool>(out);
    out.close();
    if (!flushed || !out) {
        error = "写入临时文件失败（磁盘空间或权限不足）：" + staged;
        remove_staged(staged);
        return false;
    }
    return true;
}

inline bool StagedOutput::verify_staged(const std::string& final_path, std::string& error) {
    const Item* item = find(final_path);
    if (!item) {
        error = "未登记的输出：" + final_path;
        return false;
    }
    std::error_code ec;
    const auto size = std::filesystem::file_size(path_of(item->staged_path), ec);
    if (ec || size == 0) {
        error = "输出内容为空或不可读：" + final_path;
        return false;
    }
    return true;
}

inline void StagedOutput::remove_staged(std::string_view staged) {
    for (auto it = items_.begin(); it != items_.end(); ++it) {
        if (std::string_view(it->staged_path) != staged) continue;
        std::error_code ignored;
        std::filesystem::remove(path_of(it->staged_path), ignored);
        items_.erase(it);
        return;
    }
}

inline void StagedOutput::restore_all(std::string& error) {
    for (const auto& item : items_ | std::views::reverse) {
        std::error_code ec;
        if (item.replaced) std::filesystem::remove(path_of(item.final_path), ec);
        if (!ec && item.had_original)
            std::filesystem::rename(path_of(item.backup_path), path_of(item.final_path), ec);
        if (ec) {
            error += "\n回滚失败：" + item.final_path + "（" + read_error(ec) + "）";
            if (item.had_original) error += "，原文件备份：" + item.backup_path;
        }
    }
}

inline bool StagedOutput::commit(std::string& error, std::vector<std::string>* warnings) {
    if (items_.empty()) {
        error = "没有待提交的输出";
        return false;
    }
    // 1) 预检：已有目标必须是普通文件、暂存文件必须存在且非空；全部通过前不动正式文件。
    for (const auto& item : items_) {
        std::error_code ec;
        if (std::filesystem::exists(path_of(item.final_path), ec)) {
            if (ec || !std::filesystem::is_regular_file(path_of(item.final_path), ec)) {
                error = "目标不是普通文件，无法替换：" + item.final_path;
                return false;
            }
        }
        if (ec) {
            error = "无法检查目标文件：" + item.final_path + "（" + read_error(ec) + "）";
            return false;
        }
        if (item.retire) continue;
        const auto size = std::filesystem::file_size(path_of(item.staged_path), ec);
        if (ec || size == 0) {
            error = "暂存文件缺失或为空：" + item.staged_path;
            return false;
        }
    }
    // 2) 同目录备份已有正式文件（跨卷不支持）。
    for (std::size_t i = 0; i < items_.size(); ++i) {
        auto& item = items_[i];
        std::error_code ec;
        const bool exists = std::filesystem::exists(path_of(item.final_path), ec);
        if (ec) {
            error = "备份前无法检查旧文件：" + item.final_path + "（" + read_error(ec) + "）";
            restore_all(error);
            return false;
        }
        if (!exists) continue;
        item.backup_path = std::format("{}.{}-{}.bak", item.final_path, token_, i);
        std::filesystem::rename(path_of(item.final_path), path_of(item.backup_path), ec);
        if (ec) {
            error = "无法备份旧文件：" + item.final_path + "（" + read_error(ec) + "）";
            restore_all(error);
            return false;
        }
        item.had_original = true;
    }
    // 3) 暂存文件替换正式文件；任何一步失败都按备份恢复。
    for (auto& item : items_) {
        std::error_code ec;
        if (item.retire) continue;
        std::filesystem::rename(path_of(item.staged_path), path_of(item.final_path), ec);
        if (ec) {
            error = std::format("替换正式文件失败：{}（{}）", item.final_path, read_error(ec));
            restore_all(error);
            return false;
        }
        item.replaced = true;
    }
    // 4) 成功后删除备份（尽力而为；删除失败不影响已提交结果）。
    for (auto& item : items_) {
        if (item.backup_path.empty()) continue;
        std::error_code ignored;
        std::filesystem::remove(path_of(item.backup_path), ignored);
        if (ignored && warnings) warnings->push_back("备份清理失败：" + item.backup_path + "（" + read_error(ignored) + "）");
    }
    items_.clear();
    return true;
}

inline void StagedOutput::abandon() noexcept {
    for (auto& item : items_) {
        std::error_code ignored;
        if (!item.retire) std::filesystem::remove(path_of(item.staged_path), ignored);
    }
    items_.clear();
}

struct SliceSamples {
    std::vector<float> mono;
    double speech_rms = 0.02;
    static std::shared_ptr<const SliceSamples> analyze(std::vector<float> mono);
};

enum class SliceAction { Adjust, Split, Remove, MergePrevious, EditText };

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
    // 工程 JSON 的序列化文本（save_json 与导出清单共用）；失败时返回空串并写 error。
    std::string to_json_text(std::string& error) const;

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
    // 结构化版本：工作项暂存成功后才整批替换；任何失败都不改动已有文件（见 SliceExportReport）。
    bool export_longcat(const std::string& root, const std::string& character, std::string& error,
        SliceExportReport& report) const;
    // GSV 训练：32 kHz wav + .list（音频路径|说话人|语种|文本）
    bool export_gsv(const std::string& root, const std::string& speaker, const std::string& language,
        std::string& error) const;
    bool export_gsv(const std::string& root, const std::string& speaker, const std::string& language,
        std::string& error, SliceExportReport& report) const;
    // 音色工坊：把当前切点直接生成龙猫音色包（含 profile.pt），并写入音色库根目录。
    bool export_voice_pack(const std::string& voices_root, const std::string& character, int& written,
        std::string& error) const;
    bool export_voice_pack(const std::string& voices_root, const std::string& character, int& written,
        std::string& error, SliceExportReport& report) const;

    double duration() const { return samples().empty() ? 0.0 : static_cast<double>(samples().size()) / kEditRate; }
    bool valid() const { return !samples().empty(); }
};

} // namespace voc

}
