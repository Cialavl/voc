import std;
import mkui;
import voc.workflows;
import voc.gui.components;
import voc.gui.platform;
import voc.gui.main_window;
import voc.gui.theme;
import voc.gui.destinations;
import voc.foundation.paths;
import voc.foundation.text;

namespace voc::ui {
using Mk::ui::operator""_id;
namespace {

struct BarState {
    Color32 dot = rgba(pal().text_dim);
    bool busy = false;
    std::string text;
    float progress = -1.f;
    std::size_t outputs = 0;
};

BarState current_status(Workbench& owner) {
    auto& a = owner.workflows;
    const auto page = owner.current_page();
    const auto& p = pal();
    const auto first_line = [](const std::string& text) {
        const auto newline = text.find('\n');
        return newline == std::string::npos ? text : text.substr(0, newline);
    };
    BarState s{};
    s.outputs = a.results.size();
    switch (page) {
    case screen::Studio: {   // 龙猫 · 声音克隆（引擎加载 / 生成本体）
        if (a.run.active()) {
            s.busy = true;
            s.dot = rgba(p.accent);
            s.progress = std::clamp(owner.progress.synthesis, 0.0f, 1.0f);
            s.text = "生成中";
            if (a.run.chunks > 0) s.text += " · 第 " + std::to_string(a.run.chunk) + " / " + std::to_string(a.run.chunks) + " 段";
        } else if (a.engine.loading()) {
            s.busy = true;
            s.dot = rgba(p.accent);
            s.progress = std::clamp(a.engine.progress, 0.0f, 1.0f);
            s.text = "加载模型 · " + a.engine.stage_text;
        } else if (a.engine.failed()) {
            s.dot = rgba(p.danger);
            s.text = "模型加载失败";
            if (!a.engine.error.empty()) s.text += " · " + first_line(a.engine.error);
        } else if (a.engine.ready()) {
            s.dot = rgba(p.success);
            s.text = "模型就绪 · 填好台词后开始生成";
        } else {
            s.dot = rgba(p.warning);
            s.text = a.models.longcat.issues.empty() ? "待加载 · Ctrl + L 加载模型" : "龙猫模型不可用 · 请检查模型与设备设置";
        }
        break;
    }
    case screen::Library: {   // 音色库（选择 / 试听）
        s.dot = rgba(p.success);
        s.text = "音色库 " + std::to_string(a.library.voices.size()) + " 个音色";
        if (const VoiceProfile* v = a.voice()) s.text += " · 已选 " + v->name;
        if (a.clip_playing) {
            s.busy = true;
            s.dot = rgba(p.accent);
            s.text = "试听中 · " + path_filename(a.clip_path);
        }
        break;
    }
    case screen::ModuleResults:
    case screen::Results: {
        const auto& output = page == screen::Results ? owner.pages().results : owner.module_output();
        s.dot = rgba(p.success);
        s.outputs = output.visible.size();
        s.text = "生成记录 " + std::to_string(s.outputs) + " 条";
        if (a.clip_playing && std::ranges::any_of(a.results, [&a, &output](const auto& item) {
                return item.path == a.clip_path && output.shows(item);
            })) {
            s.busy = true;
            s.dot = rgba(p.accent);
            s.text = "试听中 · " + path_filename(a.clip_path);
        }
        break;
    }
    case screen::Log: {   // 运行日志
        int warnings = 0, errors = 0;
        for (const LogLine& line : a.log_lines) {
            if (line.level == 4) ++errors;
            else if (line.level == 3) ++warnings;
        }
        s.dot = errors > 0 ? rgba(p.danger) : (warnings > 0 ? rgba(p.warning) : rgba(p.success));
        s.text = "运行日志 " + std::to_string(a.log_lines.size()) + " 行 · 警告 " + std::to_string(warnings)
            + " · 错误 " + std::to_string(errors);
        break;
    }
    case screen::Settings: {   // 设置
        s.dot = a.dirty_settings ? rgba(p.warning) : rgba(p.success);
        s.text = a.dirty_settings ? "设置已修改 · 点击「保存设置」写入" : "设置已保存";
        break;
    }
    case screen::Factory: {
        const auto& task = a.factory;
        s.busy = task.active();
        s.dot = rgba(task.failed ? p.danger : p.text_dim);
        s.text = task.phase;
        if (task.total > 0) {
            s.progress = task.progress();
            s.text += std::format("   {}/{}   已生成 {} 个音色", task.done, task.total, task.voices);
        }
        break;
    }
    case screen::Slices: {
        const auto summary = owner.pages().editor.summary();
        if (!summary.text.empty()) {
            s.text = summary.text;
            s.busy = summary.busy;
            s.progress = summary.progress;
            s.dot = summary.level >= 3 ? rgba(p.danger)
                : (summary.level == 2 ? rgba(p.warning)
                : (summary.level == 1 ? rgba(p.success) : rgba(p.text_dim)));
        } else {
            s.dot = rgba(p.warning);
            s.text = "切片编辑 · 选择角色素材后开始分析";
        }
        break;
    }
    case screen::Conversion: {   // RVC
        s.dot = rgba(p.text_dim);
        switch (owner.pages().conversion.tab_index) {
        case 0: {   // 变声
            const RvcState& rvc = a.rvc;
            if (rvc.active()) {
                s.busy = true;
                s.dot = rgba(p.accent);
                s.progress = std::clamp(owner.progress.conversion, 0.0f, 1.0f);
                s.text = rvc.phase;
            } else if (rvc.failed) {
                s.dot = rgba(p.danger);
                s.text = "RVC 变声失败";
                if (!rvc.error.empty()) s.text += " · " + first_line(rvc.error);
            } else if (rvc.done) {
                s.dot = rgba(p.success);
                s.text = rvc.summary.empty() ? "RVC 变声完成" : rvc.summary;
            } else {
                s.text = "RVC 变声 · 选择输入与模型后开始";
            }
            break;
        }
        case 1: {   // 模型工具
            const RvcToolState& tool = a.rvc_tool;
            if (tool.active()) {
                s.busy = true;
                s.dot = rgba(p.accent);
                s.progress = std::clamp(owner.progress.tools, 0.0f, 1.0f);
                s.text = "模型工具 · " + tool.phase;
            } else if (tool.failed) {
                s.dot = rgba(p.danger);
                s.text = "模型工具失败";
                if (!tool.error.empty()) s.text += " · " + first_line(tool.error);
            } else if (tool.done) {
                s.dot = rgba(p.success);
                s.text = tool.summary.empty() ? "模型工具完成" : tool.summary;
            } else {
                s.text = "模型工具 · 融合 / 提取小模型";
            }
            break;
        }
        case 2: {
            const auto separation = a.rvc_separation.snapshot();
            // R16：状态自带任务身份。空闲时标注「上次任务」，避免切换模型/目录后把旧结果当成当前选择。
            const std::string source = separation.source.empty()
                ? std::string()
                : separation.running
                    ? " · " + separation.source
                    : std::format(" · 上次任务 {}（第 {} 次）", separation.source, separation.generation);
            if (separation.running) {
                s.busy = true;
                s.dot = rgba(p.accent);
                s.progress = separation.progress;
                s.text = (separation.message.empty() ? std::string("音源分离中") : separation.message) + source;
            } else if (!separation.error.empty()) {
                s.dot = rgba(p.danger);
                s.text = "音源分离失败" + source + " · " + first_line(separation.error);
            } else if (!separation.message.empty()) {
                s.dot = rgba(p.success);
                s.text = separation.message + source;
            } else {
                s.text = "音源分离 · 选择输入后开始";
            }
            break;
        }
        default:
            s.text = "常见问题 · RVC 使用与报错";
            break;
        }
        break;
    }
    case screen::Training: {   // RVC 训练
        const RvcTrainState& train = a.rvc_train;
        if (train.active()) {
            s.busy = true;
            s.dot = rgba(p.accent);
            s.progress = std::clamp(owner.progress.training, 0.0f, 1.0f);
            s.text = "训练中 · " + train.phase;
            if (train.epochs > 0) s.text += " · 第 " + std::to_string(train.epoch) + " / " + std::to_string(train.epochs) + " 轮";
        } else if (train.failed) {
            s.dot = rgba(p.danger);
            s.text = "训练失败";
            if (!train.error.empty()) s.text += " · " + first_line(train.error);
        } else if (train.done) {
            s.dot = rgba(p.success);
            s.text = "RVC 训练完成";
        } else {
            s.text = "RVC 训练 · 选择素材与底模后开始";
        }
        break;
    }
    case screen::Gsv: {   // GSV（语音合成 / 数据工具 / 微调训练）
        if (owner.pages().gsv.view == GsvPage::View::Data) {
            s.text = "GSV 数据工具 · 音频切片 / UVR5 / 降噪 / 识别 / 标注 / 数据集准备";
        } else if (owner.pages().gsv.view == GsvPage::View::Training) {
            const bool active = a.gsv_training_busy();
            s.busy = active;
            s.dot = active ? rgba(p.accent) : rgba(p.text_dim);
            s.text = active ? "GSV 微调训练 · 进行中" : "GSV 微调训练 · 待命";
        } else {
            const auto& g = a.gsv;
            if (g.active()) {
                s.busy = true;
                s.dot = rgba(p.accent);
                s.text = g.phase_text.empty() ? "正在合成" : g.phase_text;
                if (g.chunks > 0 && g.chunk > 0) s.text += " · 第 " + std::to_string(g.chunk) + " / " + std::to_string(g.chunks) + " 段";
                s.progress = std::clamp(owner.progress.gsv, 0.0f, 1.0f);
            } else if (g.failed) {
                s.dot = rgba(p.danger);
                s.text = "合成失败";
                if (!g.error.empty()) s.text += " · " + first_line(g.error);
            } else if (g.done) {
                s.dot = rgba(p.success);
                char line[192];
                std::snprintf(line, sizeof(line), "合成完成 · %.1fs · 用时 %.1fs", g.audio_seconds, g.elapsed());
                s.text = line;
                s.progress = std::clamp(owner.progress.gsv, 0.0f, 1.0f);
            } else {
                s.dot = g.loaded ? rgba(p.warning) : rgba(p.text_dim);
                s.text = g.loaded ? "GSV 就绪 · 填好文本后开始生成" : "GSV 待命 · 首次生成会自动加载模型";
            }
        }
        break;
    }
    case screen::Realtime: {   // 实时变声
        const RealtimeState& rt = a.realtime;
        if (rt.running) {
            s.busy = true;
            s.dot = rgba(p.accent);
            s.text = rt.loading ? "实时变声加载中" : "实时变声运行中 · " + rt.phase;
        } else if (rt.failed) {
            s.dot = rgba(p.danger);
            s.text = "实时变声失败";
            if (!rt.error.empty()) s.text += " · " + first_line(rt.error);
        } else if (rt.ready) {
            s.dot = rgba(p.success);
            s.text = "实时变声就绪";
        } else {
            s.text = "实时变声 · 选择设备后开始";
        }
        break;
    }
    default:
        s.text = a.status;
        break;
    }
    if (s.text.empty()) s.text = a.status;
    if (s.busy) s.dot = rgba(p.accent);
    return s;
}

} // namespace

void Workbench::sync_status(float width) {
    auto& app = workflows;
    const auto state = current_status(*this);
    auto& status = window["status"_id];
    status.spacing = mk::metrics::fontSize() * .82f;
    auto& task = status["task"_id];
    task.text = state.text;
    set_text_color(task, mk::toVec4(state.dot));
    auto& progress = status["progress"_id];
    mk::setVisible(progress, state.progress >= 0.f || state.busy);
    progress.value = std::max(0.f, state.progress);
    progress.overlay = state.progress < 0.f ? "处理中" : "";
    if (state.busy) window.requestFrame();
    const auto* voice = app.voice();
    auto& current = status["voice"_id];
    mk::setVisible(current, voice && width > 61.f && workspace_for(sidebar_page()) == Workspace::LongCat);
    current.text = voice ? voice->name : "";
    mk::setSizeOverrides(current, {.fixedWEm = 10.f});
    auto& counts = status["totals"_id];
    counts.text = std::format("音色 {}   /   输出 {}", app.library.voices.size(), state.outputs);
    mk::setVisible(counts, width > 45.f);
    counts.textColor = mk::ColorSlot::TextDisabled;
}

} // namespace voc::ui
