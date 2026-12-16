module voc.gui.pages.longcat.workshop.slice_editor.page_slice_workbench;
import std;
import mkui;
import voc.foundation.paths;

extern "C++" {
namespace voc::ui {
using Mk::ui::operator""_id;

void SliceWorkbenchPage::run_startup_actions() {
    if (scanning_roles || scanning_presets) return;
    if (startup_pending) {
        startup_pending = false;
        if (const char* path = std::getenv("VOC_SLICE_WORKBENCH_JSON")) import_cuts(path);
        if (std::getenv("VOC_SLICE_WORKBENCH_IMPORT_SLICES")) import_result();
    }
    if (checking_export) {
        if (auto result = check_export.poll()) {
            checking_export = false;
            export_test_done = result->first.value_or(false);
            if (!export_test_done) last_error = "切片自检导出失败";
        }
        return;
    }
    if (!autorun_started && !importing && !audio_loading && std::getenv("VOC_SLICE_WORKBENCH_AUTORUN")) {
        autorun_started = true;
        start_analysis();
    }
    if (export_requested || !project.valid() || project.cuts.empty()) return;
    export_requested = true;
    auto path = [](const char* name) {
        const char* value = std::getenv(name);
        return std::string(value ? value : "");
    };
    auto voices = path("VOC_SLICE_WORKBENCH_VOICES_DIR");
    auto output = path("VOC_SLICE_WORKBENCH_EXPORT_DIR");
    if (voices.empty() && output.empty()) return;
    checking_export = true;
    check_export.submit([snapshot = project, role = character, voices, output](std::stop_token stop) {
        int written = 0;
        std::string error;
        if (!voices.empty() && !snapshot.export_voice_pack(voices, role, written, error)) return false;
        return output.empty() || (!stop.stop_requested() &&
            snapshot.export_longcat(path_join(output, "longcat"), role, error) &&
            snapshot.export_gsv(path_join(output, "gsv"), role, "zh", error) &&
            snapshot.save_json(path_join(output, "cuts.json"), error));
    });
}

// 在 GUI 自检的隔离工程上回放，与真实绘制共用 navigate、编辑命令及 JSON 读写。
bool SliceWorkbenchPage::check_timeline(const std::string& directory) {
    using namespace Mk::wg2;
    if (!can_edit || !project.valid() || project.cuts.empty()) return false;
    // 准备阶段还没有后端切片任务，取消也必须立即生效并丢弃迟到结果。
    const auto before = analysis_generation;
    const auto previous_summary = last_analysis_summary;
    preparing_analysis = true;
    root["swSheet"_id]["swControls"_id]["swRoleRow"_id]["swCancel"_id].onClick();
    if (preparing_analysis || analysis_generation == before) return false;
    last_analysis_summary = previous_summary;
    const auto original = project.cuts;
    const auto matches = [](const auto& expected, const auto& cuts) {
        return std::ranges::equal(expected, cuts, [](const SliceCut& a, const SliceCut& b) {
            return a.start == b.start && a.end == b.end && a.text == b.text && a.id == b.id &&
                   a.source_block == b.source_block && a.recognized_text == b.recognized_text;
        });
    };
    const auto same = [&](const auto& cuts) { return matches(original, cuts); };
    // 同文、漏句与乱序回调：按原文段号定位，草稿不写回工程。
    const auto original_script = script_blocks;
    script_blocks = {"同一句", "未匹配", "同一句"};
    was_analyzing = true;
    draft_cuts = {original.front(), original.back()};
    draft_cuts[0].source_block = 3;
    draft_cuts[1].source_block = 1;
    draft_cuts[0].text = "识别草稿";
    rebuild_links();
    if (linked_blocks != 2 || script_rows != std::vector<int>{1, -1, 0}) return false;
    select_script(2);
    if (draft_selected != 0 || script_blocks[2] != "同一句" || !same(project.cuts)) return false;
    was_analyzing = false;
    draft_cuts.clear();
    draft_selected = -1;
    script_blocks = original_script;
    rebuild_links();
    for (int i = 0; i < static_cast<int>(script_rows.size()); ++i) {
        if (script_rows[i] < 0) continue;
        select_script(i);
        if (selected != script_rows[i] || playhead != project.cuts[selected].start) return false;
    }
    const double length = project.duration();
    for (int i = 0; i < 100; ++i) {
        view_start = 0;
        view_span = length;
        const auto& cut = original[i % original.size()];
        const auto x = static_cast<float>(cut.start * 1000 / length);
        TimelineInput input{x, 10, 1000, 20, 180, 25, 4, true, true};
        const auto press = [&](bool middle = false) {
            input.left_press = input.left_down = !middle;
            input.middle_press = input.middle_down = middle;
            navigate(input);
            input.left_press = input.middle_press = false;
        };
        const auto release = [&] {
            input.left_down = input.middle_down = false;
            navigate(input);
        };
        selected = -1;
        press();
        input.x += 3;
        release();
        if (selected != -1 || std::abs(playhead - cut.start) > .001) return false;
        input.x = x;
        input.y = 80;
        press();
        release();
        if (selected < 0) return false;
        const auto head = playhead;
        input.wheel = 1;
        navigate(input);
        input.wheel = 0;
        if (std::abs(view_start + x / 1000 * view_span - head) > .001) return false;
        press();
        input.x += 12;
        input.y = 185;
        navigate(input);
        release();
        if (head != playhead) return false;
        view_start = .25 * length;
        view_span = .5 * length;
        input.x = 280;
        press();
        if (std::abs(view_start - length * .25) > .001) return false;
        input.y = 10;
        input.x = 380;
        release();
        if (std::abs(view_start - length * .35) > .001) return false;
        press(true);
        input.x += 20;
        navigate(input);
        if (std::abs(view_start - length * .34) > .001) return false;
        release();
        press();
        input.active = false;
        navigate(input);
        input.active = true;
        release();
        if (head != playhead || gesture.source != TimelineGesture::Source::None || !same(project.cuts)) return false;
    }
    const auto path = path_join(directory, "timeline-roundtrip.json");
    std::string error;
    SliceProject restored;
    if (!project.save_json(path, error) || !restored.load_json(path, error) || !same(restored.cuts)) return false;
    view_start = 0;
    view_span = std::min(length, 18.0);
    playhead = original.front().start;
    select_cut(0, true);
    auto& controls = root["swSheet"_id]["swControls"_id];
    auto& review = controls["swReview"_id];
    auto& edit = controls["swEdit"_id];
    auto& start = controls["swFirst"_id];
    review["adjust"_id].onClick();
    start["forward10"_id].onClick();
    edit["discard"_id].onClick();
    if (draft.row >= 0 || !same(project.cuts)) return false;
    review["adjust"_id].onClick();
    start["forward10"_id].onClick();
    edit["apply"_id].onClick();
    if (SliceProject::sample(project.cuts[0].start) != SliceProject::sample(original[0].start) + 240) return false;
    review["undo"_id].onClick();
    const auto diagnose = [](const char* message) { std::println("[slice-check] {}", message); return false; };
    if (!same(project.cuts)) return diagnose("边界撤销未恢复原工程");
    // 「修改文本」直接编辑当前显示的识别文本，应用后展示与导出同步；撤销恢复原识别转写。
    project.cuts[0].recognized_text = "原始识别文本";
    const auto with_recognized = project.cuts;
    select_cut(0, true);
    review["editText"_id].onClick();
    if (draft.row != 0) return diagnose("修改文本未进入第 0 行编辑态");
    if (draft.action != SliceAction::EditText) return diagnose("修改文本动作不是 EditText");
    if (edit["text"_id].text != "原始识别文本") return diagnose("编辑框初值不是当前识别文本");
    edit["text"_id].text = "人工修订的识别文本";
    edit["apply"_id].onClick();
    if (draft.row >= 0) return diagnose("保存修改后仍处于编辑态");
    if (project.cuts[0].text != "人工修订的识别文本") return diagnose("导出台词未更新为修订文本");
    if (project.cuts[0].recognized_text != "人工修订的识别文本") return diagnose("识别展示未同步为修订文本");
    if (project.cuts[0].start != original[0].start || project.cuts[0].end != original[0].end) return diagnose("修改文本改变了区间");
    review["undo"_id].onClick();
    if (!matches(with_recognized, project.cuts)) return diagnose("撤销未恢复原识别转写");
    project.cuts[0].recognized_text.clear();
    if (!same(original)) return diagnose("清理测试识别文本后未复原工程");
    return true;
}

} // namespace voc::ui
}
