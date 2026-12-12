module voc.gui.pages.longcat.workshop.slice_editor.page_slice_workbench;
import std;
import mkui;
import voc.foundation.paths;

extern "C++" {
namespace voc::ui {

// 在 GUI 自检的隔离工程上回放，与真实绘制共用 navigate、编辑命令及 JSON 读写。
bool SliceWorkbenchPage::check_timeline(const std::string& directory) {
    using namespace Mk::wg2;
    if (!can_edit || !project.valid() || project.cuts.empty()) return false;
    const auto original = project.cuts;
    const auto same = [&](const auto& cuts) {
        return std::ranges::equal(original, cuts, [](const SliceCut& a, const SliceCut& b) {
            return a.start == b.start && a.end == b.end && a.text == b.text && a.id == b.id &&
                   a.source_block == b.source_block && a.recognized_text == b.recognized_text;
        });
    };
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
    auto& controls = root.at<Id("swSheet")>().card.child;
    auto& review = controls.at<Id("swReview")>();
    auto& edit = controls.at<Id("swEdit")>();
    auto& start = controls.at<Id("swFirst")>();
    review.at<Id("adjust")>().onClick();
    start.at<Id("forward10")>().onClick();
    edit.at<Id("discard")>().onClick();
    if (draft.row >= 0 || !same(project.cuts)) return false;
    review.at<Id("adjust")>().onClick();
    start.at<Id("forward10")>().onClick();
    edit.at<Id("apply")>().onClick();
    if (SliceProject::sample(project.cuts[0].start) != SliceProject::sample(original[0].start) + 240) return false;
    review.at<Id("undo")>().onClick();
    return same(project.cuts);
}

} // namespace voc::ui
}
