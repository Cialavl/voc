module;
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
module voc.gui.pages.longcat.workshop.slice_editor.page_slice_workbench;
import std;
import mkui;
import voc.gui.desktop_state;
import gsv;
import voc.audio.buffer.audio_clip;
import voc.audio.codec;
import voc.gui.components;
import voc.gui.platform;
import voc.gui.theme;
import voc.workflows.workshop.slicing;
import voc.audio.spectrum;

import voc.foundation.paths;
import voc.foundation.text;

extern "C++" {
namespace voc::ui {

using namespace Mk::wg2;

namespace {
const char* const kSpeedItems[] = {"0.5×", "0.75×", "1.0×", "1.25×", "1.5×", "2.0×"};
const double kSpeedValues[] = {0.5, 0.75, 1.0, 1.25, 1.5, 2.0};

std::string resolve_denoise_weight(const DesktopApp& app) {
    std::vector<std::string> candidates;
    candidates.push_back(path_join(path_join(path_join(path_join(exe_directory(), "models"), "gsv"), "denoise"), "pytorch_model.bin"));
    candidates.push_back(path_join(path_join(path_join(path_join(exe_directory(), ".."), "models"), "gsv"), "denoise/pytorch_model.bin"));
    candidates.push_back(path_join(path_join(path_join(app.cfg.gsv_root, "out/models"), "denoise"), "pytorch_model.bin"));
    candidates.push_back(path_join(path_join(path_join(path_parent(app.cfg.gsv_root), "GPT-SoVITS/tools/denoise-model"),
        "speech_frcrn_ans_cirm_16k"), "pytorch_model.bin"));
    candidates.push_back(path_join(path_join(path_join(path_parent(path_parent(app.cfg.gsv_root)), "GPT-SoVITS/tools/denoise-model"),
        "speech_frcrn_ans_cirm_16k"), "pytorch_model.bin"));
    const std::string workspace = find_workspace_root();
    candidates.push_back(path_join(path_join(path_join(workspace, "GPT-SoVITS/tools/denoise-model"),
        "speech_frcrn_ans_cirm_16k"), "pytorch_model.bin"));
    candidates.push_back(path_join(path_join(path_join(path_parent(workspace), "voc/GPT-SoVITS/tools/denoise-model"),
        "speech_frcrn_ans_cirm_16k"), "pytorch_model.bin"));
    for (const std::string& path : candidates)
        if (path_exists(path)) return path;
    return {};
}

// 毫秒显示保留足够的小数位，避免微调一端时另一端发生采样漂移。
std::string display_position(std::int64_t samples) {
    std::string value = std::format("{:.4f}", samples * 1000.0 / SliceProject::kEditRate);
    while (value.ends_with('0')) value.pop_back();
    if (value.ends_with('.')) value.pop_back();
    return value;
}

std::optional<std::int64_t> read_position(std::string_view text) {
    double ms{};
    const auto end = text.data() + text.size();
    const auto [pos, error] = std::from_chars(text.data(), end, ms, std::chars_format::fixed);
    if (error != std::errc{} || pos != end || !std::isfinite(ms) || std::abs(ms) > 1e12) return {};
    return SliceProject::sample(ms / 1000.0);
}

}

SliceWorkbenchPage::SliceWorkbenchPage(DesktopApp& a) : app(&a) {
    raw_dir = a.slice_input.empty() ? a.cfg.raw_dir : a.slice_input;
    output_dir = a.slice_output.empty() ? path_join(path_join(a.cfg.output_dir, "longcat"), "slices") : a.slice_output;
    if (const char* value = std::getenv("VOC_SLICE_WORKBENCH_RAW"); value && *value) raw_dir = value;
    if (const char* value = std::getenv("VOC_SLICE_WORKBENCH_OUT"); value && *value) output_dir = value;
    if (const char* value = std::getenv("VOC_SLICE_WORKBENCH_FORCE_ASR"); value && *value && std::string_view(value) != "0") force_asr = true;
    if (const char* value = std::getenv("VOC_SLICE_WORKBENCH_UVR"); value && *value && std::string_view(value) != "0") use_uvr = true;
    if (const char* value = std::getenv("VOC_SLICE_WORKBENCH_DENOISE"); value && *value && std::string_view(value) != "0") use_denoise = true;
    rescan_characters();

    root.border = false;
    root.padding = {0.f, 0.f};
    auto& controls = root.at<Id("swSheet")>().card.child;
    auto& title = controls.at<Id("swTitle")>();
    title.title = "语音切片工作台";
    title.subtitle = "选择角色后自动读取素材里的 TXT，按空行分段。没有原文时可直接识别音频。";

    auto& raw = controls.at<Id("swRaw")>();
    raw.label = "原始素材目录";
    raw.compact = true;
    raw.valueFn = [this] { return raw_dir.empty() ? std::string("（未设置）") : raw_dir; };
    raw.showOpen = false;
    raw.onBrowse = [this] {
        dialogs().pick_folder([this](const std::string& path) {
            if (path.empty()) return;
            raw_dir = path;
            app->slice_input = path;
            rescan_characters();
            character.clear();
            character_index = 0;
            // 只切换目录/角色列表，不解码音频、不生成频谱；等用户点“分析”时再载入。
            clear_loaded_audio();
        }, "选择原始素材目录");
    };

    auto& output = controls.at<Id("swOutput")>();
    output.label = "输出目录";
    output.compact = true;
    output.valueFn = [this] { return output_dir.empty() ? std::string("（未设置）") : output_dir; };
    output.showOpen = false;
    output.onBrowse = [this] {
        dialogs().pick_folder([this](const std::string& path) {
            if (path.empty()) return;
            output_dir = path;
            app->slice_output = path;
        }, "选择切片输出目录");
    };

    auto& role_row = controls.at<Id("swRoleRow")>();
    role_row.at<Id("swRoleLabel")>().text = "角色";
    role_row.at<Id("swRoleLabel")>().textColor = mk::ColorSlot::TextDisabled;
    auto& role = role_row.at<Id("swRole")>();
    role.name = "";
    role.current = &character_index;
    setStretch(role, 1.0f);
    auto& force = role_row.at<Id("swForceAsr")>();
    auto& reload = role_row.at<Id("swReloadScript")>();
    reload.label = "重读原文";
    reload.onClick = [this] {
        load_script();
        if (!script_error.empty()) app->toast(script_error);
        else if (script_blocks.empty()) app->toast("未找到原文，请把 TXT 放在音频旁");
        else app->toast(std::format("已读取 {} 段原文", script_blocks.size()));
    };
    force.name = "仅识别音频";
    force.checked = &force_asr;
    force.onChange = [this](bool value) { force_asr = value; };

    auto& pre_row = controls.at<Id("swPreRow")>();
    pre_row.at<Id("swPreLabel")>().text = "预处理";
    pre_row.at<Id("swPreLabel")>().textColor = mk::ColorSlot::TextDisabled;
    auto& uvr_box = pre_row.at<Id("swUvr")>();
    uvr_box.name = "人声分离（UVR）";
    uvr_box.checked = &use_uvr;
    auto& denoise_box = pre_row.at<Id("swDenoise")>();
    denoise_box.name = "降噪（FRCRN）";
    denoise_box.checked = &use_denoise;
    auto& pre_cfg = controls.at<Id("swPreCfgRow")>();
    pre_cfg.at<Id("swUvrPresetLabel")>().text = "UVR 预设";
    pre_cfg.at<Id("swUvrPresetLabel")>().textColor = mk::ColorSlot::TextDisabled;
    auto& preset = pre_cfg.at<Id("swUvrPreset")>();
    preset.name = "";
    preset.current = &uvr_preset_index;
    pre_cfg.at<Id("swDeviceLabel")>().text = "设备";
    pre_cfg.at<Id("swDeviceLabel")>().textColor = mk::ColorSlot::TextDisabled;
    auto& device = pre_cfg.at<Id("swDevice")>();
    static const char* const kPreDevices[] = {"CPU", "CUDA", "DirectML"};
    device.name = "";
    device.current = &preprocess_device_index;
    device.items = kPreDevices;
    device.count = 3;

    denoise_weight = resolve_denoise_weight(a);
    auto& denoise_row = controls.at<Id("swDenoiseWeight")>();
    denoise_row.label = "降噪权重（FRCRN）";
    denoise_row.compact = true;
    denoise_row.showOpen = false;
    denoise_row.valueFn = [this] { return denoise_weight.empty() ? std::string("（未找到，请选择 pytorch_model.bin）") : denoise_weight; };
    denoise_row.onBrowse = [this] {
        dialogs().pick_file([this](const std::string& path) {
            if (path.empty()) return;
            denoise_weight = path;
            app->toast("已设置降噪权重");
        }, "选择 FRCRN 降噪权重", {{"PyTorch 权重", "*.bin"}, {"所有文件", "*.*"}});
    };

    auto& analyze = role_row.at<Id("swAnalyze")>();
    analyze.label = "分析";
    analyze.onClick = [this] { start_analysis(); };
    auto& cancel = role_row.at<Id("swCancel")>();
    cancel.label = "取消";
    cancel.onClick = [this] {
        if (preprocess_running.load()) preprocess_thread.cancel();
        else if (asr_running.load()) asr_thread.cancel();
        else if (audio_loading.load()) {
            audio_next_path.clear();
            audio_pending_action = 0;
            audio_thread.cancel();
        } else app->cancel_slicing();
    };

    auto& play_row = controls.at<Id("swPlayRow")>();
    play_row.at<Id("swSettings")>().onClick = [this] { expand_settings = !expand_settings; };
    auto& play = play_row.at<Id("swPlay")>();
    play.label = "播放区间";
    play.onClick = [this] { play_selected(kSpeedValues[std::clamp(speed_index, 0, 5)]); };
    auto& stop = play_row.at<Id("swStop")>();
    stop.label = "停止";
    stop.onClick = [this] { stop_preview(); };
    play_row.at<Id("swSpeedLabel")>().text = "倍速";
    play_row.at<Id("swSpeedLabel")>().textColor = mk::ColorSlot::TextDisabled;
    auto& speed = play_row.at<Id("swSpeed")>();
    speed.name = "";
    speed.current = &speed_index;
    speed.items = kSpeedItems;
    speed.count = 6;
    auto& boundaries = play_row.at<Id("swBoundaries")>();
    boundaries.name = "切割线";
    boundaries.checked = &show_boundaries;
    auto& time_label = play_row.at<Id("swTime")>();
    time_label.textColor = mk::ColorSlot::TextDisabled;

    auto& timeline = controls.at<Id("swTimeline")>();
    timeline.idname = "##swTimeline";
    timeline.border = false;
    timeline.padding = Vec2{0.0f, 0.0f};
    timeline.flags = mk::WinNoScrollbar | mk::WinNoScrollWithMouse;
    timeline.body = [this](const Vec2&) { draw_timeline(metrics::screenContentRect()); };
    setStretch(timeline, 1.0f);

    auto& lists = controls.at<Id("swLists")>();
    setStretch(lists, 1.8f);
    auto& intervals = lists.at<Id("swIntervals")>();
    intervals.idname = "##swIntervals";
    intervals.border = false;
    intervals.flags = mk::WinNoScrollbar | mk::WinNoScrollWithMouse;
    intervals.body = [this](const Vec2&) { draw_interval_list(metrics::screenContentRect()); };
    setStretch(intervals, 0.55f);
    auto& texts = lists.at<Id("swTexts")>();
    texts.idname = "##swTexts";
    texts.border = false;
    texts.flags = mk::WinNoScrollbar | mk::WinNoScrollWithMouse;
    texts.body = [this](const Vec2&) { draw_text_list(metrics::screenContentRect()); };
    setStretch(texts, 0.45f);

    auto& footer = controls.at<Id("swFooter")>();
    // 剩余宽度只给组间留白，避免宽屏上相邻的操作相隔几百像素。
    const auto grow = [](auto& spacer) { spacer.width = 1.f; setStretch(spacer, 1.f); };
    grow(play_row.at<Id("swPlayGrow")>());
    grow(controls.at<Id("swReview")>().at<Id("grow")>());
    grow(footer.at<Id("swFooterGrow")>());
    grow(controls.at<Id("swPreRow")>().at<Id("swPreGrow")>());
    grow(controls.at<Id("swPreCfgRow")>().at<Id("swPreCfgGrow")>());
    footer.at<Id("swExportLongcat")>().label = "生成音色包";
    footer.at<Id("swExportLongcat")>().onClick = [this] {
        if (!project.valid() || project.cuts.empty()) return;
        const std::string voices_root = app->cfg.voices_dir;
        if (voices_root.empty()) {
            app->toast("音色库目录未设置");
            return;
        }
        if (exporting) return;
        exporting = true;
        export_job.submit([snapshot = project, voices_root, role = character](std::stop_token) {
            int written = 0;
            std::string error;
            if (snapshot.export_voice_pack(voices_root, role, written, error))
                return std::pair{true, std::format("已生成 {} 个音色包", written)};
            return std::pair{false, "生成音色包失败：" + (error.empty() ? "没有可导出的切片" : error)};
        });
    };
    footer.at<Id("swExportGsv")>().label = "导出 GSV 清单";
    footer.at<Id("swExportGsv")>().onClick = [this] {
        if (!project.valid()) return;
        dialogs().pick_folder([this](const std::string& path) {
            if (path.empty()) return;
            if (exporting) return;
            exporting = true;
            export_job.submit([snapshot = project, path, role = character](std::stop_token) {
                std::string error;
                const bool ok = snapshot.export_gsv(path, role, "zh", error);
                return std::pair{false, ok ? std::string("已导出 GSV 音频和清单") : "导出失败：" + error};
            });
        }, "选择 GSV 导出目录");
    };
    footer.at<Id("swSaveJson")>().label = "保存工程";
    footer.at<Id("swSaveJson")>().onClick = [this] {
        if (!project.valid() && project.cuts.empty()) return;
        if (exporting) return;
        const std::string file = path_join(output_dir, (character.empty() ? std::string("slices") : character) + "_cuts.json");
        exporting = true;
        export_job.submit([snapshot = project, dir = output_dir, file](std::stop_token) {
            ensure_directory(dir);
            std::string error;
            const bool ok = snapshot.save_json(file, error);
            return std::pair{false, ok ? "切点已保存：" + file : "保存失败：" + error};
        });
    };
    footer.at<Id("swLoadJson")>().label = "打开工程";
    footer.at<Id("swLoadJson")>().onClick = [this] {
        dialogs().pick_file([this](const std::string& path) {
            import_cuts(path);
        }, "加载切点 JSON", {{"切点文件", "*.json"}, {"所有文件", "*.*"}});
    };
    auto& review = controls.at<Id("swReview")>();
    auto& filter = review.at<Id("onlyIssues")>();
    filter.checked = &review_only;
    filter.onChange = [this](bool checked) {
        review_only = checked;
        interval_scroll = 0;
        last_interval_selected = -2;
        if (checked && selected_row() < 0)
            select_cut(project.review_rows.empty() ? -1 : project.review_rows.front(), true);
    };
    review.at<Id("excluded")>().checked = &show_excluded;
    review.at<Id("listen")>().label = "试听选中";
    review.at<Id("listen")>().onClick = [this] {
        if (selected < 0) return;
        const auto& cut = project.cuts[selected];
        play_range(cut.start, cut.end, kSpeedValues[speed_index]);
    };
    review.at<Id("adjust")>().label = "调整边界";
    review.at<Id("adjust")>().onClick = [this] { begin_edit(SliceAction::Adjust); };
    review.at<Id("merge")>().label = "合并到上一段";
    review.at<Id("merge")>().onClick = [this] { begin_edit(SliceAction::MergePrevious); };
    review.at<Id("undo")>().label = "撤销";
    review.at<Id("undo")>().onClick = [this] { undo_edit(); };

    auto setup_edge = [this](auto& row, bool first) {
        row.template at<Id("caption")>().text = first ? "起点 (ms)" : "终点 (ms)";
        auto& input = row.template at<Id("ms")>();
        setStretch(input, 1.f);
        const auto nudge = [this, &input](auto& button, int delta) {
            button.label = std::format("{:+}", delta);
            button.onClick = [this, &input, delta] {
                if (const auto pos = read_position(input.text))
                    input.text = display_position(*pos + delta * (SliceProject::kEditRate / 1000));
                else app->toast("请输入有效的毫秒数");
            };
        };
        nudge(row.template at<Id("back50")>(), -50);
        nudge(row.template at<Id("back10")>(), -10);
        nudge(row.template at<Id("forward10")>(), 10);
        nudge(row.template at<Id("forward50")>(), 50);
        row.template at<Id("head")>().label = first ? "播放头设为起点" : "播放头设为终点";
        row.template at<Id("head")>().onClick = [this, &input] {
            input.text = display_position(SliceProject::sample(playhead));
        };
        row.template at<Id("listen")>().label = "前后连听";
        row.template at<Id("listen")>().onClick = [this, &input] {
            const auto pos = read_position(input.text);
            if (!pos || *pos < 0 || *pos > SliceProject::sample(project.duration())) {
                app->toast("试听位置超出音频范围");
                return;
            }
            const double edge = SliceProject::seconds(*pos);
            play_range(edge - 0.75, edge + 0.75, kSpeedValues[speed_index]);
        };
    };
    setup_edge(controls.at<Id("swFirst")>(), true);
    setup_edge(controls.at<Id("swLast")>(), false);
    auto& edit = controls.at<Id("swEdit")>();
    setStretch(edit.at<Id("text")>(), 1.f);
    setStretch(edit.at<Id("right")>(), 1.f);
    edit.at<Id("right")>().placeholder = "右段台词";
    edit.at<Id("link")>().name = "联动共用边界";
    edit.at<Id("link")>().checked = &draft.link_shared;
    edit.at<Id("apply")>().onClick = [this] { commit_edit(); };
    edit.at<Id("discard")>().label = "取消";
    edit.at<Id("discard")>().onClick = [this] { draft = {}; };

    footer.at<Id("swAddCut")>().label = "在播放头切分";
    footer.at<Id("swAddCut")>().onClick = [this] { begin_edit(SliceAction::Split); };
    footer.at<Id("swDeleteCut")>().label = "删除并留空";
    footer.at<Id("swDeleteCut")>().onClick = [this] { begin_edit(SliceAction::Remove); };
}

void SliceWorkbenchPage::begin_edit(SliceAction action) {
    if (!can_edit || draft.row >= 0 || selected < 0 || selected >= static_cast<int>(project.cuts.size())) return;
    const auto& cut = project.cuts[selected];
    draft = {action, selected, SliceProject::sample(cut.start), SliceProject::sample(cut.end), cut.text};
    if (action == SliceAction::Remove || action == SliceAction::MergePrevious) {
        commit_edit();
        return;
    }
    auto& controls = root.at<Id("swSheet")>().card.child;
    auto& edit = controls.at<Id("swEdit")>();
    const bool split = action == SliceAction::Split;
    if (split) {
        draft.first = SliceProject::sample(playhead);
        if (playhead - cut.start < .05 || cut.end - playhead < .05) {
            app->toast("请将播放头移到选中区间内，两侧各留至少 50 ms");
            draft = {};
            return;
        }
    }
    controls.at<Id("swFirst")>().at<Id("ms")>().text = display_position(draft.first);
    controls.at<Id("swLast")>().at<Id("ms")>().text = display_position(draft.last);
    edit.at<Id("caption")>().text = split ? "左 / 右台词" : std::format("第 {} 段", selected + 1);
    edit.at<Id("text")>().text = cut.text;
    edit.at<Id("text")>().placeholder = split ? "左段台词" : "对应台词";
    edit.at<Id("right")>().text.clear();
    edit.at<Id("apply")>().label = split ? "确认切分" : "应用";
    requestFrame();
}

void SliceWorkbenchPage::commit_edit() {
    if (!can_edit || draft.row < 0 || draft.row != selected) return;
    auto& controls = root.at<Id("swSheet")>().card.child;
    auto& edit = controls.at<Id("swEdit")>();
    if (draft.action == SliceAction::Adjust) {
        const auto first = read_position(controls.at<Id("swFirst")>().at<Id("ms")>().text);
        const auto last = read_position(controls.at<Id("swLast")>().at<Id("ms")>().text);
        if (!first || !last) { app->toast("请输入有效的毫秒数"); return; }
        draft.first = *first;
        draft.last = *last;
    }
    draft.text = edit.at<Id("text")>().text;
    draft.right_text = edit.at<Id("right")>().text;
    Undo before{project.cuts, selected};
    std::string error;
    if (!project.apply(draft, selected, error)) {
        app->toast(error);
        if (draft.action == SliceAction::MergePrevious || draft.action == SliceAction::Remove) draft = {};
        return;
    }
    stop_preview();
    draft = {};
    if (history.size() >= 20) history.pop_front();
    history.push_back(std::move(before));
    last_analysis_summary.clear();
    last_interval_selected = -2;
    if (review_only && selected_row() < 0) {
        const auto& rows = project.review_rows;
        const auto it = std::lower_bound(rows.begin(), rows.end(), selected);
        selected = it != rows.end() ? *it : rows.empty() ? -1 : rows.back();
    }
    rebuild_links();
    select_cut(selected, true);
    requestFrame();
}

void SliceWorkbenchPage::undo_edit() {
    if (!can_edit || draft.row >= 0 || history.empty()) return;
    stop_preview();
    project.cuts = std::move(history.back().cuts);
    selected = history.back().selection;
    history.pop_back();
    project.recheck();
    rebuild_links();
    if (selected_row() < 0) review_only = false;
    last_interval_selected = -2;
    select_cut(selected, true);
    requestFrame();
}

void SliceWorkbenchPage::reset_editing() {
    stop_preview();
    gesture = {};
    draft = {};
    history.clear();
    draft_selected = -1;
    expand_settings = false;
    review_only = show_excluded = false;
    last_interval_selected = -2;
    interval_scroll = text_scroll = excluded_scroll = 0.f;
    center_text_selection = true;
}

} // namespace voc::ui
} // extern "C++"
