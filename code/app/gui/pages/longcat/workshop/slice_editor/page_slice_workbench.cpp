module voc.gui.pages.longcat.workshop.slice_editor.page_slice_workbench;
import std;
import mkui;
import voc.gui.page_models;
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
using Mk::ui::operator""_id;

using namespace Mk::wg2;

namespace {
const char* const kSpeedItems[] = {"0.5×", "0.75×", "1.0×", "1.25×", "1.5×", "2.0×"};
const double kSpeedValues[] = {0.5, 0.75, 1.0, 1.25, 1.5, 2.0};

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

SliceWorkbenchPage::SliceWorkbenchPage() = default;

void SliceWorkbenchPage::configure() {
    auto& a = *model_;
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
    auto& controls = root["swSheet"_id]["swControls"_id];
    auto& title = controls["swTitle"_id];
    title.title = "语音切片工作台";
    title.subtitle = "选择角色后自动读取素材里的 TXT，按空行分段。没有原文时可直接识别音频。";

    auto& raw = controls["swRaw"_id];
    raw.label = "原始素材目录";
    raw.compact = true;
    raw.valueFn = [this] { return raw_dir.empty() ? std::string("（未设置）") : raw_dir; };
    raw.showOpen = false;
    raw.onBrowse = [this] {
        model_->files.pick_folder([this](const std::string& path) {
            if (path.empty()) return;
            raw_dir = path;
            model_->slice_input = path;
            rescan_characters();
            character.clear();
            character_index = 0;
            // 只切换目录/角色列表，不解码音频、不生成频谱；等用户点“分析”时再载入。
            clear_loaded_audio();
        }, "选择原始素材目录");
    };

    auto& output = controls["swOutput"_id];
    output.label = "输出目录";
    output.compact = true;
    output.valueFn = [this] { return output_dir.empty() ? std::string("（未设置）") : output_dir; };
    output.showOpen = false;
    output.onBrowse = [this] {
        model_->files.pick_folder([this](const std::string& path) {
            if (path.empty()) return;
            output_dir = path;
            model_->slice_output = path;
        }, "选择切片输出目录");
    };

    auto& role_row = controls["swRoleRow"_id];
    role_row["swRoleLabel"_id].textColor = mk::ColorSlot::TextDisabled;
    auto& role = role_row["swRole"_id];
    role.name = "";
    role.current = &character_index;
    setStretch(role, 1.0f);
    auto& force = role_row["swForceAsr"_id];
    auto& reload = role_row["swReloadScript"_id];
    reload.onClick([this] {
        load_script();
        if (!script_error.empty()) model_->toast(script_error);
        else if (script_blocks.empty()) model_->toast("未找到原文，请把 TXT 放在音频旁");
        else model_->toast(std::format("已读取 {} 段原文", script_blocks.size()));
    });
    force.name = "仅识别音频";
    force.checked = &force_asr;
    force.onChange = [this](bool value) { force_asr = value; };

    auto& pre_row = controls["swPreRow"_id];
    pre_row["swPreLabel"_id].textColor = mk::ColorSlot::TextDisabled;
    auto& uvr_box = pre_row["swUvr"_id];
    uvr_box.name = "人声分离（UVR）";
    uvr_box.checked = &use_uvr;
    auto& denoise_box = pre_row["swDenoise"_id];
    denoise_box.name = "降噪（FRCRN）";
    denoise_box.checked = &use_denoise;
    auto& pre_cfg = controls["swPreCfgRow"_id];
    pre_cfg["swUvrPresetLabel"_id].textColor = mk::ColorSlot::TextDisabled;
    auto& preset = pre_cfg["swUvrPreset"_id];
    preset.name = "";
    preset.current = &uvr_preset_index;
    pre_cfg["swDeviceLabel"_id].textColor = mk::ColorSlot::TextDisabled;
    auto& device = pre_cfg["swDevice"_id];
    static const char* const kPreDevices[] = {"CPU", "CUDA", "DirectML"};
    device.name = "";
    device.current = &preprocess_device_index;
    device.items = kPreDevices;
    device.count = 3;

    denoise_weight = AppConfig::auto_denoise_model(a.cfg.gsv_root);
    auto& denoise_row = controls["swDenoiseWeight"_id];
    denoise_row.label = "降噪权重（FRCRN）";
    denoise_row.compact = true;
    denoise_row.showOpen = false;
    denoise_row.valueFn = [this] { return denoise_weight.empty() ? std::string("（未找到，请选择 pytorch_model.bin）") : denoise_weight; };
    denoise_row.onBrowse = [this] {
        model_->files.pick_file([this](const std::string& path) {
            if (path.empty()) return;
            denoise_weight = path;
            model_->toast("已设置降噪权重");
        }, "选择 FRCRN 降噪权重", {{"PyTorch 权重", "*.bin"}, {"所有文件", "*.*"}});
    };

    auto& analyze = role_row["swAnalyze"_id];
    analyze.onClick([this] { start_analysis(); });
    auto& cancel = role_row["swCancel"_id];
    cancel.onClick([this] {
        if (preprocess_running.load()) preprocess_thread.cancel();
        else if (asr_running.load()) asr_thread.cancel();
        else if (audio_loading.load()) {
            audio_next_path.clear();
            audio_pending_action = 0;
            audio_thread.cancel();
        } else model_->cancel_slicing();
    });

    auto& play_row = controls["swPlayRow"_id];
    play_row["swSettings"_id].onClick([this] { expand_settings = !expand_settings; });
    auto& play = play_row["swPlay"_id];
    play.onClick([this] { play_selected(kSpeedValues[std::clamp(speed_index, 0, 5)]); });
    auto& stop = play_row["swStop"_id];
    stop.onClick([this] { stop_preview(); });
    play_row["swSpeedLabel"_id].textColor = mk::ColorSlot::TextDisabled;
    auto& speed = play_row["swSpeed"_id];
    speed.name = "";
    speed.current = &speed_index;
    speed.items = kSpeedItems;
    speed.count = 6;
    auto& boundaries = play_row["swBoundaries"_id];
    boundaries.name = "切割线";
    boundaries.checked = &show_boundaries;
    auto& time_label = play_row["swTime"_id];
    time_label.textColor = mk::ColorSlot::TextDisabled;

    auto& timeline = controls["swTimeline"_id];
    timeline.idname = "##swTimeline";
    timeline.border = false;
    timeline.padding = Vec2{0.0f, 0.0f};
    timeline.flags = mk::winflags::NoScrollbar | mk::winflags::NoScrollWithMouse;
    timeline.body = [this](const Vec2&) { draw_timeline(metrics::screenContentRect()); };
    setStretch(timeline, 1.35f);

    auto& lists = controls["swLists"_id];
    setStretch(lists, 1.5f);
    auto& intervals = lists["swIntervals"_id];
    intervals.idname = "##swIntervals";
    intervals.border = false;
    intervals.flags = mk::winflags::NoScrollbar | mk::winflags::NoScrollWithMouse;
    intervals.body = [this](const Vec2&) { draw_interval_list(metrics::screenContentRect()); };
    setStretch(intervals, .61f);
    auto& texts = lists["swTexts"_id];
    texts.idname = "##swTexts";
    texts.border = false;
    texts.flags = mk::winflags::NoScrollbar | mk::winflags::NoScrollWithMouse;
    texts.body = [this](const Vec2&) { draw_text_list(metrics::screenContentRect()); };
    setStretch(texts, .39f);

    auto& footer = controls["swFooter"_id];
    // 剩余宽度只给组间留白，避免宽屏上相邻的操作相隔几百像素。
    const auto grow = [](auto& spacer) { spacer.width = 1.f; setStretch(spacer, 1.f); };
    grow(play_row["swPlayGrow"_id]);
    grow(controls["swReview"_id]["grow"_id]);
    grow(footer["swFooterGrow"_id]);
    grow(controls["swPreRow"_id]["swPreGrow"_id]);
    grow(controls["swPreCfgRow"_id]["swPreCfgGrow"_id]);
    footer["swExportLongcat"_id].onClick([this] {
        if (!project.valid() || project.cuts.empty()) return;
        const std::string voices_root = model_->cfg.voices_dir;
        if (voices_root.empty()) {
            model_->toast("音色库目录未设置");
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
    });
    footer["swExportGsv"_id].onClick([this] {
        if (!project.valid()) return;
        model_->files.pick_folder([this](const std::string& path) {
            if (path.empty()) return;
            if (exporting) return;
            exporting = true;
            export_job.submit([snapshot = project, path, role = character](std::stop_token) {
                std::string error;
                const bool ok = snapshot.export_gsv(path, role, "zh", error);
                return std::pair{false, ok ? std::string("已导出 GSV 音频和清单") : "导出失败：" + error};
            });
        }, "选择 GSV 导出目录");
    });
    footer["swSaveJson"_id].onClick([this] {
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
    });
    footer["swLoadJson"_id].onClick([this] {
        model_->files.pick_file([this](const std::string& path) {
            import_cuts(path);
        }, "加载切点 JSON", {{"切点文件", "*.json"}, {"所有文件", "*.*"}});
    });
    auto& review = controls["swReview"_id];
    auto& filter = review["onlyIssues"_id];
    filter.checked = &review_only;
    filter.onChange = [this](bool checked) {
        review_only = checked;
        interval_scroll = 0;
        last_interval_selected = -2;
        if (checked && selected_row() < 0)
            select_cut(project.review_rows.empty() ? -1 : project.review_rows.front(), true);
    };
    review["excluded"_id].checked = &show_excluded;
    review["listen"_id].onClick([this] {
        if (selected < 0) return;
        const auto& cut = project.cuts[selected];
        play_range(cut.start, cut.end, kSpeedValues[speed_index]);
    });
    review["editText"_id].onClick([this] { begin_edit(SliceAction::EditText); });
    review["adjust"_id].onClick([this] { begin_edit(SliceAction::Adjust); });
    review["merge"_id].onClick([this] { begin_edit(SliceAction::MergePrevious); });
    review["undo"_id].onClick([this] { undo_edit(); });

    auto setup_edge = [this](auto& row) {
        auto& input = row["ms"_id];
        setStretch(input, 1.f);
        const auto nudge = [this, &input](auto& button, int delta) {
            button.onClick([this, &input, delta] {
                if (const auto pos = read_position(input.text))
                    input.text = display_position(*pos + delta * (SliceProject::kEditRate / 1000));
                else model_->toast("请输入有效的毫秒数");
            });
        };
        nudge(row["back50"_id], -50);
        nudge(row["back10"_id], -10);
        nudge(row["forward10"_id], 10);
        nudge(row["forward50"_id], 50);
        row["head"_id].onClick([this, &input] {
            input.text = display_position(SliceProject::sample(playhead));
        });
        row["listen"_id].onClick([this, &input] {
            const auto pos = read_position(input.text);
            if (!pos || *pos < 0 || *pos > SliceProject::sample(project.duration())) {
                model_->toast("试听位置超出音频范围");
                return;
            }
            const double edge = SliceProject::seconds(*pos);
            play_range(edge - 0.75, edge + 0.75, kSpeedValues[speed_index]);
        });
    };
    setup_edge(controls["swFirst"_id]);
    setup_edge(controls["swLast"_id]);
    auto& edit = controls["swEdit"_id];
    setStretch(edit["text"_id], 1.f);
    setStretch(edit["right"_id], 1.f);
    edit["right"_id].placeholder = "右段台词";
    edit["link"_id].name = "联动共用边界";
    edit["link"_id].checked = &draft.link_shared;
    edit["apply"_id].onClick([this] { commit_edit(); });
    edit["discard"_id].onClick([this] { draft = {}; });

    footer["swAddCut"_id].onClick([this] { begin_edit(SliceAction::Split); });
    footer["swDeleteCut"_id].onClick([this] { begin_edit(SliceAction::Remove); });
}

void SliceWorkbenchPage::begin_edit(SliceAction action) {
    if (!can_edit || draft.row >= 0 || selected < 0 || selected >= static_cast<int>(project.cuts.size())) return;
    const auto& cut = project.cuts[selected];
    draft = {action, selected, SliceProject::sample(cut.start), SliceProject::sample(cut.end), cut.text};
    if (action == SliceAction::Remove || action == SliceAction::MergePrevious) {
        commit_edit();
        return;
    }
    auto& controls = root["swSheet"_id]["swControls"_id];
    auto& edit = controls["swEdit"_id];
    const bool split = action == SliceAction::Split;
    const bool edit_text = action == SliceAction::EditText;
    if (split) {
        draft.first = SliceProject::sample(playhead);
        if (playhead - cut.start < .05 || cut.end - playhead < .05) {
            model_->toast("请将播放头移到选中区间内，两侧各留至少 50 ms");
            draft = {};
            return;
        }
    }
    controls["swFirst"_id]["ms"_id].text = display_position(draft.first);
    controls["swLast"_id]["ms"_id].text = display_position(draft.last);
    edit["caption"_id].text = split ? "左 / 右台词" : edit_text ?
        std::format("第 {} 段 · 修改识别文本", selected + 1) : std::format("第 {} 段", selected + 1);
    // 「修改文本」编辑当前显示的识别文本（旧工程无独立转写时为台词），修订后同时成为导出台词。
    edit["text"_id].text = edit_text && !cut.recognized_text.empty() ? cut.recognized_text : cut.text;
    edit["text"_id].placeholder = split ? "左段台词" :
        edit_text ? "修改后的识别文本（导出以此为准）" : "对应台词";
    edit["right"_id].text.clear();
    edit["apply"_id].label = split ? "确认切分" : edit_text ? "保存修改" : "应用";
    requestFrame();
}

void SliceWorkbenchPage::commit_edit() {
    if (!can_edit || draft.row < 0 || draft.row != selected) return;
    auto& controls = root["swSheet"_id]["swControls"_id];
    auto& edit = controls["swEdit"_id];
    if (draft.action == SliceAction::Adjust) {
        const auto first = read_position(controls["swFirst"_id]["ms"_id].text);
        const auto last = read_position(controls["swLast"_id]["ms"_id].text);
        if (!first || !last) { model_->toast("请输入有效的毫秒数"); return; }
        draft.first = *first;
        draft.last = *last;
    }
    draft.text = edit["text"_id].text;
    draft.right_text = edit["right"_id].text;
    Undo before{project.cuts, selected};
    std::string error;
    if (!project.apply(draft, selected, error)) {
        model_->toast(error);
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
