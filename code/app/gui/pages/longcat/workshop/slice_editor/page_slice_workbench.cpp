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
}

SliceWorkbenchPage::SliceWorkbenchPage(DesktopApp& a) : app(&a) {
    const float fs = metrics::fontSize();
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
    controls.spacing = metrics::fontSize() * 0.55f;
    auto& title = controls.at<Id("swTitle")>();
    title.title = "语音切片工作台";
    title.subtitle = "raw/<角色>/（媒体 + 可选同名 txt）→ 分析 → 时间轴编辑 → 生成音色包 / 导出 GSV 清单";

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
    role_row.spacing = metrics::fontSize() * 0.55f;
    role_row.at<Id("swRoleLabel")>().text = "角色";
    role_row.at<Id("swRoleLabel")>().textColor = mk::ColorSlot::TextDisabled;
    auto& role = role_row.at<Id("swRole")>();
    role.name = "";
    role.current = &character_index;
    setStretch(role, 1.0f);
    auto& force = role_row.at<Id("swForceAsr")>();
    force.name = "无文本/强制 ASR";
    force.checked = &force_asr;
    force.onChange = [this](bool value) { force_asr = value; };

    auto& pre_row = controls.at<Id("swPreRow")>();
    pre_row.spacing = fs * 0.55f;
    pre_row.at<Id("swPreLabel")>().text = "预处理";
    pre_row.at<Id("swPreLabel")>().textColor = mk::ColorSlot::TextDisabled;
    auto& uvr_box = pre_row.at<Id("swUvr")>();
    uvr_box.name = "人声分离（UVR）";
    uvr_box.checked = &use_uvr;
    auto& denoise_box = pre_row.at<Id("swDenoise")>();
    denoise_box.name = "降噪（FRCRN）";
    denoise_box.checked = &use_denoise;
    auto& pre_cfg = controls.at<Id("swPreCfgRow")>();
    pre_cfg.spacing = fs * 0.55f;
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
    play_row.spacing = metrics::fontSize() * 0.55f;
    auto& play = play_row.at<Id("swPlay")>();
    play.label = "播放区间";
    play.onClick = [this] { play_selected(kSpeedValues[std::clamp(speed_index, 0, 5)]); };
    auto& stop = play_row.at<Id("swStop")>();
    stop.label = "停止";
    stop.onClick = [this] { preparing_preview = false; preview_job.cancel(); stop_playback(); playing = false; };
    play_row.at<Id("swSpeedLabel")>().text = "倍速";
    play_row.at<Id("swSpeedLabel")>().textColor = mk::ColorSlot::TextDisabled;
    auto& speed = play_row.at<Id("swSpeed")>();
    speed.name = "";
    speed.current = &speed_index;
    speed.items = kSpeedItems;
    speed.count = 6;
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
    lists.spacing = metrics::fontSize() * 0.55f;
    setStretch(lists, 1.8f);
    auto& intervals = lists.at<Id("swIntervals")>();
    intervals.idname = "##swIntervals";
    intervals.border = false;
    intervals.padding = Vec2{metrics::fontSize() * 0.35f, metrics::fontSize() * 0.25f};
    intervals.flags = mk::WinNoScrollbar | mk::WinNoScrollWithMouse;
    intervals.body = [this](const Vec2&) { draw_interval_list(metrics::screenContentRect()); };
    setStretch(intervals, 0.55f);
    auto& texts = lists.at<Id("swTexts")>();
    texts.idname = "##swTexts";
    texts.border = false;
    texts.padding = Vec2{metrics::fontSize() * 0.35f, metrics::fontSize() * 0.25f};
    texts.flags = mk::WinNoScrollbar | mk::WinNoScrollWithMouse;
    texts.body = [this](const Vec2&) { draw_text_list(metrics::screenContentRect()); };
    setStretch(texts, 0.45f);

    auto& footer = controls.at<Id("swFooter")>();
    footer.spacing = metrics::fontSize() * 0.55f;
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
    footer.at<Id("swSaveJson")>().label = "保存切点 JSON";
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
    footer.at<Id("swLoadJson")>().label = "加载切点 JSON";
    footer.at<Id("swLoadJson")>().onClick = [this] {
        dialogs().pick_file([this](const std::string& path) {
            import_cuts(path);
        }, "加载切点 JSON", {{"切点文件", "*.json"}, {"所有文件", "*.*"}});
    };
    footer.at<Id("swAddCut")>().label = "在播放头切分";
    footer.at<Id("swAddCut")>().onClick = [this] {
        if (project.cuts.empty()) return;
        int index = selected;
        if (index < 0 || index >= static_cast<int>(project.cuts.size())) index = 0;
        SliceCut& cut = project.cuts[static_cast<std::size_t>(index)];
        if (playhead <= cut.start + 0.05 || playhead >= cut.end - 0.05) {
            app->toast("播放头不在选中区间内");
            return;
        }
        SliceCut right = cut;
        right.id = cut.id + 1;
        right.start = playhead;
        cut.end = playhead;
        project.cuts.insert(project.cuts.begin() + index + 1, right);
        project.recheck();
        select_cut(index + 1, true);
    };
    footer.at<Id("swDeleteCut")>().label = "删除选中区间";
    footer.at<Id("swDeleteCut")>().onClick = [this] {
        if (selected < 0 || selected >= static_cast<int>(project.cuts.size())) return;
        const auto index = static_cast<std::size_t>(selected);
        if (index > 0) project.cuts[index - 1].end = project.cuts[index].end;
        project.cuts.erase(project.cuts.begin() + static_cast<std::ptrdiff_t>(index));
        project.recheck();
        selected = project.cuts.empty() ? -1 : std::clamp(selected, 0, static_cast<int>(project.cuts.size()) - 1);
        center_text_selection = true;
    };

    auto& status = controls.at<Id("swStatus")>();
}

} // namespace voc::ui
} // extern "C++"
