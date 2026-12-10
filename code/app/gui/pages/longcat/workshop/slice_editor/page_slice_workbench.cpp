#include "app/gui/pages/longcat/workshop/slice_editor/page_slice_workbench.h"

#include "lib/audio/buffer/audio_clip.h"
#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"
#include "lib/workflows/workshop/slicing/slice_analysis.h"
#include "lib/audio/analysis/spectrum.h"
#include "lib/audio/codec/audio_source.h"

#include <gsv/data_tools.h>
#include "lib/audio/codec/wav_io.h"
#include "app/gui/platform/dialog_service.h"
#include "app/gui/theme/theme.h"
#include "app/gui/components/widgets.h"

#include <imgui_mk/ui/wg2/canvas.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <chrono>
#include <filesystem>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace voc::ui {

using namespace Mk::wg2;

namespace {

constexpr double kMinSpan = 0.15;
const char* const kSpeedItems[] = {"0.5×", "0.75×", "1.0×", "1.25×", "1.5×", "2.0×"};
const double kSpeedValues[] = {0.5, 0.75, 1.0, 1.25, 1.5, 2.0};

std::string format_time(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0.0) seconds = 0.0;
    const int total_ms = static_cast<int>(std::llround(seconds * 1000.0));
    const int minutes = total_ms / 60000;
    const int secs = (total_ms / 1000) % 60;
    const int ms = total_ms % 1000;
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%d:%02d.%03d", minutes, secs, ms);
    return buffer;
}

std::string format_seconds(double seconds) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.2fs", seconds);
    return buffer;
}

bool media_extension(const std::string& ext) {
    static const char* kMedia[] = {".mp4", ".wav", ".mkv", ".m4a", ".mp3", ".flac", ".aac", ".wma", ".ogg"};
    for (const char* candidate : kMedia)
        if (ext == candidate) return true;
    return false;
}

std::string utf8_path(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return {text.begin(), text.end()};
}

std::string resolve_denoise_weight(const App& app) {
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

std::string find_media(const std::string& dir) {
    std::string best;
    for (const auto& entry : list_directory(dir)) {
        if (entry.directory) continue;
        if (!media_extension(path_extension(entry.name))) continue;
        if (best.empty() || file_size(entry.path) > file_size(best)) best = entry.path;
    }
    return best;
}

double nearest_nice_step(double span, float width, float fs) {
    const double target = span / std::max(2.0, static_cast<double>(width) / (fs * 5.5f));
    const double candidates[] = {0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0};
    for (const double candidate : candidates)
        if (candidate >= target) return candidate;
    return 600.0;
}

Color32 spectrum_color(float intensity) {
    const float v = std::clamp(intensity, 0.0f, 1.0f);
    const Vec4 dark{.06f, .07f, .12f, 1.0f};
    const Vec4 mid{.24f, .20f, .55f, 1.0f};
    const Vec4 hot{.86f, .45f, .22f, 1.0f};
    Vec4 color;
    if (v < 0.55f) {
        const float t = v / 0.55f;
        color = Vec4{dark.x + (mid.x - dark.x) * t, dark.y + (mid.y - dark.y) * t,
            dark.z + (mid.z - dark.z) * t, 1.0f};
    } else {
        const float t = (v - 0.55f) / 0.45f;
        color = Vec4{mid.x + (hot.x - mid.x) * t, mid.y + (hot.y - mid.y) * t,
            mid.z + (hot.z - mid.z) * t, 1.0f};
    }
    return rgba(color);
}

} // namespace

SliceWorkbenchPage::SliceWorkbenchPage(App& a) : app(&a) {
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
    role_row.at<Id("swRoleLabel")>().textColor = mk::Col::TextDisabled;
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
    pre_row.at<Id("swPreLabel")>().textColor = mk::Col::TextDisabled;
    auto& uvr_box = pre_row.at<Id("swUvr")>();
    uvr_box.name = "人声分离（UVR）";
    uvr_box.checked = &use_uvr;
    auto& denoise_box = pre_row.at<Id("swDenoise")>();
    denoise_box.name = "降噪（FRCRN）";
    denoise_box.checked = &use_denoise;
    auto& pre_cfg = controls.at<Id("swPreCfgRow")>();
    pre_cfg.spacing = fs * 0.55f;
    pre_cfg.at<Id("swUvrPresetLabel")>().text = "UVR 预设";
    pre_cfg.at<Id("swUvrPresetLabel")>().textColor = mk::Col::TextDisabled;
    auto& preset = pre_cfg.at<Id("swUvrPreset")>();
    preset.name = "";
    preset.current = &uvr_preset_index;
    pre_cfg.at<Id("swDeviceLabel")>().text = "设备";
    pre_cfg.at<Id("swDeviceLabel")>().textColor = mk::Col::TextDisabled;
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
    play_row.at<Id("swSpeedLabel")>().textColor = mk::Col::TextDisabled;
    auto& speed = play_row.at<Id("swSpeed")>();
    speed.name = "";
    speed.current = &speed_index;
    speed.items = kSpeedItems;
    speed.count = 6;
    auto& time_label = play_row.at<Id("swTime")>();
    time_label.textColor = mk::Col::TextDisabled;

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

SliceWorkbenchPage::~SliceWorkbenchPage() {
    asr_thread.cancel();
    preprocess_thread.cancel();
    audio_thread.cancel();
}

void SliceWorkbenchPage::rescan_characters() {
    characters.clear();
    if (is_directory(raw_dir)) {
        for (const auto& entry : list_directory(raw_dir))
            if (entry.directory) characters.push_back(entry.name);
    }
    std::sort(characters.begin(), characters.end());
    character_items.clear();
    for (const std::string& name : characters) character_items.push_back(name.c_str());
    if (characters.empty()) character_index = 0;
    else character_index = std::clamp(character_index, 0, static_cast<int>(characters.size()) - 1);
}

void SliceWorkbenchPage::start_analysis() {
    if (app->slice.running || preprocess_running.load() || asr_running.load()) return;
    analysis_mtime_cutoff = std::filesystem::file_time_type::clock::now() - std::chrono::seconds(2);
    draft_cuts.clear();
    draft_done = 0;
    draft_total = 0;
    draft_stage = 0;
    if (!is_directory(raw_dir)) {
        last_error = "原始素材目录不存在";
        return;
    }
    if (characters.empty()) rescan_characters();
    if (characters.empty()) {
        last_error = "目录下没有角色子文件夹";
        return;
    }
    character = characters[static_cast<std::size_t>(std::clamp(character_index, 0, static_cast<int>(characters.size()) - 1))];
    ensure_directory(output_dir);
    processed_media.clear();
    pipeline_raw_dir.clear();
    const std::string role_dir = path_join(raw_dir, character);
    const std::string media_path = find_media(role_dir);
    std::string text_path;
    if (!media_path.empty()) {
        const std::string candidate = path_join(role_dir, path_stem(media_path) + ".txt");
        if (path_exists(candidate)) text_path = candidate;
        if (text_path.empty()) {
            const std::string by_role = path_join(role_dir, character + ".txt");
            if (path_exists(by_role)) text_path = by_role;
        }
    }
    if (use_uvr || use_denoise) {
        start_preprocess(media_path, text_path);
        return;
    }
    if (force_asr || text_path.empty()) {
        if (media_path.empty()) {
            last_error = "该角色目录下没有可解码的媒体文件";
            return;
        }
        if (project.valid() && project.audio.source_path == media_path) start_asr_analysis();
        else begin_audio_load(media_path, 1);
        return;
    }
    app->slice_input = raw_dir;
    app->slice_output = output_dir;
    app->cfg.raw_dir = raw_dir;
    // 完整对齐流水线运行期间也先把音频载入时间轴，流式草稿切点才有显示位置；
    // 最终 import_result 会用处理后的音频再载入一次。
    if (!project.valid() || project.audio.source_path != media_path) begin_audio_load(media_path, 0);
    draft_cuts.clear();
    draft_done = 0;
    draft_total = 0;
    draft_stage = 0;
    was_analyzing = true;
    last_error.clear();
    if (!app->start_slicing()) {
        was_analyzing = false;
        last_error = "切片线程启动失败";
    }
}

void SliceWorkbenchPage::refresh_uvr_presets() {
    const std::string models_dir = app->cfg.gsv_uvr.empty()
        ? path_join(path_join(app->cfg.gsv_root, "out/models"), "uvr")
        : app->cfg.gsv_uvr;
    if (models_dir == scanned_uvr_dir) return;
    scanned_uvr_dir = models_dir;
    uvr_preset_names.clear();
    uvr_preset_ptrs.clear();
    uvr_preset_paths.clear();
    if (!is_directory(models_dir)) return;
    try {
        const auto presets = gsv::train::list_uvr_presets(to_path(models_dir));
        for (const auto& preset : presets) {
            std::string label = preset.name;
            if (label.size() > 28) label = label.substr(0, 27) + "…";
            uvr_preset_names.push_back(std::move(label));
            uvr_preset_paths.push_back(preset.path);
        }
    } catch (const std::exception&) {
        // 模型目录不可读时保持空列表，由 start_preprocess 给出明确错误
    }
    for (const std::string& name : uvr_preset_names) uvr_preset_ptrs.push_back(name.c_str());
    uvr_preset_index = std::clamp(uvr_preset_index, 0, std::max(0, static_cast<int>(uvr_preset_names.size()) - 1));
}

void SliceWorkbenchPage::start_preprocess(const std::string& media, const std::string& text_path) {
    if (preprocess_running.load()) return;
    if (media.empty()) {
        last_error = "该角色目录下没有可解码的媒体文件";
        return;
    }
    if (use_uvr) {
        refresh_uvr_presets();
        if (uvr_preset_paths.empty()) {
            last_error = "UVR 模型目录里没有可用预设，请检查设置里的 GSV UVR 目录";
            return;
        }
    }
    const std::string denoise_weights = denoise_weight;
    if (use_denoise && !path_exists(denoise_weights)) {
        last_error = "降噪模型不存在：" + denoise_weights;
        return;
    }
    preprocess_running.store(true);
    preprocess_done.store(false);
    preprocess_text_path = text_path;
    {
        const std::scoped_lock lock(preprocess_mutex);
        preprocess_phase = "预处理准备中";
        preprocess_error.clear();
    }
    processed_media.clear();
    pipeline_raw_dir.clear();
    const std::string role = character;
    const std::string output_root = output_dir;
    const bool do_uvr = use_uvr;
    const bool do_denoise = use_denoise;
    const std::size_t preset_index = static_cast<std::size_t>(std::clamp(uvr_preset_index, 0,
        std::max(0, static_cast<int>(uvr_preset_paths.size()) - 1)));
    const std::string uvr_weight = uvr_preset_paths.empty() ? std::string() : utf8_path(uvr_preset_paths[preset_index]);
    const std::string uvr_name = uvr_preset_names.empty() ? std::string("UVR") : uvr_preset_names[preset_index];
    const std::string uvr_device_value = app->cfg.uvr_device == 0 ? "cpu" : (app->cfg.uvr_device == 1 ? "cuda" : "auto");
    const std::string denoise_device_value = app->cfg.denoise_device == 0 ? "cpu" : (app->cfg.denoise_device == 1 ? "cuda" : "auto");
    slice_analysis::PreprocessRequest request{media, role, output_root, denoise_weights, do_uvr, do_denoise,
        uvr_weight, uvr_name, uvr_device_value, denoise_device_value, force_asr ? std::string{} : text_path};
    preprocess_thread.submit([this, request = std::move(request)](std::stop_token token) {
        auto set_phase = [this](std::string text) {
            const std::scoped_lock lock(preprocess_mutex);
            preprocess_phase = std::move(text);
        };
        auto fail = [this, &set_phase](std::string message) {
            {
                const std::scoped_lock lock(preprocess_mutex);
                preprocess_error = std::move(message);
            }
            set_phase("预处理失败");
            preprocess_done.store(true);
            preprocess_running.store(false);
        };
        try {
            auto final_path = slice_analysis::preprocess(request, token, set_phase);
            {
                const std::scoped_lock lock(preprocess_mutex);
                processed_media = final_path;
                preprocess_phase = "预处理完成";
            }
            preprocess_done.store(true);
            preprocess_running.store(false);
        } catch (const std::exception& error) {
            fail(std::string("预处理失败：") + error.what());
        }
    });
}

void SliceWorkbenchPage::poll_preprocess() {
    if (!preprocess_done.load()) return;
    preprocess_done.store(false);
    std::string error;
    {
        const std::scoped_lock lock(preprocess_mutex);
        error = preprocess_error;
    }
    if (!error.empty()) {
        last_error = error;
        was_analyzing = false;
        return;
    }
    if (processed_media.empty()) {
        last_error = "预处理结果为空";
        return;
    }
    // 不阻塞 UI：波形/频谱后台载入；有文本时同时启动对齐流水线
    if (!preprocess_text_path.empty() && !force_asr) begin_audio_load(processed_media, 0);
    else begin_audio_load(processed_media, 1);
    if (!preprocess_text_path.empty() && !force_asr) {
        const auto raw_root = path_join(path_parent(processed_media), "raw");
        pipeline_raw_dir = raw_root;
        app->slice_input = raw_root;
        app->slice_output = output_dir;
        draft_cuts.clear();
        draft_done = 0;
        draft_total = 0;
        draft_stage = 0;
        was_analyzing = true;
        if (!app->start_slicing()) {
            was_analyzing = false;
            last_error = "预处理后切片线程启动失败";
        }
        return;
    }
    start_asr_analysis();
}

void SliceWorkbenchPage::start_asr_analysis() {
    if (asr_running.load()) return;
    draft_cuts.clear();
    draft_done = 0;
    draft_total = 0;
    draft_stage = 0;
    if (!project.valid()) {
        last_error = "没有可识别的音频";
        return;
    }
    if (app->cfg.whisper_model.empty() || !path_exists(app->cfg.whisper_model)) {
        last_error = "未配置可用的 Whisper 模型，无法对无文本音频做 ASR";
        return;
    }
    asr_running.store(true);
    asr_done.store(false);
    {
        const std::scoped_lock lock(asr_mutex);
        asr_phase = "ASR 识别中（加载模型）";
        asr_error.clear();
    }
    asr_thread.submit([this, pcm = project.pcm, model = app->cfg.whisper_model,
        use_gpu = app->cfg.asr_gpu](std::stop_token token) {
        const auto phase = [this](std::string text) {
            const std::scoped_lock lock(asr_mutex);
            asr_phase = std::move(text);
        };
        try {
            auto cuts = slice_analysis::transcribe(*pcm, model, use_gpu, token, phase);
            const std::scoped_lock lock(asr_mutex);
            asr_cuts = std::move(cuts);
            asr_phase = "ASR 完成";
        } catch (const std::exception& error) {
            const std::scoped_lock lock(asr_mutex);
            asr_error = error.what();
            asr_phase = "识别失败";
        }
        asr_done.store(true);
        asr_running.store(false);
    });
}

void SliceWorkbenchPage::poll_asr() {
    if (!asr_running.load() && !asr_done.load()) return;
    if (asr_done.load() && !asr_running.load()) {
        asr_done.store(false);
        std::vector<SliceCut> cuts;
        std::string error;
        {
            const std::scoped_lock lock(asr_mutex);
            cuts = asr_cuts;
            error = asr_error;
            asr_cuts.clear();
        }
        if (!error.empty()) {
            last_error = error;
            was_analyzing = false;
            return;
        }
        project.cuts = std::move(cuts);
        project.recheck();
        last_analysis_summary = std::format("分析完成 · {} 个切片", project.cuts.size());
        selected = project.cuts.empty() ? -1 : 0;
        center_text_selection = true;
        was_analyzing = false;
    }
}

void SliceWorkbenchPage::begin_audio_load(const std::string& media_path, int pending_action) {
    if (media_path.empty()) {
        last_error = "没有可解码的媒体文件";
        return;
    }
    if (audio_loading.load()) {
        // 当前音频还在后台解码：只记下最新请求，完成后自动接上，绝不 join/同步解码阻塞 UI。
        audio_next_path = media_path;
        audio_next_action = pending_action;
        return;
    }
    audio_next_path.clear();
    audio_loading.store(true);
    audio_ready.store(false);
    audio_failed.store(false);
    audio_path_pending = media_path;
    audio_pending_action = pending_action;
    {
        const std::scoped_lock lock(audio_mutex);
        audio_error.clear();
        loaded_pcm.reset();
        loaded_peaks.clear();
        loaded_spectrum.clear();
        loaded_spectrum_columns = 0;
    }
    audio_thread.submit([this, media_path](std::stop_token stop) {
        auto fail = [this](std::string message) {
            {
                const std::scoped_lock lock(audio_mutex);
                audio_error = std::move(message);
            }
            audio_failed.store(true);
            audio_loading.store(false);
        };
        try {
            vocsp::AudioBuffer buffer = vocsp::decode_audio(media_path, SliceProject::kEditRate);
            if (buffer.empty()) {
                fail("无法解码音频：" + media_path);
                return;
            }
            if (stop.stop_requested()) { fail("已取消载入"); return; }
            std::vector<float> peaks;
            peaks = voc::compute_peaks(buffer.mono, 3000).values;
            std::vector<float> spectrum_data;
            int columns = 0;
            audio::build_spectrum(buffer.mono, SliceProject::kEditRate, spectrum_data, columns, 12, stop);
            if (stop.stop_requested()) { fail("已取消载入"); return; }
            WavInfo info;
            const bool has_info = wav_info(media_path, info);
            auto pcm = SliceSamples::analyze(std::move(buffer.mono));
            {
                const std::scoped_lock lock(audio_mutex);
                loaded_pcm = std::move(pcm);
                loaded_peaks = std::move(peaks);
                loaded_spectrum = std::move(spectrum_data);
                loaded_spectrum_columns = columns;
                loaded_spectrum_bands = 12;
                if (has_info) {
                    loaded_info.source_sample_rate = info.sample_rate;
                    loaded_info.source_channels = info.channels;
                    loaded_info.source_bits = info.bits;
                    loaded_info.source_seconds = info.seconds;
                } else {
                    loaded_info.source_sample_rate = SliceProject::kEditRate;
                    loaded_info.source_channels = 1;
                    loaded_info.source_bits = 16;
                    loaded_info.source_seconds = static_cast<double>(loaded_pcm->mono.size()) / SliceProject::kEditRate;
                }
            }
            audio_ready.store(true);
            audio_loading.store(false);
        } catch (const std::exception& e) {
            fail(std::string("载入音频失败：") + e.what());
        }
    });
}

void SliceWorkbenchPage::start_pending_audio_load() {
    if (audio_loading.load()) return;
    if (audio_next_reset_project) {
        audio_next_reset_project = false;
        reset_loaded_audio_state();
    }
    if (audio_next_path.empty()) return;
    const std::string next = std::move(audio_next_path);
    const int action = audio_next_action;
    audio_next_path.clear();
    audio_next_action = 0;
    begin_audio_load(next, action);
}

void SliceWorkbenchPage::poll_audio_load() {
    if (audio_failed.load()) {
        audio_failed.store(false);
        {
            const std::scoped_lock lock(audio_mutex);
            last_error = audio_error;
        }
        start_pending_audio_load();
        return;
    }
    if (!audio_ready.load()) return;
    audio_ready.store(false);
    std::shared_ptr<const SliceSamples> pcm;
    std::vector<float> peaks;
    std::vector<float> spectrum_data;
    int columns = 0;
    int bands = 12;
    {
        const std::scoped_lock lock(audio_mutex);
        pcm = std::move(loaded_pcm);
        project.audio = loaded_info;
        peaks = std::move(loaded_peaks);
        spectrum_data = std::move(loaded_spectrum);
        columns = loaded_spectrum_columns;
        bands = loaded_spectrum_bands;
    }
    if (!pcm || pcm->mono.empty()) {
        last_error = "音频解码结果为空";
        return;
    }
    project.pcm = std::move(pcm);
    peak_values = std::move(peaks);
    spectrum = std::move(spectrum_data);
    spectrum_columns = columns;
    spectrum_bands = bands;
    project.audio.source_path = audio_path_pending;
    project.character = character;
    project.raw_dir = raw_dir;
    view_start = 0.0;
    view_span = std::max(kMinSpan, project.duration());
    playhead = 0.0;
    last_error.clear();
    if (audio_pending_action == 1 && audio_next_path.empty() && !audio_next_reset_project) {
        audio_pending_action = 0;
        start_asr_analysis();
    }
    start_pending_audio_load();
}

void SliceWorkbenchPage::import_cuts(const std::string& path) {
    if (path.empty() || audio_loading || asr_running || preprocess_running || app->slice.running) return;
    importing = true;
    import_job.submit([path](std::stop_token) {
        SliceProject imported;
        std::string error;
        if (!imported.load_json(path, error)) throw std::runtime_error("加载切点失败：" + error);
        return imported;
    });
}

void SliceWorkbenchPage::reset_loaded_audio_state() {
    importing = false;
    import_job.cancel();
    preparing_preview = false;
    preview_job.cancel();
    project = SliceProject{};
    peak_values.clear();
    spectrum.clear();
    spectrum_columns = 0;
    spectrum_bands = 12;
    draft_cuts.clear();
    draft_done = 0;
    draft_total = 0;
    draft_stage = 0;
    selected = -1;
    playhead = 0.0;
    view_start = 0.0;
    view_span = kMinSpan;
    last_analysis_summary.clear();
    last_error.clear();
}

void SliceWorkbenchPage::clear_loaded_audio() {
    if (audio_loading.load()) {
        // 旧音频还在后台解码：等它结束后再清，不能从 UI 线程并发改 project。
        audio_next_reset_project = true;
        audio_next_path.clear();
        audio_next_action = 0;
        return;
    }
    reset_loaded_audio_state();
}

void SliceWorkbenchPage::load_role_audio() {
    if (character.empty() && !characters.empty())
        character = characters[static_cast<std::size_t>(std::clamp(character_index, 0, static_cast<int>(characters.size()) - 1))];
    if (character.empty()) return;
    const std::string media = processed_media.empty() ? find_media(path_join(raw_dir, character)) : processed_media;
    if (media.empty()) {
        last_error = "该角色目录下没有可解码的媒体文件";
        return;
    }
    // 换目录时清旧工程，解码/峰值/频谱全部交给后台线程，UI 不再同步 load_audio。
    // 当前若仍在解码，不能直接改 project（后台线程会写 project.audio），等当前任务结束后再清。
    if (!audio_loading.load()) {
        project = SliceProject{};
        peak_values.clear();
        spectrum.clear();
        spectrum_columns = 0;
        spectrum_bands = 12;
        draft_cuts.clear();
        draft_done = 0;
        draft_total = 0;
        draft_stage = 0;
        selected = -1;
        playhead = 0.0;
        view_start = 0.0;
        view_span = kMinSpan;
        last_error.clear();
        last_analysis_summary.clear();
    } else {
        audio_next_reset_project = true;
    }
    begin_audio_load(media, 0);
}

void SliceWorkbenchPage::import_result() {
    draft_cuts.clear();
    draft_done = 0;
    draft_total = 0;
    draft_stage = 0;
    if (character.empty() && !characters.empty())
        character = characters[static_cast<std::size_t>(std::clamp(character_index, 0, static_cast<int>(characters.size()) - 1))];
    if (character.empty()) return;
    std::string error;
    if (!project.import_slice_output(output_dir, character, error, analysis_mtime_cutoff)) {
        last_error = error;
        return;
    }
    project.recheck();
    last_analysis_summary = std::format("分析完成 · {} 个切片", project.cuts.size());
    const std::string media = processed_media.empty() ? find_media(path_join(raw_dir, character)) : processed_media;
    if (!media.empty()) begin_audio_load(media, 0);
    selected = project.cuts.empty() ? -1 : 0;
    center_text_selection = true;
    last_error.clear();
}

void SliceWorkbenchPage::select_cut(int index, bool center_texts) {
    if (project.cuts.empty()) {
        selected = -1;
        return;
    }
    selected = std::clamp(index, 0, static_cast<int>(project.cuts.size()) - 1);
    if (center_texts) center_text_selection = true;
}

void SliceWorkbenchPage::ensure_text_centered() {
    if (selected < 0 || !center_text_selection) return;
    center_text_selection = false;
    const float fs = metrics::fontSize();
    const float row_h = fs * 2.0f;
    const float visible_h = std::max(row_h, metrics::screenContentRect().h);
    text_scroll = static_cast<float>(selected) * row_h - (visible_h - row_h) * 0.5f;
    text_scroll = std::max(0.0f, text_scroll);
}

void SliceWorkbenchPage::leave_preview() {
    if (!preparing_preview) return;
    preparing_preview = false;
    preview_job.cancel();
}

void SliceWorkbenchPage::play_selected(double speed) {
    if (!project.valid()) return;
    stop_playback();
    double start = playhead;
    double end = project.duration();
    if (selected >= 0 && selected < static_cast<int>(project.cuts.size())) {
        const SliceCut& cut = project.cuts[static_cast<std::size_t>(selected)];
        start = (playhead > cut.start + 0.02 && playhead < cut.end - 0.02) ? playhead : cut.start;
        end = cut.end;
    }
    start = std::clamp(start, 0.0, project.duration());
    end = std::clamp(end, start, project.duration());
    if (end - start < 0.05) return;
    const std::size_t begin = static_cast<std::size_t>(start * SliceProject::kEditRate);
    const std::size_t finish = static_cast<std::size_t>(end * SliceProject::kEditRate);
    preparing_preview = true;
    preview_job.submit([pcm = project.pcm, start, end, begin, finish, speed](std::stop_token stop) {
        SlicePreview result;
        result.start = start;
        result.end = end;
        const auto clip = std::span{pcm->mono}.subspan(begin, finish - begin);
        result.file = audio::render_preview(clip, SliceProject::kEditRate, speed, stop, result.seconds);
        return result;
    });
}

void SliceWorkbenchPage::draw(const Rect& rect) {
    if (!app) return;
    const float fs = metrics::fontSize();
    App& a = *app;
    if (auto result = export_job.poll()) {
        exporting = false;
        if (result->first) {
            const auto& [refresh_voices, message] = *result->first;
            if (refresh_voices) a.rescan_library();
            a.toast(message);
        } else a.toast("导出失败，请检查目录和磁盘空间");
    }
    if (auto result = preview_job.poll(); result && preparing_preview) {
        preparing_preview = false;
        if (auto& value = result->first; value && value->file &&
            start_playback(value->file->path, static_cast<float>(value->seconds))) {
            playing_file = std::move(value->file);
            playing = true;
            play_start = playhead = value->start;
            play_duration = value->end - value->start;
        } else last_error = "无法播放预览音频";
    }

    // 流式展示：接收分析线程已完成的区间，先画草稿；最终结果仍由 import_result 覆盖。
    if (!a.slice.partial_cuts.empty()) {
        for (const vocsp::PartialCut& partial : a.slice.partial_cuts) {
            if (partial.stage != 0 && partial.stage != draft_stage) {
                draft_cuts.clear();
                draft_stage = partial.stage;
                draft_done = 0;
                draft_total = 0;
            }
            SliceCut cut;
            cut.start = partial.start;
            cut.end = partial.end;
            cut.text = partial.text;
            cut.language = "zh";
            cut.confidence = 0.8;
            draft_cuts.push_back(std::move(cut));
            draft_done = partial.done;
            draft_total = partial.total;
        }
        a.slice.partial_cuts.clear();
        if (draft_cuts.size() > 4000) draft_cuts.erase(draft_cuts.begin(), draft_cuts.begin() + 1000);
        requestFrame();
    }

    root.height = rect.h;
    auto& sheet = root.at<Id("swSheet")>();
    sheet.minimum_height = fs * (use_uvr || use_denoise ? 40.f : 35.f);
    auto& card = sheet.card;
    style_card(card, fs);
    auto& controls = card.child;
    controls.marginX = controls.marginY = 0.f;
    controls.spacing = fs * .38f;
    sizeOf(controls.at<Id("swTimeline")>()).minHEm = 5.5f;
    sizeOf(controls.at<Id("swLists")>()).minHEm = 4.3f;

    if (!json_loaded) {
        json_loaded = true;
        if (const char* path = std::getenv("VOC_SLICE_WORKBENCH_JSON")) import_cuts(path);
    }
    if (auto update = import_job.poll()) {
        importing = false;
        if (update->first) {
            reset_loaded_audio_state();
            project = std::move(*update->first);
            if (project.character.empty()) project.character = character;
            character = project.character;
            selected = project.cuts.empty() ? -1 : 0;
            if (!project.audio.source_path.empty()) begin_audio_load(project.audio.source_path);
            app->toast("已加载切点文件");
        } else {
            try { std::rethrow_exception(update->second); }
            catch (const std::exception& error) { app->toast(error.what()); }
        }
    }

    // 角色列表
    if (raw_dir != scanned_raw) {
        scanned_raw = raw_dir;
        rescan_characters();
    }
    auto& role_row = controls.at<Id("swRoleRow")>();
    auto& role = role_row.at<Id("swRole")>();
    role.items = character_items.empty() ? nullptr : character_items.data();
    role.count = static_cast<int>(character_items.size());
    role.current = &character_index;
    if (!characters.empty()) character_index = std::clamp(character_index, 0, static_cast<int>(characters.size()) - 1);
    const std::string previous_character = character;
    if (!characters.empty() && (character.empty() || character != characters[static_cast<std::size_t>(character_index)]))
        character = characters[static_cast<std::size_t>(character_index)];

    refresh_uvr_presets();
    auto& pre_cfg = controls.at<Id("swPreCfgRow")>();
    auto& uvr_combo = pre_cfg.at<Id("swUvrPreset")>();
    uvr_combo.items = uvr_preset_ptrs.empty() ? nullptr : uvr_preset_ptrs.data();
    uvr_combo.count = static_cast<int>(uvr_preset_ptrs.size());
    uvr_combo.current = &uvr_preset_index;
    if (!uvr_preset_names.empty())
        uvr_preset_index = std::clamp(uvr_preset_index, 0, static_cast<int>(uvr_preset_names.size()) - 1);
    auto& raw = controls.at<Id("swRaw")>();
    raw.valueFn = [this] { return raw_dir.empty() ? std::string("（未设置）") : raw_dir; };
    auto& output = controls.at<Id("swOutput")>();
    output.valueFn = [this] { return output_dir.empty() ? std::string("（未设置）") : output_dir; };

    // 角色切换不自动解码大文件；点「分析」或加载工程时再加载音频
    (void)previous_character;

    poll_audio_load();
    poll_preprocess();
    poll_asr();
    // 分析结束后不再保留任何流式草稿；即使 partial 队列有迟到消息，也不能继续画草稿
    //（否则最终切点和草稿会同时显示，出现“切点8个、时间轴还有额外文本”）。
    if (!a.slice.running && !asr_running.load() && !was_analyzing) {
        draft_cuts.clear();
        draft_done = 0;
        draft_total = 0;
        draft_stage = 0;
    }
    // 分析完成 → 自动导入切片
    if (was_analyzing && !a.slice.running && !asr_running.load()) {
        was_analyzing = false;
        if (a.slice.failed > 0 && a.slice.voices == 0) {
            last_error = "切片分析失败，见运行日志";
            draft_cuts.clear();
            draft_done = 0;
            draft_total = 0;
        } else {
            import_result();
        }
    }

    // 播放进度
    if (playing) {
        if (!playback_active()) {
            playing = false;
            playhead = play_start + play_duration;
        } else {
            const float progress = std::clamp(playback_progress(), 0.0f, 1.0f);
            playhead = play_start + play_duration * static_cast<double>(progress);
            requestFrame();
        }
    }

    // 时间轴/列表高度
    setVisible(controls.at<Id("swPreCfgRow")>(), use_uvr);
    setVisible(controls.at<Id("swDenoiseWeight")>(), use_denoise);
    setVisible(controls.at<Id("swPreCfgRow")>().at<Id("swDeviceLabel")>(), false);
    setVisible(controls.at<Id("swPreCfgRow")>().at<Id("swDevice")>(), false);
    sizeOf(controls.at<Id("swPreRow")>().at<Id("swUvr")>()).fixedW = fs * 12.0f;
    sizeOf(controls.at<Id("swPreRow")>().at<Id("swDenoise")>()).fixedW = fs * 12.0f;
    sizeOf(controls.at<Id("swPreCfgRow")>().at<Id("swUvrPreset")>()).fixedW = fs * 22.0f;
    sizeOf(controls.at<Id("swPreCfgRow")>().at<Id("swDevice")>()).fixedW = fs * 6.0f;

    // 按钮状态
    auto& analyze = role_row.at<Id("swAnalyze")>();
    setEnabled(analyze, !importing && !a.slice.running && !asr_running.load() && !preprocess_running.load() && !audio_loading.load());
    setEnabled(role, !importing && !a.slice.running && !asr_running.load() && !preprocess_running.load());
    auto& cancel = role_row.at<Id("swCancel")>();
    setEnabled(cancel, a.slice.running || asr_running.load() || preprocess_running.load() || audio_loading.load());
    auto& play = controls.at<Id("swPlayRow")>().at<Id("swPlay")>();
    setEnabled(play, project.valid());
    play.label = preparing_preview ? "准备试听…" : playing ? "重新播放" : "播放区间";
    auto& stop = controls.at<Id("swPlayRow")>().at<Id("swStop")>();
    setEnabled(stop, playing || preparing_preview);
    auto& time = controls.at<Id("swPlayRow")>().at<Id("swTime")>();
    time.text = "播放头 " + format_time(playhead) + " / " + format_time(project.duration()) +
        (project.valid() ? "" : " · 未加载音频");

    // 状态文本
    auto& status = controls.at<Id("swStatus")>();
    std::string line;
    if (preprocess_running.load()) {
        const std::scoped_lock lock(preprocess_mutex);
        line = preprocess_phase;
    } else if (asr_running.load()) {
        const std::scoped_lock lock(asr_mutex);
        line = asr_phase;
    } else if (a.slice.running) {
        line = std::string("分析中 · ") + a.slice.phase;
        if (draft_stage == 1 && !draft_cuts.empty())
            line += std::format(" · 草稿 {} 段", draft_cuts.size());
        else if (a.slice.total > 0)
            line += std::format(" · {}/{}", a.slice.done, a.slice.total);
    } else if (exporting) {
        line = "正在导出切片…";
    } else if (audio_loading.load()) {
        line = "载入音频 / 生成频谱中…";
    } else if (!last_error.empty()) {
        line = "错误：" + last_error;
    } else if (!project.valid()) {
        line = "选择 raw/<角色>/ 目录后点「分析」；也可加载已有切点 JSON。";
    } else if (!last_analysis_summary.empty()) {
        line = last_analysis_summary;
    } else {
        std::size_t issue_count = 0;
        for (const SliceCut& cut : project.cuts) issue_count += cut.issues.size();
        line = std::format("音源 {} · 源 {} Hz/{} ch/{} bit · 编辑 24 kHz · 时长 {} · 切点 {} · 问题 {}",
            project.audio.source_path.empty() ? "（未知）" : path_filename(project.audio.source_path),
            project.audio.source_sample_rate, project.audio.source_channels, project.audio.source_bits,
            format_time(project.duration()), project.cuts.size(), issue_count);
    }
    status.text = line;

    a.slice_workbench_status = line;
    a.slice_workbench_busy = preprocess_running.load() || asr_running.load() || a.slice.running || audio_loading.load();
    a.slice_workbench_progress = a.slice.running && a.slice.total > 0 ? a.slice.progress() : -1.0f;
    a.slice_workbench_level = !last_error.empty() ? 3 : (a.slice_workbench_busy ? 0 : (project.valid() && !project.cuts.empty() ? 1 : 2));

    setEnabled(controls.at<Id("swFooter")>().at<Id("swExportLongcat")>(), !exporting && (project.valid() && !project.cuts.empty()));
    setEnabled(controls.at<Id("swFooter")>().at<Id("swExportGsv")>(), !exporting && (project.valid() && !project.cuts.empty()));
    setEnabled(controls.at<Id("swFooter")>().at<Id("swSaveJson")>(), !exporting && (project.valid() || !project.cuts.empty()));
    setEnabled(controls.at<Id("swFooter")>().at<Id("swAddCut")>(), selected >= 0);
    setEnabled(controls.at<Id("swFooter")>().at<Id("swLoadJson")>(),
        !audio_loading && !asr_running && !preprocess_running && !a.slice.running);
    setEnabled(controls.at<Id("swFooter")>().at<Id("swDeleteCut")>(), selected >= 0);

    if (preprocess_running.load() || asr_running.load() || a.slice.running || audio_loading.load()) requestFrame();
    if (!autorun_started && std::getenv("VOC_SLICE_WORKBENCH_AUTORUN") != nullptr) {
        autorun_started = true;
        start_analysis();
    }
    if (!import_test_done && std::getenv("VOC_SLICE_WORKBENCH_IMPORT_SLICES") != nullptr) {
        import_test_done = true;
        import_result();
    }
    if (!voice_test_done) {
        if (const char* voices_dir = std::getenv("VOC_SLICE_WORKBENCH_VOICES_DIR"); voices_dir && *voices_dir && project.valid() && !project.cuts.empty()) {
            voice_test_done = true;
            int written = 0;
            std::string error;
            project.export_voice_pack(voices_dir, character, written, error);
        }
    }
    if (!export_test_done && project.valid() && !project.cuts.empty()) {
        if (const char* dir = std::getenv("VOC_SLICE_WORKBENCH_EXPORT_DIR"); dir && *dir) {
            export_test_done = true;
            std::string error;
            const std::string root_dir = dir;
            project.export_longcat(path_join(root_dir, "longcat"), character, error);
            project.export_gsv(path_join(root_dir, "gsv"), character, "zh", error);
            project.save_json(path_join(root_dir, "cuts.json"), error);
        }
    }
    layout(root, rect);
}

void SliceWorkbenchPage::draw_timeline(const Rect& area) {
    Canvas dl = Canvas::window();
    const Palette& p = pal();
    const float fs = metrics::fontSize();
    const double duration = project.duration();
    if (!project.valid() || duration <= 0.0) {
        dl.rectFilled(area, rgba(p.card_alt), fs * 0.5f);
        dl.text(Vec2{area.x + fs, area.y + fs}, "尚未加载音频 / 切点", rgba(p.text_dim), fs);
        return;
    }
    if (view_span <= 0.0) view_span = duration;
    view_span = std::clamp(view_span, kMinSpan, std::max(kMinSpan, duration));
    view_start = std::clamp(view_start, 0.0, std::max(0.0, duration - view_span));

    const float ruler_h = fs * 1.55f;
    const float bar_h = fs * 0.55f;
    const Rect body{area.x, area.y + ruler_h, area.w, std::max(0.0f, area.h - ruler_h - bar_h)};
    const Rect scrollbar{area.x, area.y + area.h - bar_h, area.w, bar_h};
    dl.rectFilled(area, rgba(p.card_alt), fs * 0.35f);
    dl.rectFilled(body, rgba(Vec4{0.035f, 0.04f, 0.06f, 1.0f}), 0.0f);

    const auto time_to_x = [&](double t) { return body.x + static_cast<float>((t - view_start) / view_span) * body.w; };
    const auto x_to_time = [&](float x) { return view_start + static_cast<double>((x - body.x) / std::max(1.0f, body.w)) * view_span; };

    // 标尺与竖向网格
    const double step = nearest_nice_step(view_span, area.w, fs);
    const double first = std::ceil(view_start / step) * step;
    for (double t = first; t <= view_start + view_span + 1e-6; t += step) {
        const float x = time_to_x(t);
        dl.line(Vec2{x, area.y}, Vec2{x, body.y}, rgba(p.border, 1.2f), 1.0f);
        dl.line(Vec2{x, body.y}, Vec2{x, body.y + body.h}, rgba(p.border, 0.35f), 1.0f);
        const std::string label = format_seconds(t);
        dl.text(Vec2{x + fs * 0.15f, area.y + fs * 0.20f}, label, rgba(p.text_dim), fs * 0.72f);
    }

    // 区间文本带：文本画在 [cut.start, cut.end] 内，居中裁剪到区间宽度
    const float lane_h = std::min(fs * 1.35f, body.h * 0.22f);
    const Rect label_lane{body.x, body.y, body.w, lane_h};
    dl.rectFilled(label_lane, rgba(p.card_alt, 0.30f), 0.0f);

    // 频谱（列 × 频带）+ 底部波形
    const float wave_h = body.h * 0.18f;
    const Rect spec{body.x, body.y + lane_h, body.w, std::max(fs, body.h - wave_h - lane_h)};
    if (spectrum_columns > 0 && !spectrum.empty()) {
        const int draw_bands = 10;
        const int width = std::max(1, static_cast<int>(body.w));
        for (int px = 0; px < width; ++px) {
            const float x = body.x + static_cast<float>(px);
            const double t = x_to_time(x);
            if (t < 0.0 || t > duration) continue;
            const int col = std::clamp(static_cast<int>(t / duration * spectrum_columns), 0, spectrum_columns - 1);
            const float band_h = spec.h / draw_bands;
            for (int b = 0; b < draw_bands; ++b) {
                const int src = std::clamp(b * spectrum_bands / draw_bands, 0, spectrum_bands - 1);
                const float value = spectrum[static_cast<std::size_t>(col) * static_cast<std::size_t>(spectrum_bands) +
                    static_cast<std::size_t>(src)];
                if (value <= 0.02f) continue;
                const float y0 = spec.y + spec.h - band_h * static_cast<float>(b + 1);
                dl.rectFilled(Vec2{x, y0}, Vec2{x + 1.0f, y0 + band_h + 0.5f}, spectrum_color(value));
            }
        }
    }
    const std::size_t buckets = peak_values.size();
    const Rect wave{body.x, body.y + body.h - wave_h, body.w, wave_h};
    const float mid = wave.y + wave.h * 0.5f;
    const float amp = wave.h * 0.42f;
    dl.line(Vec2{wave.x, mid}, Vec2{wave.x + wave.w, mid}, rgba(p.border, 0.35f), 1.0f);
    const int columns = std::max(1, static_cast<int>(wave.w));
    for (int i = 0; i < columns; ++i) {
        const float x = wave.x + static_cast<float>(i);
        const double t = x_to_time(x);
        if (t < 0.0 || t > duration) continue;
        const std::size_t index = std::min(buckets - 1, static_cast<std::size_t>(t / duration * static_cast<double>(buckets)));
        const float value = peak_values[index];
        dl.line(Vec2{x, mid - value * amp}, Vec2{x, mid + value * amp}, rgba(p.accent, 0.85f), 1.0f);
    }

    // 区间文本：按区间宽度居中，不用切点作为文本锚点
    const auto draw_interval_texts = [&](const std::vector<SliceCut>& cuts, bool draft) {
        if (cuts.empty() || lane_h <= fs * 0.5f) return;
        const float label_size = fs * 0.68f;
        for (int i = 0; i < static_cast<int>(cuts.size()); ++i) {
            const SliceCut& cut = cuts[static_cast<std::size_t>(i)];
            if (cut.text.empty()) continue;
            const float x0 = std::clamp(time_to_x(cut.start), body.x, body.x + body.w);
            const float x1 = std::clamp(time_to_x(cut.end), body.x, body.x + body.w);
            const float inner = x1 - x0 - fs * 0.30f;
            if (inner < fs * 2.0f) continue;
            const bool active = !draft && selected == i;
            const Rect lane{x0 + fs * 0.15f, body.y + fs * 0.10f, inner, lane_h - fs * 0.20f};
            if (active) dl.rectFilled(lane, rgba(p.accent_soft, 0.65f), fs * 0.22f);
            else if (draft) dl.rectFilled(lane, rgba(p.warning, 0.10f), fs * 0.22f);
            const std::string shown = detail::ellipsize(cut.text, lane.w);
            const float tw = metrics::textSizeAt(label_size, shown).x;
            const float tx = lane.x + std::max(0.0f, (lane.w - tw) * 0.5f);
            const float ty = lane.y + (lane.h - label_size) * 0.5f;
            dl.pushClip(lane);
            dl.text(Vec2{tx, ty}, shown, rgba(active ? p.accent : (draft ? p.text_dim : p.text_muted)), label_size);
            dl.popClip();
        }
    };
    draw_interval_texts(project.cuts, false);
    draw_interval_texts(draft_cuts, true);

    // 切点
    int hover_cut = -1;
    bool hover_start = true;
    const Vec2 mouse = metrics::mousePos();
    const bool in_area = mouse.x >= area.x && mouse.x <= area.x + area.w && mouse.y >= area.y && mouse.y <= area.y + area.h;
    float nearest = fs * 0.5f;
    for (int i = 0; i < static_cast<int>(project.cuts.size()); ++i) {
        const SliceCut& cut = project.cuts[static_cast<std::size_t>(i)];
        for (const bool is_start : {true, false}) {
            const double t = is_start ? cut.start : cut.end;
            const float x = time_to_x(t);
            if (x < body.x - 2.0f || x > body.x + body.w + 2.0f) continue;
            const float distance = in_area ? std::abs(mouse.x - x) : 1e9f;
            const bool selected_edge = selected == i;
            const bool has_error = std::any_of(cut.issues.begin(), cut.issues.end(), [](const SliceIssue& issue) { return issue.severity >= 2; });
            const bool has_warning = !cut.issues.empty();
            Color32 color = selected_edge ? rgba(p.accent) : (has_error ? rgba(p.danger) : (has_warning ? rgba(p.warning) : rgba(p.text_muted)));
            // 切点竖线只画到频谱上沿，不穿进频谱/波形区域。
            dl.line(Vec2{x, area.y + ruler_h * 0.25f}, Vec2{x, body.y + lane_h}, color, selected_edge ? 2.2f : 1.2f);
            if (distance < nearest) {
                nearest = distance;
                hover_cut = i;
                hover_start = is_start;
            }
        }
    }

    // 播放头
    {
        const float x = time_to_x(playhead);
        if (x >= body.x && x <= body.x + body.w) {
            dl.line(Vec2{x, area.y}, Vec2{x, body.y + body.h}, rgba(p.success), 1.4f);
            dl.circleFilled(Vec2{x, area.y + ruler_h * 0.5f}, fs * 0.22f, rgba(p.success), 10);
        }
    }

    // 横向滚动条：放大后可拖动查看整个时间轴
    if (body.w > 1.0f) {
        dl.rectFilled(scrollbar, rgba(p.hover, 0.55f), bar_h * 0.45f);
        const float thumb_w = std::clamp(scrollbar.w * static_cast<float>(view_span / duration), fs * 1.2f, scrollbar.w);
        const float travel = std::max(0.0f, scrollbar.w - thumb_w);
        const float start_ratio = duration > 0.0 ? static_cast<float>(view_start / duration) : 0.0f;
        const float thumb_x = scrollbar.x + travel * std::clamp(start_ratio / std::max(1e-6f, 1.0f - static_cast<float>(view_span / duration)), 0.0f, 1.0f);
        const Rect thumb{thumb_x, scrollbar.y + bar_h * 0.12f, thumb_w, bar_h * 0.76f};
        dl.rectFilled(thumb, rgba(p.accent, 0.75f), bar_h * 0.38f);
        const bool in_scrollbar = mouse.x >= scrollbar.x && mouse.x <= scrollbar.x + scrollbar.w &&
            mouse.y >= scrollbar.y && mouse.y <= scrollbar.y + scrollbar.h;
        if (in_scrollbar && metrics::mouseClicked(0)) {
            timeline_panning = true;
            timeline_sb_drag = true;
            timeline_pan_x = mouse.x;
        }
        if (timeline_panning && timeline_sb_drag && metrics::mouseDown(0)) {
            const double ratio = static_cast<double>((mouse.x - scrollbar.x) / std::max(1.0f, scrollbar.w));
            view_start = std::clamp(ratio * duration - view_span * 0.5, 0.0, std::max(0.0, duration - view_span));
            requestFrame();
        }
    }

    // 鼠标：缩放、拖动切点、平移、点击 seek
    const float wheel = metrics::mouseWheel();
    if (in_area && wheel != 0.0f) {
        const double anchor = x_to_time(mouse.x);
        const double factor = wheel > 0.0f ? 0.82 : 1.22;
        const double next_span = std::clamp(view_span * factor, kMinSpan, std::max(kMinSpan, duration));
        const double ratio = (anchor - view_start) / std::max(1e-9, view_span);
        view_start = anchor - ratio * next_span;
        view_span = next_span;
        requestFrame();
    }
    if (in_area && metrics::mouseClicked(2)) {
        timeline_panning = true;
        timeline_sb_drag = false;
        timeline_pan_x = mouse.x;
    }
    if (in_area && mouse.y < area.y + ruler_h && hover_cut < 0 && metrics::mouseClicked(0)) {
        timeline_panning = true;
        timeline_sb_drag = false;
        timeline_pan_x = mouse.x;
    }
    if (timeline_panning && !timeline_sb_drag && metrics::mouseDown(0)) {
        const float dx = mouse.x - timeline_pan_x;
        timeline_pan_x = mouse.x;
        view_start = std::clamp(view_start - static_cast<double>(dx) / std::max(1.0f, body.w) * view_span,
            0.0, std::max(0.0, duration - view_span));
        requestFrame();
    }
    if (timeline_panning && !timeline_sb_drag && !metrics::mouseDown(0)) timeline_panning = false;

    if (in_area && hover_cut >= 0 && metrics::mouseClicked(0)) {
        dragging_cut = hover_cut;
        dragging_start = hover_start;
        select_cut(hover_cut, true);
        requestFrame();
    }
    if (dragging_cut >= 0 && metrics::mouseDown(0)) {
        double t = x_to_time(mouse.x);
        if (dragging_cut > 0) {
            const double lower = project.cuts[static_cast<std::size_t>(dragging_cut - 1)].start + 0.05;
            t = std::max(t, lower);
        }
        if (dragging_cut + 1 < static_cast<int>(project.cuts.size()))
            t = std::min(t, project.cuts[static_cast<std::size_t>(dragging_cut + 1)].end - 0.05);
        t = std::clamp(t, 0.0, duration);
        SliceCut& cut = project.cuts[static_cast<std::size_t>(dragging_cut)];
        if (dragging_start) {
            cut.start = t;
            if (dragging_cut > 0) project.cuts[static_cast<std::size_t>(dragging_cut - 1)].end = t;
        } else {
            cut.end = t;
            if (dragging_cut + 1 < static_cast<int>(project.cuts.size()))
                project.cuts[static_cast<std::size_t>(dragging_cut + 1)].start = t;
        }
        playhead = t;
        requestFrame();
    } else if (dragging_cut >= 0) {
        dragging_cut = -1;
        project.recheck();
        select_cut(selected, true);
    }
    if (timeline_sb_drag && !metrics::mouseDown(0)) {
        timeline_panning = false;
        timeline_sb_drag = false;
    }
    if (in_area && dragging_cut < 0 && hover_cut < 0 && !timeline_panning && metrics::mouseClicked(0)) {
        playhead = std::clamp(x_to_time(mouse.x), 0.0, duration);
        for (int i = 0; i < static_cast<int>(project.cuts.size()); ++i) {
            const SliceCut& cut = project.cuts[static_cast<std::size_t>(i)];
            if (playhead >= cut.start && playhead <= cut.end) {
                select_cut(i, true);
                break;
            }
        }
        requestFrame();
    }

    if (in_area && hover_cut >= 0 && !metrics::mouseDown(0)) {
        // 切点悬停只给拖拽光标，不再显示文本/提示；区间文本已在时间轴区间内展示。
        mk::setCursor(mk::Cursor::ResizeEW);
    }
}

void SliceWorkbenchPage::draw_interval_list(const Rect& area) {
    Canvas dl = Canvas::window();
    const Palette& p = pal();
    const float fs = metrics::fontSize();
    dl.rectFilled(area, rgba(p.panel), fs * 0.35f);
    dl.text(Vec2{area.x + fs * 0.25f, area.y + fs * 0.20f},
        "切分区间 " + std::to_string(project.cuts.size()), rgba(p.text), fs * 0.85f);
    const float header = fs * 1.6f;
    const float row_h = fs * 2.15f;
    const Rect list{area.x, area.y + header, area.w, std::max(0.0f, area.h - header)};
    const int rows = std::max(0, static_cast<int>(list.h / row_h));
    const std::size_t total_rows = project.cuts.size() + draft_cuts.size();
    const float max_scroll = std::max(0.0f, static_cast<float>(total_rows) * row_h - list.h);
    const float wheel = metrics::mouseWheel();
    const Vec2 mouse = metrics::mousePos();
    if (mouse.x >= list.x && mouse.x <= list.x + list.w && mouse.y >= list.y && mouse.y <= list.y + list.h)
        interval_scroll = std::clamp(interval_scroll - wheel * row_h * 2.0f, 0.0f, max_scroll);
    if (selected != last_interval_selected) {
        last_interval_selected = selected;
        if (selected >= 0) {
            const float row_y = static_cast<float>(selected) * row_h;
            if (row_y < interval_scroll) interval_scroll = row_y;
            else if (row_y + row_h > interval_scroll + list.h) interval_scroll = row_y + row_h - list.h;
            interval_scroll = std::clamp(interval_scroll, 0.0f, max_scroll);
        }
    }
    dl.pushClip(list);
    for (int i = 0; i < static_cast<int>(project.cuts.size()); ++i) {
        const SliceCut& cut = project.cuts[static_cast<std::size_t>(i)];
        const float y = list.y + static_cast<float>(i) * row_h - interval_scroll;
        if (y + row_h < list.y || y > list.y + list.h) continue;
        const Rect row{list.x, y, list.w, row_h};
        const bool active = selected == i;
        if (active) dl.rectFilled(row, rgba(p.accent_soft), fs * 0.3f);
        Color32 marker = rgba(p.success);
        for (const SliceIssue& issue : cut.issues) {
            if (issue.severity >= 2) { marker = rgba(p.danger); break; }
            marker = rgba(p.warning);
        }
        dl.circleFilled(Vec2{row.x + fs * 0.55f, row.y + row_h * 0.5f}, fs * 0.17f, marker, 10);
        const std::string time = format_time(cut.start) + " - " + format_time(cut.end);
        dl.text(Vec2{row.x + fs * 1.05f, row.y + fs * 0.18f}, time, rgba(active ? p.text : p.text_dim), fs * 0.72f);
        const std::string text = cut.text.empty() ? "（无文本）" : cut.text;
        const float text_x = row.x + fs * 1.05f;
        const float text_w = std::max(1.0f, row.w - fs * 1.3f);
        dl.text(Vec2{text_x, row.y + fs * 1.05f}, detail::ellipsize(text, text_w), rgba(p.text), fs * 0.78f);
        if (const auto hit = hitTest(i, "##swIntervalRow", row); hit.hovered || hit.pressed) {
            if (hit.pressed) select_cut(i, true);
            if (!cut.issues.empty() && hit.hovered) metrics::tooltip(cut.issues.front().message);
        }
    }
    dl.popClip();
}

void SliceWorkbenchPage::draw_text_list(const Rect& area) {
    Canvas dl = Canvas::window();
    const Palette& p = pal();
    const float fs = metrics::fontSize();
    dl.rectFilled(area, rgba(p.panel), fs * 0.35f);
    dl.text(Vec2{area.x + fs * 0.25f, area.y + fs * 0.20f}, "文本清单", rgba(p.text), fs * 0.85f);
    const float header = fs * 1.6f;
    const float row_h = fs * 2.25f;
    const Rect list{area.x, area.y + header, area.w, std::max(0.0f, area.h - header)};
    ensure_text_centered();
    const float max_scroll = std::max(0.0f, static_cast<float>(project.cuts.size()) * row_h - list.h);
    const float wheel = metrics::mouseWheel();
    const Vec2 mouse = metrics::mousePos();
    if (mouse.x >= list.x && mouse.x <= list.x + list.w && mouse.y >= list.y && mouse.y <= list.y + list.h)
        text_scroll = std::clamp(text_scroll - wheel * row_h * 2.0f, 0.0f, max_scroll);
    dl.pushClip(list);
    for (int i = 0; i < static_cast<int>(project.cuts.size()); ++i) {
        const SliceCut& cut = project.cuts[static_cast<std::size_t>(i)];
        const float y = list.y + static_cast<float>(i) * row_h - text_scroll;
        if (y + row_h < list.y || y > list.y + list.h) continue;
        const Rect row{list.x, y, list.w, row_h};
        const bool active = selected == i;
        if (active) dl.rectFilled(row, rgba(p.accent_soft), fs * 0.3f);
        const std::string text = cut.text.empty() ? "（无文本）" : cut.text;
        Color32 color = cut.issues.empty() ? rgba(p.text) : rgba(cut.issues.front().severity >= 2 ? p.danger : p.warning);
        dl.text(Vec2{row.x + fs * 0.20f, row.y + (row_h - fs) * 0.5f}, detail::ellipsize(text, row.w - fs * 0.4f), color, fs * 0.82f);
        if (const auto hit = hitTest(10000 + i, "##swTextRow", row); hit.hovered || hit.pressed) {
            if (hit.pressed) select_cut(i, true);
            if (!cut.issues.empty() && hit.hovered) metrics::tooltip(cut.issues.front().message);
        }
    }
    for (int i = 0; i < static_cast<int>(draft_cuts.size()); ++i) {
        const SliceCut& cut = draft_cuts[static_cast<std::size_t>(i)];
        const float y = list.y + static_cast<float>(project.cuts.size() + static_cast<std::size_t>(i)) * row_h - text_scroll;
        if (y + row_h < list.y || y > list.y + list.h) continue;
        const Rect row{list.x, y, list.w, row_h};
        const std::string text = cut.text.empty() ? "（识别中）" : cut.text;
        dl.text(Vec2{row.x + fs * 0.20f, row.y + (row_h - fs) * 0.5f},
            detail::ellipsize(text, row.w - fs * 0.4f), rgba(p.text_dim), fs * 0.82f);
    }
    dl.popClip();
}

} // namespace voc::ui
