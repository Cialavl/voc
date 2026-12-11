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
constexpr double kMinSpan = 0.15;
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
}

void SliceWorkbenchPage::draw(const Rect& rect) {
    if (!app) return;
    const float fs = metrics::fontSize();
    DesktopApp& a = *app;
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
} // extern "C++"
