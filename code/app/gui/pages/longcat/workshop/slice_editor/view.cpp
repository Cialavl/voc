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

std::optional<TimelineGesture::Seek> TimelineGesture::update(const TimelineInput& p, double duration,
                                                             double& start, double& span) {
    if (!p.active || p.width <= 1.f || duration <= 0) { *this = {}; return {}; }
    const double limit = std::max(0.0, duration - span);
    const float thumb = std::clamp(static_cast<float>(p.width * span / duration), std::min(p.min_thumb, p.width), p.width);
    const float travel = p.width - thumb;
    if (source == Source::None) {
        if (!p.inside) return {};
        if (p.left_press || p.middle_press) {
            origin_x = p.x;
            origin_y = p.y;
            initial_start = start;
            moved = false;
            if (p.y >= p.bar_top) {
                if (!p.left_press || travel <= 0.f) return {};
                source = Source::Scrollbar;
                const float left = limit > 0 ? static_cast<float>(travel * start / limit) : 0.f;
                grab = p.x >= left && p.x <= left + thumb ? p.x - left : thumb * .5f;
            } else {
                source = p.middle_press ? Source::Middle : p.y < p.ruler_bottom ? Source::Ruler : Source::Body;
            }
        } else if (p.wheel != 0 && p.y < p.bar_top) {
            const double next = std::clamp(span * std::pow(.82, p.wheel), std::min(kMinSpan, duration), duration);
            start = std::clamp(start + (span - next) * (p.x / p.width), 0.0, duration - next);
            span = next;
            return {};
        } else return {};
    }
    const bool down = source == Source::Middle ? p.middle_down : p.left_down;
    const float dx = p.x - origin_x, dy = p.y - origin_y;
    moved |= dx * dx + dy * dy > p.threshold * p.threshold;
    if (source == Source::Scrollbar) {
        if (travel > 0) start = std::clamp((p.x - grab) / travel * limit, 0.0, limit);
    } else if (moved) {
        start = std::clamp(initial_start - dx / p.width * span, 0.0, limit);
    }
    if (down) return {};
    const auto released = std::exchange(source, Source::None);
    if (moved || !p.inside || released == Source::Middle || released == Source::Scrollbar) return {};
    return Seek{std::clamp(start + origin_x / p.width * span, 0.0, duration), released == Source::Body};
}

void SliceWorkbenchPage::navigate(const TimelineInput& input) {
    if (const auto seek = gesture.update(input, project.duration(), view_start, view_span)) {
        stop_preview();
        playhead = SliceProject::seconds(SliceProject::sample(seek->time));
        if (!seek->select || draft.row >= 0) return;
        if (streaming()) {
            draft_selected = -1;
            for (int i = 0; i < static_cast<int>(draft_cuts.size()); ++i)
                if (playhead >= draft_cuts[i].start && playhead < draft_cuts[i].end) { draft_selected = i; break; }
            center_text_selection = true;
            return;
        }
        int row = -1;
        for (int i = project.first_visible(playhead); i < static_cast<int>(project.cuts.size()); ++i) {
            const auto& cut = project.cuts[i];
            if (cut.start > playhead) break;
            if (playhead < cut.end) { row = i; break; }
        }
        if (row >= 0 && review_only && !std::binary_search(project.review_rows.begin(), project.review_rows.end(), row))
            review_only = false;
        select_cut(row, true);
    }
}

SliceWorkbenchPage::Summary SliceWorkbenchPage::summary() {
    const auto& text = root["swSheet"_id]["swControls"_id]["swStatus"_id].text.get();
    const auto& task = model_->slice;
    const bool busy = preprocess_running.load() || asr_running.load() || task.running || audio_loading.load()
        || preparing_analysis;
    const float progress = task.running && task.total > 0 ? task.progress() : -1.f;
    const int level = !last_error.empty() ? 3 : busy ? 0 : project.valid() && !project.cuts.empty() ? 1 : 2;
    return {text, busy, progress, level};
}

void SliceWorkbenchPage::draw(const Rect& rect) {
    if (!model_) return;
    const float fs = metrics::fontSize();
    const bool compact = rect.w < fs * 46.f;
    SliceModel& a = *model_;
    // R18：配置改为后台加载后，页面可能在 cfg 就绪前完成 bind；目录仍为空时在首帧后补上
    // （只补默认值，不覆盖用户已经选择/清空的路径）。
    if (raw_dir.empty()) raw_dir = a.slice_input.empty() ? a.cfg.raw_dir : a.slice_input;
    if (output_dir.empty())
        output_dir = a.slice_output.empty() ? path_join(path_join(a.cfg.output_dir, "longcat"), "slices")
                                            : a.slice_output;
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

    // 流式展示：接收分析线程已完成的区间，先画草稿；结束时替换为通过质量检查的区间。
    if (was_analyzing && !a.slice.partial_cuts.empty()) {
        int focused = streaming() && draft_selected >= 0 ? draft_cuts[draft_selected].source_block : 0;
        for (const vocsp::PartialCut& partial : a.slice.partial_cuts) {
            if (partial.stage != 0 && partial.stage != draft_stage) {
                draft_cuts.clear();
                draft_stage = partial.stage;
                interval_scroll = 0;
                focused = 0;
                draft_done = 0;
                draft_total = 0;
            }
            SliceCut cut;
            cut.start = partial.start;
            cut.end = partial.end;
            cut.text = partial.text;
            cut.source_block = partial.source_block;
            cut.language = "zh";
            cut.confidence = -1;
            draft_cuts.push_back(std::move(cut));
            draft_done = std::max(draft_done, partial.done);
            draft_total = partial.total;
        }
        // 并行转写的回调顺序不固定，按时间展示，按原文段号恢复选中行。
        std::stable_sort(draft_cuts.begin(), draft_cuts.end(),
            [](const auto& l, const auto& r) { return l.start < r.start; });
        rebuild_links();
        draft_selected = focused > 0 && focused <= static_cast<int>(script_rows.size()) ? script_rows[focused - 1] : -1;
        requestFrame();
    }
    a.slice.partial_cuts.clear();

    root.height = rect.h;
    auto& sheet = root["swSheet"_id];
    auto& card = sheet.root;
    style_card(card, fs);
    auto& controls = card["swControls"_id];
    controls.marginX = controls.marginY = 0.f;
    controls.spacing = fs * .38f;
    setSizeOverrides(controls["swTimeline"_id], {.minHEm = 5.5f});
    auto& lists = controls["swLists"_id];
    setSizeOverrides(lists, {.minHEm = 4.3f});
    lists.spacing = fs * 0.55f;
    const Vec2 list_padding{fs * 0.35f, fs * 0.25f};
    lists["swIntervals"_id].padding = list_padding;
    lists["swTexts"_id].padding = list_padding;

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
            if (!character.empty() && std::ranges::find(characters, character) == characters.end()) {
                characters.push_back(character);
                character_items.clear();
                for (const auto& name : characters) character_items.push_back(name.c_str());
            }
            if (!character.empty()) character_index = static_cast<int>(std::ranges::find(characters, character) - characters.begin());
            selected = project.cuts.empty() ? -1 : 0;
            load_script();
            if (!project.audio.source_path.empty()) begin_audio_load(project.audio.source_path);
            model_->toast("已加载切点文件");
        } else {
            try { std::rethrow_exception(update->second); }
            catch (const std::exception& error) { model_->toast(error.what()); }
        }
    }

    // 角色列表
    const bool directory_changed = raw_dir != scanned_raw;
    if (directory_changed) {
        scanned_raw = raw_dir;
        rescan_characters();
    }
    auto& role_row = controls["swRoleRow"_id];
    auto& role = role_row["swRole"_id];
    role.items = character_items.empty() ? nullptr : character_items.data();
    role.count = static_cast<int>(character_items.size());
    role.current = &character_index;
    if (!characters.empty()) character_index = std::clamp(character_index, 0, static_cast<int>(characters.size()) - 1);
    const std::string previous_character = character;
    if (!characters.empty() && (character.empty() || character != characters[static_cast<std::size_t>(character_index)]))
        character = characters[static_cast<std::size_t>(character_index)];

    refresh_uvr_presets();
    auto& pre_cfg = controls["swPreCfgRow"_id];
    auto& uvr_combo = pre_cfg["swUvrPreset"_id];
    uvr_combo.items = uvr_preset_ptrs.empty() ? nullptr : uvr_preset_ptrs.data();
    uvr_combo.count = static_cast<int>(uvr_preset_ptrs.size());
    uvr_combo.current = &uvr_preset_index;
    if (!uvr_preset_names.empty())
        uvr_preset_index = std::clamp(uvr_preset_index, 0, static_cast<int>(uvr_preset_names.size()) - 1);
    auto& raw = controls["swRaw"_id];
    auto& output = controls["swOutput"_id];

    // 角色切换不自动解码大文件；点「分析」或加载工程时再加载音频
    if (!previous_character.empty() && character != previous_character && !importing && !audio_loading)
        clear_loaded_audio();
    if (previous_character != character || directory_changed) load_script();

    poll_analysis_prepare();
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
        if (a.slice.cancelled) {
            draft_cuts.clear();
            last_analysis_summary = "分析已取消";
        } else if (a.slice.failed > 0 && a.slice.voices == 0) {
            last_error = "切片分析失败，见运行日志";
            draft_cuts.clear();
            draft_done = 0;
            draft_total = 0;
        } else {
            accept_analysis(std::move(a.slice.cuts), std::move(a.slice.excluded));
        }
        draft_selected = -1;
        rebuild_links();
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
    const bool editing = draft.row >= 0;
    const bool settings = !editing && (!project.valid() || expand_settings);
    auto& toggle = controls["swPlayRow"_id]["swSettings"_id];
    toggle.label = compact ? (settings ? "收起" : "设置") : (settings ? "收起设置" : "素材设置");
    setVisible(toggle, project.valid() && !editing);
    setVisible(controls["swTitle"_id], settings);
    setVisible(raw, settings);
    setVisible(output, settings);
    setVisible(controls["swPreRow"_id], settings);
    setVisible(controls["swPreCfgRow"_id], settings && use_uvr);
    setVisible(controls["swDenoiseWeight"_id], settings && use_denoise);
    setVisible(role_row, !editing);
    setVisible(controls["swStatus"_id], settings);
    sheet.minimum_height = fs * (settings ? 35.f + (use_uvr ? 2.5f : 0.f) + (use_denoise ? 2.5f : 0.f)
                                          : editing ? 23.f : 21.f);
    setVisible(controls["swPreCfgRow"_id]["swDeviceLabel"_id], false);
    setVisible(controls["swPreCfgRow"_id]["swDevice"_id], false);
    setSizeOverrides(controls["swPreRow"_id]["swUvr"_id], {.fixedW = fs * 12.0f});
    setSizeOverrides(controls["swPreRow"_id]["swDenoise"_id], {.fixedW = fs * 12.0f});
    setSizeOverrides(controls["swPreCfgRow"_id]["swUvrPreset"_id], {.fixedW = fs * 22.0f});
    setSizeOverrides(controls["swPreCfgRow"_id]["swDevice"_id], {.fixedW = fs * 6.0f});

    // 按钮状态
    auto& analyze = role_row["swAnalyze"_id];
    auto& cancel = role_row["swCancel"_id];
    const bool busy = a.slice.running || asr_running || preprocess_running || audio_loading || preparing_analysis;
    setVisible(cancel, busy);
    setVisible(analyze, !busy);
    analyze.label = force_asr || (script_blocks.empty() && script_error.empty()) ? "识别音频" : "按原文对齐";
    setSizeOverrides(controls["swPlayRow"_id]["swSpeed"_id], {.fixedW = fs * 5.2f});
    auto& play = controls["swPlayRow"_id]["swPlay"_id];
    setEnabled(play, project.valid());
    play.label = compact ? (preparing_preview ? "准备中…" : playing ? "重播" : "播放")
                         : (preparing_preview ? "准备试听…" : playing ? "重新播放" : "播放区间");
    auto& stop = controls["swPlayRow"_id]["swStop"_id];
    setEnabled(stop, playing || preparing_preview);
    auto& time = controls["swPlayRow"_id]["swTime"_id];
    time.text = std::string(compact ? "" : "播放头 ") + format_time(playhead) + " / " + format_time(project.duration()) +
        (project.valid() ? "" : " · 未加载音频");
    // 窄窗仍保证标签可读：倍速与边界单位不被省略号吞掉，时间去掉冗余前缀，输入框/滑条承担伸缩。
    auto& speedLabel = controls["swPlayRow"_id]["swSpeedLabel"_id];
    setFixedWidth(speedLabel, metrics::textSize("倍速").x + fs * .20f);
    setRequireFullText(speedLabel);
    setWarnOnCompression(play);
    setWarnOnCompression(stop);
    const auto pin_edge_caption = [&](auto& edge, const char* wide, const char* narrow) {
        auto& caption = edge["caption"_id];
        caption.text = compact ? narrow : wide;
        setFixedWidth(caption, metrics::textSize(caption.text.get()).x + fs * 0.15f);
        setRequireFullText(caption);
    };
    pin_edge_caption(controls["swFirst"_id], "起点 (ms)", "起点 ms");
    pin_edge_caption(controls["swLast"_id], "终点 (ms)", "终点 ms");

    // 状态文本
    auto& status = controls["swStatus"_id];
    std::string line;
    if (preprocess_running.load()) {
        const std::scoped_lock lock(preprocess_mutex);
        line = preprocess_phase;
    } else if (preparing_analysis) {
        line = "正在准备分析（扫描角色/媒体、读取原稿、保存精修快照）…";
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
        line = script_blocks.empty() ? "选择角色后识别音频，或打开已有工程。" : "原文已就绪，点击「按原文对齐」生成切片。";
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

    can_edit = !importing && !a.slice.running && !asr_running && !preprocess_running && !audio_loading;
    const bool split = editing && draft.action == SliceAction::Split;
    const bool edit_text = editing && draft.action == SliceAction::EditText;
    const bool idle = can_edit && !editing;
    const bool has_row = selected >= 0 && selected < static_cast<int>(project.cuts.size());
    setEnabled(analyze, idle && !characters.empty() && (force_asr || script_error.empty()));
    setEnabled(role_row["swReloadScript"_id], idle);
    setEnabled(role, idle);
    setEnabled(raw, idle);
    setEnabled(output, idle);
    setEnabled(role_row["swForceAsr"_id], idle);
    setEnabled(controls["swPreRow"_id], idle);
    setEnabled(pre_cfg, idle);
    setEnabled(controls["swDenoiseWeight"_id], idle);
    auto& review = controls["swReview"_id];
    auto& filter = review["onlyIssues"_id];
    filter.name = std::format("只看待复核 ({})", project.review_rows.size());
    setEnabled(filter, idle && (review_only || !project.review_rows.empty()));
    auto& excluded = review["excluded"_id];
    excluded.name = std::format("未收录 ({})", project.excluded.size());
    setVisible(excluded, !project.excluded.empty() && !busy);
    setEnabled(review["listen"_id], idle && has_row && project.valid());
    setEnabled(review["editText"_id], idle && has_row);
    setEnabled(review["adjust"_id], idle && has_row && project.valid());
    setEnabled(review["merge"_id], idle && selected > 0);
    setEnabled(review["undo"_id], idle && !history.empty());
    setVisible(controls["swFirst"_id], editing && !split && !edit_text);
    setVisible(controls["swLast"_id], editing && !split && !edit_text);
    auto& edit = controls["swEdit"_id];
    setVisible(edit, editing);
    setVisible(review, !editing && !busy && (!project.cuts.empty() || !project.excluded.empty() || !history.empty()));
    setVisible(edit["link"_id], !split && !edit_text);
    setVisible(edit["right"_id], split);
    auto& footer = controls["swFooter"_id];
    setVisible(footer, !editing && !busy);
    setVisible(footer["swAddCut"_id], !project.cuts.empty());
    setVisible(footer["swDeleteCut"_id], !project.cuts.empty());
    setEnabled(footer["swExportLongcat"_id], idle && !exporting && project.valid() && !project.cuts.empty());
    setEnabled(footer["swExportGsv"_id], idle && !exporting && project.valid() && !project.cuts.empty());
    setEnabled(footer["swSaveJson"_id], idle && !exporting && (project.valid() || !project.cuts.empty()));
    setEnabled(footer["swAddCut"_id], idle && has_row && project.valid());
    setEnabled(footer["swLoadJson"_id], idle);
    setEnabled(footer["swDeleteCut"_id], idle && has_row);

    if (!can_edit || exporting || preparing_preview) requestFrame();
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
    view_span = std::clamp(view_span, std::min(kMinSpan, duration), duration);
    view_start = std::clamp(view_start, 0.0, std::max(0.0, duration - view_span));

    const float ruler_h = fs * 1.55f;
    const float bar_h = fs * 0.55f;
    const Rect body{area.x, area.y + ruler_h, area.w, std::max(0.0f, area.h - ruler_h - bar_h)};
    const Rect scrollbar{area.x, area.y + area.h - bar_h, area.w, bar_h};
    dl.rectFilled(area, rgba(p.card_alt), fs * 0.35f);
    dl.rectFilled(body, rgba(Vec4{0.035f, 0.04f, 0.06f, 1.0f}), 0.0f);

    const auto time_to_x = [&](double t) { return body.x + static_cast<float>((t - view_start) / view_span) * body.w; };
    const auto x_to_time = [&](float x) { return view_start + static_cast<double>((x - body.x) / std::max(1.0f, body.w)) * view_span; };

    const Vec2 mouse = metrics::mousePos();
    const bool inside = metrics::windowHovered() && metrics::mouseHoveringRect(area);
    const unsigned int frame = metrics::frameCount();
    if (last_timeline_frame + 1 != frame) gesture = {};
    last_timeline_frame = frame;
    if (inside || gesture.source != TimelineGesture::Source::None) {
        const TimelineInput input{mouse.x - area.x, mouse.y - area.y, area.w, ruler_h, area.h - bar_h,
            fs * 1.2f, 4.f * mk::dpiScale(), inside, main_window_has_pointer(),
            metrics::mouseClicked(0), metrics::mouseClicked(2), metrics::mouseDown(0), metrics::mouseDown(2),
            metrics::mouseWheel()};
        navigate(input);
        if (input.left_press || input.middle_press || input.wheel != 0.f || gesture.source != TimelineGesture::Source::None)
            requestFrame();
    }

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
    if (spectrum_columns > 0 && !spectrum.empty() && body.w > 1.f) {
        // 以 2 的幂聚合原始频谱。首次进入缩放档时计算颜色，平移与播放只提交可见列。
        const double columns_per_pixel = spectrum_columns * view_span / (duration * body.w);
        int stride = 1;
        while (stride * 2 <= columns_per_pixel) stride *= 2;
        const int columns = (spectrum_columns + stride - 1) / stride;
        constexpr int bands = 10;
        auto& colors = spectrum_levels[stride];
        if (colors.empty()) {
            colors.resize(static_cast<std::size_t>(columns) * bands);
            for (int col = 0; col < columns; ++col) {
                const int end = std::min((col + 1) * stride, spectrum_columns);
                for (int band = 0; band < bands; ++band) {
                    float peak = 0.f;
                    const int index = band * spectrum_bands / bands;
                    for (int i = col * stride; i < end; ++i)
                        peak = std::max(peak, spectrum[static_cast<std::size_t>(i) * spectrum_bands + index]);
                    if (peak > .02f) colors[col * bands + band] = spectrum_color(peak);
                }
            }
        }
        const double step = duration * stride / spectrum_columns;
        const float band_h = spec.h / bands;
        const int end = std::min(columns, static_cast<int>(std::ceil((view_start + view_span) / step)));
        for (int col = static_cast<int>(view_start / step); col < end; ++col) {
            const float x = std::max(body.x, time_to_x(col * step));
            const float right = std::min(body.x + body.w, time_to_x((col + 1) * step));
            for (int band = 0; band < bands; ++band) {
                const auto color = colors[col * bands + band];
                if (!color) continue;
                const float y = spec.y + spec.h - band_h * (band + 1);
                dl.rectFilled(Vec2{x, y}, Vec2{right, y + band_h + .5f}, color);
            }
        }
    }
    const std::size_t buckets = peak_values.size();
    const Rect wave{body.x, body.y + body.h - wave_h, body.w, wave_h};
    const float mid = wave.y + wave.h * 0.5f;
    const float amp = wave.h * 0.42f;
    dl.line(Vec2{wave.x, mid}, Vec2{wave.x + wave.w, mid}, rgba(p.border, 0.35f), 1.0f);
    const int columns = std::max(1, static_cast<int>(wave.w));
    for (int i = 0; buckets && i < columns; ++i) {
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
        for (int i = draft ? 0 : project.first_visible(view_start); i < static_cast<int>(cuts.size()); ++i) {
            const SliceCut& cut = cuts[static_cast<std::size_t>(i)];
            if (!draft && cut.start >= view_start + view_span) break;
            if (cut.text.empty() || cut.end <= view_start) continue;
            const float x0 = std::clamp(time_to_x(cut.start), body.x, body.x + body.w);
            const float x1 = std::clamp(time_to_x(cut.end), body.x, body.x + body.w);
            const float inner = x1 - x0 - fs * 0.30f;
            if (inner < fs * 2.0f) continue;
            const bool active = (draft ? draft_selected : selected) == i;
            const Rect lane{x0 + fs * 0.15f, body.y + fs * 0.10f, inner, lane_h - fs * 0.20f};
            if (active) dl.rectFilled(lane, rgba(p.accent_soft, 0.65f), fs * 0.22f);
            else if (draft) dl.rectFilled(lane, rgba(p.warning, 0.10f), fs * 0.22f);
            const std::string shown = fit_text(cut.text, lane.w);
            const float tw = metrics::textSizeAt(label_size, shown).x;
            const float tx = lane.x + std::max(0.0f, (lane.w - tw) * 0.5f);
            const float ty = lane.y + (lane.h - label_size) * 0.5f;
            dl.pushClip(lane);
            dl.text(Vec2{tx, ty}, shown, rgba(active ? p.accent : (draft ? p.text_dim : p.text_muted)), label_size);
            dl.popClip();
        }
    };
    const bool preview = streaming();
    const auto& visible = preview ? draft_cuts : project.cuts;
    const int current = preview ? draft_selected : selected;
    draw_interval_texts(visible, preview);

    // 切割线只作视觉定位，不注册命中区域。相邻区间共用的端点只绘制一次。
    if (show_boundaries && body.h > 0.f && body.w > 0.f) {
        dl.pushClip(body);
        float last_x = body.x - 4.f;
        const auto edge = [&](double t, bool active) {
            if (t < view_start || t > view_start + view_span) return;
            const float x = std::round(time_to_x(t));
            if (!active && x - last_x < 2.f) return;
            last_x = x;
            const auto color = active ? rgba(p.accent) : rgba(Vec4{.9f, .95f, 1.f, preview ? .45f : .76f});
            const float top = body.y + lane_h * .15f;
            dl.line({x, top}, {x, body.y + body.h}, color, active ? 2.f : 1.f);
            if (active) dl.line({x - 4.f, top + 1}, {x + 4.f, top + 1}, color, 3.f);
        };
        for (int i = preview ? 0 : project.first_visible(view_start); i < static_cast<int>(visible.size()); ++i) {
            const auto& cut = visible[i];
            if (cut.start > view_start + view_span) break;
            edge(cut.start, false);
            edge(cut.end, false);
        }
        if (current >= 0 && current < static_cast<int>(visible.size())) {
            edge(visible[current].start, true);
            edge(visible[current].end, true);
        }
        dl.popClip();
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
        const float thumb_w = std::clamp(scrollbar.w * static_cast<float>(view_span / duration),
            std::min(fs * 1.2f, scrollbar.w), scrollbar.w);
        const float travel = scrollbar.w - thumb_w;
        const float thumb_x = scrollbar.x + (duration > view_span ? travel * static_cast<float>(view_start / (duration - view_span)) : 0.f);
        const Rect thumb{thumb_x, scrollbar.y + bar_h * 0.12f, thumb_w, bar_h * 0.76f};
        dl.rectFilled(thumb, rgba(p.accent, 0.75f), bar_h * 0.38f);
    }
}

namespace {
std::string issue_details(const SliceCut& cut) {
    std::string details = cut.confirmed ? "已人工确认" : "";
    for (const auto& issue : cut.issues) {
        if (!details.empty()) details += "\n";
        details += issue.message;
    }
    return details;
}

void scroll_rows(const Rect& list, float row_h, int count, int center, float& offset) {
    if (center >= 0) offset = center * row_h - (list.h - row_h) * .5f;
    if (metrics::windowHovered() && metrics::mouseHoveringRect(list))
        offset -= metrics::mouseWheel() * row_h * 2.f;
    offset = std::clamp(offset, 0.f, std::max(0.f, count * row_h - list.h));
}

// 表头固定在滚动内容上方，两侧行高一致，滚动位置独立。
Rect list_panel(Canvas& dl, const Rect& area, const std::string& title, const std::string& info) {
    const auto& p = pal();
    const float fs = metrics::fontSize(), header = fs * 1.9f;
    dl.rectFilled(area, rgba(p.panel), fs * .35f);
    const float x = area.x + fs * .65f, y = area.y + fs * .49f;
    dl.text({x, y}, title, rgba(p.text), fs * .90f);
    const float width = metrics::textSizeAt(.78f * fs, info).x;
    if (area.w > width + metrics::textSizeAt(.90f * fs, title).x + fs * 2.f)
        dl.text({area.x + area.w - fs * .65f - width, y + .06f * fs}, info, rgba(p.text_muted), fs * .78f);
    dl.line({area.x, area.y + header}, {area.x + area.w, area.y + header}, rgba(p.border), 1.f);
    return {area.x, area.y + header, area.w, std::max(0.f, area.h - header)};
}

void list_scrollbar(Canvas& dl, const Rect& list, float row_h, int count, float offset) {
    const float height = row_h * count;
    if (height <= list.h || list.h <= 0) return;
    const float thumb = std::min(list.h, std::max(metrics::fontSize(), list.h * list.h / height));
    const float y = list.y + (list.h - thumb) * offset / (height - list.h);
    dl.rectFilled(Rect{list.x + list.w - 4.f, y, 3.f, thumb}, rgba(pal().text_dim, .65f), 1.5f);
}

std::string row_text(std::string text, float width) {
    std::replace(text.begin(), text.end(), '\n', ' ');
    return fit_text(text, std::max(1.f, width));
}
}

void SliceWorkbenchPage::draw_interval_list(const Rect& area) {
    Canvas dl = Canvas::window();
    const auto& p = pal();
    const float fs = metrics::fontSize(), row_h = fs * 2.7f;
    const bool preview = streaming();
    const int count = preview ? static_cast<int>(draft_cuts.size()) : list_size();
    const auto title = preview ? std::format("{}  {}/{}", draft_stage == 1 ? "识别草稿" : "分段复核", draft_done, draft_total)
        : std::format("{}  {}", review_only ? "待复核" : "切片与识别", count);
    const auto list = list_panel(dl, area, title, preview ? "分析中 · 只读" :
        review_only ? std::format("共 {} 段", project.cuts.size()) : "点击定位 · 悬停查看详情");
    const int current = preview ? draft_selected : selected;
    const int center = current == last_interval_selected ? -1 : preview ? current : selected_row();
    last_interval_selected = current;
    scroll_rows(list, row_h, count, center, interval_scroll);
    dl.pushClip(list);
    if (!count) {
        const auto message = !can_edit ? "正在分析音频，识别结果将在这里显示" :
            review_only ? "没有待复核的区间" : "分析音频或打开工程，查看分段时间和识别文字";
        dl.text({list.x + fs * .75f, list.y + fs * .85f}, message, rgba(p.text_muted), fs * .85f);
    }
    for (int k = static_cast<int>(interval_scroll / row_h); k < count; ++k) {
        const float y = list.y + k * row_h - interval_scroll;
        if (y >= list.y + list.h) break;
        const int i = preview ? k : list_index(k);
        const auto& cut = preview ? draft_cuts[i] : project.cuts[i];
        const Rect row{list.x, y, list.w, row_h};
        const auto hit = hitTest(i, "##swIntervalRow", row);
        const bool active = current == i;
        if (active || hit.hovered) dl.rectFilled(row, rgba(active ? p.accent_soft : p.hover), fs * .22f);
        const bool error = std::ranges::any_of(cut.issues, [](const auto& issue) { return issue.severity >= 2; });
        const auto color = rgba(preview ? p.text_dim : error ? p.danger : cut.issues.empty() || cut.confirmed ? p.success : p.warning);
        const float x = row.x + fs * 1.3f;
        dl.circleFilled({row.x + fs * .68f, y + fs * .67f}, fs * .15f, color, 10);
        auto time = std::format("{:02}    {} – {}    {:.2f} s", i + 1, format_time(cut.start), format_time(cut.end), cut.duration());
        if (cut.source_block > 0) time += std::format("    原文 {}", cut.source_block);
        dl.text({x, y + fs * .29f}, time, rgba(active ? p.accent : p.text_muted), fs * .75f);
        const auto reason = issue_details(cut);
        const auto& heard = cut.recognized_text.empty() ? cut.text : cut.recognized_text;
        const std::string tag = preview ? "" : !cut.recognized_text.empty() ? "识别" : "台词";
        const std::string label = (tag.empty() ? "" : tag + "  ") + (heard.empty() ? "未识别出文字" : heard);
        dl.text({x, y + fs * 1.37f}, row_text(label, row.w - fs * 2.f), rgba(p.text), fs * .87f);
        if (hit.pressed) focus_row(i);
        if (hit.hovered) {
            auto details = label;
            if (!cut.recognized_text.empty() && cut.text != heard) details += "\n导出  " + cut.text;
            if (!reason.empty()) details += "\n" + reason;
            metrics::tooltip(details);
        }
    }
    dl.popClip();
    list_scrollbar(dl, list, row_h, count, interval_scroll);
}

void SliceWorkbenchPage::draw_text_list(const Rect& area) {
    Canvas dl = Canvas::window();
    const auto& p = pal();
    const float fs = metrics::fontSize(), row_h = fs * 2.7f;
    const bool preview = streaming();
    const bool excluded = show_excluded && !was_analyzing;
    const auto& lines = excluded ? project.excluded : script_blocks;
    const auto& cuts = preview ? draft_cuts : project.cuts;
    const int current = preview ? draft_selected : selected;
    const int block = current >= 0 && current < static_cast<int>(cuts.size()) ? cuts[current].source_block : 0;
    const int count = static_cast<int>(lines.size());
    const auto title = std::format("{}  {}", excluded ? "未收录台词" : "素材原文", count);
    auto info = excluded ? std::string("不参与导出") : path_filename(script_path);
    if (!excluded && linked_blocks > 0) info += std::format("  ·  已关联 {}/{}", linked_blocks, count);
    const auto list = list_panel(dl, area, title, info);
    float& offset = excluded ? excluded_scroll : text_scroll;
    const int center = !excluded && std::exchange(center_text_selection, false) && block > 0 && block <= count ? block - 1 : -1;
    scroll_rows(list, row_h, count, center, offset);
    dl.pushClip(list);
    if (!count) {
        const auto hint = script_error.empty() ? "未找到原文。把同名 TXT 放到音频旁，再点「重读原文」。" : script_error;
        dl.text({list.x + fs * .75f, list.y + fs * .85f}, row_text(hint, list.w - fs), rgba(p.text_muted), fs * .85f);
        if (metrics::mouseHoveringRect(list)) metrics::tooltip(hint);
    }
    for (int k = static_cast<int>(offset / row_h); k < count; ++k) {
        const float y = list.y + k * row_h - offset;
        if (y >= list.y + list.h) break;
        const Rect row{list.x, y, list.w, row_h};
        const int i = excluded ? -1 : script_rows[k];
        const bool active = !excluded && block == k + 1;
        const auto hit = hitTest(k, "##swTextRow", row);
        if (active || hit.hovered) dl.rectFilled(row, rgba(active ? p.accent_soft : p.hover), fs * .22f);
        const float x = row.x + fs * .72f;
        const bool missing = !excluded && !preview && linked_blocks > 0 && i < 0;
        const auto meta = excluded ? "未收录" : active ? std::format("对应切片 {}", current + 1) :
            i >= 0 ? std::format("对应切片 {}", i + 1) : missing ? "未关联" : preview ? "待对齐" : "";
        dl.text({x, y + fs * .29f}, std::format("{:02}    {}", k + 1, meta),
            rgba(excluded || missing ? p.warning : active ? p.accent : p.text_muted), fs * .75f);
        dl.text({x, y + fs * 1.37f}, row_text(lines[k], row.w - fs * 1.4f), rgba(p.text), fs * .87f);
        if (hit.pressed && !excluded) select_script(k);
        if (hit.hovered) metrics::tooltip(lines[k]);
    }
    dl.popClip();
    list_scrollbar(dl, list, row_h, count, offset);
}

} // namespace voc::ui
} // extern "C++"
