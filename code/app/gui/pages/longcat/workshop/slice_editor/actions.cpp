module voc.gui.pages.longcat.workshop.slice_editor.page_slice_workbench;
import std;
import mkui;
import gsv;
import voc.models.audio_batch;
import voc.audio.buffer.audio_clip;
import voc.audio.codec;
import voc.gui.components;
import voc.gui.platform;
import voc.gui.theme;
import voc.workflows.workshop.slicing;
import voc.audio.spectrum;

import voc.foundation.paths;
import voc.foundation.file_identity;
import voc.foundation.text;
import voc.foundation.text_blocks;

extern "C++" {
namespace voc::ui {

using namespace Mk::wg2;

namespace {
constexpr double kMinSpan = 0.15;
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

std::string find_media(const std::string& dir) {
    std::string best;
    for (const auto& entry : list_directory(dir)) {
        if (entry.directory) continue;
        if (!media_extension(path_extension(entry.name))) continue;
        if (best.empty() || file_size(entry.path) > file_size(best)) best = entry.path;
    }
    return best;
}

std::string task_error(std::exception_ptr failure) {
    try {
        std::rethrow_exception(failure);
    } catch (const std::exception& ex) {
        return ex.what();
    } catch (...) {
        return "未知错误";
    }
}

std::vector<std::string> scan_roles(const std::string& directory) {
    std::vector<std::string> roles;
    if (is_directory(directory)) {
        for (const auto& entry : list_directory(directory))
            if (entry.directory) roles.push_back(entry.name);
    }
    std::ranges::sort(roles);
    return roles;
}

SliceWorkbenchPage::Transcript read_transcript(const std::string& root, const std::string& role, const std::string& media) {
    SliceWorkbenchPage::Transcript script;
    if (!media.empty() && is_directory(path_parent(media)))
        script.path = slice_analysis::find_transcript(path_parent(media), media, role, script.error);
    const auto dir = path_join(root, role);
    if (script.path.empty() && script.error.empty() && !role.empty() && is_directory(dir))
        script.path = slice_analysis::find_transcript(dir, find_media(dir), role, script.error);
    if (!script.path.empty()) {
        script.blocks = vocsp::split_blocks(read_text_file(script.path));
        if (script.blocks.empty()) script.error = "原文为空或无法读取，请检查 TXT 文件";
    }
    return script;
}
}

void SliceWorkbenchPage::rescan_characters() {
    roles().items = std::vector<std::string>{};
    script_job.cancel();
    reading_script = false;
    script_path.clear();
    script_error.clear();
    script_blocks.clear();
    rebuild_links();
    roles().scanning = true;
    roles().scan->submit([dir = fields()["swRaw"_id].path()](std::stop_token) { return scan_roles(dir); });
}

void SliceWorkbenchPage::load_script(const std::string& media, bool notify) {
    script_path.clear();
    script_error.clear();
    script_blocks.clear();
    rebuild_links();
    script_view().text_scroll = 0.f;
    show_excluded = false;
    reading_script = true;
    notify_script = notify;
    auto source = media.empty() ? project.audio.source_path : media;
    if (source == preprocessing().media) source.clear();
    script_job.submit([raw = project.raw_dir.empty() ? fields()["swRaw"_id].path() : project.raw_dir,
                       role = roles().character(), source](std::stop_token) {
        return read_transcript(raw, role, source);
    });
}

void SliceWorkbenchPage::poll_sources() {
    if (roles().scanning) {
        if (auto result = roles().scan->poll()) {
            roles().scanning = false;
            if (!result->first) {
                last_error = "读取角色失败：" + task_error(result->second);
                return;
            }
            roles().populate(std::move(*result->first), project.character);
            if (!roles().items.get().empty() && project.character.empty()) load_script();
        }
    }
    if (!reading_script) return;
    auto result = script_job.poll();
    if (!result) return;
    reading_script = false;
    if (result->first) {
        script_path = std::move(result->first->path);
        script_error = std::move(result->first->error);
        script_blocks = std::move(result->first->blocks);
    } else script_error = "读取台词失败：" + task_error(result->second);
    rebuild_links();
    script_view().center_text_selection = true;
    if (!notify_script) return;
    if (!script_error.empty()) workshop.settings.feedback.toast(script_error);
    else if (script_blocks.empty()) workshop.settings.feedback.toast("未找到原文，请把 TXT 放在音频旁");
    else workshop.settings.feedback.toast(std::format("已读取 {} 段原文", script_blocks.size()));
}

void SliceWorkbenchPage::rebuild_links() {
    script_rows.assign(script_blocks.size(), -1);
    linked_blocks = 0;
    const auto& cuts = streaming() ? draft_cuts : project.cuts;
    for (int i = 0; i < static_cast<int>(cuts.size()); ++i) {
        const int block = cuts[i].source_block;
        if (block <= 0 || block > static_cast<int>(script_rows.size())) continue;
        auto& row = script_rows[block - 1];
        if (row != -1) continue; // 同一句被手工拆分后仍指向第一段
        row = i;
        ++linked_blocks;
    }
}

void SliceWorkbenchPage::focus_row(int index) {
    const auto& cuts = streaming() ? draft_cuts : project.cuts;
    if (index < 0 || index >= static_cast<int>(cuts.size()) || draft.row >= 0) return;
    const auto& cut = cuts[index];
    stop_preview();
    if (streaming()) draft_selected = index;
    else {
        select_cut(index, true);
        if (selected_row() < 0) review_only = false;
    }
    script_view().center_text_selection = true;
    show_excluded = false;
    playhead = cut.start;
    if (cut.start < axis().view_start || cut.end > axis().view_start + axis().view_span)
        axis().view_start = std::clamp(cut.start - .2 * axis().view_span, 0., std::max(0., project.duration() - axis().view_span));
    requestFrame();
}

void SliceWorkbenchPage::select_script(int block) {
    if (block < 0 || block >= static_cast<int>(script_rows.size()) || draft.row >= 0) return;
    const int row = script_rows[block];
    if (row < 0) {
        workshop.settings.feedback.toast(was_analyzing ? "正在对齐，请等待这一句的识别结果" :
            project.cuts.empty() ? "点击「按原文对齐」生成对应区间" : "这句原文还没有对应区间");
        return;
    }
    focus_row(row);
    script_view().center_text_selection = false;
    intervals_view().last_interval_selected = -2;
}

void SliceWorkbenchPage::start_analysis() {
    if (workshop.slice.running || preprocessing().running || asr_running || preparing_analysis) return;
    if (draft.row >= 0 || importing || audio_loading || roles().scanning || presets().scanning) return;
    draft_cuts.clear();
    draft_done = 0;
    draft_total = 0;
    draft_stage = 0;
    // 冻结输入，目录扫描、台词读取和精修快照都在后台完成。
    const std::uint64_t generation = ++analysis_generation;
    preparing_analysis = true;
    last_error.clear();
    const std::string raw = fields()["swRaw"_id].path();
    const std::string out = fields()["swOutput"_id].path();
    const std::string current_character = roles().character();
    const int current_index = roles().index;
    const bool force = force_asr;
    const bool use_preprocess = preprocessing().use_uvr || preprocessing().use_denoise;
    const bool project_valid = project.valid();
    const FileIdentity identity = source_identity;
    const auto snapshot = project;   // 只读快照：pcm 是 shared_ptr，拷贝很轻
    const bool snapshot_needed = !history.empty() || std::ranges::any_of(project.cuts, &SliceCut::confirmed);
    prepare_job.submit([generation, raw, out, current_character, current_index, force, use_preprocess,
                        project_valid, identity, snapshot, snapshot_needed](std::stop_token) {
        AnalysisPrep prep;
        prep.generation = generation;
        prep.raw_dir = raw;
        prep.output_dir = out;
        prep.force_asr = force;
        prep.use_preprocess = use_preprocess;
        try {
            prep.characters = scan_roles(raw);
            if (prep.characters.empty()) {
                prep.transcript.error = "目录下没有角色子文件夹";
                return prep;
            }
            if (!current_character.empty() &&
                std::ranges::find(prep.characters, current_character) != prep.characters.end())
                prep.character = current_character;
            else
                prep.character = prep.characters[static_cast<std::size_t>(
                    std::clamp(current_index, 0, static_cast<int>(prep.characters.size()) - 1))];
            ensure_directory(out);
            const std::string role_dir = path_join(raw, prep.character);
            prep.media_path = find_media(role_dir);
            if (prep.media_path.empty()) {
                prep.transcript.error = "该角色目录下没有可解码的媒体文件";
                return prep;
            }
            prep.transcript = read_transcript(snapshot.raw_dir.empty() ? raw : snapshot.raw_dir,
                                              prep.character, prep.media_path);
            if (!force && !prep.transcript.error.empty()) return prep;
            prep.text_path = force ? std::string{} : prep.transcript.path;
            if (snapshot_needed) {
                const auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
                const std::string path = path_join(out, std::format("before-analysis-{}.json", stamp));
                std::string save_error;
                if (!snapshot.save_json(path, save_error)) {
                    prep.snapshot_error = save_error.empty() ? std::string("保存精修快照失败") : save_error;
                    return prep;
                }
                prep.snapshot_path = path;
            }
            if (prep.use_preprocess) return prep;
            prep.source_identity = file_identity(prep.media_path);
            prep.action = project_valid && prep.source_identity.bytes && prep.source_identity == identity
                ? (prep.text_path.empty() ? 1 : 2)
                : 0;
        } catch (const std::exception& error) {
            prep.exception = error.what();
        }
        return prep;
    });
}

void SliceWorkbenchPage::poll_analysis_prepare() {
    if (!preparing_analysis) return;
    auto update = prepare_job.poll();
    if (!update) return;
    preparing_analysis = false;
    if (!update->first) {
        try {
            std::rethrow_exception(update->second);
        } catch (const std::exception& error) {
            last_error = std::string("分析准备失败：") + error.what();
        } catch (...) {
            last_error = "分析准备失败：未知错误";
        }
        return;
    }
    auto prep = std::move(*update->first);
    if (!prep.exception.empty()) {
        last_error = "分析准备失败：" + prep.exception;
        return;
    }
    // 过期结果（目录/输出目录已切换，或提交了更新的请求）直接丢弃，不写回界面。
    if (!slice_analysis::accept_analysis_generation(analysis_generation, prep.generation) ||
        prep.raw_dir != fields()["swRaw"_id].path() || prep.output_dir != fields()["swOutput"_id].path())
        return;
    apply_analysis_prep(std::move(prep));
}

void SliceWorkbenchPage::apply_analysis_prep(AnalysisPrep prep) {
    roles().scan->cancel();
    script_job.cancel();
    roles().scanning = reading_script = false;
    roles().populate(std::move(prep.characters), prep.character);
    if (roles().items.get().empty()) {
        last_error = "目录下没有角色子文件夹";
        return;
    }
    // 后台已读好原稿：直接替换脚本状态（不再在 UI 线程读文件/扫目录）。
    script_path = prep.transcript.path;
    script_error = prep.transcript.error;
    script_blocks = std::move(prep.transcript.blocks);
    rebuild_links();
    script_view().center_text_selection = true;
    if (!prep.force_asr && !script_error.empty()) {
        last_error = script_error;
        return;
    }
    if (!prep.snapshot_error.empty()) {
        last_error = "保存精修快照失败：" + prep.snapshot_error;
        return;
    }
    if (!prep.snapshot_path.empty()) workshop.settings.feedback.toast("已保留精修快照：" + prep.snapshot_path);
    preprocessing().media.clear();
    stop_preview();
    last_error.clear();
    preprocessing().text_path = prep.text_path;
    if (prep.use_preprocess) {
        start_preprocess(prep.media_path, prep.text_path);
        return;
    }
    if (prep.action != 0 && project.valid() && prep.source_identity == source_identity) {
        if (prep.text_path.empty()) start_asr_analysis();
        else start_alignment();
    } else {
        reset_loaded_audio_state();
        begin_audio_load(prep.media_path, prep.text_path.empty() ? 1 : 2);
    }
}

void SliceWorkbenchPage::start_alignment() {
    was_analyzing = true;
    if (!workshop.start_slicing(fields()["swRaw"_id].path(), fields()["swOutput"_id].path(),
            {roles().character(), project.audio.source_path, preprocessing().text_path, project.pcm})) {
        was_analyzing = false;
        last_error = "切片线程启动失败";
    }
}

void SliceWorkbenchPage::refresh_uvr_presets() {
    const auto& configured = workshop.settings.cfg.gsv_uvr;
    if (preprocessing().use_uvr && presets().directory != configured) {
        presets().directory = configured;
        presets().scanning = true;
        presets().items = std::vector<std::string>{};
        presets().paths.clear();
        presets().scan->submit([configured](std::stop_token stop) {
            UvrPicker::Presets values;
            const auto dir = configured.empty() ? AppConfig::auto_gsv_uvr() : configured;
            if (is_directory(dir)) {
                for (const auto& preset : gsv::train::list_uvr_presets(to_path(dir))) {
                    if (stop.stop_requested()) break;
                    values.emplace_back(preset.name, preset.path);
                }
            }
            return values;
        });
    }
    if (!presets().scanning) return;
    auto result = presets().scan->poll();
    if (!result) return;
    presets().scanning = false;
    if (!result->first) {
        last_error = "读取 UVR 预设失败：" + task_error(result->second);
        return;
    }
    std::vector<std::string> labels;
    for (auto& [name, path] : *result->first) {
        labels.push_back(std::move(name));
        presets().paths.push_back(std::move(path));
    }
    presets().items = std::move(labels);
    presets().index = std::clamp(presets().index, 0, std::max(0, static_cast<int>(presets().items.get().size()) - 1));
}

void SliceWorkbenchPage::start_preprocess(const std::string& media, const std::string& text_path) {
    if (preprocessing().running) return;
    if (media.empty()) {
        last_error = "该角色目录下没有可解码的媒体文件";
        return;
    }
    if (preprocessing().use_uvr) {
        refresh_uvr_presets();
        if (presets().paths.empty()) {
            last_error = "UVR 模型目录里没有可用预设，请检查设置里的 GSV UVR 目录";
            return;
        }
    }
    const std::string denoise_weights = fields()["swDenoiseWeight"_id].path();
    if (preprocessing().use_denoise && !path_exists(denoise_weights)) {
        last_error = "降噪模型不存在：" + denoise_weights;
        return;
    }
    preprocessing().running = true;
    preprocessing().text_path = text_path;
    phase = std::make_shared<Phase>();
    phase->set("预处理准备中");
    preprocessing().media.clear();
    const std::string role = roles().character();
    const std::string output_root = fields()["swOutput"_id].path();
    const bool do_uvr = preprocessing().use_uvr;
    const bool do_denoise = preprocessing().use_denoise;
    const std::size_t preset_index = static_cast<std::size_t>(std::clamp(presets().index, 0,
        std::max(0, static_cast<int>(presets().paths.size()) - 1)));
    const std::string uvr_weight = presets().paths.empty() ? std::string() : utf8_path(presets().paths[preset_index]);
    const std::string uvr_name = presets().items.get().empty() ? std::string("UVR") : presets().items.get()[preset_index];
    const std::string uvr_device_value = workshop.settings.cfg.uvr_device == 0 ? "cpu" : (workshop.settings.cfg.uvr_device == 1 ? "cuda" : "auto");
    const std::string denoise_device_value = workshop.settings.cfg.denoise_device == 0 ? "cpu" : (workshop.settings.cfg.denoise_device == 1 ? "cuda" : "auto");
    slice_analysis::PreprocessRequest request{media, role, output_root, denoise_weights, do_uvr, do_denoise,
        uvr_weight, uvr_name, uvr_device_value, denoise_device_value};
    preprocessing().job->submit([phase = phase, request = std::move(request)](std::stop_token token) {
        return slice_analysis::preprocess(request, token, [phase](std::string text) { phase->set(std::move(text)); });
    });
}

void SliceWorkbenchPage::poll_preprocess() {
    if (!preprocessing().running) return;
    auto result = preprocessing().job->poll();
    if (!result) return;
    preprocessing().running = false;
    if (!result->first) {
        last_error = "预处理失败：" + task_error(result->second);
        was_analyzing = false;
        return;
    }
    preprocessing().media = std::move(*result->first);
    if (preprocessing().media.empty()) {
        last_error = "预处理结果为空";
        return;
    }
    // 只在本次预处理音频就绪后派发一次，不能在旧 PCM 上先启动 ASR。
    reset_loaded_audio_state();
    begin_audio_load(preprocessing().media, preprocessing().text_path.empty() ? 1 : 2);
}

void SliceWorkbenchPage::start_asr_analysis() {
    if (asr_running) return;
    draft_cuts.clear();
    draft_done = 0;
    draft_total = 0;
    draft_stage = 0;
    if (!project.valid()) {
        last_error = "没有可识别的音频";
        return;
    }
    if (workshop.settings.cfg.whisper_model.empty() || !path_exists(workshop.settings.cfg.whisper_model)) {
        last_error = "未配置可用的 Whisper 模型，无法对无文本音频做 ASR";
        return;
    }
    asr_running = true;
    phase = std::make_shared<Phase>();
    phase->set("ASR 识别中（加载模型）");
    asr_job.submit([phase = phase, pcm = project.pcm, model = workshop.settings.cfg.whisper_model,
        use_gpu = workshop.settings.cfg.asr_gpu, vad = workshop.settings.cfg.vad_model,
        cache = path_join(fields()["swOutput"_id].path(), ".asr-cache")](std::stop_token token) {
        return slice_analysis::transcribe(*pcm, model, use_gpu, token,
            [phase](std::string text) { phase->set(std::move(text)); }, vad, cache);
    });
}

void SliceWorkbenchPage::poll_asr() {
    if (!asr_running) return;
    auto result = asr_job.poll();
    if (!result) return;
    asr_running = false;
    was_analyzing = false;
    if (!result->first) last_error = task_error(result->second);
    else accept_analysis(std::move(*result->first), {});
}

void SliceWorkbenchPage::begin_audio_load(const std::string& media_path, int pending_action) {
    if (media_path.empty()) {
        last_error = "没有可解码的媒体文件";
        return;
    }
    audio_loading = true;
    audio_pending_action = pending_action;
    decode_job.submit([media_path](std::stop_token stop) {
        Decoded audio_data;
        audio_data.identity = file_identity(media_path);
        auto buffer = vocsp::decode_audio(media_path, SliceProject::kEditRate);
        if (buffer.empty()) throw std::runtime_error("无法解码音频：" + media_path);
        if (stop.stop_requested()) return audio_data;
        audio_data.peaks = voc::compute_peaks(buffer.mono, 3000).values;
        audio::build_spectrum(buffer.mono, SliceProject::kEditRate, audio_data.spectrum, audio_data.columns, 12, stop);
        if (stop.stop_requested()) return audio_data;
        WavInfo info;
        auto& source = audio_data.info;
        source.source_path = media_path;
        if (wav_info(media_path, info)) {
            source.source_sample_rate = info.sample_rate;
            source.source_channels = info.channels;
            source.source_bits = info.bits;
            source.source_seconds = info.seconds;
        } else {
            source.source_sample_rate = SliceProject::kEditRate;
            source.source_channels = 1;
            source.source_bits = 16;
            source.source_seconds = static_cast<double>(buffer.mono.size()) / SliceProject::kEditRate;
        }
        audio_data.pcm = SliceSamples::analyze(std::move(buffer.mono));
        return audio_data;
    });
}

void SliceWorkbenchPage::poll_audio_load() {
    if (!audio_loading) return;
    auto result = decode_job.poll();
    if (!result) return;
    audio_loading = false;
    const int action = std::exchange(audio_pending_action, 0);
    if (!result->first) {
        last_error = "载入音频失败：" + task_error(result->second);
        return;
    }
    auto& decoded = *result->first;
    if (!decoded.pcm || decoded.pcm->mono.empty()) {
        last_error = "音频解码结果为空";
        return;
    }
    project.pcm = std::move(decoded.pcm);
    project.audio = std::move(decoded.info);
    source_identity = decoded.identity;
    axis().peak_values = std::move(decoded.peaks);
    axis().spectrum_levels.clear();
    axis().spectrum = std::move(decoded.spectrum);
    axis().spectrum_columns = decoded.columns;
    if (project.character.empty()) project.character = roles().character();
    if (project.raw_dir.empty()) project.raw_dir = fields()["swRaw"_id].path();
    if (!project.cuts.empty()) project.recheck();
    axis().view_start = 0.0;
    axis().view_span = std::max(kMinSpan, project.duration());
    playhead = 0.0;
    last_error.clear();
    if (action == 1) start_asr_analysis();
    if (action == 2) start_alignment();
}

void SliceWorkbenchPage::import_cuts(const std::string& path) {
    if (path.empty() || preparing_analysis || audio_loading || asr_running || preprocessing().running || workshop.slice.running) return;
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
    reset_editing();
    source_identity = {};
    project = SliceProject{};
    script_rows.assign(script_blocks.size(), -1);
    linked_blocks = 0;
    axis().peak_values.clear();
    axis().spectrum.clear();
    axis().spectrum_levels.clear();
    axis().spectrum_columns = 0;
    draft_cuts.clear();
    draft_done = 0;
    draft_total = 0;
    draft_stage = 0;
    selected = -1;
    playhead = 0.0;
    axis().view_start = 0.0;
    axis().view_span = kMinSpan;
    last_analysis_summary.clear();
    last_error.clear();
}

void SliceWorkbenchPage::cancel_analysis() {
    if (workshop.slice.running) {
        workshop.cancel_slicing();
        return;
    }
    if (preparing_analysis) prepare_job.cancel();
    if (preprocessing().running) preprocessing().job->cancel();
    if (asr_running) asr_job.cancel();
    if (audio_loading) decode_job.cancel();
    ++analysis_generation;
    audio_pending_action = 0;
    preparing_analysis = preprocessing().running = asr_running = audio_loading = false;
    was_analyzing = false;
    last_analysis_summary = "分析已取消";
}

void SliceWorkbenchPage::clear_loaded_audio() {
    cancel_analysis();
    reset_loaded_audio_state();
}

void SliceWorkbenchPage::accept_analysis(std::vector<SliceCut> cuts, std::vector<std::string> excluded) {
    reset_editing();
    for (auto& cut : cuts)
        if (cut.source_block == 0 && cut.recognized_text.empty()) cut.recognized_text = cut.text;
    project.cuts = std::move(cuts);
    project.excluded = std::move(excluded);
    project.recheck();
    draft_cuts.clear();
    rebuild_links();
    selected = project.cuts.empty() ? -1 : 0;
    last_error.clear();
    last_analysis_summary = std::format("分析完成 · {} 个切片 · {} 段待复核 · {} 条未收录",
        project.cuts.size(), project.review_rows.size(), project.excluded.size());
}

// 仅用于显式导入历史切片目录。新任务直接交付区间，不扫描旧输出。
void SliceWorkbenchPage::import_result() {
    draft_cuts.clear();
    draft_done = 0;
    draft_total = 0;
    draft_stage = 0;
    const auto character = roles().character();
    if (character.empty()) return;
    std::string error;
    if (!project.import_slice_output(fields()["swOutput"_id].path(), character, error)) {
        last_error = error;
        return;
    }
    reset_editing();
    last_analysis_summary = std::format("分析完成 · {} 个切片", project.cuts.size());
    const std::string media = preprocessing().media.empty() ? find_media(path_join(fields()["swRaw"_id].path(), character)) : preprocessing().media;
    load_script(media);
    if (!media.empty()) begin_audio_load(media, 0);
    selected = project.cuts.empty() ? -1 : 0;
    script_view().center_text_selection = true;
    last_error.clear();
}

void SliceWorkbenchPage::select_cut(int index, bool center_texts) {
    if (draft.row >= 0 && index != draft.row) return;
    selected = index >= 0 && index < static_cast<int>(project.cuts.size()) ? index : -1;
    if (center_texts) script_view().center_text_selection = true;
}

int SliceWorkbenchPage::list_size() const {
    return static_cast<int>(review_only ? project.review_rows.size() : project.cuts.size());
}

int SliceWorkbenchPage::list_index(int row) const {
    return review_only ? project.review_rows[row] : row;
}

int SliceWorkbenchPage::selected_row() const {
    if (!review_only) return selected;
    const auto& rows = project.review_rows;
    const auto it = std::lower_bound(rows.begin(), rows.end(), selected);
    return it != rows.end() && *it == selected ? static_cast<int>(it - rows.begin()) : -1;
}

void SliceWorkbenchPage::stop_preview() {
    if (playback().playing && playback().playing_file && workshop.voices.player.playing(playback().playing_file->path)) workshop.voices.player.stop();
    playback().playing = false;
    playback().preparing_preview = false;
    playback().preview_job->cancel();
}

void SliceWorkbenchPage::leave_preview() {
    axis().gesture = {};
    if (!playback().preparing_preview) return;
    playback().preparing_preview = false;
    playback().preview_job->cancel();
}

void SliceWorkbenchPage::play_selected(double speed) {
    if (!project.valid()) return;
    double start = playhead;
    double end = project.duration();
    if (streaming() && draft_selected >= 0 && draft_selected < static_cast<int>(draft_cuts.size())) {
        start = draft_cuts[draft_selected].start;
        end = draft_cuts[draft_selected].end;
    } else if (!streaming() && selected >= 0 && selected < static_cast<int>(project.cuts.size())) {
        const SliceCut& cut = project.cuts[static_cast<std::size_t>(selected)];
        start = (playhead > cut.start + 0.02 && playhead < cut.end - 0.02) ? playhead : cut.start;
        end = cut.end;
    }
    play_range(start, end, speed);
}

void SliceWorkbenchPage::play_range(double start, double end, double speed) {
    if (!project.valid()) return;
    stop_preview();
    start = std::clamp(start, 0.0, project.duration());
    end = std::clamp(end, start, project.duration());
    if (end - start < 0.05) return;
    const std::size_t begin = static_cast<std::size_t>(SliceProject::sample(start));
    const std::size_t finish = static_cast<std::size_t>(SliceProject::sample(end));
    playback().preparing_preview = true;
    playback().preview_job->submit([pcm = project.pcm, start, end, begin, finish, speed](std::stop_token stop) {
        slice_workbench_ui::PlaybackControls::SlicePreview result;
        result.start = start;
        result.end = end;
        const auto clip = std::span{pcm->mono}.subspan(begin, finish - begin);
        result.file = audio::render_preview(clip, SliceProject::kEditRate, speed, stop, result.seconds);
        return result;
    });
}

} // namespace voc::ui
} // extern "C++"
