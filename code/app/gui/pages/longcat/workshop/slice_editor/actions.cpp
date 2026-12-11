module;
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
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
import voc.foundation.text;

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

} // namespace voc::ui
} // extern "C++"
