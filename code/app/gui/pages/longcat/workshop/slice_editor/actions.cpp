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

void SliceWorkbenchPage::load_script(const std::string& media) {
    script_path.clear();
    script_error.clear();
    script_blocks.clear();
    text_scroll = 0.f;
    show_excluded = false;
    try {
        // 导入工程优先找原音频旁的台词。预处理音频在临时目录，回到素材目录取原稿。
        const auto dir = path_join(project.raw_dir.empty() ? raw_dir : project.raw_dir, character);
        const auto source = media.empty() ? project.audio.source_path : media;
        if (!source.empty() && source != processed_media && is_directory(path_parent(source)))
            script_path = slice_analysis::find_transcript(path_parent(source), source, character, script_error);
        if (script_path.empty() && script_error.empty() && !character.empty() && is_directory(dir))
            script_path = slice_analysis::find_transcript(dir, find_media(dir), character, script_error);
        if (!script_path.empty()) {
            script_blocks = vocsp::split_blocks(read_text_file(script_path));
            if (script_blocks.empty()) script_error = "原文为空或无法读取，请检查 TXT 文件";
        }
    } catch (const std::exception& ex) {
        script_error = std::string("读取台词失败：") + ex.what();
    }
    rebuild_links();
    center_text_selection = true;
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
    center_text_selection = true;
    show_excluded = false;
    playhead = cut.start;
    if (cut.start < view_start || cut.end > view_start + view_span)
        view_start = std::clamp(cut.start - .2 * view_span, 0., std::max(0., project.duration() - view_span));
    requestFrame();
}

void SliceWorkbenchPage::select_script(int block) {
    if (block < 0 || block >= static_cast<int>(script_rows.size()) || draft.row >= 0) return;
    const int row = script_rows[block];
    if (row < 0) {
        model_->toast(was_analyzing ? "正在对齐，请等待这一句的识别结果" :
            project.cuts.empty() ? "点击「按原文对齐」生成对应区间" : "这句原文还没有对应区间");
        return;
    }
    focus_row(row);
    center_text_selection = false;
    last_interval_selected = -2;
}

void SliceWorkbenchPage::start_analysis() {
    if (model_->slice.running || preprocess_running.load() || asr_running.load() || preparing_analysis) return;
    if (draft.row >= 0 || importing || audio_loading) return;
    draft_cuts.clear();
    draft_done = 0;
    draft_total = 0;
    draft_stage = 0;
    if (!is_directory(raw_dir)) {
        last_error = "原始素材目录不存在";
        return;
    }
    // R18：角色/媒体扫描、原稿读取与分析前快照写入都移到后台任务（大目录/慢存储不再阻塞 UI）。
    // 提交时冻结本次请求的输入（目录、角色、开关、工程快照），返回时按代次决定是否应用。
    const std::uint64_t generation = ++analysis_generation;
    preparing_analysis = true;
    last_error.clear();
    const std::string raw = raw_dir;
    const std::string out = output_dir;
    const std::string current_character = character;
    const int current_index = character_index;
    const bool force = force_asr;
    const bool use_preprocess = use_uvr || use_denoise;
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
            if (is_directory(raw)) {
                for (const auto& entry : list_directory(raw))
                    if (entry.directory) prep.characters.push_back(entry.name);
            }
            std::sort(prep.characters.begin(), prep.characters.end());
            if (prep.characters.empty()) {
                prep.script_error = "目录下没有角色子文件夹";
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
                prep.script_error = "该角色目录下没有可解码的媒体文件";
                return prep;
            }
            // 与 load_script 相同的原稿查找规则（优先媒体旁同名 TXT，再角色目录），只是在后台读文件。
            const auto script_dir = path_join(snapshot.raw_dir.empty() ? raw : snapshot.raw_dir, prep.character);
            std::string script_error;
            if (!prep.media_path.empty() && is_directory(path_parent(prep.media_path)))
                prep.script_path = slice_analysis::find_transcript(path_parent(prep.media_path), prep.media_path,
                                                                   prep.character, script_error);
            if (prep.script_path.empty() && script_error.empty() && is_directory(script_dir))
                prep.script_path = slice_analysis::find_transcript(script_dir, find_media(script_dir),
                                                                   prep.character, script_error);
            prep.script_error = script_error;
            if (!prep.script_path.empty()) {
                prep.script_blocks = vocsp::split_blocks(read_text_file(prep.script_path));
                if (prep.script_blocks.empty()) prep.script_error = "原文为空或无法读取，请检查 TXT 文件";
            }
            if (!force && !prep.script_error.empty()) return prep;
            prep.text_path = force ? std::string{} : prep.script_path;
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
        prep.raw_dir != raw_dir || prep.output_dir != output_dir)
        return;
    apply_analysis_prep(std::move(prep));
}

void SliceWorkbenchPage::apply_analysis_prep(AnalysisPrep prep) {
    characters = std::move(prep.characters);
    character_items.clear();
    for (const auto& name : characters) character_items.push_back(name.c_str());
    if (characters.empty()) {
        last_error = "目录下没有角色子文件夹";
        return;
    }
    if (!prep.character.empty()) {
        const auto it = std::ranges::find(characters, prep.character);
        character = prep.character;
        character_index = it == characters.end() ? 0 : static_cast<int>(it - characters.begin());
    }
    // 后台已读好原稿：直接替换脚本状态（不再在 UI 线程读文件/扫目录）。
    script_path = prep.script_path;
    script_error = prep.script_error;
    script_blocks = std::move(prep.script_blocks);
    rebuild_links();
    center_text_selection = true;
    if (!prep.force_asr && !script_error.empty()) {
        last_error = script_error;
        return;
    }
    if (!prep.snapshot_error.empty()) {
        last_error = "保存精修快照失败：" + prep.snapshot_error;
        return;
    }
    if (!prep.snapshot_path.empty()) model_->toast("已保留精修快照：" + prep.snapshot_path);
    processed_media.clear();
    stop_preview();
    last_error.clear();
    preprocess_text_path = prep.text_path;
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
    model_->slice_input = raw_dir;
    model_->slice_output = output_dir;
    model_->cfg.raw_dir = raw_dir;
    was_analyzing = true;
    if (!model_->start_slicing({character, project.audio.source_path, preprocess_text_path, project.pcm})) {
        was_analyzing = false;
        last_error = "切片线程启动失败";
    }
}

void SliceWorkbenchPage::refresh_uvr_presets() {
    const std::string models_dir = model_->cfg.gsv_uvr.empty()
        ? AppConfig::auto_gsv_uvr()
        : model_->cfg.gsv_uvr;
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
    const std::string role = character;
    const std::string output_root = output_dir;
    const bool do_uvr = use_uvr;
    const bool do_denoise = use_denoise;
    const std::size_t preset_index = static_cast<std::size_t>(std::clamp(uvr_preset_index, 0,
        std::max(0, static_cast<int>(uvr_preset_paths.size()) - 1)));
    const std::string uvr_weight = uvr_preset_paths.empty() ? std::string() : utf8_path(uvr_preset_paths[preset_index]);
    const std::string uvr_name = uvr_preset_names.empty() ? std::string("UVR") : uvr_preset_names[preset_index];
    const std::string uvr_device_value = model_->cfg.uvr_device == 0 ? "cpu" : (model_->cfg.uvr_device == 1 ? "cuda" : "auto");
    const std::string denoise_device_value = model_->cfg.denoise_device == 0 ? "cpu" : (model_->cfg.denoise_device == 1 ? "cuda" : "auto");
    slice_analysis::PreprocessRequest request{media, role, output_root, denoise_weights, do_uvr, do_denoise,
        uvr_weight, uvr_name, uvr_device_value, denoise_device_value};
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
    // 只在本次预处理音频就绪后派发一次，不能在旧 PCM 上先启动 ASR。
    reset_loaded_audio_state();
    begin_audio_load(processed_media, preprocess_text_path.empty() ? 1 : 2);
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
    if (model_->cfg.whisper_model.empty() || !path_exists(model_->cfg.whisper_model)) {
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
    asr_thread.submit([this, pcm = project.pcm, model = model_->cfg.whisper_model,
        use_gpu = model_->cfg.asr_gpu, vad = model_->cfg.vad_model,
        cache = path_join(output_dir, ".asr-cache")](std::stop_token token) {
        const auto phase = [this](std::string text) {
            const std::scoped_lock lock(asr_mutex);
            asr_phase = std::move(text);
        };
        try {
            auto cuts = slice_analysis::transcribe(*pcm, model, use_gpu, token, phase, vad, cache);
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
            cuts = std::move(asr_cuts);
            error = asr_error;
            asr_cuts.clear();
        }
        if (!error.empty()) {
            last_error = error;
            was_analyzing = false;
            return;
        }
        accept_analysis(std::move(cuts), {});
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
    pending_identity = file_identity(media_path);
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
    source_identity = pending_identity;
    peak_values = std::move(peaks);
    spectrum_levels.clear();
    spectrum = std::move(spectrum_data);
    spectrum_columns = columns;
    spectrum_bands = bands;
    project.audio.source_path = audio_path_pending;
    if (project.character.empty()) project.character = character;
    if (project.raw_dir.empty()) project.raw_dir = raw_dir;
    if (!project.cuts.empty()) project.recheck();
    view_start = 0.0;
    view_span = std::max(kMinSpan, project.duration());
    playhead = 0.0;
    last_error.clear();
    if (audio_next_path.empty() && !audio_next_reset_project) {
        const int action = std::exchange(audio_pending_action, 0);
        if (action == 1) start_asr_analysis();
        if (action == 2) start_alignment();
    }
    start_pending_audio_load();
}

void SliceWorkbenchPage::import_cuts(const std::string& path) {
    if (path.empty() || audio_loading || asr_running || preprocess_running || model_->slice.running) return;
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
    peak_values.clear();
    spectrum.clear();
    spectrum_levels.clear();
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
    // R18：目录/角色已切换，后台准备结果不再有效，先取消（代次校验仍会兜底丢弃迟到结果）。
    prepare_job.cancel();
    preparing_analysis = false;
    if (audio_loading.load()) {
        // 旧音频还在后台解码：等它结束后再清，不能从 UI 线程并发改 project。
        audio_next_reset_project = true;
        audio_next_path.clear();
        audio_next_action = 0;
        return;
    }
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
    if (character.empty() && !characters.empty())
        character = characters[static_cast<std::size_t>(std::clamp(character_index, 0, static_cast<int>(characters.size()) - 1))];
    if (character.empty()) return;
    std::string error;
    if (!project.import_slice_output(output_dir, character, error)) {
        last_error = error;
        return;
    }
    reset_editing();
    last_analysis_summary = std::format("分析完成 · {} 个切片", project.cuts.size());
    const std::string media = processed_media.empty() ? find_media(path_join(raw_dir, character)) : processed_media;
    load_script(media);
    if (!media.empty()) begin_audio_load(media, 0);
    selected = project.cuts.empty() ? -1 : 0;
    center_text_selection = true;
    last_error.clear();
}

void SliceWorkbenchPage::select_cut(int index, bool center_texts) {
    if (draft.row >= 0 && index != draft.row) return;
    selected = index >= 0 && index < static_cast<int>(project.cuts.size()) ? index : -1;
    if (center_texts) center_text_selection = true;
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
    if (playing) stop_playback();
    playing = false;
    preparing_preview = false;
    preview_job.cancel();
}

void SliceWorkbenchPage::leave_preview() {
    gesture = {};
    if (!preparing_preview) return;
    preparing_preview = false;
    preview_job.cancel();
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
