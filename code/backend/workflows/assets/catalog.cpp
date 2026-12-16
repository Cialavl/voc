#include <cmath>
#include <windows.h>

import std;
import voc.audio.codec;
import voc.workflows.catalog;
import voc.workflows.assets.history.result_catalog;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc {

const VoiceProfile* VoiceCatalog::voice() const {
    return library.find(settings.cfg.selected_voice);
}

void VoiceCatalog::select_voice(const std::string& dir, bool reload) {
    if (reload && can_select_voice && !can_select_voice()) {
        settings.feedback.toast("当前任务结束后才能切换音色");
        return;
    }
    settings.cfg.selected_voice = dir;
    if (!initial_voice_scan_) player.load_clip(path_join(dir, "source.wav"));
    if (on_selection) on_selection(reload);
}

void VoiceCatalog::rescan_library() {
    voice_job_.submit([directory = settings.cfg.voices_dir](std::stop_token) {
        VoiceLibrary found;
        found.scan(directory);
        return found;
    });
}

void VoiceCatalog::poll() {
    auto& selected_voice = settings.cfg.selected_voice;
    if (auto update = voice_job_.poll()) {
        if (update->first) {
            library = std::move(*update->first);
            ++library_revision;
            if (!selected_voice.empty() && !voice()) {
                selected_voice.clear();
                if (on_selection) on_selection(false);
            }
            if (initial_voice_scan_) {
                if (selected_voice.empty()) {
                    for (const auto &v : library.voices)
                        if (v.usable()) {
                            select_voice(v.dir);
                            break;
                        }
                } else
                    select_voice(selected_voice);
                settings.feedback.set_status(library.voices.empty() ? "音色库为空" : "音色库已就绪");
            }
        } else
            settings.log.append_log("音色库读取失败", 4);
        initial_voice_scan_ = false;
    }
}

const ResultItem *OutputHistory::result() const {
    for (const auto &r : results)
        if (r.path == selected_result)
            return &r;
    return nullptr;
}

void OutputHistory::rescan_results() {
    result_job_.submit([directory = settings.cfg.output_dir, entries = registered_results](std::stop_token stop) mutable {
        const auto probe = [](const std::string& path, workflows::assets::AudioProbeInfo& out) {
            WavInfo info;
            if (!wav_info(path, info)) return false;
            out.sample_rate = info.sample_rate;
            out.channels = info.channels;
            out.seconds = info.seconds;
            return true;
        };
        // 合并前在后台规范化路径，避免批量转换结束时阻塞窗口。
        workflows::assets::merge_result_items(entries, {});
        workflows::assets::refresh_registered_results(entries, stop, probe);
        auto merged = entries;
        workflows::assets::merge_result_items(merged, workflows::assets::scan_results(directory, stop, probe));
        return ResultScan{std::move(entries), std::move(merged)};
    });
}

void OutputHistory::register_results(const std::vector<std::string>& paths, std::string_view module,
                           std::string_view origin) {
    // 新登记优先，扫描期间再次登记的文件也会进入下一次快照。
    std::vector<ResultItem> fresh;
    fresh.reserve(paths.size());
    for (const auto& path : paths) {
        if (path.empty()) continue;
        ResultItem item;
        item.path = path;
        item.name = path_filename(path);
        item.module = module;
        item.origin = origin;
        item.format = workflows::assets::audio_format_label(path);
        fresh.push_back(std::move(item));
        if (player.wave_path() == path) player.load_clip({});
    }
    registered_results.insert(registered_results.begin(),
        std::make_move_iterator(fresh.begin()), std::make_move_iterator(fresh.end()));
    rescan_results();
}

void OutputHistory::select_result(const std::string& path) {
    selected_result = path;
    player.load_clip(path);
    if (const auto* item = result()) settings.feedback.set_status("结果 · " + item->name);
}

bool OutputHistory::start_result_playback(std::string& error) {
    if (const auto* item = result()) return player.play_result(*item, error);
    error = "请先选择一条记录";
    return false;
}

void OutputHistory::remove(std::string path) {
    if (path.empty() || deleting_) return;
    deleting_ = true;
    player.forget(path);
    removal_.submit([path = std::move(path)](std::stop_token) {
        const auto file = utf8_to_wide(path);
        const DWORD error = DeleteFileW(file.c_str()) ? ERROR_SUCCESS : GetLastError();
        return std::pair{path, error};
    });
}

void OutputHistory::poll() {
    if (auto done = removal_.poll()) {
        deleting_ = false;
        if (!done->first || done->first->second != ERROR_SUCCESS) {
            settings.feedback.toast(done->first ? "删除失败（Windows 错误 " + std::to_string(done->first->second) + "）" : "删除失败");
        } else {
            if (selected_result == done->first->first) selected_result.clear();
            rescan_results();
            settings.feedback.toast("已删除生成结果");
        }
    }
    if (auto update = result_job_.poll()) {
        if (update->first) {
            registered_results = std::move(update->first->registered);
            results = std::move(update->first->merged);
            ++results_revision;
            if (!selected_result.empty() && !result())
                selected_result.clear();
            if (initial_result_scan_) {
                if (selected_result.empty() && !results.empty())
                    select_result(results.front().path);
            }
        } else
            settings.log.append_log("生成记录读取失败", 4);
        initial_result_scan_ = false;
    }
}

void PreviewPlayer::load_clip(const std::string& path) {
    if (path == wave_path_ && (clip_.valid() || wave_loading_)) return;
    clip_.clear();
    peaks_ = {};
    wave_path_ = path;
    preview_file_.reset();
    play_when_loaded_ = false;
    wave_loading_ = !path.empty();
    if (wave_loading_) wave_job_.submit([path](std::stop_token stop) { return audio::read_preview(path, stop); });
    else wave_job_.cancel();
}

bool PreviewPlayer::play(const std::string& path, float seconds) {
    stop();
    if (!start_playback(path, seconds)) return false;
    source_ = path;
    return true;
}

void PreviewPlayer::stop() {
    play_when_loaded_ = false;
    if (active()) stop_playback();
    source_.clear();
    playing_file_.reset();
}

void PreviewPlayer::forget(const std::string& path) {
    if (playing(path)) stop();
    if (wave_path_ == path) load_clip({});
}

bool PreviewPlayer::play_result(const ResultItem& item, std::string& error) {
    stop();
    load_clip(item.path);
    if (path_extension(item.path) == ".wav") {
        if (play(item.path, item.seconds)) return true;
        error = "无法播放该文件";
        return false;
    }
    if (wave_loading_) {
        play_when_loaded_ = true;
        settings_.feedback.set_status("正在准备试听");
        return true;
    }
    if (!preview_file_ || !play(preview_file_->path, clip_.duration())) {
        error = "无法解码或播放所选音频";
        return false;
    }
    source_ = item.path;
    playing_file_ = preview_file_;
    return true;
}

void PreviewPlayer::poll() {
    if (auto error = take_playback_error(); !error.empty()) settings_.feedback.toast(std::move(error));
    if (active() && !playback_active()) stop();
    auto update = wave_job_.poll();
    if (!update) return;
    wave_loading_ = false;
    const bool requested = std::exchange(play_when_loaded_, false);
    if (update->second) {
        std::string message;
        try { std::rethrow_exception(update->second); }
        catch (const std::exception& error) { message = error.what(); }
        catch (...) { message = "无法读取试听音频：" + wave_path_; }
        settings_.log.append_log(message, 4);
        if (requested) settings_.feedback.toast(message);
        return;
    }
    auto& preview = *update->first;
    if (preview.source != wave_path_) return;
    clip_ = std::move(preview.clip);
    peaks_ = std::move(preview.peaks);
    preview_file_ = std::move(preview.file);
    if (!requested) return;
    if (preview_file_ && play(preview_file_->path, clip_.duration())) {
        source_ = wave_path_;
        playing_file_ = preview_file_;
    } else settings_.feedback.toast("无法解码或播放所选音频");
}

} // namespace voc
