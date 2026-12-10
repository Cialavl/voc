#include "lib/workflows/application.h"
#include "lib/workflows/support.h"
#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"
#include <algorithm>
#include <cmath>
#include <format>
#include <windows.h>
#include "lib/audio/codec/audio_source.h"
#include "lib/audio/codec/wav_io.h"

namespace voc {

namespace {
bool is_audio_extension(const std::string &ext) {
    static constexpr const char *kExtensions[] = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".wma"};
    for (const char *item : kExtensions)
        if (ext == item)
            return true;
    return false;
}

std::string audio_format_label(const std::string &path) {
    std::string ext = path_extension(path);
    if (!ext.empty() && ext.front() == '.')
        ext.erase(0, 1);
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    return ext;
}

} // namespace

const VoiceProfile *App::voice() const { return library.find(selected_voice); }

const ResultItem *App::result() const {
    for (const auto &r : results)
        if (r.path == selected_result)
            return &r;
    return nullptr;
}

void App::import_script(const std::string& path) {
    if (path.empty()) return;
    script_job_.submit([path, original = script](std::stop_token) {
        if (!path_exists(path) || is_directory(path)) throw std::runtime_error("无法打开台词文件");
        auto text = read_text_file(path);
        constexpr std::size_t editor_limit = 12000;
        if (text.size() > editor_limit) {
            auto last = editor_limit;
            while (last && (static_cast<unsigned char>(text[last]) & 0xc0) == 0x80) --last;
            text.resize(last);
        }
        return ScriptImport{path_filename(path), original, std::move(text)};
    });
}

void App::rescan_library() {
    voice_job_.submit([directory = cfg.voices_dir](std::stop_token) {
        VoiceLibrary found;
        found.scan(directory);
        return found;
    });
}

namespace {
std::vector<ResultItem> scan_results(const std::string &directory, std::stop_token stop) {
    std::vector<ResultItem> results;
    const auto scan = [&](const std::string &dir, const char *module) {
        if (!is_directory(dir))
            return;
        for (const auto &e : list_directory(dir)) {
            if (stop.stop_requested())
                return;
            if (e.directory)
                continue;
            const std::string ext = path_extension(e.name);
            if (!is_audio_extension(ext))
                continue;
            ResultItem r;
            r.path = e.path;
            r.name = e.name;
            r.module = module;
            r.format = audio_format_label(e.path);
            r.bytes = e.size;
            r.write_time = e.write_time;
            if (ext == ".wav") {
                WavInfo info;
                if (wav_info(e.path, info)) {
                    r.seconds = info.seconds;
                    r.sample_rate = info.sample_rate;
                    r.channels = info.channels;
                }
            }
            results.push_back(std::move(r));
        }
    };
    // 模块子目录（新布局）：out\longcat、out\gsv、out\rvc
    scan(path_join(directory, "longcat"), "longcat");
    scan(path_join(directory, "gsv"), "gsv");
    scan(path_join(directory, "rvc"), "rvc");
    // 旧布局：输出根目录的历史文件按龙猫克隆归档
    scan(directory, "longcat");
    std::sort(results.begin(), results.end(),
              [](const ResultItem &a, const ResultItem &b) { return a.write_time > b.write_time; });
    return results;
}
} // namespace

void App::rescan_results() {
    result_job_.submit(
        [directory = cfg.output_dir](std::stop_token stop) { return scan_results(directory, stop); });
}

void App::load_clip(const std::string &path) {
    if (path == wave_path_ && path == clip_path && (clip.valid() || wave_loading_))
        return;
    clip.clear();
    clip_peaks = {};
    wave_path_ = clip_path = path;
    preview_file_.reset();
    play_when_loaded_ = false;
    wave_loading_ = !path.empty();
    wave_job_.submit([path](std::stop_token stop) { return audio::read_preview(path, stop); });
}

void App::poll_assets() {
    if (auto update = script_job_.poll()) {
        if (auto& file = update->first; file && script == file->original) {
            script = std::move(file->text);
            toast("已载入台词：" + file->filename);
        } else if (update->second) toast("读取台词文件失败");
        else toast("台词已被编辑，保留当前内容");
    }
    if (auto update = voice_job_.poll()) {
        if (update->first) {
            library = std::move(*update->first);
            if (!selected_voice.empty() && !voice()) {
                selected_voice.clear();
                invalidate_engine("音色库已变化");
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
                if (!selected_result.empty())
                    select_result(selected_result);
                set_status(library.voices.empty() ? "音色库为空" : "音色库已就绪");
            }
        } else
            append_log("音色库读取失败", 4);
        initial_voice_scan_ = false;
    }
    if (auto update = result_job_.poll()) {
        if (update->first) {
            results = std::move(*update->first);
            if (!selected_result.empty() && !result())
                selected_result.clear();
            if (initial_result_scan_) {
                if (selected_result.empty() && !results.empty())
                    select_result(results.front().path);
                // 冒烟钩子：VOC_GUI_SELECT_RESULT=1 选中第一条输出；也可填文件名片段，选中匹配项
                if (const std::string pick = env_utf8("VOC_GUI_SELECT_RESULT"); !pick.empty()) {
                    const auto matches_filter = [&](const ResultItem &item) {
                        return results_filter.empty() || item.module == results_filter;
                    };
                    const ResultItem *target = nullptr;
                    if (pick != "1") {
                        for (const ResultItem &item : results)
                            if (matches_filter(item) && item.name.find(pick) != std::string::npos) {
                                target = &item;
                                break;
                            }
                    }
                    if (target == nullptr) {
                        for (const ResultItem &item : results)
                            if (matches_filter(item)) {
                                target = &item;
                                break;
                            }
                    }
                    if (target != nullptr)
                        select_result(target->path);
                }
                // 冒烟钩子：VOC_GUI_PLAY_RESULT=1 时对当前选中的结果走一次「试听」路径（校验非 WAV 解码 + 临时
                // WAV）
                if (std::getenv("VOC_GUI_PLAY_RESULT") != nullptr && !selected_result.empty()) {
                    std::string play_error;
                    if (start_result_playback(play_error)) {
                        append_log("试听启动：" + path_filename(clip_path), 0);
                    } else {
                        append_log("试听失败：" + play_error, 3);
                    }
                }
            }
        } else
            append_log("生成记录读取失败", 4);
        initial_result_scan_ = false;
    }
    if (auto update = wave_job_.poll()) {
        wave_loading_ = false;
        if (update->first && update->first->source == clip_path) {
            auto &preview = *update->first;
            clip = std::move(preview.clip);
            clip_peaks = std::move(preview.peaks);
            preview_file_ = std::move(preview.file);
        }
        if (std::exchange(play_when_loaded_, false) && clip_path == selected_result) {
            if (preview_file_ && start_playback(preview_file_->path, clip.duration()))
                clip_playing = true;
            else
                toast("无法解码或播放所选音频");
        }
    }
}

void App::select_voice(const std::string &dir) {
    selected_voice = dir;
    cfg.selected_voice = dir;
    load_clip(path_join(dir, "source.wav"));
    const VoiceProfile *v = voice();
    if (v) {
        out_name = suggested_out_name();
        if ((engine.ready() || engine.loading()) && engine.voice_dir != dir) {
            invalidate_engine("音色已切换");
        } else {
            set_status("已选音色 · " + v->name);
        }
    }
}

void App::select_result(const std::string &path) {
    selected_result = path;
    load_clip(path);
    if (const ResultItem *r = result())
        set_status("结果 · " + r->name);
}

bool App::start_result_playback(std::string &error) {
    const ResultItem *item = result();
    if (item == nullptr) {
        error = "请先选择一条记录";
        return false;
    }
    stop_playback();
    clip_playing = false;
    if (path_extension(item->path) == ".wav") {
        if (!start_playback(item->path, item->seconds)) {
            error = "无法播放该文件";
            return false;
        }
        clip_playing = true;
        clip_path = item->path;
        return true;
    }
    if (wave_path_ != item->path || clip_path != item->path)
        load_clip(item->path);
    if (wave_loading_) {
        play_when_loaded_ = true;
        set_status("正在准备试听");
        return true;
    }
    if (!preview_file_ || !start_playback(preview_file_->path, clip.duration())) {
        error = "无法解码或播放所选音频";
        return false;
    }
    clip_playing = true;
    clip_path = item->path;
    return true;
}

} // namespace voc
