export module voc.workflows.catalog;
import std;
export import voc.workflows.workspace;
export import voc.audio.playback.preview;
export import voc.workflows.assets.history.result_catalog;
export import voc.workflows.assets.voices.voice_library;

export extern "C++" {
namespace voc {

// 波形来源、播放来源和列表选中项各自独立。只有播放器能发布正在试听的文件。
struct PlaybackFixture;
class PreviewPlayer {
    friend struct PlaybackFixture;
public:
    explicit PreviewPlayer(WorkspaceSettings& settings) : settings_(settings) {}
    ~PreviewPlayer() { stop(); }
    void load_clip(const std::string& path);
    bool play(const std::string& path, float seconds = 0.f);
    void stop();
    void forget(const std::string& path);
    bool play_result(const ResultItem& item, std::string& error);
    bool playing(std::string_view path) const { return !path.empty() && source_ == path; }
    bool active() const { return !source_.empty(); }
    const std::string& source() const { return source_; }
    const std::string& wave_path() const { return wave_path_; }
    const AudioClip& clip() const { return clip_; }
    const Peaks& peaks() const { return peaks_; }
    void poll();
    void notify(const auto& signal) { wave_job_.set_completion_signal(signal); }

private:
    WorkspaceSettings& settings_;
    std::string source_;
    AudioClip clip_;
    Peaks peaks_;
    std::shared_ptr<audio::PreviewFile> playing_file_;
    tasks::Latest<audio::Preview> wave_job_;
    std::shared_ptr<audio::PreviewFile> preview_file_;
    std::string wave_path_;
    bool wave_loading_ = false, play_when_loaded_ = false;
};

struct OutputHistory {
    WorkspaceSettings& settings;
    PreviewPlayer& player;
    OutputHistory(WorkspaceSettings& prefs, PreviewPlayer& audio) : settings(prefs), player(audio) {}

    std::string selected_result;
    std::size_t results_revision = 0;
    std::vector<ResultItem> results;
    void register_results(const std::vector<std::string>& paths, std::string_view module, std::string_view origin);
    void rescan_results();
    void select_result(const std::string& path);
    const ResultItem* result() const;
    bool start_result_playback(std::string& error);
    bool initial_results_loading() const { return initial_result_scan_; }
    void poll();
    void remove(std::string path);
    void notify(const auto& signal) {
        result_job_.set_completion_signal(signal);
        removal_.set_completion_signal(signal);
    }

private:
    // 本次运行登记的自定义目录产物。后台与默认目录扫描结果按路径合并。
    std::vector<ResultItem> registered_results;
    bool initial_result_scan_ = true;
    tasks::Latest<std::pair<std::string, unsigned long>> removal_;
    bool deleting_ = false;
    struct ResultScan {
        std::vector<ResultItem> registered;
        std::vector<ResultItem> merged;
    };
    tasks::Latest<ResultScan> result_job_;
};

struct VoiceCatalog {
    WorkspaceSettings& settings;
    PreviewPlayer& player;
    VoiceCatalog(WorkspaceSettings& prefs, PreviewPlayer& audio) : settings(prefs), player(audio) {}
    VoiceLibrary library;
    std::size_t library_revision = 0;
    std::function<bool()> can_select_voice;
    std::function<void(bool)> on_selection;
    void select_voice(const std::string& dir, bool reload_if_ready = false);
    const VoiceProfile* voice() const;
    void rescan_library();
    void poll();
    void notify(const auto& signal) { voice_job_.set_completion_signal(signal); }
    bool initial_voices_loading() const { return initial_voice_scan_; }

private:
    bool initial_voice_scan_ = true;
    tasks::Latest<VoiceLibrary> voice_job_;
};

} // namespace voc
}
