export module voc.gui.page_models;
import std;
export import voc.workflows;
export import voc.gui.platform;
export import voc.gui.destinations;

export extern "C++" {
namespace voc::ui {

// 窗口拥有工作流。各页只借用所需字段，命令仍由 GUI 和 CLI 共用的工作流执行。
struct Messages {
    AppLog& log;
    AppFeedback& feedback;

    explicit Messages(voc::App& source) : log(source), feedback(source) {}
    void toast(std::string text) const { feedback.toast(std::move(text)); }
};

struct DataFiles : Messages {
    AppConfig& cfg;
    DialogService& files;

    DataFiles(voc::App& source, DialogService& dialogs)
        : Messages(source), cfg(source.cfg), files(dialogs) {}
};

// 选音色的两个入口共用相同的条件，页面无需持有推理会话。
inline bool voice_selection_enabled(const voc::App& source) {
    return !source.run.active() && !source.engine.loading()
        && !source.runner.busy() && !source.factory.active();
}

class StudioModel : public DataFiles {
    voc::App& actions_;

public:
    StudioModel(voc::App& source, DialogService& dialogs) : DataFiles(source, dialogs), actions_(source) {}

    const VoiceLibrary& library = actions_.library;
    const std::size_t& library_revision = actions_.library_revision;
    const std::string& selected_voice = actions_.selected_voice;
    EngineState& engine = actions_.engine;
    RunState& run = actions_.run;
    ModelCatalog& models = actions_.models;
    std::string& script = actions_.script;
    std::string& out_name = actions_.out_name;
    const std::vector<ResultItem>& results = actions_.results;
    std::string& clip_path = actions_.clip_path;
    bool& clip_playing = actions_.clip_playing;
    bool& dirty_settings = actions_.dirty_settings;

    const VoiceProfile* voice() const { return actions_.voice(); }
    bool can_select_voice() const { return voice_selection_enabled(actions_); }
    void select_voice(const std::string& dir, bool reload = false) { actions_.select_voice(dir, reload); }
    void rescan_library() { actions_.rescan_library(); }
    void import_script(const std::string& path) { actions_.import_script(path); }
    std::string text_trimmed() const { return actions_.text_trimmed(); }
    float estimate_seconds(const std::string& text) const { return actions_.estimate_seconds(text); }
    int estimate_chunks(const std::string& text) const { return actions_.estimate_chunks(text); }
    double eta_seconds() const { return actions_.eta_seconds(); }
    std::string model_summary() const { return actions_.model_summary(); }
    bool engine_loaded_current() const { return actions_.engine_loaded_current(); }
    bool can_load() const { return actions_.can_load(); }
    bool can_unload() const { return actions_.can_unload(); }
    bool load_engine() { return actions_.load_engine(); }
    bool reload_engine() { return actions_.reload_engine(); }
    bool unload_engine() { return actions_.unload_engine(); }
    void invalidate_engine(std::string reason) { actions_.invalidate_engine(std::move(reason)); }
    bool can_run() const { return actions_.can_run(); }
    bool start_run() { return actions_.start_run(); }
    void cancel_run() { actions_.cancel_run(); }
    const ResultItem* result() const { return actions_.result(); }
    void select_result(const std::string& path) { actions_.select_result(path); }
};

class LibraryModel : public Messages {
    voc::App& actions_;

public:
    explicit LibraryModel(voc::App& source) : Messages(source), actions_(source) {}

    const VoiceLibrary& library = actions_.library;
    const std::string& selected_voice = actions_.selected_voice;
    std::string& clip_path = actions_.clip_path;
    const Peaks& clip_peaks = actions_.clip_peaks;
    bool& clip_playing = actions_.clip_playing;
    bool& dirty_settings = actions_.dirty_settings;

    const VoiceProfile* voice() const { return actions_.voice(); }
    bool can_select_voice() const { return voice_selection_enabled(actions_); }
    void select_voice(const std::string& dir, bool reload = false) { actions_.select_voice(dir, reload); }
    void rescan_library() { actions_.rescan_library(); }
    void load_clip(const std::string& path) { actions_.load_clip(path); }
};

class SliceModel : public DataFiles {
    voc::App& actions_;

public:
    SliceModel(voc::App& source, DialogService& dialogs) : DataFiles(source, dialogs), actions_(source) {}

    FactoryState& slice = actions_.slice;
    std::string& slice_input = actions_.slice_input;
    std::string& slice_output = actions_.slice_output;

    bool start_slicing(vocsp::EditorInput input) { return actions_.start_slicing(std::move(input)); }
    void cancel_slicing() { actions_.cancel_slicing(); }
    void rescan_library() { actions_.rescan_library(); }
};

class FactoryModel : public DataFiles {
    voc::App& actions_;

public:
    FactoryModel(voc::App& source, DialogService& dialogs) : DataFiles(source, dialogs), actions_(source) {}

    FactoryState& factory = actions_.factory;
    bool& dirty_settings = actions_.dirty_settings;

    bool start_factory() { return actions_.start_factory(); }
    void cancel_factory() { actions_.cancel_factory(); }
};

class SynthesisModel : public DataFiles {
    voc::App& actions_;

public:
    SynthesisModel(voc::App& source, DialogService& dialogs) : DataFiles(source, dialogs), actions_(source) {}

    GsvState& gsv = actions_.gsv;
    std::string& clip_path = actions_.clip_path;
    bool& clip_playing = actions_.clip_playing;
    bool& dirty_settings = actions_.dirty_settings;

    bool gsv_can_run() const { return actions_.gsv_can_run(); }
    bool start_gsv() { return actions_.start_gsv(); }
    void cancel_gsv() { actions_.cancel_gsv(); }
    void request_gsv_weight_reload() { actions_.request_gsv_weight_reload(); }
};

class GsvTrainingModel : public DataFiles {
    voc::App& actions_;

public:
    GsvTrainingModel(voc::App& source, DialogService& dialogs) : DataFiles(source, dialogs), actions_(source) {}

    std::optional<voc::App::GpuSupport>& gsv_support = actions_.gsv_support;

    bool gsv_busy() const { return actions_.gsv_busy(); }
    bool gsv_training_busy() const { return actions_.gsv_training_busy(); }
    TrainingStatus gsv_training_status() const { return actions_.gsv_training_status(); }
    void start_gsv_training(gsv::train::TrainingJobOptions options, std::string label, bool gpu) {
        actions_.start_gsv_training(std::move(options), std::move(label), gpu);
    }
    void cancel_gsv_training() { actions_.cancel_gsv_training(); }
    void probe_gsv_device() { actions_.probe_gsv_device(); }
};

class ConversionModel : public DataFiles {
    voc::App& actions_;

public:
    ConversionModel(voc::App& source, DialogService& dialogs) : DataFiles(source, dialogs), actions_(source) {}

    RvcState& rvc = actions_.rvc;
    std::string& rvc_input = actions_.rvc_input;
    std::vector<std::string>& rvc_inputs = actions_.rvc_inputs;
    bool& rvc_batch_overwrite = actions_.rvc_batch_overwrite;
    bool& rvc_batch_recursive = actions_.rvc_batch_recursive;
    RvcToolState& rvc_tool = actions_.rvc_tool;
    SeparationJob& rvc_separation = actions_.rvc_separation;
    bool& clip_playing = actions_.clip_playing;
    bool& dirty_settings = actions_.dirty_settings;

    bool converting() const { return actions_.rvc_runner.busy(); }
    bool unload_model() { return actions_.rvc_runner.unload_model(); }
    bool rvc_can_run() const { return actions_.rvc_can_run(); }
    bool start_rvc() { return actions_.start_rvc(); }
    void cancel_rvc() { actions_.cancel_rvc(); }
    void request_rvc_speakers(std::string path) { actions_.request_rvc_speakers(std::move(path)); }
    auto poll_rvc_speakers() { return actions_.poll_rvc_speakers(); }
    void probe_rvc_output_formats() { actions_.probe_rvc_output_formats(); }
    bool start_rvc_model_tool(RvcModelToolOptions options) {
        return actions_.start_rvc_model_tool(std::move(options));
    }
    void cancel_rvc_model_tool() { actions_.cancel_rvc_model_tool(); }
};

class RealtimeModel : public DataFiles {
    voc::App& actions_;

public:
    RealtimeModel(voc::App& source, DialogService& dialogs) : DataFiles(source, dialogs), actions_(source) {}

    RealtimeState& realtime = actions_.realtime;
    bool& dirty_settings = actions_.dirty_settings;

    bool realtime_can_run() const { return actions_.realtime_can_run(); }
    bool start_realtime() { return actions_.start_realtime(); }
    void stop_realtime() { actions_.stop_realtime(); }
};

class TrainingModel : public DataFiles {
    voc::App& actions_;

public:
    TrainingModel(voc::App& source, DialogService& dialogs) : DataFiles(source, dialogs), actions_(source) {}

    RvcTrainState& rvc_train = actions_.rvc_train;
    bool& dirty_settings = actions_.dirty_settings;

    std::string rvc_train_base_path() const { return actions_.rvc_train_base_path(); }
    std::string rvc_train_discriminator_path() const { return actions_.rvc_train_discriminator_path(); }
    bool rvc_train_can_run(RvcTrainStage stage) const { return actions_.rvc_train_can_run(stage); }
    bool start_rvc_train(RvcTrainStage stage) { return actions_.start_rvc_train(stage); }
    void cancel_rvc_train() { actions_.cancel_rvc_train(); }
};

class ResultsModel : public Messages {
    voc::App& actions_;

public:
    explicit ResultsModel(voc::App& source) : Messages(source), actions_(source) {}

    AppConfig& cfg = actions_.cfg;
    const std::vector<ResultItem>& results = actions_.results;
    std::string& selected_result = actions_.selected_result;
    AudioClip& clip = actions_.clip;
    const Peaks& clip_peaks = actions_.clip_peaks;
    std::string& clip_path = actions_.clip_path;
    bool& clip_playing = actions_.clip_playing;

    const ResultItem* result() const { return actions_.result(); }
    void select_result(const std::string& path) { actions_.select_result(path); }
    void rescan_results() { actions_.rescan_results(); }
    bool start_result_playback(std::string& error) { return actions_.start_result_playback(error); }
};

class SettingsModel : public DataFiles {
    voc::App& actions_;

public:
    SettingsModel(voc::App& source, DialogService& dialogs) : DataFiles(source, dialogs), actions_(source) {}

    EngineState& engine = actions_.engine;
    const GsvState& gsv = actions_.gsv;
    ModelCatalog& models = actions_.models;
    bool& dirty_settings = actions_.dirty_settings;

    bool editing_locked() const {
        return actions_.runner.busy() || actions_.run.active() || actions_.factory.active();
    }
    bool save_settings() { return actions_.save_settings(); }
    const VoiceProfile* voice() const { return actions_.voice(); }
    void rescan_library() { actions_.rescan_library(); }
    void rescan_results() { actions_.rescan_results(); }
    void refresh_models() { actions_.refresh_models(); }
    bool engine_loaded_current() const { return actions_.engine_loaded_current(); }
    bool can_load() const { return actions_.can_load(); }
    bool can_unload() const { return actions_.can_unload(); }
    bool load_engine() { return actions_.load_engine(); }
    bool reload_engine() { return actions_.reload_engine(); }
    bool unload_engine() { return actions_.unload_engine(); }
    void invalidate_engine(std::string reason) { actions_.invalidate_engine(std::move(reason)); }
};

} // namespace voc::ui
}
