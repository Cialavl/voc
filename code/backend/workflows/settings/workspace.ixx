export module voc.workflows.workspace;
import std;
export import voc.tasks.tasks;
export import voc.workflows.app_log;
export import voc.workflows.app_feedback;
export import voc.workflows.settings.config;
export import voc.workflows.assets.models;

export extern "C++" {
namespace voc {

double now_since_start();
std::string env_utf8(const char* name);

class WorkspaceSettings {
public:
    AppConfig cfg;
    ModelCatalog models;
    std::size_t models_revision = 0;
    AppLog log{&now_since_start};
    AppFeedback feedback;
    bool dirty_settings = false;

    void load();
    bool poll_config();
    bool config_loading() const { return load_state_ == State::Loading; }
    bool ready() const { return load_state_ == State::Ready; }
    void save_settings(bool announce = false);
    void poll_save();
    bool saving() const { return saving_; }
    void finish();
    void refresh_models();
    void poll_models(bool refresh_model_catalog = false);
    bool model_catalog_scanning() const { return scanning_models_; }
    void notify(const auto& signal) {
        writes_.emplace().set_completion_signal(signal);
        config_job_.set_completion_signal(signal);
        model_job_.set_completion_signal(signal);
    }

private:
    enum class State { Empty, Loading, Ready, Failed };
    State load_state_ = State::Empty;
    tasks::Latest<AppConfig> config_job_;
    std::optional<tasks::Latest<bool>> writes_;
    bool announce_ = false;
    bool saving_ = false;
    tasks::Latest<ModelCatalog> model_job_;
    std::array<std::string, 14> model_paths_;
    int encoder_ = -1, gsv_version_ = -1, rvc_f0_ = -1, rvc_device_ = -1;
    bool scanning_models_ = false;
    double next_model_scan_ = 0.0;
};

} // namespace voc
}
