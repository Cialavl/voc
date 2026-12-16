export module voc.workflows.gsv;
import std;
export import voc.workflows.catalog;
export import voc.compute.gsv.synthesis;
export import voc.compute.gsv.synthesis_service;
export import voc.training.service;

export extern "C++" {
namespace voc {

struct GsvState {
    unsigned semantic_blocks = 0;
    enum class Phase { Idle, Loading, Preparing, Generating, Done, Failed, Cancelled };

    Phase phase = Phase::Idle;
    std::string phase_text;
    bool running = false;       // 加载/编码参考音/生成任一阶段进行中
    float progress = 0.0f;      // 目标进度 0..1

    bool done = false;
    bool failed = false;
    bool loaded = false;        // gsv 模型已加载
    bool reference_ready = false;  // 参考音已编码
    std::string error;
    std::string out_path;
    double audio_seconds = 0.0;
    double started_at = 0.0;
    double ended_at = 0.0;
    int chunks = 0;             // 分段计划总段数
    int chunk = 0;              // 当前段（1 起）
    std::deque<LogLine> lines;  // 本页日志（与主日志分开）

    bool active() const { return running; }
    double elapsed() const { return (ended_at > 0.0 ? ended_at : now_seconds()) - started_at; }
    static double now_seconds();
};

struct GsvSynthesis {
    WorkspaceSettings& settings;
    OutputHistory& history;
    GsvSynthesis(WorkspaceSettings& prefs, OutputHistory& output) : settings(prefs), history(output) {}
    ~GsvSynthesis();
    GsvState gsv;
    bool gsv_training_busy() const { return training_job.busy(); }
    TrainingStatus gsv_training_status() const { return training_job.snapshot(); }
    void start_gsv_training(gsv::train::TrainingJobOptions options, std::string label, bool gpu_available);
    void cancel_gsv_training() { training_job.cancel(); }
    struct GpuSupport { bool infer = false, train = false; std::string error; };
    std::optional<GpuSupport> gsv_support;
    void probe_gsv_device();
    bool gsv_busy() const;
    bool gsv_models_ready() const;      // 模型目录文件齐全
    bool gsv_can_run() const;
    bool start_gsv();                   // 加载/编码参考音/生成 自动串接
    void request_gsv_weight_reload();
    void cancel_gsv();
    void poll_gsv();
    void poll_training();
    void notify(const auto& signal) {
        training_job.set_completion_signal(signal);
        gsv_session_.set_completion_signal(signal);
        gpu_probe_.set_completion_signal(signal);
        gsv_frontend_job_.set_completion_signal(signal);
    }

private:
    void poll_gsv_cpu();
    void poll_gsv_gpu();
    voc::compute::gsv::Request make_gsv_request() const;
    TrainingJob training_job;
    inference::GsvSynthesisSession gsv_session_;
    voc::compute::gsv::Request gsv_req_;
    void log_gsv_cpu_mode(inference::GsvCpuMode mode);
    void report_gsv_fallback(const inference::GsvStart& started);
    tasks::Latest<GpuSupport> gpu_probe_;
    bool probing_gpu_ = false, waiting_gsv_start_ = false;
    bool gsv_weight_reload_pending_ = false;
    struct GsvFrontendResult {
        std::string models, frontend, warning;
        bool preload = false;
    };
    tasks::Latest<GsvFrontendResult> gsv_frontend_job_;
    bool preparing_gsv_frontend_ = false;
    void prepare_gsv_frontend(bool preload);
    bool start_prepared_gsv();
    bool gsv_preloading_ = false;
    void preload_gsv_weights();
    void finish_gsv_preload();
};

} // namespace voc
}
