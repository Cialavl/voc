export module voc.workflows.longcat;
import std;
export import voc.workflows.workshop;
export import voc.inference.longcat;
export import voc.workflows.synthesis.longcat.plan;

export extern "C++" {
namespace voc {

using Phase = workflows::longcat::Phase;

const char* phase_title(Phase p);

struct RunState {
    Phase phase = Phase::Idle;
    int step = 0;
    int steps = 0;
    int chunk = 0;              // 当前段（1 起；0 = 分段计划还没到）
    int chunks = 0;             // 总段数（0 = 尚未规划）
    double total_seconds = 0.0; // 计划预计音频总时长（秒）
    float chunk_seconds = 0.0f; // 当前段预计音频时长（秒）
    float step_seconds = 0.0f;
    double started_at = 0.0;
    double ended_at = 0.0;
    float progress = 0.0f;   // 目标进度 0..1

    bool ok = false;
    std::string error;
    std::string out_path;

    bool active() const {
        return phase != Phase::Idle && phase != Phase::Done && phase != Phase::Failed && phase != Phase::Cancelled;
    }
    double elapsed() const { return (ended_at > 0.0 ? ended_at : now_seconds()) - started_at; }
    static double now_seconds();
};
// 模型 / 音色加载状态：与生成分离，由用户显式触发「加载模型」
struct EngineState {
    enum class State { Idle, Loading, Ready, Failed };

    State state = State::Idle;
    std::string stage_text = "未加载";   // 加载阶段的文案
    std::string models_dir;              // 已加载的模型目录
    std::string voice_dir;               // 已加载（已编码）的音色目录
    std::string encoder;                 // 已加载的 VAE 编码器文件名
    std::string error;
    double started_at = 0.0;
    double done_at = 0.0;
    float progress = 0.0f;               // 加载进度 0..1

    bool loading() const { return state == State::Loading; }
    bool ready() const { return state == State::Ready; }
    bool failed() const { return state == State::Failed; }
};

struct LongCat {
    WorkspaceSettings& settings;
    VoiceCatalog& voices;
    OutputHistory& history;
    const FactoryState& factory;
    LongCat(WorkspaceSettings& prefs, VoiceCatalog& catalog, OutputHistory& output, const FactoryState& batch);
    ~LongCat();
    inference::longcat::LongCatSession runner;   // LongCat 服务会话：后台任务/事件队列由服务拥有，宿主线程 drain
    RunState run;
    EngineState engine;              // 模型加载状态（与 run 分开）
    std::string out_name;
    // —— 模型加载（与生成分开）——
    bool load_engine(bool discard_previous = false);                         // 只加载模型 + 编码音色，不生成
    bool reload_engine();                       // 强制卸载后重新加载
    void invalidate_engine(std::string reason); // 模型目录 / 音色 / 编码器变化后调用
    bool engine_loaded_current() const;         // 已加载状态是否匹配当前配置
    bool can_load() const;
    bool can_unload() const;                    // 已加载且引擎空闲 → 可卸载
    bool unload_engine();                       // 卸载模型（释放内存，保留配置）
    std::string model_summary() const;          // 例：dit_lt256_pkg · LT=256 TL=256
    bool start_run();
    void cancel_run();
    void import_script(const std::string& path);
    bool engine_ready() const;             // 模型目录就位（引擎已编进本进程）
    float estimate_seconds(const std::string& text) const;
    int estimate_chunks(const std::string& text) const;
    double eta_seconds() const;
    std::string suggested_out_name() const;
    std::string text_trimmed() const;
    bool can_run() const;
    bool editing_locked() const { return runner.busy() || run.active() || factory.active(); }
    bool can_select_voice() const { return !editing_locked() && !engine.loading(); }
    void poll();
    void notify(const auto& signal) {
        runner.set_completion_signal(signal);
        script_job_.set_completion_signal(signal);
    }

private:
    void voice_changed(bool reload_if_ready);
    void apply_loaded(bool ok, bool cancelled, const std::string& error);
    void flush_invalidate();
    struct ScriptImport { std::string filename, original, text; };
    tasks::Latest<ScriptImport> script_job_;
    bool invalidate_pending_ = false;
    std::string invalidate_reason_;

    void apply_update(const inference::longcat::Update& update);
    void apply_stage(inference::longcat::Stage stage);
    void finish_run(bool ok, bool cancelled, const std::string& error);
};

} // namespace voc
}
