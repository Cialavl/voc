export module voc.workflows.conversion;
import std;
export import voc.training.service;
export import voc.workflows.catalog;
export import voc.inference.service.rvc;
export import voc.inference.service.rvc.model_tools;
export import voc.workflows.controllers.rvc_model_tool;
export import voc.workflows.enhancement.separation_job;

export extern "C++" {
namespace voc {

struct RvcState {
    bool running = false;
    std::string phase = "待命";   // 阶段文案（准备 / 加载模型 / 推理中 / 完成）
    float progress = 0.0f;        // 目标进度 0..1

    bool done = false;
    bool failed = false;
    std::string error;
    std::string out_path;
    float audio_seconds = 0.0f;   // 输出音频时长（批量时所有产物之和）
    double elapsed_seconds = 0.0;
    std::deque<LogLine> lines;    // 独立于主日志
    // —— 目录批处理（task-32；单文件时 batch=false, total=1）——
    bool batch = false;
    int batch_total = 0;
    int batch_ok = 0;
    int batch_skipped = 0;
    int batch_failed = 0;
    std::vector<std::string> batch_outputs;    // 成功写出的产物（进生成记录）
    std::vector<std::string> batch_failures;   // "<输入>：<错误>"
    std::string summary;                       // 结束汇总文案

    bool active() const { return running; }
};

// RVC 训练页状态（纯 C++ 训练链）
struct RvcTrainState {
    bool running = false;
    std::string phase = "待命";
    float progress = 0.0f;

    bool done = false;
    bool failed = false;
    bool cancelled = false;
    std::string error;
    std::string model_path;
    std::string index_path;
    std::string dataset_manifest;
    std::string checkpoint_dir;
    std::filesystem::file_time_type dataset_modified{};
    int segments = 0;
    int epoch = 0;
    int epochs = 0;
    float loss = 0.0F;
    float mel_loss = 0.0F;
    RvcTrainDiagnostics diagnostics;
    double elapsed_seconds = 0.0;
    std::deque<LogLine> lines;
    // —— R07/R13/R22：训练有效更新、实际设备与取消终态（WS3 从 RvcTrainOutcome 映射，纯增字段）——
    std::string device;                    // 实际执行设备："cpu" / "cuda" / "cuda:N"；空 = 未知
    int device_index = -1;                 // 实际使用的 CUDA 卡号；CPU/未知 = -1
    std::string device_fallback_reason;    // 从 CUDA 回退 CPU 的结构化原因（未回退为空）
    std::int64_t effective_updates = 0;    // 本次训练实际执行的 optimizer.step() 次数
    std::int64_t skipped_updates = 0;      // AMP 因非有限梯度跳过的更新次数
    std::int64_t pending_gradients = 0;    // 结束时已累积但尚未 step 的批次数
    bool deliverable = false;              // 本次成功是否产出可交付产物（零有效更新 = false）
    bool no_effective_update = false;      // 训练结束但本次有效更新为 0（不发布权重，仅诊断断点）
    bool cancel_requested = false;         // 宿主已请求取消（与最终完成/已停止区分）
    int terminal = 0;                      // RvcTrainTerminal 枚举值（0=Failed,1=Completed,2=CompletedAfterCancelRequest,3=Stopped,4=NoEffectiveUpdate）

    bool active() const { return running; }
};

// RVC 实时变声页状态（src/audio/realtime_host 线程 → UI 只读镜像；由 RealtimeConversion 读取）
struct RealtimeState {
    bool running = false;    // 主机 worker 线程忙（加载或运行）
    bool loading = false;
    bool ready = false;
    bool failed = false;
    std::string phase = "待命";
    std::string error;
    std::string input_device;
    std::string output_device;
    std::string device_label;   // 例："CUDA fp16 · ... + CUDA Graph"
    std::string f0_name = "rmvpe";
    std::string mode_name = "输出变声";
    std::string index_path;
    int sample_rate = 0;
    int block_frames = 0;
    int buffer_frames = 0;
    bool exclusive = false;
    bool cuda = false;
    bool fp16 = false;
    bool cuda_graphs = false;
    std::uint64_t captured_blocks = 0;
    std::uint64_t processed_blocks = 0;
    std::uint64_t rendered_blocks = 0;
    std::uint64_t dropped_blocks = 0;
    std::uint64_t underrun_blocks = 0;
    double last_infer_ms = 0.0;
    double avg_infer_ms = 0.0;
    double max_infer_ms = 0.0;
    double output_latency_ms = 0.0;
    double algo_latency_ms = 0.0;
    double elapsed_seconds = 0.0;

};

// 构造检查条件不访问磁盘。界面取最近一次异步检查结果，提交时复用同一套规则复核。
struct RvcInputs {
    std::string root;
    std::vector<std::string> files;
    std::string prepared_dataset;
    bool complete = true;
    bool operator==(const RvcInputs&) const = default;
    bool valid() const;
};

class RvcInputCheck {
public:
    bool available(RvcInputs inputs);
    void notify(const auto& signal) { check_.set_completion_signal(signal); }

private:
    RvcInputs requested_;
    tasks::Latest<bool> check_;
    double next_check_ = 0;
    bool valid_ = false, checking_ = false;
};

using RvcModelToolController = BasicRvcModelToolController<RvcModelToolRunner>;

struct RvcConversion {
    WorkspaceSettings& settings;
    OutputHistory& history;
    RvcConversion(WorkspaceSettings& prefs, OutputHistory& output)
        : settings(prefs), history(output), tools(prefs.log, prefs.feedback) {}
    ~RvcConversion() {
        rvc_runner.cancel();
        rvc_separation.cancel();
    }
    RvcRunner rvc_runner;
    RvcState rvc;
    std::string rvc_input;   // RVC 页输入音频或目录（运行期状态，不持久化）
    std::vector<std::string> rvc_inputs;  // 从不同目录选取的批量文件
    // 批量转换选项（页面勾选框写入；仅运行期状态，不持久化）
    bool rvc_batch_recursive = false;
    bool rvc_batch_overwrite = true;
    RvcModelToolController tools;
    SeparationJob rvc_separation;
    RvcInputs inputs() const;
    RvcInputCheck validation;
    bool available();
    bool rvc_can_run() const;
    bool start_rvc();
    void cancel_rvc();
    void poll_rvc();
    void request_rvc_speakers(std::string model);
    std::optional<std::expected<RvcModelSpeakerInfo, std::string>> poll_rvc_speakers();
    void probe_rvc_output_formats();
    void notify(const auto& signal) {
        validation.notify(signal);
        rvc_speakers_task_.set_completion_signal(signal);
        rvc_runner.set_completion_signal(signal);
        tools.runner.set_completion_signal(signal);
    }

private:
    tasks::Latest<std::expected<RvcModelSpeakerInfo, std::string>> rvc_speakers_task_;
};

struct RvcTraining {
    WorkspaceSettings& settings;
    explicit RvcTraining(WorkspaceSettings& prefs) : settings(prefs) {}
    ~RvcTraining() { rvc_train_runner.cancel(); }
    RvcTrainRunner rvc_train_runner;
    RvcTrainState rvc_train;
    std::string rvc_train_base_path() const;
    std::string rvc_train_discriminator_path() const;
    RvcInputs inputs(RvcTrainStage stage) const;
    RvcInputCheck validation;
    bool available(RvcTrainStage stage);
    bool rvc_train_can_run(RvcTrainStage stage = RvcTrainStage::All) const;
    bool start_rvc_train(RvcTrainStage stage = RvcTrainStage::All);
    void cancel_rvc_train();
    void poll_rvc_train();
    void notify(const auto& signal) {
        validation.notify(signal);
        rvc_train_runner.set_completion_signal(signal);
    }
};

struct RealtimeConversion {
    WorkspaceSettings& settings;
    explicit RealtimeConversion(WorkspaceSettings& prefs) : settings(prefs) {}
    ~RealtimeConversion() { stop_realtime(); }
    audio::RealtimeHost realtime_host;
    RealtimeState realtime;
    RvcInputs inputs() const;
    RvcInputCheck validation;
    bool available();
    bool realtime_can_run() const;
    bool start_realtime();
    void stop_realtime();
    void poll_realtime();
    int run_realtime_selftest() const;
    audio::RealtimeHostConfig make_realtime_config() const;
    bool realtime_transitioning() const { return starting_realtime_ || stopping_realtime_; }
    void notify(const auto& signal) {
        validation.notify(signal);
        realtime_command_.set_completion_signal(signal);
    }

private:
    tasks::Latest<bool> realtime_command_;
    bool starting_realtime_ = false;
    bool stopping_realtime_ = false;
    bool realtime_failure_logged_ = false;
};

} // namespace voc
}
