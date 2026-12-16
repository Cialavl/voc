export module voc.inference.longcat;
import std;

// LongCat 3.5B 推理服务契约。
//
// 边界：本模块只暴露项目自有的请求、结果、进度/事件、错误和会话生命周期；
// 模型运行时（tvlib）及其事件、线程、停止令牌和引擎句柄都留在服务实现内部。
// 调用方在宿主线程提交操作、拉取 Update；后台线程由服务会话拥有并负责汇合。

export namespace voc::inference::longcat {

// 设备选择：Auto/Cpu 使用随包的 CPU AOTI 内核；显式 Cuda 必须报错，不能静默回退。
enum class Device { Auto, Cpu, Cuda };

enum class ErrorKind {
    None,
    Busy,
    Closed,
    DeviceUnavailable,
    WorkerStartFailed,
    NotLoaded,
    ModelMismatch,
    ModelLoadFailed,
    SynthesisFailed,
    Cancelled,
    Internal,
};

struct Error {
    ErrorKind kind = ErrorKind::None;
    std::string message;
};

enum class Outcome { Succeeded, Cancelled, Failed };

struct ExecutionInfo {
    Device requested = Device::Auto;
    Device actual = Device::Cpu;
    std::string backend = "longcat-tvlib-cpu";
};

// 日志级别：与工作台的 LogLine::level 0..5 一一对应。
enum class LogLevel { Info, Stage, Step, Warning, Error, Success };

// 生成阶段：项目自有枚举，不依赖模型运行时的事件类型。
enum class Stage { Idle, Loading, Encoding, LoadingDit, Sampling, Decoding, Saving, Done, Failed, Cancelled };

struct LoadRequest {
    std::string models_dir;                 // 模型根目录
    std::string voice_dir;                  // 音色包目录
    std::string encoder = "vae_encoder.pt"; // VAE 编码器权重
    Device device = Device::Auto;
    bool discard_previous = false;          // true：先卸载已加载模型，再重新加载
};

struct LoadResult {
    Outcome outcome = Outcome::Failed;
    Error error;
    ExecutionInfo execution;
};

struct SynthesisRequest {
    std::string models_dir;
    std::string voice_dir;
    std::string text;                       // 台词（UTF-8，未规范化）
    std::string output_path;                // 输出 wav 路径
    std::string encoder = "vae_encoder.pt";
    int steps = 32;
    float guidance = 4.0f;
    bool use_apg = true;
    Device device = Device::Auto;
};

struct SynthesisResult {
    Outcome outcome = Outcome::Failed;
    Error error;
    std::string output_path;
    double audio_seconds = 0.0;
    ExecutionInfo execution;
};

// 服务进度/事件流：宿主线程定期 drain()，不再通过模型回调直接更新 UI。
struct LogEntry {
    LogLevel level = LogLevel::Info;
    std::string text;
};

struct StageChanged {
    Stage stage = Stage::Idle;
};

struct PlanReady {
    int chunks = 0;
    double total_seconds = 0.0;
};

struct ChunkStarted {
    int index = 0;
    int total = 0;
    double seconds = 0.0;
};

struct StepCompleted {
    int step = 0;
    int total = 0;
    double seconds = 0.0;
};

struct SavedFile {
    std::string path;
    double seconds = 0.0;
};

struct LoadFinished {
    LoadResult result;
};

struct SynthesisFinished {
    SynthesisResult result;
};

using Update = std::variant<LogEntry, StageChanged, PlanReady, ChunkStarted, StepCompleted, SavedFile, LoadFinished,
                            SynthesisFinished>;

enum class SessionState { Idle, Loading, Ready, Synthesizing, Releasing };

struct SessionSnapshot {
    SessionState state = SessionState::Idle;
    bool busy = false;
    bool loaded = false;
    // 已加载后模型/音色参考资产的同路径内容发生变化（需要重新加载才能生成）。
    // 由服务在提交生成时检测；界面据此把「加载模型」置为必须。
    bool assets_changed = false;
    Device requested_device = Device::Auto;
    Device actual_device = Device::Cpu;
    std::string backend = "longcat-tvlib-cpu";
    std::string models_dir;
    std::string voice_dir;
    std::string encoder;
};

// 一次进程内 LongCat 会话：拥有常驻模型、后台任务、停止令牌和事件队列。
//
// 线程模型：只允许一个宿主线程调用 load/synthesize/release/cancel/drain/snapshot/close；
// 工作线程只由会话内部创建和 join，不向调用方暴露。析构等价于 close()：
// 协作式取消当前任务、等待线程退出、卸载模型，不 detach、不悬挂。
// 取消是协作式的：加载/采样在检查点退出，不会强杀计算；close/析构可能等待
// 当前采样步、模型加载或 VAE 编解码完成。
class LongCatSession {
public:
    LongCatSession();
    ~LongCatSession();
    void set_completion_signal(std::move_only_function<void() noexcept> signal);
    LongCatSession(const LongCatSession&) = delete;
    LongCatSession& operator=(const LongCatSession&) = delete;

    // 异步加载模型并编码参考音；结果通过 Update{LoadFinished} 回报。
    [[nodiscard]] std::expected<void, Error> load(LoadRequest request);
    // 异步生成；要求会话已成功加载且请求的模型/编码器/音色一致，
    // 结果通过 Update{SynthesisFinished} 回报。
    [[nodiscard]] std::expected<void, Error> synthesize(SynthesisRequest request);
    // 异步卸载模型；仅空闲时受理，完成时不产生 Update。
    [[nodiscard]] std::expected<void, Error> release();
    // 协作式取消当前加载或生成；幂等，不影响下一次提交。
    void cancel();
    // 宿主线程取走自上次调用以来的全部事件。
    [[nodiscard]] std::vector<Update> drain();
    // 是否有加载/生成/释放任务在途（供宿主禁用按钮等轻量查询）。
    [[nodiscard]] bool busy() const;
    // 只读状态快照。
    [[nodiscard]] SessionSnapshot snapshot() const;
    // 取消并等待当前任务，卸载模型，丢弃未消费事件；幂等；关闭后不可再提交。
    void close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// 与引擎内部一致的文本时长估算，不加载模型、不依赖运行时类型。
double estimate_seconds(std::string_view text, double max_seconds = 1.0e9);

} // namespace voc::inference::longcat
