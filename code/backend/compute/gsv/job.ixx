export module gsv.training.job;
import std;

export extern "C++" {
namespace gsv::train {

inline constexpr int kTrainingNoEffectiveUpdate = 4;

enum class TrainingKind { S1, S2Lora, S2Full };
enum class TrainingVersion { Turbo, Dev };
enum class AmpMode { Auto, On, Off };
enum class TrainingStage { Features, Loading, Batch, Saving, Published };

std::filesystem::path training_log_directory(const std::filesystem::path& experiment, TrainingKind kind,
                                            TrainingVersion version, int rank);

struct TrainingJobOptions {
    TrainingKind kind = TrainingKind::S1;
    TrainingVersion version = TrainingVersion::Turbo;
    std::filesystem::path dataset, frontend, train_models, sovits_base, output;
    std::filesystem::path resume_from;
    int epochs = 3;
    int batch = 1;
    int save_every = 1;
    int lora_rank = 32;
    int max_steps = 0;
    bool cuda = false;
    AmpMode amp = AmpMode::Auto;
    bool resume = true;
    bool keep_latest = true;
    bool save_weights = true;
    bool grad_checkpointing = false;
    bool dpo = false;
    std::string devices;
};

struct TrainingProgress {
    TrainingStage stage = TrainingStage::Features;
    int epoch = 0, epochs = 0;
    std::size_t batch = 0, batches = 0;
    std::int64_t global_step = 0;
    double loss = 0;
    std::filesystem::path checkpoint, weights;
    // R07：本次有效/跳过/待累积的参数更新计数（后端填充；0 值表示该实现尚未统计）。
    // 用于把“训练完成并交付权重”和“零次有效更新”区分开，GPU ABI v2 会转发这些计数。
    std::int64_t effective_updates = 0;
    std::int64_t skipped_updates = 0;
    std::int64_t pending_gradients = 0;
    std::string device;  // 主副本实际绑定的设备
};

using TrainingProgressFn = std::function<void(const TrainingProgress&)>;

struct TrainingJobResult {
    bool cancelled = false;
    std::filesystem::path checkpoint, weights;
    // 每次启动重新计数，不包含续训断点的历史更新。
    std::int64_t effective_updates = 0;
    std::int64_t skipped_updates = 0;
    std::int64_t pending_gradients = 0;
    bool deliverable = false;
    bool training_effective = false;
    std::string device;

    void observe(const TrainingProgress& update) {
        if (!update.device.empty()) device = update.device;
        if (!update.checkpoint.empty()) checkpoint = update.checkpoint;
        if (!update.weights.empty()) weights = update.weights;
        if (update.stage == TrainingStage::Batch || update.stage == TrainingStage::Saving) {
            effective_updates = update.effective_updates;
            skipped_updates = update.skipped_updates;
            pending_gradients = update.pending_gradients;
        }
    }

    void finish(bool stopped) {
        cancelled = stopped;
        training_effective = effective_updates > 0;
        deliverable = training_effective && !weights.empty();
        if (!training_effective) weights.clear();
    }
};

// ---------------------------------------------------------------------------
// GPU 训练 ABI 边界的纯规则（不依赖 DLL/Torch，可被离线回归测试直接链接）
//
// 这些函数服务于 voc.training.synthesis.gsv.gpu_abi 的 C 接口：
//   * 路径字段一律 UTF-8。Windows 上 std::filesystem::path(std::string) 会按当前
//     ANSI 代码页解释，插件接收端必须显式按 UTF-8 解码（std::filesystem 的
//     char8_t 构造器），否则中文/空格/非本地代码页字符会解析到错误路径
//     （CPU 能读、GPU 报缺文件）。
//   * 设备查询要把“插件入口 / 版本 / 导出 / 可用设备”分层，避免统一归并为
//     “入口或设备不可用”，让界面能显示具体原因。
//   * 取消信号不能只靠进度/日志回调传递；独立监视线程把宿主取消回调转发到内部
//     停止源，并区分“已请求取消 / 已停止 / 已完成提交”。
// ---------------------------------------------------------------------------

// GPU 训练接口的路径字段（与 GsvTrainRequest 的六个 const char* 一一对应，UTF-8）。
struct TrainingAbiPaths {
    std::string dataset;
    std::string frontend;
    std::string train_models;
    std::string sovits_base;
    std::string output;
    std::string resume_from;
};

// UTF-8 -> path（显式按 UTF-8 解码；空串得到空 path）。
inline std::filesystem::path training_path_from_utf8(std::string_view utf8) {
    if (utf8.empty()) return {};
    return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(utf8.data()), utf8.size()));
}
// path -> UTF-8（写回进度/结果/诊断时使用，保证跨 ABI 文本编码一致）。
inline std::string training_path_to_utf8(const std::filesystem::path& path) {
    if (path.empty()) return {};
    const auto text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}
// 把六个 UTF-8 路径字段写入 options；其它字段由调用方先行填充。
inline void assign_training_abi_paths(TrainingJobOptions& options, const TrainingAbiPaths& paths) {
    options.dataset = training_path_from_utf8(paths.dataset);
    options.frontend = training_path_from_utf8(paths.frontend);
    options.train_models = training_path_from_utf8(paths.train_models);
    options.sovits_base = training_path_from_utf8(paths.sovits_base);
    options.output = training_path_from_utf8(paths.output);
    options.resume_from = training_path_from_utf8(paths.resume_from);
}

// 设备查询分层结果：缺插件、版本/握手错误、缺导出、无可用 GPU 设备、可用。
enum class TrainingGpuDeviceState { Available, PluginMissing, ApiMismatch, MissingExports, NoCudaDevice };

struct TrainingGpuDeviceProbe {
    bool plugin_present = false;   // 模块可被 RuntimeLibrary 打开
    bool api_version_ok = false;   // 版本协商通过
    bool exports_ok = false;       // 必需导出齐全
    bool cuda_available = false;   // 插件报告有可用 CUDA 设备
};

inline TrainingGpuDeviceState classify_training_gpu_device(const TrainingGpuDeviceProbe& probe) noexcept {
    if (!probe.plugin_present) return TrainingGpuDeviceState::PluginMissing;
    if (!probe.api_version_ok) return TrainingGpuDeviceState::ApiMismatch;
    if (!probe.exports_ok) return TrainingGpuDeviceState::MissingExports;
    if (!probe.cuda_available) return TrainingGpuDeviceState::NoCudaDevice;
    return TrainingGpuDeviceState::Available;
}

inline std::string_view training_gpu_device_state_name(TrainingGpuDeviceState state) noexcept {
    switch (state) {
    case TrainingGpuDeviceState::Available: return "available";
    case TrainingGpuDeviceState::PluginMissing: return "plugin-missing";
    case TrainingGpuDeviceState::ApiMismatch: return "api-mismatch";
    case TrainingGpuDeviceState::MissingExports: return "missing-exports";
    case TrainingGpuDeviceState::NoCudaDevice: return "no-cuda-device";
    }
    return "unknown";
}

// 训练设备标识：把 "cuda"/"cpu"/"cuda:0"/"0"/"0,1" 这类请求说明解析为可展示的实际
// 执行设备。空说明表示由训练会话取默认 CUDA 设备，不臆测具体卡号（index=-1）。
struct TrainingDeviceLabel {
    std::string label;
    int device_index = -1;
};

inline TrainingDeviceLabel training_device_label(std::string_view devices) {
    if (devices.empty() || devices == "cuda") return {"cuda", -1};
    if (devices == "cpu") return {"cpu", -1};
    std::string_view digits = devices;
    if (digits.starts_with("cuda:")) digits.remove_prefix(5);
    if (const auto comma = digits.find(','); comma != std::string_view::npos) digits = digits.substr(0, comma);
    int index = -1;
    const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), index);
    if (error == std::errc{} && end == digits.data() + digits.size() && index >= 0)
        return {"cuda:" + std::to_string(index), index};
    return {std::string(devices), -1};
}

// 训练终态：区分正常完成、取消请求后仍完成提交、在可中断点停止（发布前/后）与失败。
enum class TrainingRunTerminal { Completed, CompletedAfterCancelRequest, Stopped, StoppedAfterPublish, Failed };

inline TrainingRunTerminal classify_training_run_terminal(bool failed, bool completed, bool cancel_requested,
                                                          bool published) noexcept {
    if (failed) return TrainingRunTerminal::Failed;
    if (completed) return cancel_requested ? TrainingRunTerminal::CompletedAfterCancelRequest
                                           : TrainingRunTerminal::Completed;
    return published ? TrainingRunTerminal::StoppedAfterPublish : TrainingRunTerminal::Stopped;
}

inline std::string_view training_run_terminal_name(TrainingRunTerminal terminal) noexcept {
    switch (terminal) {
    case TrainingRunTerminal::Completed: return "completed";
    case TrainingRunTerminal::CompletedAfterCancelRequest: return "completed-after-cancel-request";
    case TrainingRunTerminal::Stopped: return "stopped";
    case TrainingRunTerminal::StoppedAfterPublish: return "stopped-after-publish";
    case TrainingRunTerminal::Failed: return "failed";
    }
    return "unknown";
}

// 独立取消监视线程：按固定间隔轮询宿主取消回调，命中后请求内部停止源停止。
// 与进度/日志回调频率解耦，因此长时间没有回调的计算阶段也能在可中断点停止。
// 线程在析构（或显式 stop_now）时请求退出并 join，不会悬挂；宿主回调必须快速返回，
// 与既有 cancelled 回调契约相同。
class TrainingCancelWatcher {
public:
    explicit TrainingCancelWatcher(std::stop_source& stop, std::function<bool()> host_cancelled,
                                   std::chrono::milliseconds interval = std::chrono::milliseconds(25))
        : stop_(&stop), host_cancelled_(std::move(host_cancelled)) {
        if (host_cancelled_) thread_ = std::jthread([this, interval](std::stop_token token) { watch(token, interval); });
    }
    ~TrainingCancelWatcher() { stop_now(); }
    TrainingCancelWatcher(const TrainingCancelWatcher&) = delete;
    TrainingCancelWatcher& operator=(const TrainingCancelWatcher&) = delete;

    // 幂等；结束后宿主回调不会再被调用。
    void stop_now() noexcept {
        if (!thread_.joinable()) return;
        thread_.request_stop();
        try {
            thread_.join();
        } catch (...) {
            // 汇合失败时保留线程对象由 jthread 析构兜底，不向调用方抛异常。
        }
    }
    // 已观察到宿主取消请求（并已请求内部停止）。
    [[nodiscard]] bool requested() const noexcept { return requested_.load(std::memory_order_acquire); }

private:
    void watch(std::stop_token token, std::chrono::milliseconds interval) noexcept {
        while (!token.stop_requested()) {
            if (host_cancelled_()) {
                requested_.store(true, std::memory_order_release);
                stop_->request_stop();
                return;
            }
            std::this_thread::sleep_for(interval);
        }
    }

    std::stop_source* stop_ = nullptr;
    std::function<bool()> host_cancelled_;
    std::atomic<bool> requested_{false};
    std::jthread thread_;
};

// Converts the prepared dataset to training tensors and runs the selected V5 trainer.
// Cancellation is cooperative. Files published at completed save points are retained.
TrainingJobResult run_training_job(const TrainingJobOptions& options, std::stop_token stop = {},
                                   const TrainingProgressFn& progress = {});

} // namespace gsv::train
}
