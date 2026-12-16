export module voc.training.service;
import std;
export import gsv.training.annotation;
export import gsv.training.data;
export import gsv.training.job;
export import voc.tasks.tasks;
export import voc.training.conversion.rvc;

export extern "C++" {

// RVC C++ 训练后台运行器（voc 训练页用）：
//   素材解码（vocsp/FFmpeg）→ build_dataset（HuBERT/RMVPE/mel 特征）
//   → rvc::train::train（微调 net_g）→ 导出 savee .pth（变声页可直接加载）。
//
// 线程模型：tasks::Job 单活动槽负责工作线程、取消、终止状态与析构汇合；
// 日志/诊断/进度与结果由领域事件适配回 UI。

namespace voc {

enum class TrainingModel { Gsv, Rvc };

struct TrainingDevices {
    bool cpu = false;
    bool cuda = false;
    std::string cuda_error;
    // R13：结构化设备查询。入口存在、版本协商、导出齐全和实际可用设备分层可区分，
    // 界面按具体原因显示，不再统一归并为“入口或设备不可用”。旧调用方只看
    // cuda / cuda_error 仍然兼容。
    bool plugin_present = false;   // 训练 GPU 插件模块可加载
    bool api_version_ok = false;   // 与宿主版本协商通过
    bool exports_ok = false;       // 必需入口导出齐全
    int cuda_device_count = 0;
    bool gpu_available = false;    // 实际可用 CUDA 训练设备
    std::string device;            // 可用时的执行设备标识（cuda / cuda:N）
    std::string detail;            // 不可用时的具体原因
};

TrainingDevices query_training_devices(TrainingModel model, const std::string& hint = {});

// GSV 文案本地化桥：训练/数据工具工作流只导入本服务模块，不直接依赖 gsv 运行时。
// 语言选择与翻译表仍由 gsv::i18n 提供；未命中词条时按原样返回原生文案。
const char* gsv_caption(const char* native_caption, const char* source_key = nullptr);

template<class... Args>
std::string gsv_format(const char* caption, Args&&... args) {
    return std::vformat(gsv_caption(caption), std::make_format_args(args...));
}

bool edit_gsv_annotations(const gsv::train::AnnotationOptions& options, const gsv::train::AnnotationView& view);

gsv::train::PrepareDatasetResult prepare_gsv_dataset(const gsv::train::PrepareDatasetOptions &options,
    std::stop_token stop, const std::function<void(const gsv::train::DatasetProgress &)> &progress);

// 查询已安装或显式指定的 CUDA 训练模块。
// R13：rvc_train_cuda_available 基于结构化探测（实际可用 CUDA 设备）而非只查入口地址；
// rvc_train_devices 返回分层状态/卡数/原因（类型定义在 voc.training.conversion.rvc.backend，
// 由 rvc_train_runner.cpp 实现）；旧接口保持签名兼容。
RvcTrainDevices rvc_train_devices();
bool rvc_train_cuda_available();
std::string rvc_train_device_info();

struct RvcTrainRunner {
    RvcTrainRunner();
    ~RvcTrainRunner();
    RvcTrainRunner(const RvcTrainRunner&) = delete;
    RvcTrainRunner& operator=(const RvcTrainRunner&) = delete;

    bool start(RvcTrainOptions options);
    void cancel();
    // 在结果入队后发送唤醒信号。回调在训练工作线程执行，只投递事件。
    void set_completion_signal(std::move_only_function<void() noexcept> signal);
    bool running() const;
    bool busy() const;

    std::vector<RvcTrainLogLine> drain_lines();
    RvcTrainDiagnostics drain_diagnostics();
    bool take_progress(RvcTrainProgress& out);
    bool take_outcome(RvcTrainOutcome& out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace voc

namespace voc {
struct TrainingStatus {
    bool running = false, cancelling = false, completed = false;
    std::string job, message, output, checkpoint, weights;
    float fraction = 0;
    std::string device, error;
    std::int64_t global_step = 0;
    bool cancelled = false;
    bool no_effective_update = false, deliverable = false;
    std::int64_t effective_updates = 0, skipped_updates = 0, pending_gradients = 0;
};

struct TrainingJob {
    struct Event {
        std::string text;
        int level;
        bool notify = false;
    };
    TrainingJob();
    ~TrainingJob();
    void set_completion_signal(std::move_only_function<void() noexcept> signal);
    TrainingJob(const TrainingJob&) = delete;
    TrainingJob& operator=(const TrainingJob&) = delete;

    TrainingStatus snapshot() const;
    bool busy() const;
    std::deque<Event> drain();
    void start(gsv::train::TrainingJobOptions options, std::string label, bool use_gpu);
    void cancel();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace voc

}
