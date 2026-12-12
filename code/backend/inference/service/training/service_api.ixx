export module voc.training.service;
import std;
export import gsv.training.data;
export import gsv.training.job;
export import voc.tasks.tasks;
export import voc.training.conversion.rvc;

export extern "C++" {

// RVC C++ 训练后台运行器（voc 训练页用）：
//   素材解码（vocsp/Media Foundation）→ build_dataset（HuBERT/RMVPE/mel 特征）
//   → rvc::train::train（微调 net_g）→ 导出 savee .pth（变声页可直接加载）。
//
// 线程模型与 RvcRunner/FactoryRunner 一致：后台线程 + 事件队列回 UI。

namespace voc {

enum class TrainingModel { Gsv, Rvc };

struct TrainingDevices {
    bool cpu = false;
    bool cuda = false;
    std::string cuda_error;
};

TrainingDevices query_training_devices(TrainingModel model, const std::string& hint = {});

bool edit_gsv_annotations(const gsv::train::AnnotationOptions& options, const gsv::train::AnnotationView& view);

gsv::train::PrepareDatasetResult prepare_gsv_dataset(const gsv::train::PrepareDatasetOptions &options,
    std::stop_token stop, const std::function<void(const gsv::train::DatasetProgress &)> &progress);

// —— 训练页「断点续训」「梯度裁剪」进程级镜像（持久化配置在 AppConfig::rvc_train_resume /
// rvc_train_grad_clip，task-22 起写 settings.ini；页面与 App::init 会同步这两个函数）——
// 默认：断点续训开、梯度裁剪关（= 官方 train.py 的 clip_grad_value_(params, None) 口径）。
bool rvc_train_resume_enabled();
void set_rvc_train_resume_enabled(bool enabled);
bool rvc_train_grad_clip_enabled();
void set_rvc_train_grad_clip_enabled(bool enabled);

// 查询已安装或显式指定的 CUDA 训练模块。
bool rvc_train_cuda_available();
std::string rvc_train_device_info();

struct RvcTrainRunner {
    RvcTrainRunner();
    ~RvcTrainRunner();
    RvcTrainRunner(const RvcTrainRunner&) = delete;
    RvcTrainRunner& operator=(const RvcTrainRunner&) = delete;

    bool start(RvcTrainOptions options);
    void cancel();
    // 在结果入队后发送唤醒信号。回调在训练线程执行，只投递事件。
    void set_completion_signal(std::move_only_function<void() noexcept> signal);
    bool running() const { return running_.load(std::memory_order_acquire); }
    bool busy() const { return running_.load(std::memory_order_acquire) || thread_.joinable(); }

    std::vector<RvcTrainLogLine> drain_lines();
    RvcTrainDiagnostics drain_diagnostics();
    bool take_progress(RvcTrainProgress& out);
    bool take_outcome(RvcTrainOutcome& out);

private:
    void run(RvcTrainOptions options, std::stop_token token);
    void push_line(std::string text, int level);
    void push_progress(RvcTrainProgress progress);
    void push_diagnostic(const RvcTrainLossPoint& point,
        std::shared_ptr<const rvc::train::TrainMelPreview> preview = {});

    std::thread thread_;
    std::stop_source stop_;
    std::atomic<bool> running_{false};
    mutable std::mutex mutex_;
    std::vector<RvcTrainLogLine> lines_;
    RvcTrainDiagnostics diagnostics_;
    RvcTrainProgress progress_;
    bool has_progress_ = false;
    RvcTrainOutcome outcome_;
    bool has_outcome_ = false;
    std::move_only_function<void() noexcept> completion_signal_;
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
};

struct TrainingJob {
    struct Event {
        std::string text;
        int level;
        bool notify = false;
    };
    TrainingStatus snapshot() const;
    bool busy() const;
    std::deque<Event> drain();
    void start(gsv::train::TrainingJobOptions options, std::string label, bool use_gpu);
    void cancel();

  private:
    mutable std::mutex mutex_;
    TrainingStatus status_;
    std::deque<Event> events_;
    tasks::Lane lane_;
};
} // namespace voc

}
