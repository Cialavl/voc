export module voc.training.conversion.rvc.backend;
import std;
export import rvc.train;

// ============================================================================
// RVC 训练执行端口（项目自有契约，位于训练业务层）。
//
// 方向：业务门面 voc.training.conversion.rvc（voc_rvc_training_session）只通过
// 本模块的纯值类型、纯路径规则与 RvcTrainingBackend 接口调度训练；具体执行
// （输入校验、素材解码、数据集/特征构建、trainer 微调、faiss 索引构建、事件
// 与结果收集）由 Torch 后端拥有的 RvcTrainingSession（rvc.training.torch_session /
// voc_compute_rvc_training）实现。组合根（训练服务 / GPU 适配器）负责链接并安装
// 后端（voc_rvc_training_backend）；没有安装后端时业务入口以明确诊断失败，
// 而不是静默回退到未链接的实现。
//
// 本模块只依赖项目纯契约：rvc.train（compute/rvc/model_contract.ixx）是值类型，
// 不含 Torch/SDK 类型；voc.training.conversion.rvc 继续 export import 本模块，
// 现有导入方的源码兼容性保持不变。
// ============================================================================

export extern "C++" {

namespace voc {

enum class RvcTrainStage { All, Preprocess, Features, Model, Index };

struct RvcTrainOptions {
    std::string media_path;    // 输入素材（mp4/mkv/m4a/wav）
    std::string dataset_dir;   // 数据集目录
    std::string assets_root;   // RVC 包根目录（含 assets/hubert_base、assets/rmvpe）
    std::string base_model;    // 初始 .pth
    std::string discriminator_base;
    std::string output_model;  // 导出 .pth
    int epochs = 3;
    int batch_size = 2;
    float learning_rate = 1e-4F;
    int max_segments = 60;     // 0 = 全部
    double min_seconds = 3.0;
    double max_seconds = 10.0;
    int max_minutes = 2;       // 数据集总时长上限（分钟）；0 = 不限
    bool use_cuda = true;
    bool all_cuda_devices = false;
    std::string f0_method = "rmvpe";
    // —— 训练页参数（官方 webui.py:2389-2412 / task-7 GUI 接线）——
    /// 每 N 个 epoch 写官方检查点（官方 webui.py:2389-2396 save_every_epoch slider 1..50，默认 5）。
    int save_every_epoch = 5;
    bool save_latest = false;
    bool save_weights = false;
    /// AMP GradScaler 初始 scale（官方默认 65536；极短训练可调低）。
    float amp_init_scale = 65536.0F;
    /// AMP 三态：0=Auto（官方 GPU 规则，默认）/ 1=强制开 / 2=强制关。
    /// 兼容旧字段 use_amp：use_amp=true 等价 1。
    int amp_mode = 0;
    /// 预处理/F0/HuBERT 阶段并行线程数：0=自动（官方 np7 默认 ceil(n_cpu/1.5)），1=串行。
    int n_process = 0;
    std::string feature_devices;
    std::string pitch_devices;
    /// 素材目录模式：0=自动（先按多说话人根扫描，失败再按单说话人目录）/ 1=单说话人目录 /
    /// 2=多说话人根（名称_ID_重复次数）/ 3=多说话人清单（media_path 指向 JSON）。
    int dataset_mode = 0;
    int single_speaker_id = 0;
    bool use_gan = true;         // 判别器 GAN 微调（MPD/MSD）
    bool build_index = true;     // 训练后构建 faiss IVF index
    int index_nlist = 0;         // 0 = 按官方公式自动：min(16*sqrt(N), N/39)；>0 手动指定
    bool hf_teacher = false;      // 高频保持（冻结底模做高频 mel 蒸馏）
    float hf_weight = 2.0f;       // 高频蒸馏权重
    bool official_slicer = true;  // 官方 Slicer2 + 每切片 norm_write 预处理

    // —— faiss index 工作流（对齐官方 train/train_index.py；默认即官方行为）——
    // 已有匹配的 added 索引时跳过构建并链接（官方 existing_added_path 分支）。
    bool index_skip_if_exists = true;
    // 已有 trained 索引时复用它训练的 centroids（官方 existing_trained_path 分支）。
    bool index_reuse_trained = true;
    // > 该数量特征时先做 MiniBatchKMeans 预聚类（官方阈值 200000 / 10000 中心）。
    int index_precluster_threshold = 200000;
    int index_precluster_clusters = 10000;
    // 预聚类/IVF kmeans 参数（官方用 sklearn/faiss 默认：max_iter=100；C++ 允许更早收敛）。
    int index_precluster_max_iter = 100;
    double index_precluster_tolerance = 1e-4;
    // Save the original feature rows before index reuse or preclustering.
    bool index_save_total_features = true;
    // 外部索引目录（官方 outside_index_root）：非空时把 added 索引硬链接过去；
    // 空则回退环境变量 RVC_OUTSIDE_INDEX_ROOT / outside_index_root。
    std::string outside_index_root;
    // 额外写一个 <模型名>.index 兼容别名（硬链接，失败回退拷贝）；便于旧路径/文档使用。
    bool index_legacy_alias = true;

    // —— 断点续训 / 梯度裁剪（P0-1 / P1-4 应用层接线；请求自包含：由调用方按配置显式填写）——
    std::string checkpoint_dir;  // 空 = 自动 <输出目录>/ckpt_<时间戳>
    bool resume = true;          // 断点续训（Auto 语义：目录里有最新 G_*.pth 就续）
    double grad_clip = 1.0;      // 梯度裁剪阈值；>0 生效，0 = 不裁剪。工作流在「梯度裁剪」关闭时显式填 0（官方口径不裁剪）

    // —— P1-8 训练性能（task-27 应用层接线；仅 CUDA 训练生效）——
    /// 兼容旧字段：true 等价 amp_mode=1（显式开）。正式入口用 amp_mode 三态。
    bool use_amp = false;
    bool cache_data_on_device = false;  // 数据集张量一次性缓存到训练 device（GPU）
    int cache_data_max_mb = 2048;       // 缓存预算 MB（0 = 不限制）
    RvcTrainStage stage = RvcTrainStage::All;
};

struct RvcTrainLogLine {
    std::string text;
    int level = 0;   // 0 普通 1 阶段 3 警告 4 错误 5 成功
};

struct RvcTrainProgress {
    std::string stage;
    float fraction = 0.0F;
    int epoch = 0;
    int epochs = 0;
};

struct RvcTrainLossPoint {
    std::int64_t step = 0;
    float loss = 0.0F;
    float mel_loss = 0.0F;
};

inline constexpr std::size_t kRvcLossHistory = 2048;

struct RvcTrainDiagnostics {
    std::deque<RvcTrainLossPoint> points;
    std::shared_ptr<const rvc::train::TrainMelPreview> mel;
};

// R22/R07：一次 RVC 训练运行的终态。区分“宿主已请求取消但训练已完成提交”“已请求取消并停止”
// “零有效参数更新（不可交付）”与普通失败，不再只靠 ok/cancelled 两个布尔值猜测。
enum class RvcTrainTerminal { Failed = 0, Completed = 1, CompletedAfterCancelRequest = 2, Stopped = 3, NoEffectiveUpdate = 4 };

RvcTrainTerminal classify_rvc_train_terminal(bool ok, bool cancelled, bool no_effective_update,
                                            bool cancel_requested) noexcept;
std::string_view rvc_train_terminal_name(RvcTrainTerminal terminal) noexcept;

struct RvcTrainOutcome {
    bool ok = false;
    bool cancelled = false;
    std::string error;
    std::string model_path;
    std::string index_path;
    std::string dataset_manifest;
    std::filesystem::file_time_type dataset_modified{};
    std::string checkpoint_dir;
    int segments = 0;
    int speaker_count = 1;   // 多说话人训练的说话人数（单说话人 = 1）
    double seconds = 0.0;
    RvcTrainStage stage = RvcTrainStage::All;
    std::string device;
    // —— R07/R11/R13/R22：只增不删的结果字段（默认值保持旧语义）——
    RvcTrainTerminal terminal = RvcTrainTerminal::Failed;  ///< 终态分类（见 classify_rvc_train_terminal）
    bool deliverable = false;            ///< 本次成功是否产出可交付产物（零有效更新/失败/取消 = false）
    bool no_effective_update = false;    ///< 训练结束但本次有效参数更新为 0（未发布推理权重，仅诊断断点）
    bool cancel_requested = false;       ///< 宿主已请求取消（即使最终仍完成提交也保留）
    int device_index = -1;               ///< 实际使用的 CUDA 卡号；CPU/未知 = -1
    std::string device_fallback_reason;  ///< 从 CUDA 回退到 CPU 的结构化原因（未回退为空）
    std::int64_t effective_updates = 0;  ///< 本次实际执行的 optimizer.step() 次数
    std::int64_t skipped_updates = 0;    ///< 本次因非有限梯度被 GradScaler 跳过的更新次数
    std::int64_t pending_gradients = 0;  ///< 结束时已累积但尚未 step 的批次数
};

struct RvcTrainingEvents {
    std::function<void(const std::string&, int)> log;
    std::function<void(const RvcTrainProgress&)> progress;
    std::function<void(const RvcTrainLossPoint&, std::shared_ptr<const rvc::train::TrainMelPreview>)> diagnostic;
};

// ============================================================================
// RVC 训练纯规则（无 Torch、无线程/文件系统副作用；rvc_training_contract_checks 可离线断言）
// ============================================================================

/// R07：只有本次至少发生一次有效参数更新，训练产物才可作为可交付推理权重。
inline bool rvc_training_is_deliverable(std::int64_t effective_updates) noexcept { return effective_updates > 0; }

/// R11：数据集清单身份（模型 ↔ 训练清单关联）。
struct RvcManifestIdentity {
    std::string path;
    std::filesystem::file_time_type modified{};
    [[nodiscard]] bool valid() const noexcept {
        return !path.empty() && modified != std::filesystem::file_time_type{};
    }
};

/// 只读捕获清单文件身份：读取真实 last_write_time；不存在/不可读返回 invalid。
RvcManifestIdentity rvc_capture_manifest_identity(const std::string& manifest_path);

/// 仅当记录的清单路径与真实修改时间都与当前候选清单一致时才可复用上次模型/诊断；
/// 清单被替换（时间变化）或切换到另一份清单 → false（拒绝复用过期模型关联）。
bool rvc_manifest_identity_matches(const RvcManifestIdentity& recorded, const std::string& candidate_manifest);

/// R13：RVC CUDA 训练设备/插件探测的分层状态（不依赖日志文案）。
enum class RvcTrainDeviceState { Available, Disabled, PluginMissing, ApiMismatch, MissingExports, NoCudaDevice };

struct RvcTrainDeviceProbe {
    bool disabled = false;          ///< 宿主通过 VOC_DISABLE_GPU_MODULE 关闭了插件
    bool plugin_present = false;    ///< voc_torch_gpu.dll 已加载且公共握手通过
    bool api_version_ok = false;    ///< 训练插件版本导出存在且与宿主兼容
    bool exports_ok = false;        ///< 训练所需导出（run_v2 / devices）齐全
    bool cuda_available = false;    ///< 插件报告确有可用 CUDA 设备
    int cuda_device_count = 0;      ///< 可用 CUDA 卡数
};

struct RvcTrainDevices {
    RvcTrainDeviceState state = RvcTrainDeviceState::PluginMissing;
    bool cuda_available = false;
    int cuda_device_count = 0;
    std::string reason;  ///< 供界面/日志的结构化原因说明
};

RvcTrainDeviceState classify_rvc_train_device(const RvcTrainDeviceProbe& probe) noexcept;
std::string_view rvc_train_device_state_name(RvcTrainDeviceState state) noexcept;
/// 由探测事实生成结构化设备状态与可读原因（detail 可附加上层加载诊断文本）。
RvcTrainDevices describe_rvc_train_devices(const RvcTrainDeviceProbe& probe, const std::string& detail = {});

/// R13/R22：训练入口返回的结构化结果（宿主由 GPU 插件 v2 结果/内建后端结果组装）。
struct RvcTrainGpuOutcome {
    int status = 0;                 ///< 0=失败 1=已完成提交 2=已停止（取消）
    bool cancel_requested = false;  ///< 宿主已请求取消
    bool used_cuda = false;
    int device_index = -1;
    std::string device;             ///< "cuda:N" / "cpu" / 空
    std::string fallback_reason;    ///< 从 CUDA 回退 CPU 的原因（未回退为空）
    std::string error;
    bool deliverable = false;
    bool no_effective_update = false;
    std::int64_t effective_updates = 0;
    std::int64_t skipped_updates = 0;
    std::int64_t pending_gradients = 0;
    std::string model_path, index_path, dataset_manifest, checkpoint_dir;
    int segments = 0;
    int speaker_count = 1;
    double seconds = 0.0;
    RvcTrainStage stage = RvcTrainStage::All;
};

/// 纯映射：结构化训练结果 → RvcTrainOutcome（ok/cancelled/terminal/实际设备/更新计数/路径）。
RvcTrainOutcome map_rvc_train_outcome(const RvcTrainGpuOutcome& gpu);

/// R22：独立取消监视线程。按固定间隔轮询宿主取消回调，命中后立即请求内部停止源停止；
/// 与进度/日志回调频率解耦，因此长时间无回调的计算阶段也能在可中断点停止。析构/stop_now
/// 请求线程退出并 join（幂等），不会悬挂；宿主回调必须线程安全且快速返回。
class RvcTrainCancelWatcher {
public:
    explicit RvcTrainCancelWatcher(std::stop_source& stop, std::function<bool()> host_cancelled,
                                   std::chrono::milliseconds interval = std::chrono::milliseconds(25))
        : stop_(&stop), host_cancelled_(std::move(host_cancelled)) {
        if (host_cancelled_) {
            thread_ = std::jthread([this, interval](std::stop_token token) { watch(token, interval); });
        }
    }
    ~RvcTrainCancelWatcher() { stop_now(); }
    RvcTrainCancelWatcher(const RvcTrainCancelWatcher&) = delete;
    RvcTrainCancelWatcher& operator=(const RvcTrainCancelWatcher&) = delete;

    /// 幂等；结束后宿主回调不会再被监视线程调用。
    void stop_now() noexcept {
        if (!thread_.joinable()) return;
        thread_.request_stop();
        try {
            thread_.join();
        } catch (...) {
            // 汇合失败时由 jthread 析构兜底，不向调用方抛异常。
        }
    }
    /// 已观察到宿主取消请求（并已请求内部停止）。
    [[nodiscard]] bool requested() const noexcept { return requested_.load(std::memory_order_acquire); }
    /// 进入耗时阶段前的同步检查：宿主已请求取消时立即置位并请求内部停止，不等下一次轮询。
    bool poll_now() noexcept {
        if (requested_.load(std::memory_order_acquire)) return true;
        if (host_cancelled_ && host_cancelled_()) {
            requested_.store(true, std::memory_order_release);
            stop_->request_stop();
            return true;
        }
        return false;
    }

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

// 后端端口：一次 run_training 完整执行请求并把终态/富结果写入 RvcTrainOutcome。
// 实现负责阶段判定、输入校验、解码、数据集/特征、微调、索引与事件上报；结果
// （含取消/失败文本与耗时）通过返回值给出，事件回调只用于日志/进度/诊断。
class RvcTrainingBackend {
public:
    virtual ~RvcTrainingBackend() = default;
    RvcTrainingBackend(const RvcTrainingBackend&) = delete;
    RvcTrainingBackend& operator=(const RvcTrainingBackend&) = delete;

    virtual RvcTrainOutcome run_training(const RvcTrainOptions& options, std::stop_token stop,
                                         const RvcTrainingEvents& events) = 0;

protected:
    RvcTrainingBackend() = default;
};

// 安装/替换进程内后端实现；服务或组合根在调度训练前调用一次（可为测试注入假后端）。
void install_rvc_training_backend(std::shared_ptr<RvcTrainingBackend> backend);
// 清除已安装实现（主要供测试隔离/恢复使用）。
void uninstall_rvc_training_backend() noexcept;
// 当前已安装实现；未安装时返回空。
std::shared_ptr<RvcTrainingBackend> rvc_training_backend();
// 当前已安装实现；未安装时抛出带修复提示的 std::runtime_error。
std::shared_ptr<RvcTrainingBackend> require_rvc_training_backend();

// 业务纯规则：选择当前有效的训练数据集清单（官方一键 dataset/manifest.json 与
// 预处理 preprocessed/manifest.json 取最新；staged 优先于同级一次性清单）。
std::string rvc_prepared_manifest(const std::string& dataset_dir);
std::string rvc_speaker_source_path(const std::string& dataset_dir);

} // namespace voc

} // export extern "C++"
