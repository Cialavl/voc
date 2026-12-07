#pragma once
// RVC C++ 训练后台运行器（voc 训练页用）：
//   素材解码（vocsp/Media Foundation）→ build_dataset（HuBERT/RMVPE/mel 特征）
//   → rvc::train::train（微调 net_g）→ 导出 savee .pth（变声页可直接加载）。
//
// 线程模型与 RvcRunner/FactoryRunner 一致：后台线程 + 事件队列回 UI。
#include "rvc/train/diagnostics.hpp"

#include <atomic>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

namespace voc {

enum class RvcTrainStage { All, Preprocess, Features, Model, Index };
const char* rvc_train_stage_name(RvcTrainStage stage);
std::string rvc_prepared_manifest(const std::string& dataset_dir);
std::string rvc_speaker_source_path(const std::string& dataset_dir);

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

    // —— 断点续训 / 梯度裁剪（P0-1 / P1-4 应用层接线；训练页会话开关会覆盖）——
    std::string checkpoint_dir;  // 空 = 自动 <输出目录>/ckpt_<时间戳>
    bool resume = true;          // 断点续训（Auto 语义：目录里有最新 G_*.pth 就续）
    double grad_clip = 1.0;      // 梯度裁剪阈值；训练页「梯度裁剪」关闭时强制 0（官方口径不裁剪）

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
    int64_t step = 0;
    float loss = 0.0F;
    float mel_loss = 0.0F;
};

inline constexpr std::size_t kRvcLossHistory = 2048;

struct RvcTrainDiagnostics {
    std::deque<RvcTrainLossPoint> points;
    std::shared_ptr<const rvc::train::TrainMelPreview> mel;
};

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
};

// —— 训练页「断点续训」「梯度裁剪」进程级镜像（持久化配置在 AppConfig::rvc_train_resume /
// rvc_train_grad_clip，task-22 起写 settings.ini；页面与 App::init 会同步这两个函数）——
// 默认：断点续训开、梯度裁剪关（= 官方 train.py 的 clip_grad_value_(params, None) 口径）。
bool rvc_train_resume_enabled();
void set_rvc_train_resume_enabled(bool enabled);
bool rvc_train_grad_clip_enabled();
void set_rvc_train_grad_clip_enabled(bool enabled);

// 当前进程链接的 LibTorch 是否真的有可用 CUDA（CPU-only 构建返回 false；训练页用它置灰 AMP/GPU 缓存）
bool rvc_train_cuda_available();
std::string rvc_train_device_info();

class RvcTrainRunner {
public:
    RvcTrainRunner();
    ~RvcTrainRunner();
    RvcTrainRunner(const RvcTrainRunner&) = delete;
    RvcTrainRunner& operator=(const RvcTrainRunner&) = delete;

    bool start(RvcTrainOptions options);
    void cancel();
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
    void push_diagnostic(const RvcTrainLossPoint& point);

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
};

}  // namespace voc
