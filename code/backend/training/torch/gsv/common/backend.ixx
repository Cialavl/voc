export module gsv.training.backend;
import std;
export import gsv.training.control;
export import gsv.training.gpt;
export import gsv.training.job;
export import gsv.training.publication;
export import gsv.training.sovits;

// ============================================================================
// GSV 训练执行端口（项目自有契约，位于训练业务层）。
//
// 方向：业务编排（gsv.training / gsv_training）只通过本模块的纯值类型和
// TrainingBackend 接口调度训练；具体执行（epoch/batch 循环、优化器/AMP/loss、
// 保存/恢复、报告写入与发布钩子调用）由 Torch 后端拥有的 TrainingSession
// （gsv.training.torch_session / voc_gsv_training_backend）实现。
// 组合根（服务/GPU 适配器）负责链接并安装后端；没有安装后端时业务入口以
// 明确诊断失败，而不是静默回退到未链接的实现。
// ============================================================================

export extern "C++" {
namespace gsv::train {

// 设备后端提供数值计算入口，训练层统一映射参数、汇总进度和处理终态。
struct TrainingStages {
    std::function<int(const TrainingControl&)> features;
    decltype(&run_s1_finetune) s1 = nullptr;
    decltype(&run_s2_finetune) s2 = nullptr;
};

TrainingJobResult run_training_stages(const TrainingJobOptions& options, const std::filesystem::path& features,
                                      std::stop_token stop, const TrainingProgressFn& progress,
                                      const PublicationHooks& hooks, const TrainingStages& stages);

class TrainingBackend {
public:
    virtual ~TrainingBackend() = default;
    TrainingBackend(const TrainingBackend&) = delete;
    TrainingBackend& operator=(const TrainingBackend&) = delete;

    // 完整执行一次 V5 训练任务：输入校验、输出目录锁、特征暂存构建、
    // epoch/batch 训练、AMP/优化器、断点保存、train_report.txt 写入与发布钩子调用。
    virtual TrainingJobResult run_training_job(const TrainingJobOptions& options, std::stop_token stop,
                                               const TrainingProgressFn& progress,
                                               const PublicationHooks& hooks) = 0;

    // 单实验入口：解析默认目录、加锁、构建特征并执行 S1/S2 微调。
    virtual int run_experiment_finetune(S1FinetuneOptions options, const std::filesystem::path& experiment,
                                        const std::filesystem::path& frontend,
                                        const PublicationHooks& hooks) = 0;
    virtual int run_experiment_finetune(S2FinetuneOptions options, const std::filesystem::path& experiment,
                                        const std::filesystem::path& frontend,
                                        const PublicationHooks& hooks) = 0;

protected:
    TrainingBackend() = default;
};

// 安装/替换进程内后端实现；服务或组合根在调度训练前调用一次（可为测试注入假后端）。
void install_training_backend(std::shared_ptr<TrainingBackend> backend);
// 清除已安装实现（主要供测试隔离/恢复使用）。
void uninstall_training_backend() noexcept;
// 当前已安装实现；未安装时返回空。
std::shared_ptr<TrainingBackend> training_backend();
// 当前已安装实现；未安装时抛出带修复提示的 std::runtime_error。
std::shared_ptr<TrainingBackend> require_training_backend();

} // namespace gsv::train
} // export extern "C++"
