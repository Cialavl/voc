export module gsv.training.torch_session;
import std;
import gsv.training.backend;
import gsv.training.control;
import gsv.training.gpt;
import gsv.training.job;
import gsv.training.publication;
import gsv.training.sovits;

// ============================================================================
// 后端拥有的 Torch 训练会话（切片 C）。
//
// TorchTrainingSession 实现项目端口 gsv.training.backend::TrainingBackend，
// 拥有 V5 训练任务与实验级微调的完整执行：输入校验、输出锁、特征暂存目录、
// 特征构建调用、epoch/batch 循环（s1/s2_finetune.cpp）、优化器/AMP/loss、
// 保存/恢复、train_report.txt 写入（含错误追加行）以及通过 PublicationHooks
// 触发的业务发布副作用。训练业务 gsv_training 只负责调度与提供 hooks。
// ============================================================================

export extern "C++" {
namespace gsv::train {

class TorchTrainingSession final : public TrainingBackend {
public:
    TorchTrainingSession();
    ~TorchTrainingSession() override;
    TorchTrainingSession(const TorchTrainingSession&) = delete;
    TorchTrainingSession& operator=(const TorchTrainingSession&) = delete;

    TrainingJobResult run_training_job(const TrainingJobOptions& options, std::stop_token stop,
                                       const TrainingProgressFn& progress,
                                       const PublicationHooks& hooks) override;
    int run_experiment_finetune(S1FinetuneOptions options, const std::filesystem::path& experiment,
                                const std::filesystem::path& frontend,
                                const PublicationHooks& hooks) override;
    int run_experiment_finetune(S2FinetuneOptions options, const std::filesystem::path& experiment,
                                const std::filesystem::path& frontend,
                                const PublicationHooks& hooks) override;
};

// 组合根/测试可显式取得的 Torch 训练后端实例。
std::shared_ptr<TrainingBackend> make_torch_training_session();
// 幂等安装显式入口：已安装实现存在时不覆盖，返回后保证进程内已有后端。
void install_torch_training_session();

} // namespace gsv::train
} // export extern "C++"
