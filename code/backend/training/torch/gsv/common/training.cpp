module gsv.training;
import std;
import gsv.training.api;
import gsv.training.backend;

extern "C++" {
namespace gsv::train {
namespace {

// 切片 B：业务层接管发布/保留副作用。后端只在保存点触发事件并保留序列化；
// 共享权重复制、旧断点清理、Lightning last.ckpt 别名切换在此执行。
// 后端使用 publish_weights 返回的共享路径写 report 的 shared_weights= 行，并保持
// 既有通知顺序（先本地导出/发布，再 Published 通知，最后 adapter/weights 记录）。
PublicationHooks business_publication_hooks() {
    PublicationHooks hooks;
    hooks.lightning_checkpoint_saved = [](const LightningCheckpointEvent& event) {
        publish_checkpoint_alias(event.target, event.alias);
        if (event.prune_old) prune_lightning_s1_checkpoints(event.target);
    };
    hooks.checkpoint_saved = [](const SavedCheckpointEvent& event) {
        if (event.prune_old) prune_training_checkpoints(event.checkpoint, event.prefix, event.suffix);
    };
    hooks.publish_weights = [](const InferenceWeightEvent& event) {
        return publish_inference_weight(event.local_path, event.save_weight_dir, event.family, event.version, event.filename);
    };
    return hooks;
}

} // namespace

// 业务入口只做调度：具体训练执行由组合根安装的 TorchTrainingSession 拥有。
// 发布/清理副作用仍通过业务 PublicationHooks 注入，保持切片 B 的所有权划分。
int run_experiment_finetune(S1FinetuneOptions options, const std::filesystem::path& experiment,
                           const std::filesystem::path& frontend) {
    return require_training_backend()->run_experiment_finetune(std::move(options), experiment, frontend,
                                                               business_publication_hooks());
}

int run_experiment_finetune(S2FinetuneOptions options, const std::filesystem::path& experiment,
                           const std::filesystem::path& frontend) {
    return require_training_backend()->run_experiment_finetune(std::move(options), experiment, frontend,
                                                               business_publication_hooks());
}

TrainingJobResult run_training_job(const TrainingJobOptions& options, std::stop_token stop,
                                  const TrainingProgressFn& progress) {
    // 与旧入口一致：已取消的请求不启动后端。
    if (stop.stop_requested()) return {.cancelled = true};
    return require_training_backend()->run_training_job(options, stop, progress, business_publication_hooks());
}

} // namespace gsv::train
} // extern "C++"
