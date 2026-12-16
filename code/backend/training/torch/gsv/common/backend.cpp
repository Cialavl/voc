module gsv.training.backend;
import std;

extern "C++" {
namespace gsv::train {
namespace {

std::mutex& registry_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::shared_ptr<TrainingBackend>& registry_slot() {
    static std::shared_ptr<TrainingBackend> slot;
    return slot;
}

} // namespace

TrainingJobResult run_training_stages(const TrainingJobOptions& options, const std::filesystem::path& features,
                                      std::stop_token stop, const TrainingProgressFn& progress,
                                      const PublicationHooks& hooks, const TrainingStages& stages) {
    if (stop.stop_requested()) return {.cancelled = true};
    const bool s1 = options.kind == TrainingKind::S1;
    if (!stages.features || (s1 ? !stages.s1 : !stages.s2)) throw std::invalid_argument("缺少训练计算入口");
    TrainingJobResult result;
    const TrainingControl control{stop, [&](const TrainingProgress& update) {
        result.observe(update);
        if (progress) progress(update);
    }};
    control.notify({.stage = TrainingStage::Features});
    int status = stages.features(control);
    if (status == kTrainingCancelled || stop.stop_requested()) return {.cancelled = true};
    if (status != 0) throw std::runtime_error("训练特征构建失败，请检查数据集的样本与训练日志");

    const auto output = std::filesystem::absolute(options.output);
    const auto experiment = std::filesystem::weakly_canonical(options.dataset).filename().u8string();
    const auto configure = [&](auto& train) {
        if (!experiment.empty()) train.experiment_name.assign(reinterpret_cast<const char*>(experiment.data()), experiment.size());
        train.features_dir = features;
        train.train_models = options.train_models;
        train.out_dir = output;
        train.epochs = options.epochs;
        train.batch = options.batch;
        train.cuda = options.cuda;
        train.devices = options.devices;
        train.amp = options.amp;
        train.max_steps = options.max_steps;
        train.resume = options.resume;
        train.resume_from = options.resume_from;
        train.full_ckpt_every_epochs = options.save_every;
        train.keep_latest_ckpt = options.keep_latest;
    };
    const auto version = options.version == TrainingVersion::Dev ? "v5dev" : "v5turbo";
    try {
        if (s1) {
            S1FinetuneOptions train;
            configure(train);
            train.version = version;
            train.dpo = options.dpo;
            train.save_half_ckpt = options.save_weights;
            status = stages.s1(train, control, hooks);
        } else {
            S2FinetuneOptions train;
            configure(train);
            const bool lora = options.kind == TrainingKind::S2Lora;
            train.lora_rank = lora ? options.lora_rank : 0;
            train.lora_version = version;
            if (lora) train.lora_base = options.sovits_base;
            else train.full_base = options.sovits_base;
            train.save_inference_weights = options.save_weights;
            train.lora_weights_at_checkpoint = true;
            train.use_grad_ckpt = options.grad_checkpointing;
            status = stages.s2(train, control, hooks);
        }
    } catch (const std::exception& error) {
        std::ofstream report(output / "train_report.txt", std::ios::binary | std::ios::app);
        report << "\nerror: " << error.what() << '\n';
        throw;
    }
    if (status != 0 && status != kTrainingCancelled && status != kTrainingNoEffectiveUpdate)
        throw std::runtime_error("训练失败，请检查设备、模型与训练日志");
    result.finish(status == kTrainingCancelled);
    return result;
}

void install_training_backend(std::shared_ptr<TrainingBackend> backend) {
    std::lock_guard lock(registry_mutex());
    registry_slot() = std::move(backend);
}

void uninstall_training_backend() noexcept {
    try {
        std::lock_guard lock(registry_mutex());
        registry_slot().reset();
    } catch (...) {
    }
}

std::shared_ptr<TrainingBackend> training_backend() {
    std::lock_guard lock(registry_mutex());
    return registry_slot();
}

std::shared_ptr<TrainingBackend> require_training_backend() {
    if (auto backend = training_backend()) return backend;
    throw std::runtime_error(
        "GSV Torch 训练后端尚未安装：组合根需链接 voc_gsv_training_backend 并安装 TorchTrainingSession");
}

} // namespace gsv::train
} // extern "C++"
