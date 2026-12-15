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
