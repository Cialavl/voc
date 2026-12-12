import std;
import voc.workflows.enhancement.separation_job;

import voc.inference.separation;

namespace voc {

SeparationResult run_separation(const SeparationRequest& request, std::stop_token stop,
    const std::function<void(SeparationProgress)>& progress) {
    return inference::separate(request, stop, progress);
}

std::span<const SeparationPreset> SeparationJob::presets() {
    return inference::separation_model_presets();
}

void SeparationJob::start(SeparationRequest request) {
    if ((request.input.empty() && request.inputs.empty()) || request.primary.empty() ||
        (request.preset_id.empty() ? request.weights.empty() : request.models.empty())) return;

    const std::lock_guard lock(mutex_);
    if (status_.running) return;
    lane_.submit([this, request = std::move(request)](std::stop_token stop) {
        auto finish = [this](std::string message, std::string error = {}) {
            const std::lock_guard update(mutex_);
            status_.message = std::move(message);
            if (!error.empty()) status_.error = std::move(error);
            status_.running = false;
        };
        try {
            if (stop.stop_requested()) {
                finish("已取消");
                return;
            }
            const auto result = run_separation(request, stop, [this](SeparationProgress event) {
                const std::lock_guard update(mutex_);
                if (event.total > 0) {
                    status_.progress = std::clamp((static_cast<float>(event.processed) + event.file_fraction) /
                        static_cast<float>(event.total), 0.0f, 1.0f);
                }
                if (event.error) status_.error = std::move(event.message);
                else if (!event.message.empty()) status_.message = std::move(event.message);
            });
            finish(std::format("{} · 成功 {} / {} · 失败 {}",
                result.cancelled ? "已取消" : "已完成", result.completed, result.total, result.failed));
        } catch (const std::exception& error) {
            finish(stop.stop_requested() ? "已取消" : "分离失败", stop.stop_requested() ? "" : error.what());
        } catch (...) {
            finish("分离失败", "未知错误");
        }
    });
    status_ = {.running = true, .message = "准备分离"};
}

void SeparationJob::cancel() {
    lane_.cancel();
}

SeparationStatus SeparationJob::snapshot() const {
    const std::lock_guard lock(mutex_);
    return status_;
}

} // namespace voc
