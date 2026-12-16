import std;
import gsv;
import voc.training.gsv.gpu_client;
import voc.training.synthesis.gsv.gpu_abi;
import voc.training.service;
import voc.tasks.job;

import voc.foundation.text;
import voc.foundation.paths;

namespace voc {
using namespace gsv::train;
// 工作流只通过 voc.training.service 取文案；这里转发到 gsv::i18n 的翻译表。
// gsv_format 由服务接口中的模板基于本函数实现，内部调用仍保持原有格式语义。
const char* gsv_caption(const char* native_caption, const char* source_key) {
    return gsv::i18n::gsv_caption(native_caption, source_key);
}
namespace {
std::string display_path(const std::filesystem::path &path) { return wide_to_utf8(path.wstring()); }

// Domain event/status adapter. tasks::Job owns the worker, single active slot,
// stop token and terminal state; this state only keeps the rich TrainingStatus
// and the event queue that the UI drains.
struct TrainingJobState {
    std::move_only_function<void() noexcept> signal;
    mutable std::mutex mutex;
    TrainingStatus status;
    std::deque<TrainingJob::Event> events;
};

void no_effective_update(TrainingJobState& state) {
    auto& status = state.status;
    status.no_effective_update = true;
    status.weights.clear();
    status.message = gsv_format("无有效更新，未发布模型（跳过 {} · 待累积 {}）",
                                status.skipped_updates, status.pending_gradients);
    state.events.push_back({status.message, 3, true});
}

// The v1 progress callback includes the save point but carries no file paths.
std::filesystem::path gpu_checkpoint(const TrainingJobOptions& options, int epoch, std::int64_t step) {
    if (epoch <= 0 || (options.save_every > 1 && epoch % options.save_every != 0)) return {};
    if (options.kind == TrainingKind::S1)
        return options.output / std::format("s1_ckpt_e{}.pt", epoch);
    const auto prefix = options.kind == TrainingKind::S2Lora ? "LORA_G_" : "G_";
    return options.output / std::format("{}{}.pth", prefix, options.keep_latest ? 233333333333LL : step);
}

std::string published_weights(const std::filesystem::path& output) {
    std::ifstream report(output / "train_report.txt", std::ios::binary);
    constexpr std::string_view field = "shared_weights=";
    std::string weights;
    for (std::string line; std::getline(report, line);) {
        if (line.starts_with(field)) {
            if (line.ends_with('\r')) line.pop_back();
            weights = line.substr(field.size());
        }
    }
    std::error_code error;
    return !weights.empty() && std::filesystem::is_regular_file(to_path(weights), error) ? weights : "";
}
} // namespace

struct TrainingJob::Impl {
    // Declared before job: job is destroyed first (cancels and joins the worker)
    // while the event adapter is still alive.
    std::shared_ptr<TrainingJobState> state = std::make_shared<TrainingJobState>();
    tasks::Job<std::monostate> job;

    Impl() {
        auto shared = state;
        // The completion notification runs after Job publishes its terminal state;
        // clearing running/cancelling here keeps snapshot()/busy() aligned with the slot.
        job.set_completion_signal([shared]() noexcept {
            std::lock_guard lock(shared->mutex);
            shared->status.running = false;
            shared->status.cancelling = false;
            if (shared->signal) shared->signal();
        });
    }
};

TrainingDevices query_training_devices(TrainingModel model, const std::string& hint) {
    if (model == TrainingModel::Gsv) {
        // R13：分层设备查询。缺插件、版本/握手错误、缺导出、无可用 GPU 设备分别显示，
        // 只有插件入口与设备都可用才报告 cuda（旧的 cuda/cuda_error 字段保持兼容）。
        const auto status = training::query_gpu_training_devices(hint);
        const bool available = status.state == TrainingGpuDeviceState::Available;
        TrainingDevices devices{.cpu = true, .cuda = available,
                                .cuda_error = available ? std::string{} : status.detail};
        devices.plugin_present = status.plugin_present;
        devices.api_version_ok = status.api_version_ok;
        devices.exports_ok = status.exports_ok;
        devices.gpu_available = status.cuda_available;
        devices.device = available ? "cuda" : "";
        devices.detail = status.detail;
        return devices;
    }
    const auto probe = rvc_train_devices();
    TrainingDevices devices{.cpu = true, .cuda = probe.cuda_available};
    devices.plugin_present = probe.state != RvcTrainDeviceState::PluginMissing &&
                             probe.state != RvcTrainDeviceState::Disabled;
    devices.api_version_ok = devices.plugin_present && probe.state != RvcTrainDeviceState::ApiMismatch;
    devices.exports_ok = devices.api_version_ok && probe.state != RvcTrainDeviceState::MissingExports;
    devices.gpu_available = probe.cuda_available;
    devices.cuda_device_count = probe.cuda_device_count;
    devices.device = probe.cuda_available ? "cuda" : "";
    devices.detail = probe.reason;
    if (!devices.cuda) devices.cuda_error = probe.reason;
    return devices;
}

TrainingJob::TrainingJob() : impl_(std::make_unique<Impl>()) {}
TrainingJob::~TrainingJob() = default;

void TrainingJob::set_completion_signal(std::move_only_function<void() noexcept> signal) {
    std::lock_guard lock(impl_->state->mutex);
    impl_->state->signal = std::move(signal);
}


TrainingStatus TrainingJob::snapshot() const {
    auto& state = *impl_->state;
    std::lock_guard lock(state.mutex);
    return state.status;
}
bool TrainingJob::busy() const {
    auto& state = *impl_->state;
    std::lock_guard lock(state.mutex);
    return state.status.running || impl_->job.running();
}
std::deque<TrainingJob::Event> TrainingJob::drain() {
    auto& state = *impl_->state;
    std::lock_guard lock(state.mutex);
    return std::exchange(state.events, {});
}
void TrainingJob::start(TrainingJobOptions options, std::string label, bool use_gpu) {
    auto state = impl_->state;
    std::lock_guard lock(state->mutex);
    if (state->status.running || impl_->job.running())
        return;
    const std::string output = display_path(options.output);
    state->status = {.running = true,
                     .job = std::move(label),
                     .message = gsv_caption("正在检查训练输入"),
                     .output = output};

    // A single work item handles both GPU and CPU branches. Domain failures are
    // recorded in the adapter and rethrown so Job publishes Failed; cancellation
    // is observed through JobContext::stop and reflected in the terminal status.
    const bool started = impl_->job.start([state, use_gpu, options = std::move(options)](
                                              tasks::JobContext context) mutable -> std::monostate {
        const std::stop_token stop = context.stop;
        try {
            if (use_gpu) {
                const auto devices = query_training_devices(TrainingModel::Gsv);
                if (!devices.cuda) throw std::runtime_error(devices.cuda_error);
                struct GpuCallbackContext {
                    TrainingJobState *state = nullptr;
                    std::stop_token stop;
                    const TrainingJobOptions *options = nullptr;
                    bool published = false;
                    // v2 插件回传的发布路径（UTF-8）；旧插件为空，宿主按既有规则兜底。
                    std::string checkpoint;
                    std::string weights;
                    // R07：后端的有效/跳过/待累积更新计数（v1 旧插件恒为 0）。
                    std::int64_t effective_updates = 0;
                    std::int64_t skipped_updates = 0;
                    std::int64_t pending_gradients = 0;
                } callback{state.get(), stop, &options};

                const std::string dataset = display_path(options.dataset);
                const std::string frontend = display_path(options.frontend);
                const std::string train_models = display_path(options.train_models);
                const std::string sovits_base = display_path(options.sovits_base);
                const std::string output = display_path(options.output);
                const std::string resume_from = display_path(options.resume_from);
                GsvTrainRequest request{};
                request.dataset = dataset.c_str();
                request.frontend = frontend.c_str();
                request.train_models = train_models.c_str();
                request.sovits_base = sovits_base.c_str();
                request.output = output.c_str();
                request.resume_from = resume_from.empty() ? nullptr : resume_from.c_str();
                request.devices = options.devices.empty() ? nullptr : options.devices.c_str();
                request.kind = static_cast<int>(options.kind);
                request.version = static_cast<int>(options.version);
                request.epochs = options.epochs;
                request.batch = options.batch;
                request.save_every = options.save_every;
                request.lora_rank = options.lora_rank;
                request.max_steps = options.max_steps;
                request.cuda = 1;
                request.amp = static_cast<int>(options.amp);
                request.resume = options.resume ? 1 : 0;
                request.keep_latest = options.keep_latest ? 1 : 0;
                request.save_weights = options.save_weights ? 1 : 0;
                request.grad_checkpointing = options.grad_checkpointing ? 1 : 0;
                request.dpo = options.dpo ? 1 : 0;

                const auto log_fn = [](void *user, int level, const char *message) {
                    auto *ctx = static_cast<GpuCallbackContext *>(user);
                    if (message && *message) {
                        std::lock_guard lock(ctx->state->mutex);
                        auto &events = ctx->state->events;
                        if (events.size() == 600)
                            events.pop_front();
                        events.push_back({message, level});
                    }
                };
                const auto progress = [&callback](const training::GsvTrainingProgress &update) {
                    auto *ctx = &callback;
                    std::scoped_lock lock(ctx->state->mutex);
                    auto& status = ctx->state->status;
                    if (update.stage == 2 || update.stage == 3) {
                        status.effective_updates = ctx->effective_updates = update.effective_updates;
                        status.skipped_updates = ctx->skipped_updates = update.skipped_updates;
                        status.pending_gradients = ctx->pending_gradients = update.pending_gradients;
                    }
                    status.global_step = std::max(status.global_step, update.global_step);
                    if (update.stage == 2 && update.epochs > 0 && update.batches > 0) {
                        status.fraction = (update.epoch - 1 + static_cast<float>(update.batch) / update.batches) /
                                          update.epochs;
                        status.message = gsv_format("GPU 第 {} / {} 轮 · 批次 {} / {} · 累计 {} · loss {:.5f}",
                                                    update.epoch, update.epochs, update.batch, update.batches,
                                                    update.global_step, update.loss);
                    } else if (update.stage == 4) {
                        ctx->published = true;
                        // v2 插件直接回传发布产物路径（UTF-8）；旧插件没有路径时按既有命名规则兜底。
                        if (!update.checkpoint.empty()) {
                            ctx->checkpoint = update.checkpoint;
                            status.checkpoint = update.checkpoint;
                        }
                        if (!update.weights.empty()) {
                            ctx->weights = update.weights;
                            status.weights = update.weights;
                        }
                        if (update.checkpoint.empty() && update.weights.empty() && ctx->options != nullptr) {
                            std::error_code error;
                            const auto path = gpu_checkpoint(*ctx->options, update.epoch, update.global_step);
                            if (!path.empty() && std::filesystem::is_regular_file(path, error))
                                status.checkpoint = display_path(path);
                        }
                    } else if (update.stage == 3) {
                        status.message = gsv_format("正在保存训练产物 · 累计批次 {}", update.global_step);
                    } else {
                        status.message = update.stage == 0 ? gsv_caption("GPU 构建训练特征")
                                                           : gsv_caption("GPU 加载训练图/权重");
                    }
                };
                const auto cancelled_fn = [](void *user) -> int {
                    auto *ctx = static_cast<GpuCallbackContext *>(user);
                    return ctx->stop.stop_requested() ? 1 : 0;
                };
                const auto outcome = training::run_gpu_training(request, log_fn, progress, cancelled_fn, &callback);
                if (outcome.rc < 0)
                    throw std::runtime_error(outcome.error.empty() ? "GPU 训练失败" : outcome.error);
                std::string weights = outcome.weights;
                if (!outcome.published_paths_supported && weights.empty() && callback.published && options.save_weights)
                    weights = published_weights(options.output);   // 旧 v1 插件：读 report 的 shared_weights
                const auto terminal = classify_training_run_terminal(false, outcome.completed,
                                                                     outcome.cancel_requested, outcome.published);
                {
                    std::scoped_lock lock(state->mutex);
                    auto& status = state->status;
                    status.device = outcome.device;
                    status.effective_updates = callback.effective_updates;
                    status.skipped_updates = callback.skipped_updates;
                    status.pending_gradients = callback.pending_gradients;
                    if (outcome.rc == kTrainingNoEffectiveUpdate) {
                        no_effective_update(*state);
                        return {};
                    }
                    status.weights = weights;
                    status.deliverable = !weights.empty();
                    if (status.checkpoint.empty() && !outcome.checkpoint.empty())
                        status.checkpoint = outcome.checkpoint;
                    switch (terminal) {
                    case TrainingRunTerminal::Completed:
                        status.completed = true;
                        status.fraction = 1;
                        status.message = gsv_caption("GPU 训练完成");
                        break;
                    case TrainingRunTerminal::CompletedAfterCancelRequest:
                        status.completed = true;
                        status.fraction = 1;
                        status.message = gsv_caption("GPU 训练在取消请求后完成提交");
                        state->events.push_back({"GPU 训练在取消请求后完成提交（已发布产物保留）", 3, false});
                        break;
                    case TrainingRunTerminal::Stopped:
                        status.cancelled = true;
                        status.message = gsv_caption("训练已取消");
                        break;
                    case TrainingRunTerminal::StoppedAfterPublish:
                        status.cancelled = true;
                        status.message = gsv_caption("训练已取消（已发布断点保留）");
                        state->events.push_back({"GPU 训练已停止；已发布的检查点/权重保留", 3, false});
                        break;
                    case TrainingRunTerminal::Failed:
                        throw std::runtime_error("GPU 训练失败");
                    }
                    if (callback.effective_updates != 0 || callback.skipped_updates != 0 ||
                        callback.pending_gradients != 0)
                        status.message += gsv_format("（有效更新 {} · 跳过 {} · 待累积 {}）",
                                                     callback.effective_updates, callback.skipped_updates,
                                                     callback.pending_gradients);
                }
                return {};
            }
            options.cuda = false;
            options.devices.clear();
            const auto result = run_training_job(options, stop, [state](const TrainingProgress &update) {
                std::scoped_lock lock(state->mutex);
                auto& status = state->status;
                if (!update.device.empty()) status.device = update.device;
                if (update.stage == TrainingStage::Batch || update.stage == TrainingStage::Saving) {
                    status.effective_updates = update.effective_updates;
                    status.skipped_updates = update.skipped_updates;
                    status.pending_gradients = update.pending_gradients;
                }
                status.global_step = std::max(status.global_step, update.global_step);
                switch (update.stage) {
                case TrainingStage::Features:
                    status.message = update.batches == 0 ? gsv_caption("正在构建训练特征")
                                                          : gsv_format("构建训练特征 · {} / {}",
                                                                       update.batch, update.batches);
                    break;
                case TrainingStage::Loading:
                    status.message = gsv_caption("正在加载训练图、基础权重或续训断点");
                    break;
                case TrainingStage::Batch:
                    status.fraction =
                        (update.epoch - 1 + static_cast<float>(update.batch) / update.batches) /
                        update.epochs;
                    status.message = gsv_format("第 {} / {} 轮 · 批次 {} / {} · 累计 {} · loss {:.5f}",
                                                 update.epoch, update.epochs, update.batch, update.batches,
                                                 update.global_step, update.loss);
                    break;
                case TrainingStage::Saving:
                case TrainingStage::Published:
                    status.message = gsv_format("正在保存训练产物 · 累计批次 {}", update.global_step);
                    break;
                }
                if (!update.checkpoint.empty())
                    status.checkpoint = display_path(update.checkpoint);
                if (!update.weights.empty())
                    status.weights = display_path(update.weights);
            });
            const auto weights = display_path(result.weights);
            std::scoped_lock lock(state->mutex);
            auto& status = state->status;
            status.device = result.device;
            status.effective_updates = result.effective_updates;
            status.skipped_updates = result.skipped_updates;
            status.pending_gradients = result.pending_gradients;
            status.deliverable = result.deliverable;
            if (!result.cancelled && !result.training_effective) {
                no_effective_update(*state);
                return {};
            }
            status.weights = weights;
            status.completed = !result.cancelled;
            status.cancelled = result.cancelled;
            status.message = result.cancelled ? gsv_caption("训练已取消") : gsv_caption("训练完成");
            if (!result.cancelled) {
                status.fraction = 1;
                status.message += gsv_format("（有效更新 {} · 跳过 {} · 待累积 {}）",
                                             result.effective_updates, result.skipped_updates, result.pending_gradients);
            }
            return {};
        } catch (const std::exception &error) {
            std::scoped_lock lock(state->mutex);
            auto& status = state->status;
            status.error = error.what();
            const std::string_view message = error.what();
            status.message =
                gsv_caption("训练失败 · ") + std::string(message.substr(0, message.find('\n')));
            state->events.push_back({"GSV 训练失败：" + std::string(message), 4, true});
            throw;
        } catch (...) {
            std::scoped_lock lock(state->mutex);
            auto& status = state->status;
            status.error = "未知异常";
            status.message = gsv_caption("训练失败 · ") + status.error;
            state->events.push_back({"GSV 训练失败：" + status.error, 4, true});
            throw;
        }
    });
    if (!started) {
        const auto error = impl_->job.snapshot().error;
        auto& status = state->status;
        status.running = false;
        status.cancelling = false;
        status.error = error.empty() ? "无法启动训练" : error;
        status.message = std::string(gsv_caption("无法启动训练 · ")) + status.error;
    }
}

void TrainingJob::cancel() {
    auto& state = *impl_->state;
    std::scoped_lock lock(state.mutex);
    if (!state.status.running)
        return;
    state.status.cancelling = true;
    impl_->job.cancel();
}

} // namespace voc
