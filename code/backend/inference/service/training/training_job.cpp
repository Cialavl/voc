import std;
import gsv;
import voc.training.gsv.gpu_client;
import voc.training.synthesis.gsv.gpu_abi;
import voc.training.service;

import voc.foundation.text;
import voc.foundation.paths;

namespace voc {
using namespace gsv::train;
using gsv::i18n::gsv_caption;
using gsv::i18n::gsv_format;
namespace {
std::string display_path(const std::filesystem::path &path) { return wide_to_utf8(path.wstring()); }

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

TrainingDevices query_training_devices(TrainingModel model, const std::string& hint) {
    if (model == TrainingModel::Gsv) {
        const bool available = training::gpu_training_available(hint);
        return {.cpu = true, .cuda = available,
                .cuda_error = available ? "" : "GPT-SoVITS CUDA 训练入口或设备不可用"};
    }
#ifdef VOC_HAS_RVC_CPU_TRAINING
    constexpr bool cpu = true;
#else
    constexpr bool cpu = false;
#endif
    const bool cuda = rvc_train_cuda_available();
    return {.cpu = cpu, .cuda = cuda, .cuda_error = cuda ? "" : "RVC CUDA 训练入口或设备不可用"};
}

TrainingStatus TrainingJob::snapshot() const {
    std::lock_guard lock(mutex_);
    return status_;
}
bool TrainingJob::busy() const {
    std::lock_guard lock(mutex_);
    return status_.running;
}
std::deque<TrainingJob::Event> TrainingJob::drain() {
    std::lock_guard lock(mutex_);
    return std::exchange(events_, {});
}
void TrainingJob::start(TrainingJobOptions options, std::string label, bool use_gpu) {
    {
        std::scoped_lock lock(mutex_);
        if (status_.running)
            return;
        status_ = {.running = true,
                   .job = std::move(label),
                   .message = gsv_caption("正在检查训练输入"),
                   .output = display_path(options.output),
                   .device = use_gpu ? "" : "cpu"};
    }

    try {
        lane_.submit([this, use_gpu, options = std::move(options)](std::stop_token stop) mutable {
            try {
                if (use_gpu) {
                    const auto devices = query_training_devices(TrainingModel::Gsv);
                    if (!devices.cuda) throw std::runtime_error(devices.cuda_error);
                    struct GpuCallbackContext {
                        TrainingJob *self = nullptr;
                        std::stop_token stop;
                        const TrainingJobOptions& options;
                        bool published = false;
                    } context{this, stop, options};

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
                            std::lock_guard lock(ctx->self->mutex_);
                            auto &events = ctx->self->events_;
                            if (events.size() == 600)
                                events.pop_front();
                            events.push_back({message, level});
                        }
                    };
                    const auto progress_fn = [](void *user, int stage, int epoch, int epochs,
                                                std::int64_t global_step, int batch, int batches, double loss) {
                        auto *ctx = static_cast<GpuCallbackContext *>(user);
                        std::scoped_lock lock(ctx->self->mutex_);
                        auto& status = ctx->self->status_;
                        status.device = ctx->options.devices.empty() ? "cuda" : ctx->options.devices;
                        status.global_step = std::max(status.global_step, global_step);
                        if (stage == 2 && epochs > 0 && batches > 0) {
                            status.fraction = (epoch - 1 + static_cast<float>(batch) / batches) / epochs;
                            status.message = gsv_format("GPU 第 {} / {} 轮 · 批次 {} / {} · 累计 {} · loss {:.5f}",
                                                        epoch, epochs, batch, batches, global_step, loss);
                        } else if (stage == 4) {
                            ctx->published = true;
                            std::error_code error;
                            const auto path = gpu_checkpoint(ctx->options, epoch, global_step);
                            if (!path.empty() && std::filesystem::is_regular_file(path, error))
                                status.checkpoint = display_path(path);
                        } else if (stage == 3) {
                            status.message = gsv_format("正在保存训练产物 · 累计批次 {}", global_step);
                        } else {
                            status.message = stage == 0 ? gsv_caption("GPU 构建训练特征")
                                                        : gsv_caption("GPU 加载训练图/权重");
                        }
                    };
                    const auto cancelled_fn = [](void *user) -> int {
                        auto *ctx = static_cast<GpuCallbackContext *>(user);
                        return ctx->stop.stop_requested() ? 1 : 0;
                    };
                    char error[1024]{};
                    const int rc =
                        training::run_gpu_training(request, log_fn, progress_fn, cancelled_fn, &context, error,
                                                    static_cast<int>(sizeof(error)));
                    if (rc < 0) throw std::runtime_error(error[0] ? error : "GPU 训练失败");
                    const auto weights = context.published && options.save_weights ? published_weights(options.output) : "";
                    {
                        std::scoped_lock lock(mutex_);
                        status_.running = false;
                        status_.cancelling = false;
                        status_.weights = weights;
                        if (rc == 1) {
                            status_.cancelled = true;
                            status_.message = gsv_caption("训练已取消");
                        } else {
                            status_.completed = true;
                            status_.fraction = 1;
                            status_.message = gsv_caption("GPU 训练完成");
                        }
                    }

                    return;
                }
                options.cuda = false;
                options.devices.clear();
                const auto result = run_training_job(options, stop, [this](const TrainingProgress &update) {
                    std::scoped_lock lock(mutex_);
                    status_.global_step = std::max(status_.global_step, update.global_step);
                    switch (update.stage) {
                    case TrainingStage::Features:
                        status_.message = update.batches == 0 ? gsv_caption("正在构建训练特征")
                                                              : gsv_format("构建训练特征 · {} / {}",
                                                                           update.batch, update.batches);
                        break;
                    case TrainingStage::Loading:
                        status_.message = gsv_caption("正在加载训练图、基础权重或续训断点");
                        break;
                    case TrainingStage::Batch:
                        status_.fraction =
                            (update.epoch - 1 + static_cast<float>(update.batch) / update.batches) /
                            update.epochs;
                        status_.message = gsv_format("第 {} / {} 轮 · 批次 {} / {} · 累计 {} · loss {:.5f}",
                                                     update.epoch, update.epochs, update.batch, update.batches,
                                                     update.global_step, update.loss);
                        break;
                    case TrainingStage::Saving:
                    case TrainingStage::Published:
                        status_.message = gsv_format("正在保存训练产物 · 累计批次 {}", update.global_step);
                        break;
                    }
                    if (!update.checkpoint.empty())
                        status_.checkpoint = display_path(update.checkpoint);
                    if (!update.weights.empty())
                        status_.weights = display_path(update.weights);
                });
                const auto weights = !result.weights.empty() ? published_weights(options.output) : "";
                std::scoped_lock lock(mutex_);
                if (!weights.empty()) status_.weights = weights;
                status_.running = false;
                status_.completed = !result.cancelled;
                status_.cancelled = result.cancelled;
                status_.cancelling = false;
                status_.message = result.cancelled ? gsv_caption("训练已取消") : gsv_caption("训练完成");
                if (!result.cancelled)
                    status_.fraction = 1;
            } catch (const std::exception &error) {
                std::scoped_lock lock(mutex_);
                status_.running = false;
                status_.cancelling = false;
                status_.error = error.what();
                const std::string_view message = error.what();
                status_.message =
                    gsv_caption("训练失败 · ") + std::string(message.substr(0, message.find('\n')));
                events_.push_back({"GSV 训练失败：" + std::string(message), 4, true});
            }
        });
    } catch (const std::exception &error) {
        std::scoped_lock lock(mutex_);
        status_.running = false;
        status_.error = error.what();
        status_.message = std::string(gsv_caption("无法启动训练 · ")) + error.what();
    }
}

void TrainingJob::cancel() {
    std::scoped_lock lock(mutex_);
    if (!status_.running)
        return;
    status_.cancelling = true;
    lane_.cancel();
}

} // namespace voc
