#include "lib/training/service/training_job.h"
#include "lib/inference/service/gsv/detail/gsv_gpu_client.h"
#include "lib/foundation/text/text.h"
#include "gsv/i18n.hpp"

namespace voc {
using namespace gsv::train;
using gsv::i18n::gsv_caption;
using gsv::i18n::gsv_format;
namespace {
std::string display_path(const std::filesystem::path &path) { return wide_to_utf8(path.wstring()); }
} // namespace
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
                   .output = display_path(options.output)};
    }

    try {
        lane_.submit([this, use_gpu, options = std::move(options)](std::stop_token stop) {
            try {
                if (use_gpu) {
                    struct GpuCallbackContext {
                        TrainingJob *self = nullptr;
                        std::stop_token stop;
                    } context{this, stop};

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
                    request.devices = nullptr;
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
                        if (stage == 2 && epochs > 0 && batches > 0)
                            ctx->self->status_.fraction =
                                (epoch - 1 + static_cast<float>(batch) / batches) / epochs;
                        ctx->self->status_.message =
                            stage == 2 ? gsv_format("GPU 第 {} / {} 轮 · 批次 {} / {} · 累计 {} · loss {:.5f}",
                                                    epoch, epochs, batch, batches, global_step, loss)
                                       : (stage == 0 ? gsv_caption("GPU 构建训练特征")
                                                     : gsv_caption("GPU 加载训练图/权重"));
                    };
                    const auto cancelled_fn = [](void *user) -> int {
                        auto *ctx = static_cast<GpuCallbackContext *>(user);
                        return ctx->stop.stop_requested() ? 1 : 0;
                    };
                    char error[1024]{};
                    const int rc =
                        gpu::gsv_gpu_client().train(request, log_fn, progress_fn, cancelled_fn, &context, error,
                                                    static_cast<int>(sizeof(error)));
                    {
                        std::scoped_lock lock(mutex_);
                        status_.running = false;
                        if (rc == 1) {
                            status_.cancelling = false;
                            status_.completed = false;
                            status_.message = gsv_caption("训练已取消");
                        } else if (rc < 0) {
                            throw std::runtime_error(error[0] ? error : "GPU 训练失败");
                        } else {
                            status_.completed = true;
                            status_.fraction = 1;
                            status_.message = gsv_caption("GPU 训练完成");
                        }
                    }

                    return;
                }
                const auto result = run_training_job(options, stop, [this](const TrainingProgress &update) {
                    std::scoped_lock lock(mutex_);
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
                std::scoped_lock lock(mutex_);
                status_.running = false;
                status_.completed = !result.cancelled;
                status_.message = result.cancelled ? gsv_caption("训练已取消") : gsv_caption("训练完成");
                if (!result.cancelled)
                    status_.fraction = 1;
            } catch (const std::exception &error) {
                std::scoped_lock lock(mutex_);
                status_.running = false;
                const std::string_view message = error.what();
                status_.message =
                    gsv_caption("训练失败 · ") + std::string(message.substr(0, message.find('\n')));
                events_.push_back({"GSV 训练失败：" + std::string(message), 4, true});
            }
        });
    } catch (const std::exception &error) {
        std::scoped_lock lock(mutex_);
        status_.running = false;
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
