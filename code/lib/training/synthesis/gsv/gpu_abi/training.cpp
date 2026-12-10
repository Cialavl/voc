#include "gsv/train_abi.h"
#include "gsv/training.h"
#include "model/torch_env.hpp"

#include <torch/torch.h>
#include <algorithm>
#include <cstring>
#include <stop_token>
#include <string>

namespace {

void copy_error(char* error, int error_size, const std::string& message) {
    if (error == nullptr || error_size <= 0) return;
    const int n = static_cast<int>(std::min<std::size_t>(message.size(), static_cast<std::size_t>(error_size - 1)));
    std::memcpy(error, message.data(), static_cast<std::size_t>(n));
    error[n] = '\0';
}

int map_stage(gsv::train::TrainingStage stage) {
    switch (stage) {
    case gsv::train::TrainingStage::Features: return 0;
    case gsv::train::TrainingStage::Loading: return 1;
    case gsv::train::TrainingStage::Batch: return 2;
    case gsv::train::TrainingStage::Saving: return 3;
    case gsv::train::TrainingStage::Published: return 4;
    }
    return 0;
}

} // namespace

GSV_TRAIN_EXPORT int gsv_train_api_version() { return 1; }

GSV_TRAIN_EXPORT int gsv_train_available() {
    try {
        gsv::model::initialize();
        return torch::cuda::is_available() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

GSV_TRAIN_EXPORT int gsv_train_run(const GsvTrainRequest* request,
                                   GsvTrainLogFn log_fn, GsvTrainProgressFn progress_fn,
                                   GsvTrainCancelledFn cancelled_fn, void* user,
                                   char* error, int error_size) {
    if (request == nullptr) {
        copy_error(error, error_size, "训练请求为空");
        return -2;
    }
    if (gsv_train_available() == 0) {
        copy_error(error, error_size, "当前 GPU 模块 没有可用的 CUDA 训练设备");
        return -2;
    }
    try {
        gsv::train::TrainingJobOptions options;
        options.dataset = request->dataset ? request->dataset : "";
        options.frontend = request->frontend ? request->frontend : "";
        options.train_models = request->train_models ? request->train_models : "";
        options.sovits_base = request->sovits_base ? request->sovits_base : "";
        options.output = request->output ? request->output : "";
        options.resume_from = request->resume_from ? request->resume_from : "";
        options.devices = request->devices ? request->devices : "";
        options.kind = static_cast<gsv::train::TrainingKind>(request->kind);
        options.version = static_cast<gsv::train::TrainingVersion>(request->version);
        options.epochs = request->epochs;
        options.batch = request->batch;
        options.save_every = request->save_every;
        options.lora_rank = request->lora_rank;
        options.max_steps = request->max_steps;
        options.cuda = request->cuda != 0;
        options.amp = static_cast<gsv::train::AmpMode>(request->amp);
        options.resume = request->resume != 0;
        options.keep_latest = request->keep_latest != 0;
        options.save_weights = request->save_weights != 0;
        options.grad_checkpointing = request->grad_checkpointing != 0;
        options.dpo = request->dpo != 0;

        std::stop_source stop_source;
        const auto progress = [&](const gsv::train::TrainingProgress& update) {
            if (cancelled_fn != nullptr && cancelled_fn(user) != 0) stop_source.request_stop();
            if (progress_fn != nullptr) {
                progress_fn(user, map_stage(update.stage), update.epoch, update.epochs,
                            update.global_step, static_cast<int>(update.batch), static_cast<int>(update.batches),
                            update.loss);
            }
        };
        if (log_fn != nullptr) log_fn(user, 0, "GPU 训练开始（CUDA）");
        const auto result = gsv::train::run_training_job(options, stop_source.get_token(), progress);
        if (result.cancelled) {
            if (log_fn != nullptr) log_fn(user, 0, "GPU 训练已取消");
            return 1;
        }
        if (log_fn != nullptr) log_fn(user, 5, "GPU 训练完成");
        return 0;
    } catch (const std::exception& e) {
        copy_error(error, error_size, e.what());
        return -1;
    } catch (...) {
        copy_error(error, error_size, "GPU 训练未知异常");
        return -1;
    }
}

