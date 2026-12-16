module voc.training.synthesis.gsv.gpu_abi;
import std;
import voc.compute.runtime;
import gsv;
import gsv.training.job;
import gsv.torch_environment;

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

// 请求映射：六个路径字段走 gsv.training.job 的显式 UTF-8 -> path 转换（R05）。
// 其余字段是纯数值/枚举，直接按既有语义映射。
gsv::train::TrainingJobOptions map_request(const GsvTrainRequest& request) {
    gsv::train::TrainingJobOptions options;
    const gsv::train::TrainingAbiPaths paths{
        .dataset = request.dataset ? request.dataset : "",
        .frontend = request.frontend ? request.frontend : "",
        .train_models = request.train_models ? request.train_models : "",
        .sovits_base = request.sovits_base ? request.sovits_base : "",
        .output = request.output ? request.output : "",
        .resume_from = request.resume_from ? request.resume_from : "",
    };
    gsv::train::assign_training_abi_paths(options, paths);
    options.devices = request.devices ? request.devices : "";
    options.kind = static_cast<gsv::train::TrainingKind>(request.kind);
    options.version = static_cast<gsv::train::TrainingVersion>(request.version);
    options.epochs = request.epochs;
    options.batch = request.batch;
    options.save_every = request.save_every;
    options.lora_rank = request.lora_rank;
    options.max_steps = request.max_steps;
    options.cuda = request.cuda != 0;
    options.amp = static_cast<gsv::train::AmpMode>(request.amp);
    options.resume = request.resume != 0;
    options.keep_latest = request.keep_latest != 0;
    options.save_weights = request.save_weights != 0;
    options.grad_checkpointing = request.grad_checkpointing != 0;
    options.dpo = request.dpo != 0;
    return options;
}

// 最近一次发布事件的产物路径（UTF-8）。训练后端在 Published 进度事件里给出路径，
// 插件原样回传，宿主不再按命名规则猜检查点或读 train_report.txt（R13）。
struct PublishTracker {
    bool published = false;
    std::string checkpoint;
    std::string weights;
};

void observe_progress(PublishTracker& tracker, const gsv::train::TrainingProgress& update) {
    if (update.stage != gsv::train::TrainingStage::Published) return;
    if (!update.checkpoint.empty()) {
        tracker.checkpoint = gsv::train::training_path_to_utf8(update.checkpoint);
        tracker.published = true;
    }
    if (!update.weights.empty()) {
        tracker.weights = gsv::train::training_path_to_utf8(update.weights);
        tracker.published = true;
    }
}

void copy_device(char (&device)[32], const std::string& text) {
    const auto count = std::min<std::size_t>(text.size(), sizeof(device) - 1);
    std::memcpy(device, text.data(), count);
    device[count] = '\0';
}

// v1/v2 共用的执行体：独立取消监视线程（R22）+ 进度/发布路径跟踪（R13）。
int run_with_progress(const GsvTrainRequest* request, GsvTrainLogFn log_fn,
                      const std::function<void(const gsv::train::TrainingProgress&)>& emit,
                      GsvTrainCancelledFn cancelled_fn, void* user,
                      PublishTracker& tracker, GsvTrainRunOutcome& outcome, char* error, int error_size) {
    if (request == nullptr) {
        copy_error(error, error_size, "训练请求为空");
        return -2;
    }
    if (gsv_train_available() == 0) {
        copy_error(error, error_size, "当前 GPU 模块 没有可用的 CUDA 训练设备");
        return -2;
    }
    try {
        auto options = map_request(*request);
        outcome.device_index = -1;

        std::stop_source stop_source;
        // 与进度/日志回调频率解耦：训练阶段长时间不回调时也能在可中断点停止。
        gsv::train::TrainingCancelWatcher watcher(stop_source, [&] {
            return cancelled_fn != nullptr && cancelled_fn(user) != 0;
        });
        if ((cancelled_fn != nullptr && cancelled_fn(user) != 0) || watcher.requested() ||
            stop_source.get_token().stop_requested()) {
            // 进入耗时阶段前先看取消；监视线程可能已先一步请求停止。
            outcome.cancel_requested = 1;
            outcome.stopped = 1;
            watcher.stop_now();
            copy_error(error, error_size, "训练已取消");
            return 1;
        }

        const auto progress = [&](const gsv::train::TrainingProgress& update) {
            if (!update.device.empty()) {
                copy_device(outcome.device, update.device);
                outcome.device_index = gsv::train::training_device_label(update.device).device_index;
            }
            observe_progress(tracker, update);
            if (emit) emit(update);
        };
        if (log_fn != nullptr) log_fn(user, 0, "GPU 训练开始（CUDA）");
        const auto result = gsv::train::run_training_job(options, stop_source.get_token(), progress);
        // 训练结束后先停监视线程再分类/返回，避免回调悬挂。
        watcher.stop_now();
        outcome.cancel_requested = watcher.requested() || stop_source.get_token().stop_requested() ? 1 : 0;
        outcome.stopped = result.cancelled ? 1 : 0;
        outcome.completed = !result.cancelled && result.training_effective ? 1 : 0;
        outcome.published = tracker.published ? 1 : 0;
        if (result.cancelled) {
            if (log_fn != nullptr) log_fn(user, 0, "GPU 训练已取消");
            return 1;
        }
        if (!result.training_effective) {
            copy_error(error, error_size, "本次训练无有效参数更新，未发布模型");
            return gsv::train::kTrainingNoEffectiveUpdate;
        }
        if (log_fn != nullptr) {
            if (outcome.cancel_requested)
                log_fn(user, 0, "GPU 训练在取消请求后完成提交（已发布产物保留）");
            else
                log_fn(user, 5, "GPU 训练完成");
        }
        return 0;
    } catch (const std::exception& e) {
        copy_error(error, error_size, e.what());
        return -1;
    } catch (...) {
        copy_error(error, error_size, "GPU 训练未知异常");
        return -1;
    }
}

} // namespace

extern "C" int gsv_train_api_version() { return GSV_TRAIN_API_VERSION; }

extern "C" int gsv_train_available() {
    try {
        gsv::model::initialize();
        return voc::compute::cuda_available() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

extern "C" int gsv_train_run(const GsvTrainRequest* request,
                                   GsvTrainLogFn log_fn, GsvTrainProgressFn progress_fn,
                                   GsvTrainCancelledFn cancelled_fn, void* user,
                                   char* error, int error_size) {
    PublishTracker tracker;
    GsvTrainRunOutcome outcome{};
    outcome.struct_size = static_cast<std::int32_t>(sizeof(GsvTrainRunOutcome));
    outcome.api_version = GSV_TRAIN_API_VERSION;
    const auto emit = [&](const gsv::train::TrainingProgress& update) {
        if (progress_fn != nullptr)
            progress_fn(user, map_stage(update.stage), update.epoch, update.epochs, update.global_step,
                        static_cast<int>(update.batch), static_cast<int>(update.batches), update.loss);
    };
    const int rc = run_with_progress(request, log_fn, emit, cancelled_fn, user, tracker, outcome, error, error_size);
    return rc == gsv::train::kTrainingNoEffectiveUpdate ? -1 : rc;
}

extern "C" int gsv_train_run_v2(const GsvTrainRequest* request,
                                GsvTrainLogFn log_fn, GsvTrainProgressV2Fn progress_fn,
                                GsvTrainCancelledFn cancelled_fn, void* user,
                                GsvTrainRunOutcome* outcome,
                                char* error, int error_size) {
    if (outcome == nullptr) {
        copy_error(error, error_size, "训练结果结构为空");
        return -2;
    }
    if (outcome->struct_size != static_cast<std::int32_t>(sizeof(GsvTrainRunOutcome)) ||
        outcome->api_version != GSV_TRAIN_API_VERSION) {
        copy_error(error, error_size,
                   std::format("训练接口结果结构版本不兼容：宿主 {}/{}，插件 {}/{}，必须与主程序同版本重建",
                               outcome->struct_size, outcome->api_version,
                               static_cast<std::int32_t>(sizeof(GsvTrainRunOutcome)), GSV_TRAIN_API_VERSION));
        return -3;
    }
    PublishTracker tracker;
    GsvTrainRunOutcome local{};
    local.struct_size = static_cast<std::int32_t>(sizeof(GsvTrainRunOutcome));
    local.api_version = GSV_TRAIN_API_VERSION;
    const auto emit = [&](const gsv::train::TrainingProgress& update) {
        if (progress_fn == nullptr) return;
        const bool published = update.stage == gsv::train::TrainingStage::Published;
        const std::string checkpoint =
            published ? gsv::train::training_path_to_utf8(update.checkpoint) : std::string{};
        const std::string weights = published ? gsv::train::training_path_to_utf8(update.weights) : std::string{};
        const GsvTrainProgressV2 event{
            .stage = map_stage(update.stage),
            .epoch = update.epoch,
            .epochs = update.epochs,
            .global_step = update.global_step,
            .batch = static_cast<int>(update.batch),
            .batches = static_cast<int>(update.batches),
            .loss = update.loss,
            .checkpoint = checkpoint.empty() ? nullptr : checkpoint.c_str(),
            .weights = weights.empty() ? nullptr : weights.c_str(),
            .effective_updates = update.effective_updates,
            .skipped_updates = update.skipped_updates,
            .pending_gradients = update.pending_gradients,
        };
        progress_fn(user, &event);
    };
    const auto rc = run_with_progress(request, log_fn, emit, cancelled_fn, user, tracker, local, error, error_size);
    *outcome = local;
    return rc;
}
