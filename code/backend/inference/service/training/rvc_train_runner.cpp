#include <cctype>
#include <cmath>
#include <cstdlib>
#include <windows.h>
import std;
import voc.inference.service.runtime;
import voc.training.conversion.rvc;
import voc.training.conversion.rvc.gpu_abi.rvc_train_gpu_api;
import voc.training.service;

import voc.foundation.paths;
import voc.foundation.text;

namespace {

using RvcTrainGpuRunFn = VocRvcTrainGpuRunFn;

struct TrainingAbi {
    using Function = RvcTrainGpuRunFn;
    static constexpr auto backend = VOC_INFERENCE_RVC_TRAINING;
    static constexpr auto name = "voc_rvc_train_gpu_run";
};

RvcTrainGpuRunFn load_rvc_train_gpu_run() { return voc::gpu::entry<TrainingAbi>(); }

} // namespace

namespace voc {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::atomic<bool> g_rvc_train_resume_enabled{true};
std::atomic<bool> g_rvc_train_grad_clip_enabled{false};

} // namespace

bool rvc_train_resume_enabled() { return g_rvc_train_resume_enabled.load(std::memory_order_relaxed); }
void set_rvc_train_resume_enabled(bool enabled) { g_rvc_train_resume_enabled.store(enabled); }
bool rvc_train_grad_clip_enabled() { return g_rvc_train_grad_clip_enabled.load(std::memory_order_relaxed); }
void set_rvc_train_grad_clip_enabled(bool enabled) { g_rvc_train_grad_clip_enabled.store(enabled); }

bool rvc_train_cuda_available() { return load_rvc_train_gpu_run() != nullptr; }

std::string rvc_train_device_info() {
    const auto devices = query_training_devices(TrainingModel::Rvc);
    if (devices.cuda) return devices.cpu ? "CPU / CUDA · voc_torch_gpu.dll" : "CUDA · voc_torch_gpu.dll";
    return devices.cpu ? "当前可用设备为 CPU" : devices.cuda_error;
}

RvcTrainRunner::RvcTrainRunner() = default;

RvcTrainRunner::~RvcTrainRunner() {
    stop_.request_stop();
    if (thread_.joinable()) thread_.join();
}

bool RvcTrainRunner::start(RvcTrainOptions options) {
    if (running_.load(std::memory_order_acquire)) return false;
    if (thread_.joinable()) thread_.join();
    // 训练页的两个会话开关是 UI 的权威值：续训关闭 = 不读/不写 ckpt；梯度裁剪关闭 = 官方口径（0）。
    options.resume = options.resume && rvc_train_resume_enabled();
    if (!rvc_train_grad_clip_enabled()) options.grad_clip = 0.0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        lines_.clear();
        diagnostics_ = {};
        progress_ = RvcTrainProgress{};
        has_progress_ = false;
        outcome_ = RvcTrainOutcome{};
        has_outcome_ = false;
    }
    stop_ = std::stop_source{};
    running_.store(true, std::memory_order_release);
    try {
        thread_ = std::thread([this, opts = std::move(options)]() mutable {
            run(std::move(opts), stop_.get_token());
        });
    } catch (const std::exception& error) {
        std::lock_guard lock(mutex_);
        outcome_.error = error.what();
        has_outcome_ = true;
        running_.store(false, std::memory_order_release);
        if (completion_signal_) completion_signal_();
        return false;
    }
    return true;
}

void RvcTrainRunner::cancel() {
    stop_.request_stop();
}

void RvcTrainRunner::set_completion_signal(std::move_only_function<void() noexcept> signal) {
    std::lock_guard<std::mutex> lock(mutex_);
    completion_signal_ = std::move(signal);
}

const char* rvc_train_stage_name(RvcTrainStage stage) {
    switch (stage) {
    case RvcTrainStage::Preprocess: return "预处理";
    case RvcTrainStage::Features: return "提取特征";
    case RvcTrainStage::Model: return "训练模型";
    case RvcTrainStage::Index: return "构建索引";
    default: return "一键训练";
    }
}

void RvcTrainRunner::run(RvcTrainOptions options, std::stop_token token) {
    const auto started = Clock::now();
    RvcTrainOutcome outcome;
    outcome.stage = options.stage;
    auto finish = [&](bool ok, std::string error) {
        outcome.ok = ok;
        outcome.error = std::move(error);
        outcome.seconds = seconds_since(started);
        std::lock_guard<std::mutex> lock(mutex_);
        outcome_ = std::move(outcome);
        has_outcome_ = true;
        running_.store(false, std::memory_order_release);
        if (completion_signal_) completion_signal_();
    };

    if (options.use_cuda) {
        if (RvcTrainGpuRunFn run_gpu = load_rvc_train_gpu_run()) {
            push_line("[GPU] 使用 voc_torch_gpu.dll 训练入口", 0);
            struct CallbackContext {
                RvcTrainRunner* self = nullptr;
                std::stop_token token;
                RvcTrainOutcome& outcome;
            } context{this, token, outcome};
            const auto log_callback = [](void* user, const char* text, int level) {
                auto& context = *static_cast<CallbackContext*>(user);
                const std::string_view line = text == nullptr ? "" : text;
                // Existing DLLs report this fallback through the log callback.
                if (line.starts_with("[audit] CUDA 不可用，训练回退 CPU"))
                    context.outcome.device = "cpu";
                context.self->push_line(std::string(line), level);
            };
            const auto progress_callback = [](void* user, const char* stage, float fraction, int epoch, int epochs) {
                RvcTrainProgress progress;
                progress.stage = stage == nullptr ? "" : stage;
                progress.fraction = fraction;
                progress.epoch = epoch;
                progress.epochs = epochs;
                static_cast<CallbackContext*>(user)->self->push_progress(std::move(progress));
            };
            const auto loss_callback = [](void* user, long long step, float loss, float mel_loss) {
                static_cast<CallbackContext*>(user)->self->push_diagnostic(RvcTrainLossPoint{step, loss, mel_loss});
            };
            const auto cancel_callback = [](void* user) -> int {
                return static_cast<CallbackContext*>(user)->token.stop_requested() ? 1 : 0;
            };
            VocRvcTrainGpuOptions gpu_options{};
            gpu_options.media_path = options.media_path.c_str();
            gpu_options.dataset_dir = options.dataset_dir.c_str();
            gpu_options.assets_root = options.assets_root.c_str();
            gpu_options.base_model = options.base_model.c_str();
            gpu_options.discriminator_base = options.discriminator_base.c_str();
            gpu_options.output_model = options.output_model.c_str();
            gpu_options.epochs = options.epochs;
            gpu_options.batch_size = options.batch_size;
            gpu_options.learning_rate = options.learning_rate;
            gpu_options.max_segments = options.max_segments;
            gpu_options.min_seconds = options.min_seconds;
            gpu_options.max_seconds = options.max_seconds;
            gpu_options.max_minutes = options.max_minutes;
            gpu_options.use_cuda = options.use_cuda ? 1 : 0;
            gpu_options.all_cuda_devices = options.all_cuda_devices ? 1 : 0;
            gpu_options.f0_method = options.f0_method.c_str();
            gpu_options.save_every_epoch = options.save_every_epoch;
            gpu_options.save_latest = options.save_latest ? 1 : 0;
            gpu_options.save_weights = options.save_weights ? 1 : 0;
            gpu_options.amp_init_scale = options.amp_init_scale;
            gpu_options.amp_mode = options.amp_mode;
            gpu_options.n_process = options.n_process;
            gpu_options.feature_devices = options.feature_devices.c_str();
            gpu_options.pitch_devices = options.pitch_devices.c_str();
            gpu_options.dataset_mode = options.dataset_mode;
            gpu_options.single_speaker_id = options.single_speaker_id;
            gpu_options.use_gan = options.use_gan ? 1 : 0;
            gpu_options.build_index = options.build_index ? 1 : 0;
            gpu_options.index_nlist = options.index_nlist;
            gpu_options.hf_teacher = options.hf_teacher ? 1 : 0;
            gpu_options.hf_weight = options.hf_weight;
            gpu_options.official_slicer = options.official_slicer ? 1 : 0;
            gpu_options.index_skip_if_exists = options.index_skip_if_exists ? 1 : 0;
            gpu_options.index_reuse_trained = options.index_reuse_trained ? 1 : 0;
            gpu_options.index_precluster_threshold = options.index_precluster_threshold;
            gpu_options.index_precluster_clusters = options.index_precluster_clusters;
            gpu_options.index_precluster_max_iter = options.index_precluster_max_iter;
            gpu_options.index_precluster_tolerance = options.index_precluster_tolerance;
            gpu_options.index_save_total_features = options.index_save_total_features ? 1 : 0;
            gpu_options.outside_index_root = options.outside_index_root.c_str();
            gpu_options.index_legacy_alias = options.index_legacy_alias ? 1 : 0;
            gpu_options.checkpoint_dir = options.checkpoint_dir.c_str();
            gpu_options.resume = options.resume ? 1 : 0;
            gpu_options.grad_clip = options.grad_clip;
            gpu_options.use_amp = options.use_amp ? 1 : 0;
            gpu_options.cache_data_on_device = options.cache_data_on_device ? 1 : 0;
            gpu_options.cache_data_max_mb = options.cache_data_max_mb;
            gpu_options.stage = static_cast<int>(options.stage);
            char gpu_error[2048]{};
            char gpu_model[2048]{};
            char gpu_index[2048]{};
            char gpu_manifest[2048]{};
            char gpu_checkpoint[2048]{};
            int gpu_segments = 0;
            int gpu_speakers = 1;
            double gpu_seconds = 0.0;
            const int ok = run_gpu(&gpu_options, &context, log_callback, progress_callback, loss_callback,
                cancel_callback, gpu_error, static_cast<int>(sizeof(gpu_error)),
                gpu_model, static_cast<int>(sizeof(gpu_model)), gpu_index, static_cast<int>(sizeof(gpu_index)),
                gpu_manifest, static_cast<int>(sizeof(gpu_manifest)), gpu_checkpoint,
                static_cast<int>(sizeof(gpu_checkpoint)), &gpu_segments, &gpu_speakers, &gpu_seconds);
            if (ok != 0 && outcome.device.empty()) outcome.device = "cuda";
            if (ok != 0) {
                outcome.model_path = gpu_model;
                outcome.index_path = gpu_index;
                outcome.dataset_manifest = gpu_manifest;
                outcome.checkpoint_dir = gpu_checkpoint;
                outcome.segments = gpu_segments;
                outcome.speaker_count = gpu_speakers;
                outcome.seconds = gpu_seconds;
                finish(true, {});
                return;
            }
            if (token.stop_requested()) {
                outcome.cancelled = true;
                finish(false, "已取消");
                return;
            }
            finish(false, gpu_error[0] ? gpu_error : "RVC CUDA 训练失败");
            return;
        }
        finish(false, "RVC CUDA 训练入口或设备不可用");
        return;
    }

#ifdef VOC_HAS_RVC_CPU_TRAINING
    outcome = run_rvc_training(options, token, {
        .log = [this](const std::string& line, int level) { push_line(line, level); },
        .progress = [this](const RvcTrainProgress& progress) { push_progress(progress); },
        .diagnostic = [this](const RvcTrainLossPoint& point, auto preview) {
            push_diagnostic(point, std::move(preview));
        },
    });
    outcome.device = "cpu";
    const bool ok = outcome.ok;
    auto error = std::move(outcome.error);
    finish(ok, std::move(error));
#else
    finish(false, "当前宿主未启用 RVC CPU 训练");
#endif
}

std::vector<RvcTrainLogLine> RvcTrainRunner::drain_lines() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<RvcTrainLogLine> out;
    out.swap(lines_);
    return out;
}

RvcTrainDiagnostics RvcTrainRunner::drain_diagnostics() {
    RvcTrainDiagnostics result;
    std::lock_guard<std::mutex> lock(mutex_);
    result.points.swap(diagnostics_.points);
    result.mel = std::move(diagnostics_.mel);
    return result;
}

bool RvcTrainRunner::take_progress(RvcTrainProgress& out) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!has_progress_) return false;
    out = progress_;
    has_progress_ = false;
    return true;
}

bool RvcTrainRunner::take_outcome(RvcTrainOutcome& out) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!has_outcome_) return false;
        out = std::move(outcome_);
        has_outcome_ = false;
    }
    if (thread_.joinable()) thread_.join();
    return true;
}

void RvcTrainRunner::push_line(std::string text, int level) {
    std::lock_guard<std::mutex> lock(mutex_);
    lines_.push_back(RvcTrainLogLine{std::move(text), level});
    while (lines_.size() > 300) lines_.erase(lines_.begin());
}

void RvcTrainRunner::push_diagnostic(const RvcTrainLossPoint& point,
                                    std::shared_ptr<const rvc::train::TrainMelPreview> preview) {
    std::lock_guard<std::mutex> lock(mutex_);
    diagnostics_.points.push_back(point);
    while (diagnostics_.points.size() > kRvcLossHistory) diagnostics_.points.pop_front();
    if (preview) diagnostics_.mel = std::move(preview);
}

void RvcTrainRunner::push_progress(RvcTrainProgress progress) {
    std::lock_guard<std::mutex> lock(mutex_);
    progress.fraction = std::clamp(progress.fraction, 0.0F, 1.0F);
    progress_ = std::move(progress);
    has_progress_ = true;
}

}  // namespace voc
