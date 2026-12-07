#include "gsv/gpu_abi.h"

#include <torch/torch.h>
#include <torch/script.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <stop_token>
#include <mutex>
#include <string>
#include <thread>

#include "gsv/engine.h"
#include "gsv/training.h"
#include "gsv/train_abi.h"
#include "gsv/ctc_abi.h"
#include "model/torch_env.hpp"
#include "model/fp16_auto.hpp"

namespace {

struct GsvGpuState {
    gsv::Engine engine;
    std::mutex run_mutex;
};

struct CallbackContext {
    GsvGpuLogFn log_fn = nullptr;
    GsvGpuProgressFn progress_fn = nullptr;
    GsvGpuCancelledFn cancelled_fn = nullptr;
    void* user = nullptr;
};

int clamp_percent(int value) { return value < 0 ? 0 : (value > 100 ? 100 : value); }

void emit_log(const CallbackContext& context, int level, const std::string& message) {
    if (context.log_fn) {
        context.log_fn(context.user, level, message.c_str());
    }
}

void emit_progress(const CallbackContext& context, int stage, int percent) {
    if (context.progress_fn) {
        context.progress_fn(context.user, stage, clamp_percent(percent));
    }
}

}  // namespace

GSV_GPU_EXPORT int gsv_gpu_api_version() { return 6; }

GSV_GPU_EXPORT int gsv_gpu_available() {
    try {
        gsv::model::initialize();
        return torch::cuda::is_available() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

GSV_GPU_EXPORT void* gsv_gpu_create() { return new (std::nothrow) GsvGpuState(); }

GSV_GPU_EXPORT void gsv_gpu_destroy(void* handle) { delete static_cast<GsvGpuState*>(handle); }

GSV_GPU_EXPORT int gsv_gpu_load_weights(void* handle, const char* models_dir, GsvGpuPrecision precision,
                                        const GsvGpuWeights* weights, GsvGpuLogFn log_fn, void* user) {
    auto* state = static_cast<GsvGpuState*>(handle);
    if (!state || !models_dir || !*models_dir) return -2;
    try {
        std::lock_guard lock(state->run_mutex);
        gsv::Request request;
        request.models_dir = models_dir;
        request.use_cuda = true;
        request.device_index = gsv::model::resolve_fp16_auto(true,-1).index;
        request.automatic_device = true;
        switch (precision) {
        case GsvGpuPrecision::Auto: request.fp16 = gsv::Fp16Mode::Auto; break;
        case GsvGpuPrecision::On: request.fp16 = gsv::Fp16Mode::On; break;
        case GsvGpuPrecision::Off: request.fp16 = gsv::Fp16Mode::Off; break;
        default: return -2;
        }
        gsv::Engine candidate;
        const auto status = candidate.load_with_sovits_base(request,
            weights && weights->gpt ? weights->gpt : "",
            weights && weights->sovits ? weights->sovits : "",
            weights && weights->sovits_base ? weights->sovits_base : "");
        if (!status.ok) {
            if (log_fn) log_fn(user, 4, status.error.c_str());
            return -1;
        }
        state->engine = std::move(candidate);
        return 0;
    } catch (const std::exception& error) {
        if (log_fn) log_fn(user, 4, error.what());
        return -3;
    }
}

GSV_GPU_EXPORT int gsv_gpu_run(void* handle, const GsvGpuRequest* request, GsvGpuLogFn log_fn,
                               GsvGpuProgressFn progress_fn, GsvGpuCancelledFn cancelled_fn, void* user) {
    return gsv_gpu_run_v2(handle, request, nullptr, log_fn, progress_fn, cancelled_fn, user);
}

GSV_GPU_EXPORT int gsv_gpu_run_v2(void* handle, const GsvGpuRequest* request, const GsvGpuOptions* options,
                                  GsvGpuLogFn log_fn, GsvGpuProgressFn progress_fn,
                                  GsvGpuCancelledFn cancelled_fn, void* user) {
    return gsv_gpu_run_v3(handle, request, options, nullptr, log_fn, progress_fn, cancelled_fn, user);
}

GSV_GPU_EXPORT int gsv_gpu_run_v3(void* handle, const GsvGpuRequest* request, const GsvGpuOptions* options,
                                  const GsvGpuWeights* weights, GsvGpuLogFn log_fn,
                                  GsvGpuProgressFn progress_fn, GsvGpuCancelledFn cancelled_fn, void* user) {
    return gsv_gpu_run_v4(handle, request, options, weights, nullptr, log_fn, progress_fn, cancelled_fn, user);
}

GSV_GPU_EXPORT int gsv_gpu_run_v4(void* handle, const GsvGpuRequest* request, const GsvGpuOptions* options,
                                  const GsvGpuWeights* weights, const GsvGpuAdvancedOptions* advanced,
                                  GsvGpuLogFn log_fn, GsvGpuProgressFn progress_fn,
                                  GsvGpuCancelledFn cancelled_fn, void* user) {
    return gsv_gpu_run_v5(handle, request, options, weights, advanced, 0, log_fn, progress_fn, cancelled_fn, user);
}

GSV_GPU_EXPORT int gsv_gpu_run_v5(void* handle, const GsvGpuRequest* request, const GsvGpuOptions* options,
                                  const GsvGpuWeights* weights, const GsvGpuAdvancedOptions* advanced, int semantic_streaming,
                                  GsvGpuLogFn log_fn, GsvGpuProgressFn progress_fn,
                                  GsvGpuCancelledFn cancelled_fn, void* user) {
    auto* state = static_cast<GsvGpuState*>(handle);
    if (state == nullptr || request == nullptr || request->models_dir == nullptr ||
        ((!request->out_wav || !*request->out_wav) && !(advanced && advanced->audio))) {
        return -2;
    }
    CallbackContext context{log_fn, progress_fn, cancelled_fn, user};
    std::lock_guard<std::mutex> lock(state->run_mutex);

    gsv::Request req;
    req.models_dir = request->models_dir;
    req.ref_wav = request->ref_wav ? request->ref_wav : "";
    req.ref_text = request->ref_text ? request->ref_text : "";
    req.text = request->text ? request->text : "";
    req.ref_lang = request->ref_lang ? request->ref_lang : "zh";
    req.text_lang = request->text_lang ? request->text_lang : "zh";
    req.split_method = request->split_method ? request->split_method : "cut5";
    if (request->out_wav) req.out_wav = request->out_wav;
    req.speed = request->speed > 0.05 ? request->speed : 1.0;
    req.seed = request->seed;
    req.top_k = request->top_k > 0 ? request->top_k : 15;
    req.use_cuda = true;
    req.cache_dit.static_conditioning = false;
    req.device_index = gsv::model::resolve_fp16_auto(true,-1).index;
    req.automatic_device = true;
    if (options) {
        req.top_p = options->top_p;
        req.temperature = options->temperature;
        req.repetition_penalty = options->repetition_penalty;
        req.fragment_interval = options->fragment_interval;
        req.sample_steps = options->sample_steps;
        req.cfg_rate = options->cfg_rate;
        switch (options->precision) {
            case GsvGpuPrecision::Auto: req.fp16 = gsv::Fp16Mode::Auto; break;
            case GsvGpuPrecision::On: req.fp16 = gsv::Fp16Mode::On; break;
            case GsvGpuPrecision::Off: req.fp16 = gsv::Fp16Mode::Off; break;
            default: return -2;
        }
    }
    if (advanced) {
        req.batch_size = advanced->batch_size;
        req.batch_threshold = advanced->batch_threshold;
        req.split_bucket = advanced->split_bucket != 0;
        req.use_flash_attention = advanced->use_flash_attention != 0;
        req.use_cuda_graph = advanced->use_cuda_graph != 0;
        if (advanced->cache_dit_mode) req.cache_dit.mode = advanced->cache_dit_mode;
        if (advanced->cache_dit_front_blocks >= 0) req.cache_dit.front_blocks = advanced->cache_dit_front_blocks;
        req.cache_dit.threshold = advanced->cache_dit_threshold;
        req.cache_dit.warmup = advanced->cache_dit_warmup;
        req.cache_dit.downsample = advanced->cache_dit_downsample;
    }

    gsv::Events events;
    events.log = [&context](gsv::Level level, std::string_view text) {
        int mapped = 0;
        switch (level) {
        case gsv::Level::Stage: mapped = 1; break;
        case gsv::Level::Warning: mapped = 3; break;
        case gsv::Level::Error: mapped = 4; break;
        case gsv::Level::Success: mapped = 5; break;
        default: mapped = 0; break;
        }
        emit_log(context, mapped, std::string(text));
    };
    events.stage = [&context](gsv::Stage stage) {
        switch (stage) {
        case gsv::Stage::Loading: emit_progress(context, 0, 5); break;
        case gsv::Stage::PreparingReference: emit_progress(context, 1, 25); break;
        case gsv::Stage::Synthesizing: emit_progress(context, 2, 35); break;
        case gsv::Stage::Saving: emit_progress(context, 3, 92); break;
        case gsv::Stage::Done: emit_progress(context, 4, 100); break;
        case gsv::Stage::Failed: emit_progress(context, 5, 100); break;
        case gsv::Stage::Cancelled: emit_progress(context, 6, 100); break;
        default: break;
        }
    };
    const auto chunk_fn = advanced ? advanced->chunk : nullptr;
    events.chunk = [&context, chunk_fn](int index, int count, double seconds) {
        if (chunk_fn) chunk_fn(context.user, index, count, seconds);
        if (count > 0) {
            emit_progress(context, 2, 35 + static_cast<int>(55.0 * index / count));
        }
    };
    if (advanced && advanced->audio) {
        events.audio = [audio_fn = advanced->audio, user](const std::int16_t* pcm, std::size_t count,
                                                        int rate, bool last) {
            audio_fn(user, pcm, count, rate, last ? 1 : 0);
        };
    }

    std::stop_source stop_source;
    if (cancelled_fn && cancelled_fn(user)) {
        emit_progress(context, 6, 100);
        return 1;
    }

    int result = 0;
    try {
        std::jthread watcher;
        if (cancelled_fn) {
            watcher = std::jthread([&](std::stop_token stop) {
                while (!stop.stop_requested()) {
                    if (cancelled_fn(user) != 0) {
                        stop_source.request_stop();
                        return;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(120));
                }
            });
        }
        gsv::WeightSources sources;
        if (weights) {
            if (weights->gpt) sources.gpt = weights->gpt;
            if (weights->sovits) sources.sovits = weights->sovits;
            if (weights->sovits_base) sources.sovits_base = weights->sovits_base;
        }
        const auto token = stop_source.get_token();
        const auto generated = semantic_streaming ? state->engine.synthesize_semantic_with_weights(req, sources, events, token)
            : advanced && advanced->return_fragment
            ? state->engine.synthesize_fragment_with_weights(req, sources, events, token)
            : state->engine.synthesize_with_weights(req, sources, events, token);
        if (generated.cancelled) {
            emit_progress(context, 6, 100);
            result = 1;
        } else if (!generated.ok) {
            emit_log(context, 4, generated.error.empty() ? std::string("生成失败") : generated.error);
            emit_progress(context, 5, 100);
            result = -1;
        } else {
            emit_log(context, 5, "生成完成: " + std::to_string(generated.seconds) + " s -> " + generated.out_wav);
            emit_progress(context, 4, 100);
        }
    } catch (const std::exception& error) {
        emit_log(context, 4, std::string("gsv_gpu 异常: ") + error.what());
        emit_progress(context, 5, 100);
        result = -3;
    }
    return result;
}

// ---------------------------------------------------------------------------
// GPU 训练 ABI：复用 gsv_core::train 的 C++ trainer；训练图/底模路径由 voc 传入。
// 这个 DLL 是 CUDA 构建时才存在的，CPU 包没有这些导出。
// ---------------------------------------------------------------------------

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
        copy_error(error, error_size, "当前 gsv_gpu.dll 没有可用的 CUDA 训练设备");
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

// ---------------------------------------------------------------------------
// wav2vec2 CTC GPU 前向：模型在 CUDA 上，logits 回传到 CPU 后由 voc 做 Viterbi。
// ---------------------------------------------------------------------------

namespace {

struct GsvCtcState {
    torch::jit::Module module;
};

void ctc_copy_error(char* error, int error_size, const std::string& message) {
    if (error == nullptr || error_size <= 0) return;
    const int n = static_cast<int>(std::min<std::size_t>(message.size(), static_cast<std::size_t>(error_size - 1)));
    std::memcpy(error, message.data(), static_cast<std::size_t>(n));
    error[n] = '\0';
}

} // namespace

GSV_CTC_EXPORT int gsv_ctc_api_version() { return 1; }

GSV_CTC_EXPORT int gsv_ctc_available() {
    try {
        gsv::model::initialize();
        return torch::cuda::is_available() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

GSV_CTC_EXPORT void* gsv_ctc_create(const char* model_path, char* error, int error_size) {
    if (model_path == nullptr || *model_path == '\0') {
        ctc_copy_error(error, error_size, "CTC 模型路径为空");
        return nullptr;
    }
    try {
        auto* state = new (std::nothrow) GsvCtcState();
        if (state == nullptr) return nullptr;
        state->module = torch::jit::load(model_path);
        state->module.to(torch::kCUDA);
        state->module.eval();
        if (gsv_ctc_available() == 0) {
            delete state;
            ctc_copy_error(error, error_size, "CUDA 不可用");
            return nullptr;
        }
        return state;
    } catch (const std::exception& e) {
        ctc_copy_error(error, error_size, e.what());
        return nullptr;
    } catch (...) {
        ctc_copy_error(error, error_size, "CTC GPU 模型加载失败");
        return nullptr;
    }
}

GSV_CTC_EXPORT void gsv_ctc_destroy(void* handle) { delete static_cast<GsvCtcState*>(handle); }

GSV_CTC_EXPORT int gsv_ctc_forward(void* handle, const float* samples, int count,
                                   float* out, int out_capacity,
                                   int* frames, int* vocab,
                                   char* error, int error_size) {
    auto* state = static_cast<GsvCtcState*>(handle);
    if (state == nullptr || samples == nullptr || count <= 0) {
        ctc_copy_error(error, error_size, "CTC 输入为空");
        return -2;
    }
    try {
        torch::NoGradGuard no_grad;
        auto input = torch::from_blob(const_cast<float*>(samples), {1, count}, torch::kFloat32).clone();
        input = input.to(torch::kCUDA);
        auto output = state->module.forward({input}).toTensor();
        output = output.to(torch::kCPU).contiguous();
        if (output.dim() != 3 || output.size(0) != 1) {
            ctc_copy_error(error, error_size, "CTC 模型输出不是 [1,T,V]");
            return -4;
        }
        const int t = static_cast<int>(output.size(1));
        const int v = static_cast<int>(output.size(2));
        if (frames != nullptr) *frames = t;
        if (vocab != nullptr) *vocab = v;
        const std::int64_t needed = static_cast<std::int64_t>(t) * v;
        if (out == nullptr || needed > out_capacity) return -3;
        std::memcpy(out, output.data_ptr<float>(), static_cast<std::size_t>(needed) * sizeof(float));
        return static_cast<int>(needed);
    } catch (const std::exception& e) {
        ctc_copy_error(error, error_size, e.what());
        return -5;
    } catch (...) {
        ctc_copy_error(error, error_size, "CTC GPU 前向失败");
        return -5;
    }
}
