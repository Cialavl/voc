
#include <cstdio>

import std;
import voc.compute.runtime;
import gsv;
import gsv.model;
import gsv.torch_environment;
#include "../detail/device_policy.h"

namespace {

// R14 设备策略：宿主请求原样跨 ABI 到达插件。旧宿主不调用 set_device_policy 时
// specified=false，保持历史“自动选择最优卡”的行为。
struct GsvGpuDevicePolicy {
    bool specified = false;
    bool automatic_device = true;
    int requested_index = 0;
    int resolved_index = -1;
};

struct GsvGpuState {
    gsv::Engine engine;
    std::mutex run_mutex;
    std::string frontend;
    GsvGpuDevicePolicy device;
};

struct CallbackContext {
    GsvGpuLogFn log_fn = nullptr;
    GsvGpuProgressFn progress_fn = nullptr;
    GsvGpuCancelledFn cancelled_fn = nullptr;
    void* user = nullptr;
};

int clamp_percent(int value) { return value < 0 ? 0 : (value > 100 ? 100 : value); }

// 预加载与实际合成共用同一解析结果：自动模式解析一次最优卡后缓存；显式模式
// 严格使用请求编号（不再把 automatic_device 重置为 true）。
void apply_device_policy(GsvGpuState& state, gsv::Request& request) {
    request.use_cuda = true;
    if (!state.device.specified || state.device.automatic_device) {
        if (state.device.resolved_index < 0)
            state.device.resolved_index = gsv::model::resolve_fp16_auto(true, -1).index;
        request.automatic_device = true;
        request.device_index = state.device.resolved_index;
        return;
    }
    request.automatic_device = false;
    request.device_index = state.device.requested_index;
    state.device.resolved_index = request.device_index;
}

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

extern "C" int gsv_gpu_api_version() { return 6; }

extern "C" int gsv_gpu_available() {
    try {
        gsv::model::initialize();
        return voc::compute::cuda_available() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

extern "C" void* gsv_gpu_create() { return new (std::nothrow) GsvGpuState(); }

extern "C" void gsv_gpu_destroy(void* handle) { delete static_cast<GsvGpuState*>(handle); }

// 设备策略入口（R14）：新增导出，旧宿主不调用时行为不变。编号范围与宿主侧的
// kGsvMaxCudaDeviceIndex 一致；策略变化会卸载已按旧策略加载的引擎。
extern "C" int gsv_gpu_set_device_policy(void* handle, int device_index, int automatic_device) {
    auto* state = static_cast<GsvGpuState*>(handle);
    if (state == nullptr) return -2;
    const bool automatic = automatic_device != 0;
    if (!automatic && (device_index < 0 || device_index > voc::inference::detail::kGsvMaxCudaDeviceIndex)) return -2;
    try {
        std::lock_guard lock(state->run_mutex);
        const bool same = state->device.specified && state->device.automatic_device == automatic &&
                          (automatic || state->device.requested_index == device_index);
        if (same) return 0;
        if (state->engine.loaded()) state->engine.unload();
        state->device = GsvGpuDevicePolicy{.specified = true,
                                           .automatic_device = automatic,
                                           .requested_index = device_index,
                                           .resolved_index = -1};
        return 0;
    } catch (...) {
        return -1;
    }
}

// 最近一次加载/合成实际使用的 CUDA 设备编号（R14）；-1 = CPU 或未知。
extern "C" int gsv_gpu_actual_device(void* handle) {
    auto* state = static_cast<GsvGpuState*>(handle);
    if (state == nullptr) return -1;
    std::lock_guard lock(state->run_mutex);
    if (!state->engine.loaded() || !state->engine.cuda()) return -1;
    return state->device.resolved_index >= 0 ? state->device.resolved_index : 0;
}

// Optional entry point keeps all published request layouts unchanged.
extern "C" int gsv_gpu_set_frontend(void* handle, const char* directory) {
    auto* state = static_cast<GsvGpuState*>(handle);
    if (!state) return -2;
    try {
        std::lock_guard lock(state->run_mutex);
        state->frontend = directory ? directory : "";
        return 0;
    } catch (...) {
        return -1;
    }
}

extern "C" int gsv_gpu_load_weights(void* handle, const char* models_dir, GsvGpuPrecision precision,
                                        const GsvGpuWeights* weights, GsvGpuLogFn log_fn, void* user) {
    auto* state = static_cast<GsvGpuState*>(handle);
    if (!state || !models_dir || !*models_dir) return -2;
    try {
        std::lock_guard lock(state->run_mutex);
        gsv::Request request;
        request.models_dir = models_dir;
        request.data_dir = state->frontend;
        apply_device_policy(*state, request);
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
        if (log_fn) {
            const std::string text =
                std::format("GPU 模型加载完成（实际设备 cuda:{}）", state->device.resolved_index);
            log_fn(user, 0, text.c_str());
        }
        return 0;
    } catch (const std::exception& error) {
        if (log_fn) log_fn(user, 4, error.what());
        return -3;
    }
}

extern "C" int gsv_gpu_run(void* handle, const GsvGpuRequest* request, GsvGpuLogFn log_fn,
                               GsvGpuProgressFn progress_fn, GsvGpuCancelledFn cancelled_fn, void* user) {
    return gsv_gpu_run_v2(handle, request, nullptr, log_fn, progress_fn, cancelled_fn, user);
}

extern "C" int gsv_gpu_run_v2(void* handle, const GsvGpuRequest* request, const GsvGpuOptions* options,
                                  GsvGpuLogFn log_fn, GsvGpuProgressFn progress_fn,
                                  GsvGpuCancelledFn cancelled_fn, void* user) {
    return gsv_gpu_run_v3(handle, request, options, nullptr, log_fn, progress_fn, cancelled_fn, user);
}

extern "C" int gsv_gpu_run_v3(void* handle, const GsvGpuRequest* request, const GsvGpuOptions* options,
                                  const GsvGpuWeights* weights, GsvGpuLogFn log_fn,
                                  GsvGpuProgressFn progress_fn, GsvGpuCancelledFn cancelled_fn, void* user) {
    return gsv_gpu_run_v4(handle, request, options, weights, nullptr, log_fn, progress_fn, cancelled_fn, user);
}

extern "C" int gsv_gpu_run_v4(void* handle, const GsvGpuRequest* request, const GsvGpuOptions* options,
                                  const GsvGpuWeights* weights, const GsvGpuAdvancedOptions* advanced,
                                  GsvGpuLogFn log_fn, GsvGpuProgressFn progress_fn,
                                  GsvGpuCancelledFn cancelled_fn, void* user) {
    return gsv_gpu_run_v5(handle, request, options, weights, advanced, 0, log_fn, progress_fn, cancelled_fn, user);
}

extern "C" int gsv_gpu_run_v5(void* handle, const GsvGpuRequest* request, const GsvGpuOptions* options,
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
    req.data_dir = state->frontend;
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
    req.cache_dit.static_conditioning = false;
    apply_device_policy(*state, req);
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
