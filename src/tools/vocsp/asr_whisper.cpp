#include "tools/vocsp/asr_whisper.h"

#include "tools/vocsp/gpu_whisper.h"
#include "tools/vocsp/similarity.h"
#include "core/fsutil.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <thread>
#include <utility>

#if defined(VOCSP_WITH_WHISPER)
#include "gpu/whisper_model_file.h"
#endif

namespace voc::vocsp {
namespace {

enum class Backend { None, Cpu, Gpu };

} // namespace

bool whisper_backend_available() {
#if defined(VOCSP_WITH_WHISPER)
    return true;
#else
    return gpu_whisper_available();
#endif
}

std::vector<std::string> whisper_languages() {
    std::vector<std::string> result{"auto"};
#if defined(VOCSP_WITH_WHISPER)
    for (int id = 0; id <= whisper_lang_max_id(); ++id) {
        if (const char* code = whisper_lang_str(id)) result.emplace_back(code);
    }
    std::ranges::sort(result.begin() + 1, result.end());
#endif
    return result;
}

bool whisper_language_supported(std::string_view language) {
    if (language == "auto") return true;
#if defined(VOCSP_WITH_WHISPER)
    const std::string code(language);
    const int id = whisper_lang_id(code.c_str());
    return id >= 0 && language == whisper_lang_str(id);
#else
    return !language.empty();
#endif
}

struct WhisperAsr::Impl {
#if defined(VOCSP_WITH_WHISPER)
    whisper_context* ctx = nullptr;
    ~Impl() {
        if (ctx != nullptr) whisper_free(ctx);
    }
#endif
    GpuWhisper gpu;
    Backend backend = Backend::None;
};

WhisperAsr::WhisperAsr() : impl_(std::make_unique<Impl>()) {}
WhisperAsr::~WhisperAsr() = default;

std::unique_ptr<WhisperAsr> WhisperAsr::create(const std::string& model_path, bool use_gpu, std::string& error,
                                             bool require_extended) {
    auto instance = std::unique_ptr<WhisperAsr>(new WhisperAsr());
    std::string gpu_error;

    // 1) 优先 GPU 模块（voc_gpu.dll）：只有 use_gpu 才尝试
    if (use_gpu && (require_extended ? gpu_whisper_extended_available() : gpu_whisper_available())) {
        if (instance->impl_->gpu.create(model_path, gpu_error)) {
            instance->impl_->backend = Backend::Gpu;
            return instance;
        }
        // GPU 初始化失败（例如驱动不匹配）：继续尝试 CPU
    }

    // 2) CPU 静态后端
#if defined(VOCSP_WITH_WHISPER)
    whisper_context_params params = whisper_context_default_params();
    params.use_gpu = false;
    instance->impl_->ctx = load_whisper_model(voc::to_path(model_path), params);
    if (instance->impl_->ctx == nullptr) {
        error = "无法加载 whisper 模型：" + model_path;
        if (!gpu_error.empty()) error += "；GPU 模块错误：" + gpu_error;
        return nullptr;
    }
    instance->impl_->backend = Backend::Cpu;
    return instance;
#else
    (void)model_path;
    if (!gpu_error.empty())
        error = "本构建未启用 CPU whisper 后端，且 GPU 模块不可用：" + gpu_error;
    else if (!use_gpu)
        error = "本构建未启用 whisper.cpp 后端（VOCSP_WITH_WHISPER）";
    else
        error = "本构建未启用 whisper.cpp 后端，且未找到 voc_gpu.dll";
    return nullptr;
#endif
}

bool WhisperAsr::valid() const { return impl_->backend != Backend::None; }

bool WhisperAsr::using_gpu() const {
    return impl_->backend == Backend::Gpu && impl_->gpu.using_gpu();
}

const char* WhisperAsr::backend_name() const {
    switch (impl_->backend) {
    case Backend::Gpu: return "GPU (voc_gpu.dll)";
    case Backend::Cpu: return "CPU";
    case Backend::None: break;
    }
    return "无";
}

bool WhisperAsr::transcribe(const std::vector<float>& mono_16k, const std::string& language, AsrResult& out,
                            std::string& error, const WhisperDecodeOptions& options) const {
    if (impl_->backend == Backend::None) {
        error = "whisper 上下文未初始化";
        return false;
    }
    if (mono_16k.empty() || mono_16k.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        error = "待转写音频为空或超过长度上限";
        return false;
    }
    if (options.stop.stop_requested()) {
        error = "已取消";
        return false;
    }

    out = AsrResult{};
    out.seconds = static_cast<double>(mono_16k.size()) / 16000.0;

    if (impl_->backend == Backend::Gpu) {
        std::string text;
        std::vector<GpuWhisperToken> tokens;
        if (!impl_->gpu.transcribe(mono_16k, language, text, tokens, error, out.language, options)) return false;
        out.text = std::move(text);
        out.tokens.reserve(tokens.size());
        for (auto& token : tokens) {
            AsrToken item;
            item.text = std::move(token.text);
            item.start = token.start;
            item.end = token.end;
            out.tokens.push_back(std::move(item));
        }
        return true;
    }

#if defined(VOCSP_WITH_WHISPER)
    if (impl_->ctx == nullptr) {
        error = "whisper 上下文未初始化";
        return false;
    }

    auto stop = options.stop;
    whisper_full_params params = whisper_full_default_params(options.beam_size > 1 ?
        WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);
    params.beam_search.beam_size = options.beam_size;
    params.print_progress = false;
    params.print_realtime = false;
    params.print_timestamps = false;
    params.token_timestamps = options.token_timestamps;
    params.translate = false;
    params.language = language.empty() ? "zh" : language.c_str();
    params.n_threads = options.num_threads > 0
        ? static_cast<int>(options.num_threads)
        : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    if (options.beam_size > 1) params.n_threads = std::min(params.n_threads, 8);
    if (stop.stop_possible()) {
        params.abort_callback = [](void* context) { return static_cast<std::stop_token*>(context)->stop_requested(); };
        params.abort_callback_user_data = &stop;
    }

    if (whisper_full(impl_->ctx, params, mono_16k.data(), static_cast<int>(mono_16k.size())) != 0) {
        error = stop.stop_requested() ? "已取消" : "whisper_full 推理失败";
        return false;
    }

    if (stop.stop_requested()) {
        error = "已取消";
        return false;
    }
    if (const char* code = whisper_lang_str(whisper_full_lang_id(impl_->ctx))) out.language = code;
    const int segments = whisper_full_n_segments(impl_->ctx);
    for (int i = 0; i < segments; ++i) {
        if (!options.token_timestamps) {
            if (const char* segment = whisper_full_get_segment_text(impl_->ctx, i)) out.text += segment;
            continue;
        }
        const int tokens = whisper_full_n_tokens(impl_->ctx, i);
        for (int k = 0; k < tokens; ++k) {
            const whisper_token_data data = whisper_full_get_token_data(impl_->ctx, i, k);
            if (data.id >= whisper_token_eot(impl_->ctx)) continue;   // 特殊 token
            const char* text = whisper_full_get_token_text(impl_->ctx, i, k);
            if (text == nullptr || text[0] == '\0') continue;
            AsrToken token;
            token.text = text;
            token.start = static_cast<double>(data.t0) * 0.01;   // t0/t1 以 10ms 为单位
            token.end = static_cast<double>(data.t1) * 0.01;
            out.text += token.text;
            out.tokens.push_back(std::move(token));
        }
    }
    return true;
#else
    error = "本构建未启用 CPU whisper 后端";
    return false;
#endif
}

} // namespace voc::vocsp
