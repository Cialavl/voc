module;

#include <whisper.h>

module voc.models.whisper.ggml;
import std;

namespace voc::whisper::ggml {
namespace {

whisper_context* load_model_file(const std::filesystem::path& path, whisper_context_params params) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return nullptr;
    whisper_model_loader loader{
        &file,
        [](void* context, void* output, std::size_t size) {
            auto& input = *static_cast<std::ifstream*>(context);
            input.read(static_cast<char*>(output), static_cast<std::streamsize>(size));
            return static_cast<std::size_t>(input.gcount());
        },
        [](void* context) { return !*static_cast<std::ifstream*>(context); },
        [](void*) {},
    };
    return whisper_init_with_params(&loader, params);
}

} // namespace
} // namespace voc::whisper::ggml

extern "C++" {
namespace voc::whisper::ggml {

struct Context {
    std::unique_ptr<whisper_context, decltype(&whisper_free)> model{nullptr, whisper_free};
};

void FreeContext::operator()(Context* context) const noexcept {
    delete context;
}

Session open(const std::filesystem::path& file, bool cuda) {
    auto params = whisper_context_default_params();
    params.use_gpu = cuda;
    Session session(std::make_unique<Context>().release());
    session->model.reset(load_model_file(file, params));
    if (!session->model) return {};
    return session;
}

bool transcribe(const Session& session, std::span<const float> samples, const char* language,
                const Decode& options, AsrResult& result, std::string& error) {
    auto params = whisper_full_default_params(options.beam_size > 1
        ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);
    params.beam_search.beam_size = options.beam_size;
    params.print_progress = false;
    params.print_realtime = false;
    params.print_timestamps = false;
    params.token_timestamps = options.token_timestamps;
    params.translate = false;
    params.language = language && *language ? language : "zh";
    params.n_threads = options.threads > 0 ? options.threads : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    auto control = options;
    if (control.stop) {
        params.abort_callback = [](void* context) {
            const auto& decode = *static_cast<const Decode*>(context);
            return decode.stop(decode.stop_context);
        };
        params.abort_callback_user_data = &control;
    }

    auto* ctx = session->model.get();
    const int status = whisper_full(ctx, params, samples.data(), static_cast<int>(samples.size()));
    const bool cancelled = control.stop && control.stop(control.stop_context);
    if (status != 0 || cancelled) {
        error = cancelled ? "已取消" : "whisper_full 推理失败";
        return false;
    }

    if (const char* code = whisper_lang_str(whisper_full_lang_id(ctx))) result.language = code;
    for (int i = 0, segments = whisper_full_n_segments(ctx); i < segments; ++i) {
        if (!options.token_timestamps) {
            if (const char* text = whisper_full_get_segment_text(ctx, i)) result.text += text;
            continue;
        }
        for (int k = 0, count = whisper_full_n_tokens(ctx, i); k < count; ++k) {
            const auto data = whisper_full_get_token_data(ctx, i, k);
            if (data.id >= whisper_token_eot(ctx)) continue;
            const char* text = whisper_full_get_token_text(ctx, i, k);
            if (!text || !*text) continue;
            result.text += text;
            result.tokens.push_back({text, data.t0 * 0.01, data.t1 * 0.01});
        }
    }
    return true;
}

bool transcribe_cpu(const Session& session, std::span<const float> samples, const std::string& language,
                    const WhisperDecodeOptions& options, AsrResult& result, std::string& error) {
    auto stop = options.stop;
    auto threads = options.num_threads > 0
        ? options.num_threads : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    if (options.beam_size > 1) threads = std::min(threads, 8);
    Decode decode{options.beam_size, options.token_timestamps, threads};
    if (stop.stop_possible()) {
        decode.stop = [](void* context) { return static_cast<std::stop_token*>(context)->stop_requested(); };
        decode.stop_context = &stop;
    }
    return transcribe(session, samples, language.c_str(), decode, result, error);
}

std::vector<std::string> languages() {
    std::vector<std::string> result{"auto"};
    for (int id = 0; id <= whisper_lang_max_id(); ++id) {
        if (const char* code = whisper_lang_str(id)) result.emplace_back(code);
    }
    std::ranges::sort(result.begin() + 1, result.end());
    return result;
}

bool supports_language(std::string_view language) {
    if (language == "auto") return true;
    const std::string code(language);
    const int id = whisper_lang_id(code.c_str());
    return id >= 0 && language == whisper_lang_str(id);
}

} // namespace voc::whisper::ggml
} // extern "C++"
