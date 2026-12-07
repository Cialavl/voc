#include "gsv/engine.h"
#include "gsv/checkpoint_version.h"
#include "core/paths.hpp"

#include "frontend/frontend_types.hpp"
#include "frontend/utf8.hpp"
#include "core/audio_decode.hpp"
#include "core/utf8.hpp"
#include "model/model_set.hpp"
#include "model/fp16_auto.hpp"
#include "server/audio_encode.hpp"
#include "server/http_docs.hpp"

#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/post.hpp>
#include <boost/asio/thread_pool.hpp>
#include <boost/asio/write.hpp>
#include <boost/beast/core/flat_buffer.hpp>
#include <boost/beast/http.hpp>
#include <boost/json.hpp>

#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <type_traits>

#include <windows.h>

#ifdef GSV_HAVE_YAML_CPP
#include <yaml-cpp/yaml.h>
#endif

namespace {
namespace asio = boost::asio;
namespace beast = boost::beast;
namespace http = beast::http;
namespace json = boost::json;
using tcp = asio::ip::tcp;

void restart_process() {
    std::wstring executable(32768, L'\0');
    const DWORD length = GetModuleFileNameW(nullptr, executable.data(), static_cast<DWORD>(executable.size()));
    if (length == 0 || length == executable.size()) {
        throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), "GetModuleFileNameW");
    }
    executable.resize(length);
    std::wstring command_line = GetCommandLineW();
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(executable.c_str(), command_line.data(), nullptr, nullptr, TRUE,
                        0, nullptr, nullptr, &startup, &process)) {
        throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), "CreateProcessW");
    }
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
}

std::string decode_query(std::string_view text) {
    std::string decoded;
    decoded.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '%') {
            unsigned byte = 0;
            if (i + 2 >= text.size()) throw std::invalid_argument("invalid query encoding");
            const auto end = text.data() + i + 3;
            const auto result = std::from_chars(text.data() + i + 1, end, byte, 16);
            if (result.ec != std::errc{} || result.ptr != end) {
                throw std::invalid_argument("invalid query encoding");
            }
            decoded.push_back(static_cast<char>(byte));
            i += 2;
        } else {
            decoded.push_back(text[i] == '+' ? ' ' : text[i]);
        }
    }
    return decoded;
}

json::object query_params(std::string_view query) {
    json::object params;
    while (!query.empty()) {
        const auto end = query.find('&');
        const auto field = query.substr(0, end);
        const auto eq = field.find('=');
        if (eq != std::string_view::npos) {
            const auto key = decode_query(field.substr(0, eq));
            const auto value = decode_query(field.substr(eq + 1));
            if (key == "inp_refs" || key == "aux_ref_audio_paths") {
                if (!params.contains(key)) params[key] = json::array{};
                params.at(key).as_array().emplace_back(value);
            } else {
                params[key] = value;
            }
        }
        if (end == std::string_view::npos) break;
        query.remove_prefix(end + 1);
    }
    return params;
}

template<class T>
T get_param(const json::object& params, std::string_view key, T fallback) {
    const auto* value = params.if_contains(key);
    if (!value || value->is_null()) return fallback;
    if (value->is_string()) {
        const auto& text = value->as_string();
        if constexpr (std::is_same_v<T, std::string>) {
            return std::string(text);
        } else if constexpr (std::is_same_v<T, bool>) {
            if (text == "true" || text == "1") return true;
            if (text == "false" || text == "0") return false;
        } else {
            T number{};
            const auto result = std::from_chars(text.data(), text.data() + text.size(), number);
            if (result.ec == std::errc{} && result.ptr == text.data() + text.size()) return number;
        }
    } else if (auto converted = json::try_value_to<T>(*value)) {
        return *converted;
    }
    throw std::invalid_argument("invalid parameter: " + std::string(key));
}

void respond(tcp::socket& socket, unsigned version, http::status status,
             std::string_view type, std::string body) {
    http::response<http::string_body> response{status, version};
    response.set(http::field::content_type, type);
    response.keep_alive(false);
    response.body() = std::move(body);
    response.prepare_payload();
    http::write(socket, response);
}

void json_response(tcp::socket& socket, unsigned version, http::status status, std::string_view message) {
    respond(socket, version, status, "application/json", json::serialize(json::object{{"message", message}}));
}

void legacy_response(tcp::socket& socket, unsigned version, http::status status, std::string_view message) {
    respond(socket, version, status, "application/json",
            json::serialize(json::object{{"code", status == http::status::ok ? 0 : static_cast<int>(status)},
                                         {"message", message}}));
}

std::string legacy_language(std::string_view value) {
    constexpr std::pair<std::string_view, std::string_view> names[] = {
        {"中文", "all_zh"}, {"粤语", "all_yue"}, {"英文", "en"}, {"日文", "all_ja"}, {"韩文", "all_ko"},
        {"中英混合", "zh"}, {"粤英混合", "yue"}, {"日英混合", "ja"}, {"韩英混合", "ko"},
        {"多语种混合", "auto"}, {"多语种混合(粤语)", "auto_yue"}
    };
    for (const auto& [name, language] : names) {
        if (value == name) return std::string(language);
    }
    return std::string(value);
}

std::string legacy_cut_text(std::string_view text, std::string_view punctuation) {
    std::string result;
    const auto selected = gsv::utf8::to_codepoints(punctuation);
    constexpr std::u32string_view allowed = U",.;?!、，。？！；：…";
    for (const auto symbol : gsv::utf8::to_codepoints(text)) {
        gsv::utf8::append_codepoint(result, symbol);
        if (allowed.find(symbol) != allowed.npos && gsv::utf8::in_set(symbol, selected)) {
            result += '\n';
        }
    }
    return result;
}

std::string wav_header(std::uint32_t bytes, int sample_rate) {
    // x64 Windows PCM 使用小端序，与源项目 wave_header_chunk 一致。
    static_assert(std::endian::native == std::endian::little);
    std::string header = "RIFF";
    const auto append = [&header](auto data) {
        header.append(reinterpret_cast<const char*>(&data), sizeof(data));
    };
    append(std::uint32_t(36 + bytes));
    header += "WAVEfmt ";
    append(std::uint32_t(16));
    append(std::uint16_t(1));
    append(std::uint16_t(1));
    append(std::uint32_t(sample_rate));
    append(std::uint32_t(sample_rate * 2));
    append(std::uint16_t(2));
    append(std::uint16_t(16));
    header += "data";
    append(bytes);
    return header;
}

int streaming_mode(const json::object& params) {
    const auto* mode = params.if_contains("streaming_mode");
    if (mode && mode->is_bool()) return mode->as_bool() ? 1 : 0;
    if (mode && mode->is_string()) {
        if (mode->as_string() == "true") return 1;
        if (mode->as_string() == "false") return 0;
    }
    const auto number = get_param(params, "streaming_mode", 0);
    if (number < 0 || number > 3) throw std::invalid_argument("streaming_mode must be 0, 1, 2, 3 or a boolean");
    return number;
}

struct Service {
    gsv::Request defaults;
    std::string gpt_models_dir;
    std::string sovits_checkpoint;
    std::string sovits_base;
    std::string default_sovits_base;
    std::string bert_source, hubert_source;
    gsv::Engine engine;
    std::tuple<std::string, std::string, std::string> prepared_reference;
    std::string model_version;
    std::string legacy_media = "wav";
    std::string legacy_cut;
    int legacy_stream = 0;
    std::mutex inference;
    std::atomic<bool> exit_requested{false};
    std::atomic<bool> restart_requested{false};

    std::string base_for(const std::string& checkpoint, const std::string& explicit_base,
                         const std::string& models_dir) const {
        if (!explicit_base.empty() || checkpoint.empty()) return explicit_base;
        std::ifstream file(gsv::utf8::to_path(checkpoint), std::ios::binary);
        std::array<char, 2> prefix{};
        if (!file.read(prefix.data(), prefix.size())) return {};
        const std::string_view marker(prefix.data(), prefix.size());
        if (marker != "07" && marker != "08") return {};
        if (!default_sovits_base.empty()) {
            const auto default_version = gsv::model::identify_v5_checkpoint(gsv::utf8::to_path(default_sovits_base));
            if (default_version.empty() || default_version == (marker == "07" ? "v5dev" : "v5turbo"))
                return default_sovits_base;
        }
        const auto name = marker == "07" ? "s2Gv5dev.pth" : "s2Gv5turbo.pth";
        auto directory = std::filesystem::absolute(gsv::utf8::to_path(models_dir));
        while (true) {
            const auto pretrained = std::filesystem::path("GPT_SoVITS/pretrained_models/gsv-v5-pretrained") / name;
            for (const auto& candidate : {directory / name, directory / pretrained,
                                           directory / "GPT-SoVITS" / pretrained}) {
                if (std::filesystem::is_regular_file(candidate)) return gsv::utf8::to_utf8(candidate);
            }
            const auto parent = directory.parent_path();
            if (parent == directory || parent.empty()) break;
            directory = parent;
        }
        return {};
    }

    void select_checkpoint_bundle(gsv::Request& request, const std::filesystem::path& source) const {
        const auto version = gsv::model::identify_v5_checkpoint(source);
        if (version.empty()) return;
        if (!request.models_dir.empty()) {
            const auto current = gsv::utf8::to_path(request.models_dir);
            if (gsv::model::ModelFiles::resolve(current).version == version) return;
            const auto sibling = current.parent_path() / std::string(version);
            if (std::filesystem::is_regular_file(sibling / "meta.json")) {
                request.models_dir = gsv::utf8::to_utf8(sibling);
                return;
            }
        }
        request.models_dir = gsv::utf8::to_utf8(gsv::core::default_models_dir(version));
    }

    void load_models(const gsv::Request& request, const std::string& gpt,
                     const std::string& sovits, const std::string& base) {
        gsv::Engine candidate;
        candidate.set_encoder_sources(bert_source,hubert_source);
        const auto status = candidate.load_with_sovits_base(request, gpt, sovits, base);
        if (!status.ok) throw std::runtime_error(status.error);
        const auto current_version = gsv::model::ModelFiles::resolve(gsv::utf8::to_path(request.models_dir)).version;
        engine = std::move(candidate);
        model_version = current_version;
        prepared_reference = {};
    }

    void set_weights(const std::string& new_gpt, const std::string& new_sovits, const std::string& base) {
        if (new_gpt.empty() && new_sovits.empty()) throw std::invalid_argument("weights_path is required");
        auto requested = defaults;
        auto requested_gpt = gpt_models_dir;
        auto requested_sovits = sovits_checkpoint;
        auto requested_base = sovits_base;
        if (!new_gpt.empty()) {
            auto source = gsv::utf8::to_path(new_gpt);
            if (source.filename() == "t2s.pt" && std::filesystem::is_regular_file(source)) {
                source = source.parent_path();
                if (source.empty()) source = ".";
            }
            if (!std::filesystem::is_directory(source) &&
                !(source.extension() == ".ckpt" && std::filesystem::is_regular_file(source))) {
                throw std::invalid_argument("weights_path must be a V5 GPT directory, t2s.pt or S1 .ckpt");
            }
            requested_gpt = gsv::utf8::to_utf8(source);
        }
        if (!new_sovits.empty()) {
            const auto source = gsv::utf8::to_path(new_sovits);
            if (source.extension() == ".pth" && std::filesystem::is_regular_file(source)) {
                requested_sovits = new_sovits;
                select_checkpoint_bundle(requested,source);
                requested_base = base_for(new_sovits, base, requested.models_dir);
            } else if (std::filesystem::is_directory(source) && base.empty()) {
                requested.models_dir = new_sovits;
                requested_sovits.clear();
                requested_base.clear();
            } else {
                throw std::invalid_argument("weights_path must be a V5 SoVITS directory or S2 .pth");
            }
        }

        load_models(requested, requested_gpt, requested_sovits, requested_base);
        defaults = std::move(requested);
        gpt_models_dir = std::move(requested_gpt);
        sovits_checkpoint = std::move(requested_sovits);
        sovits_base = std::move(requested_base);
    }

    void set_legacy_reference(const json::object& params) {
        auto path = get_param(params, "refer_wav_path", std::string{});
        auto text = get_param(params, "prompt_text", std::string{});
        auto lang = legacy_language(get_param(params, "prompt_language", std::string{}));
        if (path.empty() && text.empty() && lang.empty()) {
            throw std::invalid_argument("refer_wav_path, prompt_text or prompt_language is required");
        }
        defaults.ref_wav = std::move(path);
        defaults.ref_text = std::move(text);
        defaults.ref_lang = std::move(lang);
        prepared_reference = {};
    }

    json::object legacy_tts_params(const json::object& params) const {
        auto request = params;
        const auto path = get_param(params, "refer_wav_path", std::string{});
        const auto prompt = get_param(params, "prompt_text", std::string{});
        const auto language = get_param(params, "prompt_language", std::string{});
        if (!path.empty() && !prompt.empty() && !language.empty()) {
            request["ref_audio_path"] = path;
            request["prompt_lang"] = legacy_language(language);
        } else {
            request["ref_audio_path"] = defaults.ref_wav;
            request["prompt_text"] = defaults.ref_text;
            request["prompt_lang"] = defaults.ref_lang;
        }
        request["text"] = legacy_cut_text(get_param(params, "text", std::string{}),
                                          get_param(params, "cut_punc", legacy_cut));
        request["text_lang"] = legacy_language(get_param(params, "text_language", std::string{}));
        request["speed_factor"] = get_param(params, "speed", 1.0);
        request["text_split_method"] = "cut0";
        request["media_type"] = legacy_media;
        request["streaming_mode"] = legacy_stream;
        return request;
    }

    void tts(tcp::socket& socket, unsigned version, const json::object& params, bool& started) {
        auto request = defaults;
        request.ref_wav = get_param(params, "ref_audio_path", request.ref_wav);
        request.ref_text = get_param(params, "prompt_text", request.ref_text);
        request.ref_lang = get_param(params, "prompt_lang", request.ref_lang);
        request.text = get_param(params, "text", std::string{});
        request.text_lang = get_param(params, "text_lang", std::string{});
        request.split_method = get_param(params, "text_split_method", request.split_method);
        request.top_k = get_param(params, "top_k", request.top_k);
        request.top_p = get_param(params, "top_p", request.top_p);
        request.temperature = get_param(params, "temperature", request.temperature);
        request.use_flash_attention = get_param(params, "use_flash_attention", request.use_flash_attention);
        request.use_cuda_graph = get_param(params, "use_cuda_graph", true);
        request.repetition_penalty = get_param(params, "repetition_penalty", request.repetition_penalty);
        request.speed = get_param(params, "speed_factor", request.speed);
        request.fragment_interval = get_param(params, "fragment_interval", request.fragment_interval);
        request.sample_steps = get_param(params, "sample_steps", request.sample_steps);
        request.cfg_rate = get_param(params, "cfg_rate", request.cfg_rate);
        auto& cache = request.cache_dit;
        cache.mode = get_param(params, "cache_dit", get_param(params, "dbcache", cache.mode));
        if (const auto* fn = params.if_contains("dbcache_fn"); fn && !fn->is_null()) {
            cache.front_blocks = get_param<std::int64_t>(params, "dbcache_fn", 0);
        }
        cache.threshold = get_param(params, "dbcache_threshold", cache.threshold);
        cache.warmup = get_param(params, "dbcache_warmup", cache.warmup);
        cache.downsample = get_param(params, "dbcache_downsample", cache.downsample);
        cache.warmup_interval = get_param(params, "dbcache_warmup_interval", cache.warmup_interval);
        cache.max_cached = get_param(params, "dbcache_max_cached", cache.max_cached);
        cache.max_continuous = get_param(params, "dbcache_max_cont", cache.max_continuous);
        cache.max_accumulated = get_param(params, "dbcache_max_accum", cache.max_accumulated);
        cache.ignore_prompt = get_param(params, "dbcache_fd_ignore_prompt", cache.ignore_prompt);
        cache.force = get_param(params, "dbcache_force", cache.force);
        cache.trace = get_param(params, "dbcache_trace", cache.trace);
        request.batch_size = get_param(params, "batch_size", request.batch_size);
        request.batch_threshold = get_param(params, "batch_threshold", request.batch_threshold);
        request.split_bucket = get_param(params, "split_bucket", request.split_bucket);
        request.seed = get_param<std::int64_t>(params, "seed", -1);
        if (request.seed == -1) request.seed = std::random_device{}();
        const bool parallel_infer = get_param(params, "parallel_infer", true);

        if (request.ref_wav.empty()) throw std::invalid_argument("ref_audio_path is required");
        if (request.text.empty()) throw std::invalid_argument("text is required");
        if (request.ref_text.empty()) throw std::invalid_argument("prompt_text is required for v5");
        for (auto [parameter, language] : {std::pair{"text_lang", &request.text_lang},
                                           std::pair{"prompt_lang", &request.ref_lang}}) {
            for (auto& ch : *language) {
                if (ch >= 'A' && ch <= 'Z') ch += 'a' - 'A';
            }
            if (language->empty()) throw std::invalid_argument(std::string(parameter) + " is required");
            if (!gsv::frontend::is_supported_language(*language)) {
                throw std::invalid_argument(std::string(parameter) + ": " + *language +
                                            " is not supported in version " + model_version);
            }
        }
        if (request.split_method.size() != 4 || !request.split_method.starts_with("cut") ||
            request.split_method.back() < '0' || request.split_method.back() > '5') {
            throw std::invalid_argument("text_split_method must be cut0 through cut5");
        }
        if (request.top_k < 1 || !(request.top_p > 0 && request.top_p <= 1) ||
            !(request.temperature > 0 && std::isfinite(request.temperature)) ||
            !(request.repetition_penalty > 0 && std::isfinite(request.repetition_penalty)) ||
            !(request.speed >= 0.1 && request.speed <= 4.0) ||
            !(request.fragment_interval >= 0 && request.fragment_interval <= 10.0) ||
            !(request.batch_threshold > 0 && request.batch_threshold <= 1) ||
            request.batch_size < 1 || request.batch_size > 64 || request.sample_steps < 0 ||
            (!std::isnan(request.cfg_rate) && !(request.cfg_rate >= 0 && std::isfinite(request.cfg_rate)))) {
            throw std::invalid_argument("invalid synthesis parameter range");
        }
        const bool semantic_streaming = get_param(params, "gpt_streaming", false);
        // Upstream applies super_sampling only to V3, so this flag has no effect for V5.
        const auto media = get_param(params, "media_type", std::string("wav"));
        const bool compressed = media == "ogg" || media == "aac";
        if (!compressed && media != "wav" && media != "raw") {
            throw std::invalid_argument("supported media_type: wav, raw, ogg, aac");
        }
        const auto content_type = "audio/" + media;
        const int mode = streaming_mode(params);
        const bool streaming = mode != 0;
        const auto* auxiliary = params.if_contains("aux_ref_audio_paths");
        if (auxiliary && !auxiliary->is_null() && !auxiliary->is_array()) {
            throw std::invalid_argument("aux_ref_audio_paths must be an array");
        }
        std::vector<std::string> auxiliary_paths;
        if (auxiliary && auxiliary->is_array()) {
            for (const auto& entry : auxiliary->as_array()) {
                if (!entry.is_null() && !entry.is_string())
                    throw std::invalid_argument("aux_ref_audio_paths entries must be paths");
                auxiliary_paths.emplace_back(entry.is_null() ? std::string{} : std::string(entry.as_string()));
            }
        }
        (void)get_param(params, "super_sampling", false);
        (void)get_param(params, "overlap_length", 2);
        if (streaming || parallel_infer || request.speed != 1.0) request.split_bucket = false;
        if (streaming && version < 11) throw std::invalid_argument("streaming requires HTTP/1.1");
        gsv::SemanticStreamingOptions semantic;
        if (semantic_streaming) {
            if (mode < 2 || compressed || request.batch_size != 1 || get_param(params, "if_freeze", false)) {
                throw std::invalid_argument("gpt_streaming requires streaming_mode 2 or 3, wav/raw and batch_size 1");
            }
            if (auxiliary && !auxiliary->is_null() && !auxiliary->as_array().empty()) {
                throw std::invalid_argument("V5 semantic streaming supports one reference audio");
            }
            const auto window = get_param(params, "streaming_window_mode", std::string("fixed"));
            if (window != "fixed" && window != "hybrid") {
                throw std::invalid_argument("streaming_window_mode must be fixed or hybrid");
            }
            semantic.hybrid = window == "hybrid";
            semantic.chunk_seconds = get_param(params, "streaming_chunk_seconds", semantic.chunk_seconds);
            semantic.lookahead_seconds = get_param(params, "streaming_lookahead_seconds", semantic.lookahead_seconds);
            semantic.overlap_seconds = get_param(params, "streaming_overlap_seconds", semantic.overlap_seconds);
            semantic.gpt_lookahead_seconds = get_param(params, "gpt_streaming_lookahead_seconds", semantic.gpt_lookahead_seconds);
            semantic.token_interval = get_param(params, "min_chunk_length", semantic.token_interval);
        }
        gsv::Events events;
        std::string body;
        events.audio = [&](const std::int16_t* samples, std::size_t count, int rate, bool) {
            if (count == 0) return;
            std::string encoded;
            if (compressed) encoded = gsv::http_audio::encode(media, {samples, count}, rate);
            const auto* payload = compressed ? encoded.data() : reinterpret_cast<const char*>(samples);
            const auto size = compressed ? encoded.size() : count * sizeof(*samples);
            if (!streaming) {
                if (media == "wav") {
                    if (size > UINT32_MAX - 36u) throw std::runtime_error("PCM exceeds WAV size limit");
                    body = wav_header(static_cast<std::uint32_t>(size), rate);
                }
                body.append(payload, size);
                return;
            }
            if (!started) {
                http::response<http::empty_body> response{http::status::ok, version};
                response.set(http::field::content_type, content_type);
                response.keep_alive(false);
                response.chunked(true);
                http::response_serializer<http::empty_body> serializer{response};
                started = true;
                http::write_header(socket, serializer);
                if (media == "wav") {
                    const auto header = wav_header(0, rate);
                    asio::write(socket, http::make_chunk(asio::buffer(header)));
                }
            }
            asio::write(socket, http::make_chunk(asio::buffer(payload, size)));
        };
        auto reference = std::make_tuple(request.ref_wav, request.ref_text, request.ref_lang);
        if (!engine.reference_ready() || reference != prepared_reference) {
            const auto prepared = engine.prepare_reference(request);
            if (!prepared.ok) throw std::runtime_error(prepared.error);
            prepared_reference = std::move(reference);
        }
        const auto auxiliary_status = engine.prepare_auxiliary_references(auxiliary_paths);
        if (!auxiliary_status.ok) throw std::runtime_error(auxiliary_status.error);
        // V5's vocoder falls back to grouped text fragments for ordinary modes 2 and 3.
        const auto result = semantic_streaming ? engine.generate_semantic_stream(request, semantic, events)
            : streaming ? engine.generate_fragment(request, events, {}, parallel_infer)
                        : engine.generate(request, events, {}, parallel_infer);
        if (!result.ok && !result.recovery_audio) throw std::runtime_error(result.error);
        if (streaming && started) {
            asio::write(socket, http::make_chunk_last());
        } else if (!body.empty()) {
            respond(socket, version, http::status::ok, content_type, std::move(body));
        } else {
            throw std::runtime_error("TTS produced no audio");
        }
    }

    void handle(tcp::socket& socket) {
        beast::flat_buffer buffer;
        http::request_parser<http::string_body> parser;
        parser.body_limit(std::numeric_limits<std::uint64_t>::max());
        http::read(socket, buffer, parser);
        const auto& request = parser.get();
        const std::string_view target(request.target().data(), request.target().size());
        const auto separator = target.find('?');
        const auto route = target.substr(0, separator);
        const auto query = separator == std::string_view::npos ? std::string_view{} : target.substr(separator + 1);
        const auto method = request.method();
        const auto version = request.version();
        const bool legacy = route == "/" || route == "/set_model" || route == "/change_refer" ||
                            (route == "/control" && method == http::verb::post);
        bool started = false;
        try {
            if (route == "/openapi.json" && method == http::verb::get) {
                respond(socket, version, http::status::ok, "application/json", gsv::server::openapi_document());
                return;
            }
            if ((route == "/docs" || route == "/redoc") && method == http::verb::get) {
                respond(socket, version, http::status::ok, "text/html; charset=utf-8",
                        gsv::server::documentation_page(route == "/docs"));
                return;
            }
            std::lock_guard lock(inference);
            if (exit_requested || restart_requested) {
                json_response(socket, version, http::status::service_unavailable, "service is stopping");
                return;
            }
            const auto read_params = [&]() -> json::object {
                if (method == http::verb::post) {
                    boost::system::error_code parse_error;
                    auto payload = json::parse(request.body(), parse_error);
                    if (parse_error || !payload.is_object()) throw std::invalid_argument("expected a JSON object");
                    return std::move(payload.as_object());
                }
                return query_params(query);
            };
            if ((route == "/tts" || route == "/") && (method == http::verb::get || method == http::verb::post)) {
                auto params = read_params();
                if (legacy) params = legacy_tts_params(params);
                else if (method == http::verb::get &&
                         (!params.contains("text_lang") || !params.contains("prompt_lang"))) {
                    respond(socket, version, http::status::internal_server_error,
                            "text/plain; charset=utf-8", "Internal Server Error");
                    return;
                }
                tts(socket, version, params, started);
            } else if (route == "/change_refer" && (method == http::verb::get || method == http::verb::post)) {
                set_legacy_reference(read_params());
                legacy_response(socket, version, http::status::ok, "Success");
            } else if (route == "/set_model" && (method == http::verb::get || method == http::verb::post)) {
                const auto params = read_params();
                set_weights(get_param(params, "gpt_model_path", std::string{}),
                            get_param(params, "sovits_model_path", std::string{}),
                            get_param(params, "base_path", std::string{}));
                legacy_response(socket, version, http::status::ok, "Success");
            } else if (route == "/set_refer_audio" && method == http::verb::get) {
                auto ref = get_param(query_params(query), "refer_audio_path", std::string{});
                try {
                    const auto path = gsv::utf8::to_path(ref);
                    if (ref.empty() || !std::filesystem::is_regular_file(path)) {
                        throw std::invalid_argument("refer_audio_path must be an existing audio file");
                    }
                    const auto audio = gsv::core::decode_audio(path);
                    if (audio.samples.empty() || audio.sample_rate <= 0) {
                        throw std::invalid_argument("reference audio is empty");
                    }
                } catch (const std::exception& error) {
                    respond(socket, version, http::status::bad_request, "application/json",
                            json::serialize(json::object{{"message", "set refer audio failed"},
                                                         {"Exception", error.what()}}));
                    return;
                }
                defaults.ref_wav = std::move(ref);
                prepared_reference = {};
                json_response(socket, version, http::status::ok, "success");
            } else if ((route == "/set_gpt_weights" || route == "/set_sovits_weights") && method == http::verb::get) {
                const auto parameters = query_params(query);
                const auto path = get_param(parameters, "weights_path", std::string{});
                if (route == "/set_gpt_weights") set_weights(path, {}, {});
                else set_weights({}, path, get_param(parameters, "base_path", std::string{}));
                json_response(socket, version, http::status::ok, "success");
            } else if (route == "/control" && (method == http::verb::get || method == http::verb::post)) {
                const auto command = get_param(read_params(), "command", std::string{});
                if (command != "exit" && command != "restart") {
                    throw std::invalid_argument("supported control commands: exit, restart");
                }
                json_response(socket, version, http::status::ok, "success");
                restart_requested = command == "restart";
                exit_requested = command == "exit";
            } else {
                json_response(socket, version, http::status::not_found, "endpoint not found");
            }
        } catch (const boost::system::system_error&) {
            throw;  // Disconnect. Release the model call and close the socket.
        } catch (const std::exception& error) {
            if (!started) {
                if (legacy) legacy_response(socket, version, http::status::bad_request, error.what());
                else json_response(socket, version, http::status::bad_request, error.what());
            }
        }
    }
};

void set_device(gsv::Request& request, std::string_view name) {
    const auto device = gsv::model::parse_inference_device(name);
    request.use_cuda = device.cuda;
    request.device_index = device.index;
    request.automatic_device = name=="auto";
}

void read_startup_config(Service& service, const std::filesystem::path& path,
                         const std::filesystem::path& executable) {
#ifdef GSV_HAVE_YAML_CPP
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::invalid_argument("cannot open tts_config");
    const auto config = YAML::Load(stream);
    const auto section = config["custom"] ? config["custom"] : config;
    if (!section.IsMap()) throw std::invalid_argument("tts_config must contain a mapping");
    const auto get = [&section](const char* name) {
        const auto field = section[name];
        return field && !field.IsNull() ? field.as<std::string>() : std::string{};
    };
    const auto resolve_path = [&path](const std::string& text) {
        if (text.empty()) return text;
        const auto parsed = gsv::utf8::to_path(text);
        if (parsed.is_absolute() || std::filesystem::exists(parsed)) return text;
        return gsv::utf8::to_utf8(path.parent_path() / parsed);
    };
    const auto get_path = [&](const char* name) { return resolve_path(get(name)); };
    const auto version = get("version");
    if (!version.empty() && version != "v5turbo" && version != "v5dev") {
        throw std::invalid_argument("tts_config version must be v5turbo or v5dev");
    }
    service.defaults.models_dir = get_path("models_dir");
    if (service.defaults.models_dir.empty() && !version.empty()) {
        const auto candidate = executable.parent_path().parent_path() / "models" / gsv::utf8::to_path(version);
        if (std::filesystem::is_directory(candidate)) service.defaults.models_dir = gsv::utf8::to_utf8(candidate);
    }
    service.defaults.data_dir = get_path("data_dir");
    const auto startup_weight = [&](const char* name) {
        const auto custom = get_path(name);
        if (!custom.empty() && std::filesystem::exists(gsv::utf8::to_path(custom))) return custom;
        if (!version.empty() && config[version] && config[version].IsMap()) {
            const auto fallback = config[version][name];
            if (fallback && !fallback.IsNull()) {
                const auto candidate = resolve_path(fallback.as<std::string>());
                if (!candidate.empty() && std::filesystem::exists(gsv::utf8::to_path(candidate))) {
                    std::cerr << name << " -> " << candidate << '\n';
                    return candidate;
                }
            }
        }
        if (!custom.empty()) std::cerr << name << " missing: " << custom << "; using bundled weights\n";
        return std::string{};
    };
    service.gpt_models_dir = startup_weight("t2s_weights_path");
    service.sovits_checkpoint = startup_weight("vits_weights_path");
    service.bert_source = startup_weight("bert_base_path");
    service.hubert_source = startup_weight("cnhuhbert_base_path");
    service.default_sovits_base = get_path("sovits_base");
    const auto device = get("device");
    if (!device.empty()) set_device(service.defaults,device);
    const auto half = section["is_half"];
    if (half && !half.IsNull()) service.defaults.fp16 = half.as<bool>() ? gsv::Fp16Mode::On : gsv::Fp16Mode::Off;
#else
    throw std::invalid_argument("this build has no native YAML support (set GSV_YAML_ROOT)");
#endif
}
}  // namespace

int wmain(int argc, wchar_t** argv) try {
    Service service;
    set_device(service.defaults,"auto");
    service.defaults.ref_lang.clear();
    std::string host = "127.0.0.1";
    int port = 9880;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::wstring_view key(argv[i]);
        if (key == L"--tts_config" || key == L"-c") {
            read_startup_config(service, std::filesystem::path(argv[i + 1]), std::filesystem::absolute(argv[0]));
        }
    }
    for (int i = 1; i < argc; ++i) {
        const auto key = gsv::utf8::to_utf8(std::filesystem::path(argv[i]));
        if (key == "--help") {
            std::cout << "gsv_api_v2 [--models <V5 directory> | -c <V5 tts_infer.yaml>] "
                         "[--gpt-weights <S1.ckpt>] [--sovits-weights <S2.pth>] [--sovits-base <V5 S2.pth>] "
                         "[--host 127.0.0.1] [--port 9880] [--device auto|cpu|cuda|cuda:N]\n"
                         "API v1 and v2 share V5 Turbo/Dev models. See /docs.\n";
            return 0;
        }
        if (++i == argc) throw std::invalid_argument("missing value for " + std::string(key));
        const auto value = gsv::utf8::to_utf8(std::filesystem::path(argv[i]));
        if (key == "--tts_config" || key == "-c") continue;
        if (key == "--models") service.defaults.models_dir = value;
        else if (key == "--gpt-weights" || key == "--gpt_path" || key == "-g") service.gpt_models_dir = value;
        else if (key == "--sovits-weights" || key == "--sovits_path" || key == "-s") service.sovits_checkpoint = value;
        else if (key == "--sovits-base") service.default_sovits_base = value;
        else if (key == "--host" || key == "--bind_addr" || key == "-a") host = value;
        else if (key == "--port" || key == "-p") {
            const auto* end = value.data() + value.size();
            const auto parsed = std::from_chars(value.data(), end, port);
            if (parsed.ec != std::errc{} || parsed.ptr != end) throw std::invalid_argument("invalid port");
        }
        else if (key == "--device" || key == "-d") set_device(service.defaults,value);
        else if (key == "--default_refer_path" || key == "-dr") service.defaults.ref_wav = value;
        else if (key == "--default_refer_text" || key == "-dt") service.defaults.ref_text = value;
        else if (key == "--default_refer_language" || key == "-dl") service.defaults.ref_lang = legacy_language(value);
        else if (key == "--cut_punc" || key == "-cp") service.legacy_cut = value;
        else if ((key == "--media_type" || key == "-mt") && (value == "wav" || value == "ogg" || value == "aac")) {
            service.legacy_media = value;
        }
        else if ((key == "--stream_mode" || key == "-sm") &&
                 (value == "close" || value == "normal" || value == "keepalive")) {
            service.legacy_stream = value == "close" ? 0 : 1;
        }
        else throw std::invalid_argument("invalid option: " + std::string(key));
    }
    if (!service.sovits_checkpoint.empty())
        service.select_checkpoint_bundle(service.defaults,gsv::utf8::to_path(service.sovits_checkpoint));
    if (service.defaults.models_dir.empty() || port < 1 || port > 65535) {
        throw std::invalid_argument("--models is required; --port must be between 1 and 65535");
    }
    service.sovits_base = service.base_for(service.sovits_checkpoint, {}, service.defaults.models_dir);
    service.load_models(service.defaults, service.gpt_models_dir, service.sovits_checkpoint, service.sovits_base);
    asio::io_context io;
    tcp::acceptor acceptor(io, tcp::endpoint(asio::ip::make_address(host), static_cast<unsigned short>(port)));
    acceptor.non_blocking(true);
    asio::thread_pool clients(4);
    std::cout << "GPT-SoVITS API v2 listening on " << host << ":" << port << std::endl;
    while (!service.exit_requested && !service.restart_requested) {
        boost::system::error_code error;
        auto socket = acceptor.accept(error);
        if (error == asio::error::would_block || error == asio::error::try_again) {
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            continue;
        }
        if (error) throw boost::system::system_error(error);
        asio::post(clients, [&service, socket = std::move(socket)]() mutable {
            const DWORD timeout_ms = 30000;
            for (const auto option : {SO_RCVTIMEO, SO_SNDTIMEO}) {
                setsockopt(socket.native_handle(), SOL_SOCKET, option,
                           reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms));
            }
            try {
                service.handle(socket);
            } catch (const std::exception& error) {
                std::cerr << "HTTP connection ended: " << error.what() << '\n';
            }
            boost::system::error_code ignored;
            socket.shutdown(tcp::socket::shutdown_send, ignored);
        });
    }
    acceptor.close();
    clients.join();
    if (service.restart_requested) restart_process();
    return 0;
} catch (const std::exception& error) {
    std::cerr << "gsv_api_v2: " << error.what() << '\n';
    return 1;
}
