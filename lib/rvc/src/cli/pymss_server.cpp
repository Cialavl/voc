#ifdef RVC_PYMSS_HTTP
#include <httplib.h>
#include <windows.h>
#include <wincrypt.h>
#include <miniz.h>
#endif

#include "cli/pymss_server.hpp"
#include "cli/pymss_parameters.hpp"
#include "rvc/models/separation_model.hpp"

#ifdef RVC_PYMSS_HTTP
#include "cli/pymss_audio.hpp"
#include "rvc/core/audio.hpp"
#include "rvc/core/precision.hpp"
#include "rvc/core/utf8_path.hpp"
#include "rvc/models/dml/roformer.hpp"
#include "rvc/models/dml/dml_assets.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <mutex>
#include <optional>
#include <print>
#include <set>
#include <torch/torch.h>
#ifdef RVC_HAVE_WORKFLOW_YAML
#include <yaml-cpp/yaml.h>
#endif

namespace {
namespace json = boost::json;
namespace fs = std::filesystem;
using Request = httplib::Request;
using Response = httplib::Response;

void add_separator_metadata(json::object& card, const PymssModelFiles& files, const json::object& overrides) {
    static constexpr const char* keys[] = {
        "batch_size", "overlap_size", "chunk_size", "standardize", "normalize", "mask_mode",
        "window_size", "aggression", "enable_tta", "enable_post_process", "post_process_threshold",
        "high_end_process", "use_amp", "cuda_attention_backend", "mps_attention_backend",
        "mps_mlx_min_tokens", "mps_mlx_clear_cache", "mps_model_backend", "mps_model_compute_dtype",
        "model_dtype", "fuse_conv_bn", "use_channels_last", "shifts", "split", "overlap", "stem_batch_size"
    };
    static const std::set<std::string_view> vr_keys{
        "batch_size","aggression","window_size","enable_tta","enable_post_process","post_process_threshold",
        "high_end_process","use_amp","mps_model_backend","mps_model_compute_dtype","fuse_conv_bn","use_channels_last"
    };
    const bool vr = files.architecture == "vr";
    const bool legacy = files.architecture == "demucs" || files.architecture == "tasnet";
#ifdef RVC_HAVE_WORKFLOW_YAML
    YAML::Node config;
    if (!vr && !legacy && !files.config.empty()) {
        std::ifstream stream(files.config, std::ios::binary);
        if (stream) config = YAML::Load(stream);
    }
    if (config.IsMap() && config["training"].IsMap()) {
        const auto instruments = config["training"]["instruments"];
        if (instruments.IsSequence()) {
            json::array names;
            for (const auto& item : instruments) names.emplace_back(item.as<std::string>());
            card["instruments"] = std::move(names);
        }
    }
#endif
    json::object supported;
    for (const auto* key : keys) {
        const std::string_view name(key);
        const char* section = name == "chunk_size" ? "audio" : "inference";
        bool present = overrides.contains(key) || name == "normalize" || name == "standardize" ||
            (vr && vr_keys.contains(name)) || (!vr && name == "mps_mlx_clear_cache") ||
            (legacy && (name == "chunk_size" || name == "batch_size" || name == "overlap_size" ||
                        name == "shifts" || name == "split"));
#ifdef RVC_HAVE_WORKFLOW_YAML
        if (!present && config.IsMap() && config[section].IsMap())
            present = config[section][key].IsDefined();
#endif
        if (!present) continue;
        if (!supported.contains(section)) supported[section] = json::array{};
        supported.at(section).as_array().emplace_back(key);
    }
    card["instruments_source"] = "separator.config.training.instruments";
    card["supported_parameters"] = std::move(supported);
}

struct Error : std::runtime_error {
    int status;
    std::string code;
    Error(int http_status, std::string machine_code, std::string message)
        : runtime_error(std::move(message)), status(http_status), code(std::move(machine_code)) {}
};

void reply(Response& res, json::value object) {
    res.set_content(json::serialize(object), "application/json");
}
void fail(Response& res, int status, const std::string& code, const std::string& message) {
    res.status = status;
    reply(res, json::object{{"error",
                             {{"code", code},
                              {"message", message},
                              {"type", status >= 500 ? "server_error" : "invalid_request_error"},
                              {"param", nullptr}}}});
}
std::string field(const json::object& obj, const char* key, std::string fallback = {}) {
    const auto* value = obj.if_contains(key);
    if (!value || value->is_null())
        return fallback;
    if (!value->is_string())
        throw Error(400, "invalid_request", std::string(key) + " requires a string");
    return std::string(value->as_string());
}
int number(std::string_view s, int min, int max) {
    int n = 0;
    auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (ec != std::errc{} || end != s.data() + s.size() || n < min || n > max)
        throw Error(400, "invalid_request", "Invalid integer: " + std::string(s));
    return n;
}
int integer(const json::object& obj, const char* key, int min, int max) {
    const auto* x = obj.if_contains(key);
    if (!x)
        throw Error(400, "invalid_request", std::string("Missing ") + key);
    return number(x->is_string() ? std::string(x->as_string()) : json::serialize(*x), min, max);
}
json::object payload(const Request& req) {
    boost::system::error_code ec;
    auto value = json::parse(req.body, ec);
    if (ec || !value.is_object())
        throw Error(400, "invalid_request", "Expected a JSON object");
    return std::move(value.as_object());
}
std::string query(const Request& req, const std::string& key, std::string fallback = {}) {
    return req.has_param(key) ? req.get_param_value(key) : fallback;
}
json::array strings(const std::vector<std::string>& values) {
    json::array items;
    for (const auto& value : values)
        items.emplace_back(value);
    return items;
}
std::string b64(std::string_view bytes) {
    DWORD size = 0;
    auto data = reinterpret_cast<const BYTE*>(bytes.data());
    auto count = static_cast<DWORD>(bytes.size());
    const auto flags = CRYPT_STRING_BASE64 | CRYPT_STRING_NOCRLF;
    if (!CryptBinaryToStringA(data, count, flags, nullptr, &size))
        throw std::runtime_error("Base64 size failed");
    std::string out(size, '\0');
    if (!CryptBinaryToStringA(data, count, flags, out.data(), &size))
        throw std::runtime_error("Base64 encoding failed");
    out.resize(size);
    return out;
}
std::string unb64(const std::string& encoded) {
    if (encoded.empty() || encoded.size() % 4 ||
        encoded.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=") !=
            encoded.npos)
        throw Error(400, "invalid_base64", "Invalid base64 PCM");
    DWORD size = 0;
    const auto flags = CRYPT_STRING_BASE64 | CRYPT_STRING_STRICT;
    const auto n = static_cast<DWORD>(encoded.size());
    if (!CryptStringToBinaryA(encoded.data(), n, flags, nullptr, &size, nullptr, nullptr))
        throw Error(400, "invalid_base64", "Invalid base64 PCM");
    std::string decoded(size, '\0');
    if (!CryptStringToBinaryA(encoded.data(), n, flags, reinterpret_cast<BYTE*>(decoded.data()), &size, nullptr,
                              nullptr))
        throw Error(400, "invalid_base64", "Invalid base64 PCM");
    decoded.resize(size);
    return decoded;
}
class TempFile {
  public:
    fs::path path;
    explicit TempFile(const std::string& suffix) {
        wchar_t name[MAX_PATH + 1]{};
        if (!GetTempFileNameW(fs::temp_directory_path().c_str(), L"mss", 0, name))
            throw std::runtime_error("Cannot create temporary audio file");
        path = name;
        auto typed = path;
        typed += suffix;
        if (!MoveFileW(path.c_str(), typed.c_str())) {
            DeleteFileW(path.c_str());
            throw std::runtime_error("Cannot name temporary audio file");
        }
        path = std::move(typed);
    }
    ~TempFile() {
        std::error_code ec;
        fs::remove(path, ec);
    }
    TempFile(const TempFile&) = delete;
};
class Zip {
    mz_zip_archive zip_{};

  public:
    Zip() {
        if (!mz_zip_writer_init_heap(&zip_, 0, 0))
            throw std::runtime_error("Cannot create ZIP");
    }
    ~Zip() { mz_zip_writer_end(&zip_); }
    void add(const std::string& name, std::string_view bytes) {
        if (!mz_zip_writer_add_mem(&zip_, name.c_str(), bytes.data(), bytes.size(), 0))
            throw std::runtime_error("Cannot add ZIP entry");
    }
    std::string finish() {
        void* raw = nullptr;
        size_t size = 0;
        if (!mz_zip_writer_finalize_heap_archive(&zip_, &raw, &size))
            throw std::runtime_error("Cannot finalize ZIP");
        std::unique_ptr<void, decltype(&mz_free)> data(raw, mz_free);
        return std::string(static_cast<const char*>(raw), size);
    }
};
std::string escape(std::string_view value) {
    std::string escaped;
    for (char c : value) {
        if (c == '&')
            escaped += "&amp;";
        else if (c == '<')
            escaped += "&lt;";
        else if (c == '>')
            escaped += "&gt;";
        else if (c == '"')
            escaped += "&quot;";
        else
            escaped += c;
    }
    return escaped;
}
std::string folded(std::string s) {
    for (char& ch : s)
        if (ch >= 'A' && ch <= 'Z')
            ch += 'a' - 'A';
    return s;
}
struct Options {
    fs::path catalog, directory;
    std::string host = "127.0.0.1", model, device = "auto", api_key;
    int port = 8000, max_bytes = 536870912, max_queue = 8;
    double max_seconds = 600, timeout_seconds = 0;
    bool webui = false;
    bool debug = false;
    std::vector<int> device_ids;
    json::object defaults;
    PymssDownloadOptions remote;
};
struct Loaded {
    std::string id, device;
    std::unique_ptr<rvc::models::SeparationModel> model;
    std::mutex inference;
    json::object card;
};
class Service {
    Options options_;
    PymssCatalog catalog_;
    std::mutex state_, changes_;
    std::shared_ptr<Loaded> current_;
    std::atomic<bool> loading_{false};
    std::atomic<int> queued_{0};
    std::atomic<uint64_t> sequence_{0};

  public:
    explicit Service(Options opt)
        : options_(std::move(opt)), catalog_(open_pymss_catalog(options_.catalog, options_.directory)) {}
    PymssDownloadOptions remote() {
        std::lock_guard lock(state_);
        return options_.remote;
    }
    std::shared_ptr<Loaded> current() {
        std::lock_guard lock(state_);
        return current_;
    }
    const json::object& find(const std::string& name) {
        try {
            return catalog_.find(name);
        } catch (const std::invalid_argument& e) {
            throw Error(404, "model_not_found", e.what());
        }
    }
    static void source(PymssDownloadOptions& setting, const json::object& obj) {
        setting.source = field(obj, "source", setting.source);
        if (setting.source != "modelscope" && setting.source != "hf-mirror" && setting.source != "huggingface")
            throw Error(400, "invalid_source", "Unknown download source");
        if (obj.contains("endpoint"))
            setting.endpoint = field(obj, "endpoint");
        if (auto x = obj.if_contains("force"))
            setting.force = x->as_bool();
    }
    json::object card(const json::object& row, const PymssDownloadOptions& setting,
                      bool include_files = false) {
        auto fields = row;
        const auto files = catalog_.files(row);
        auto category = field(row, "primary_category");
        const auto sub = field(row, "secondary_category");
        if (!sub.empty())
            category += "/" + sub;
        fields["category"] = category;
        int missing = 0;
        json::array assets;
        const auto check = [&](const char* role, const std::string& rel) {
            if (rel.empty())
                return;
            const auto file = catalog_.asset(rel);
            const bool exists = fs::is_regular_file(file);
            if (!exists)
                ++missing;
            if (include_files)
                assets.emplace_back(json::object{{"role", role},
                                                 {"relpath", rel},
                                                 {"exists", exists},
                                                 {"size_bytes", exists ? fs::file_size(file) : 0},
                                                 {"remote_url", pymss_remote_url(rel, setting)}});
        };
        check("model", field(row, "relpath"));
        check("config", field(row, "config_relpath"));
        if (auto aux = row.if_contains("auxiliary_relpaths"); aux && aux->is_array())
            for (const auto& path : aux->as_array())
                check("auxiliary", std::string(path.as_string()));
        fields["local"] = {{"complete", missing == 0}, {"missing_count", missing}};
        if (include_files)
            fields["files"] = std::move(assets);
        fields["remote"] = {
            {"available", true},
            {"source", setting.source},
            {"endpoint", setting.endpoint.empty() ? json::value(nullptr) : json::value(setting.endpoint)}};
        fields["native_architecture_supported"] =
            rvc::models::supports_separation_architecture(files.architecture, field(row, "name"));
        return {{"id", row.at("name")},
                {"object", "pymss.model_catalog_entry"},
                {"owned_by", "pymss"},
                {"pymss", std::move(fields)}};
    }
    json::object load(const json::object& obj) {
        std::lock_guard change(changes_);
        const auto name = field(obj, "model");
        if (name.empty())
            throw Error(400, "invalid_model", "model is required");
        const auto& row = find(name);
        const auto files = catalog_.files(row);
        if (!rvc::models::supports_separation_architecture(files.architecture, field(row, "name")))
            throw Error(400, "unsupported_model", "This architecture is not available in the native engine");
        auto device = field(obj, "device", options_.device);
        if (device == "auto") {
            const auto gpu = rvc::core::select_cuda_inference_device();
            device = gpu ? "cuda:" + std::to_string(options_.device_ids.empty() ? *gpu : options_.device_ids.front()) : "cpu";
        }
        const auto dml_adapter = rvc::models::dml::parse_adapter(device);
        if (!dml_adapter && device != "cpu" && device != "cuda" && !device.starts_with("cuda:"))
            throw Error(400, "invalid_device", "Expected cpu, cuda[:N] or dml[:N]");
        rvc::models::RoformerOptions inference;
        inference.pymss_config=true;
        if (!options_.device_ids.empty() &&
            (device == "cuda" || device == "cuda:" + std::to_string(options_.device_ids.front())))
            inference.cuda_device_ids = options_.device_ids;
        const auto target = rvc::models::roformer_device(device, inference);
        if (target.is_cuda() && (!torch::cuda::is_available() || target.index() >= torch::cuda::device_count() ||
            std::ranges::any_of(inference.cuda_device_ids, [](int id) { return id >= torch::cuda::device_count(); })))
            throw Error(400, "invalid_device", "CUDA device unavailable");
        auto parameters = options_.defaults;
        if (auto params = obj.if_contains("inference_params"))
            for (const auto& p : params->as_object())
                parameters[p.key()] = p.value();
        {
            for (const auto& p : parameters) {
                if (p.key() == "overlap_size")
                    inference.overlap_samples = integer(parameters, "overlap_size", 0, 2000000);
                else if (p.key() == "batch_size")
                    inference.batch_size = integer(parameters, "batch_size", 1, 32);
                else if (p.key() == "stem_batch_size")
                    inference.stem_batch_size = integer(parameters, "stem_batch_size",
                        std::numeric_limits<int>::min(), std::numeric_limits<int>::max());
                else if (p.key() == "chunk_size")
                    inference.chunk_samples = integer(parameters, "chunk_size", 1, 2000000);
                else if (p.key() == "mask_mode" && p.value().is_string())
                    inference.mask_mode = std::string(p.value().as_string());
                else if (p.key() == "cuda_attention_backend" && p.value().is_string())
                    inference.cuda_attention_backend = std::string(p.value().as_string());
                else if (p.key() == "model_dtype" && p.value().is_string())
                    inference.model_dtype = std::string(p.value().as_string());
                else if (p.key() == "shifts")
                    inference.legacy.shifts = integer(parameters, "shifts", 0, std::numeric_limits<int>::max());
                else if (p.key() == "split" && p.value().is_bool())
                    inference.legacy.split = p.value().as_bool();
                else if (p.key() == "overlap" && p.value().is_number())
                    inference.legacy.overlap = p.value().to_number<double>();
                else if (p.key() == "standardize" || p.key() == "normalize") {
                    if (!p.value().is_bool())
                        throw Error(400, "invalid_inference_parameter", "Expected boolean for " + std::string(p.key()));
                    if (p.key() == "standardize") inference.standardize = p.value().as_bool();
                    else inference.normalize_outputs = p.value().as_bool();
                }
                else if (p.key() == "use_tta")
                    inference.tta = p.value().as_bool();
                else {
                    try {
                        const auto scalar = p.value().is_string() ? std::string(p.value().as_string()) : json::serialize(p.value());
                        if (pymss_mps_parameter(std::string(p.key()), scalar)) continue;
                        if (!inference.vr.set(std::string(p.key()),json::serialize(p.value()),inference.tta))
                            throw std::invalid_argument("Unsupported inference parameter");
                    } catch (const std::invalid_argument& e) {
                        throw Error(400, "invalid_inference_parameter", e.what());
                    }
                }
            }
        }
        loading_ = true;
        struct Reset {
            std::atomic<bool>& flag;
            ~Reset() { flag = false; }
        } reset{loading_};
        auto setting = remote();
        source(setting, obj);
        if (!files.cached && download_pymss_models({row}, catalog_.directory, setting))
            throw Error(500, "model_download_failed", "Could not fetch model files");
        const auto resolved = catalog_.files(row);
        auto candidate = std::make_shared<Loaded>();
        candidate->id = field(row, "name");
        candidate->device = dml_adapter ? "dml:" + std::to_string(*dml_adapter) : target.str();
        candidate->model =
            std::make_unique<rvc::models::SeparationModel>(resolved.weights, resolved.config, target, inference);
        auto meta = card(row, setting).at("pymss").as_object();
        meta["sample_rate"] = candidate->model->sample_rate();
        meta["instruments"] = strings(candidate->model->instruments());
        meta["catalog_name"] = candidate->id;
        meta["catalog_target_stem"] = row.at("target_stem");
        add_separator_metadata(meta, resolved, parameters);
        candidate->card = {{"id", candidate->id},
                           {"object", "model"},
                           {"created", 0},
                           {"owned_by", "pymss"},
                           {"pymss", std::move(meta)}};
        {
            std::lock_guard lock(state_);
            current_ = candidate;
        }
        return candidate->card;
    }
    void separate(const Request& req, Response& res, bool browser);
    void routes(httplib::Server& server);
};

void Service::separate(const Request& req, Response& res, bool browser) {
    auto loaded = current();
    if (!loaded)
        throw Error(409, "model_not_loaded", "Load a model first");
    struct Slot {
        std::atomic<int>& count;
        ~Slot() { --count; }
    } slot{queued_};
    if (queued_.fetch_add(1) > options_.max_queue)
        throw Error(429, "queue_full", "The inference queue is full");
    const torch::InferenceMode guard;
    const int rate = loaded->model->sample_rate();
    json::object params;
    torch::Tensor mix;
    if (browser) {
        const auto upload = req.form.files.find("audio");
        if (upload == req.form.files.end())
            throw Error(400, "missing_audio", "Choose a WAV file");
        const auto& wav = upload->second.content;
        if (wav.size() < 44 || !wav.starts_with("RIFF") || wav.compare(8, 4, "WAVE"))
            throw Error(400, "invalid_audio_format", "Expected a RIFF WAV file");
        TempFile tmp(".wav");
        {
            std::ofstream out(tmp.path, std::ios::binary);
            out.write(wav.data(), wav.size());
            if (!out)
                throw std::runtime_error("Cannot store input");
        }
        auto input = rvc::core::load_audio_channels(tmp.path);
        if (!input)
            throw Error(400, "invalid_audio", input.error());
        if (input->samples.size(0) > 2 ||
            (options_.max_seconds &&
             input->samples.size(1) > int64_t(input->sample_rate) * options_.max_seconds))
            throw Error(400, "invalid_audio",
                        "Only mono/stereo WAV within the configured duration is supported");
        std::vector<torch::Tensor> channels;
        for (auto channel : input->samples.unbind(0)) {
            auto converted = rvc::core::resample({input->sample_rate, channel}, rate);
            if (!converted)
                throw Error(400, "invalid_audio", converted.error());
            channels.push_back(std::move(converted->samples));
        }
        mix = torch::stack(channels);
        params = {{"model", loaded->id}, {"response_format", "zip"}, {"output_audio_format", "wav"}};
    } else {
        const auto is_json = req.get_header_value("Content-Type").starts_with("application/json");
        if (!is_json && !req.get_header_value("Content-Type").starts_with("application/octet-stream"))
            throw Error(415, "unsupported_media_type", "Expected JSON or binary PCM");
        json::object input;
        std::string decoded;
        if (is_json) {
            params = payload(req);
            const auto* data = params.if_contains("input");
            if (!data || !data->is_object())
                throw Error(400, "invalid_request", "input is required");
            input = std::move(params.at("input").as_object());
            decoded = unb64(field(input, "data"));
        } else {
            for (const auto& [k, v] : req.params)
                params[k] = v;
            input = params;
        }
        const auto& bytes = is_json ? decoded : req.body;
        const auto fmt = field(input, "format");
        if (fmt != "pcm_f32le" && fmt != "pcm_s16le")
            throw Error(400, "invalid_audio_format", "Unsupported PCM format");
        if (integer(input, "sample_rate", 1, 1000000) != rate)
            throw Error(400, "invalid_sample_rate", "PCM rate must match the model");
        const auto channels = integer(input, "channels", 1, 2);
        const bool fp = fmt == "pcm_f32le";
        const auto width = channels * (fp ? 4 : 2);
        if (bytes.empty() || bytes.size() % width)
            throw Error(400, "invalid_audio_length", "Incomplete PCM frames");
        const auto frames = static_cast<int64_t>(bytes.size() / width);
        if (options_.max_seconds && frames > int64_t(rate) * options_.max_seconds)
            throw Error(413, "audio_too_long", "PCM duration exceeds limit");
        auto raw = torch::empty({frames, channels}, fp ? torch::kFloat32 : torch::kInt16);
        std::memcpy(raw.data_ptr(), bytes.data(), bytes.size());
        mix = (fp ? raw : raw.to(torch::kFloat32).div_(32768)).transpose(0, 1).contiguous();
    }
    if (field(params, "model") != loaded->id)
        throw Error(404, "model_not_found", "Requested model is not loaded");
    if (!torch::isfinite(mix).all().item<bool>())
        throw Error(400, "invalid_audio", "Audio must be finite");
    if (mix.size(0) == 1)
        mix = mix.expand({2, -1}).contiguous();
    const double seconds = static_cast<double>(mix.size(1)) / rate;
    const auto response_format = field(params, "response_format", "json");
    const auto output_format = field(params, "output_audio_format", "pcm_f32le");
    if (response_format != "json" && response_format != "zip")
        throw Error(400, "invalid_response_format", "Expected json or zip");
    if (output_format != "pcm_f32le" &&
        (response_format != "zip" || (output_format != "wav" && output_format != "flac")))
        throw Error(400, "invalid_output_audio_format", "Invalid output format");
    std::vector<std::string> selected;
    if (const auto* stems = params.if_contains("stems"); stems && !stems->is_null()) {
        if (stems->is_array())
            for (const auto& v : stems->as_array())
                selected.emplace_back(v.as_string());
        else {
            std::string_view names(stems->as_string().data(), stems->as_string().size());
            for (;;) {
                const auto pos = names.find(',');
                selected.emplace_back(names.substr(0, pos));
                if (pos == names.npos)
                    break;
                names.remove_prefix(pos + 1);
            }
        }
        std::vector<std::string> canonical;
        for (auto name : selected) {
            const auto start = name.find_first_not_of(" \t\r\n");
            if (start == name.npos)
                continue;
            name = folded(name.substr(start, name.find_last_not_of(" \t\r\n") - start + 1));
            const auto& stems = loaded->model->instruments();
            const auto it = std::ranges::find_if(stems, [&](const auto& stem) { return folded(stem) == name; });
            if (it == stems.end())
                throw Error(400, "invalid_stem", "Unknown stem: " + name);
            if (std::ranges::find(canonical, *it) == canonical.end())
                canonical.push_back(*it);
        }
        selected = std::move(canonical);
    }
    std::vector<rvc::models::RoformerStem> tracks;
    {
        std::lock_guard lock(loaded->inference);
        if (options_.timeout_seconds > 0) {
            const auto until =
                std::chrono::steady_clock::now() + std::chrono::duration<double>(options_.timeout_seconds);
            std::stop_source stop;
            tracks = loaded->model->separate(mix, stop.get_token(), [&](float) {
                if (std::chrono::steady_clock::now() >= until)
                    stop.request_stop();
            });
            if (std::chrono::steady_clock::now() >= until)
                throw Error(504, "request_timeout", "Inference deadline exceeded");
        } else
            tracks = loaded->model->separate(mix);
    }
    json::array outputs, names;
    std::unique_ptr<Zip> zip;
    if (response_format == "zip")
        zip = std::make_unique<Zip>();
    if (selected.empty())
        selected = loaded->model->instruments();
    for (const auto& wanted : selected) {
        const auto it = std::ranges::find(tracks, wanted, &rvc::models::RoformerStem::name);
        if (it == tracks.end())
            throw std::runtime_error("Model did not return the requested stem");
        const auto& track = *it;
        auto pcm = track.audio.transpose(0, 1).to(torch::kCPU, torch::kFloat32).contiguous();
        const std::string_view raw(reinterpret_cast<const char*>(pcm.data_ptr<float>()),
                                   pcm.numel() * sizeof(float));
        json::object audio{{"format", output_format}, {"sample_rate", rate}, {"channels", pcm.size(1)}};
        if (zip) {
            const auto name = std::format("{:04d}-{}.{}", outputs.size() + 1, track.name,
                                          output_format == "pcm_f32le" ? "f32le" : output_format);
            if (output_format == "pcm_f32le")
                zip->add(name, raw);
            else {
                TempFile tmp("." + output_format);
                write_pymss_audio(tmp.path, track.audio, rate, output_format, 32, 16, 320, 512);
                std::ifstream in(tmp.path, std::ios::binary);
                if (!in)
                    throw std::runtime_error("Cannot read encoded audio");
                const std::string bytes{std::istreambuf_iterator<char>(in), {}};
                zip->add(name, bytes);
            }
            audio["filename"] = name;
            audio["stem"] = track.name;
            outputs.emplace_back(std::move(audio));
        } else {
            audio["data"] = b64(raw);
            outputs.emplace_back(json::object{{"stem", track.name}, {"audio", std::move(audio)}});
        }
        names.emplace_back(track.name);
    }
    const auto now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    json::object data{
        {"id", "sep_" + std::to_string(now) + "_" + std::to_string(++sequence_)},
        {"object", "audio.separation"},
        {"created", now},
        {"model", loaded->id},
        {"outputs", std::move(outputs)},
        {"metadata",
         {{"input_seconds", seconds}, {"output_stems", std::move(names)}, {"device", loaded->device}}},
        {"usage", {{"type", "duration"}, {"seconds", seconds}}}};
    if (!zip) {
        reply(res, std::move(data));
        return;
    }
    zip->add("manifest.json", json::serialize(data));
    res.set_header("Content-Disposition", "attachment; filename=\"stems.zip\"");
    res.set_content(zip->finish(), "application/zip");
}

void Service::routes(httplib::Server& server) {
    server.set_payload_max_length(options_.max_bytes);
    server.set_pre_routing_handler([this](const Request& req, Response& res) {
        using Next = httplib::Server::HandlerResponse;
        if (req.method == "POST" && req.has_header("Origin") &&
            req.get_header_value("Origin") != "http://" + req.get_header_value("Host") &&
            req.get_header_value("Origin") != "https://" + req.get_header_value("Host")) {
            fail(res, 403, "invalid_origin", "Cross-origin POST is not permitted");
            return Next::Handled;
        }
        const bool ui = options_.webui && req.path.starts_with("/ui/");
        if (options_.api_key.empty() || req.path == "/health" || ui ||
            req.get_header_value("Authorization") == "Bearer " + options_.api_key)
            return Next::Unhandled;
        fail(res, 401, "invalid_api_key", "Invalid or missing API key");
        return Next::Handled;
    });
    server.set_exception_handler([](const Request&, Response& res, std::exception_ptr ep) {
        try {
            std::rethrow_exception(ep);
        } catch (const Error& e) {
            fail(res, e.status, e.code, e.what());
        } catch (const std::invalid_argument& e) {
            fail(res, 400, "invalid_request", e.what());
        } catch (const boost::system::system_error& e) {
            fail(res, 400, "invalid_request", e.what());
        } catch (const std::exception& e) {
            fail(res, 500, "server_error", e.what());
        }
    });
    server.Get("/health", [this](const Request&, Response& res) {
        auto model = current();
        reply(res, json::object{{"status", "ok"},
                                {"model_loaded", bool(model)},
                                {"model_loading", loading_.load()},
                                {"model", model ? json::value(model->id) : json::value(nullptr)},
                                {"device", model ? json::value(model->device) : json::value(nullptr)}});
    });
    server.Get("/v1/models", [this](const Request&, Response& res) {
        json::array data;
        if (const auto model = current())
            data.emplace_back(model->card);
        reply(res, json::object{{"object", "list"}, {"data", std::move(data)}});
    });
    server.Get(R"(/v1/models/([^/]+))", [this](const Request& req, Response& res) {
        auto m = current();
        if (!m || req.matches[1].str() != m->id)
            throw Error(404, "model_not_found", "Model is not loaded");
        reply(res, m->card);
    });
    server.Get("/v1/catalog/models", [this](const Request& req, Response& res) {
        json::array rows;
        const auto setting = remote();
        const auto category = query(req, "category"), search = folded(query(req, "q"));
        const auto local = query(req, "local"), supported = query(req, "supported", "true");
        const auto files = query(req, "include_files");
        for (const auto& item : catalog_.rows) {
            const auto& row = item.as_object();
            if (!search.empty()) {
                bool found = false;
                for (const auto key : {"name", "architecture", "target_stem"})
                    found |= folded(field(row, key)).contains(search);
                if (const auto* aliases = row.if_contains("aliases"); aliases && aliases->is_array())
                    for (const auto& alias : aliases->as_array())
                        found |= folded(std::string(alias.as_string())).contains(search);
                if (!found)
                    continue;
            }
            auto entry = card(row, setting, files == "true" || files == "1");
            const auto& meta = entry.at("pymss").as_object();
            if (!category.empty() && category != field(meta, "category") &&
                category != field(row, "primary_category") && category != field(row, "secondary_category"))
                continue;
            const auto matches = [](const std::string& filter, bool flag) {
                if (filter.empty() || filter == "all")
                    return true;
                if (filter == "true" || filter == "1" || filter == "yes" || filter == "on" ||
                    filter == "complete")
                    return flag;
                if (filter == "false" || filter == "0" || filter == "no" || filter == "missing")
                    return !flag;
                throw Error(400, "invalid_request", "Invalid catalog filter: " + filter);
            };
            if (!matches(local, meta.at("local").as_object().at("complete").as_bool()) ||
                !matches(supported, row.at("supported").as_bool()))
                continue;
            rows.emplace_back(std::move(entry));
        }
        reply(res, json::object{
                       {"object", "list"}, {"data", std::move(rows)}, {"pymss", {{"source", setting.source}}}});
    });
    server.Get(R"(/v1/catalog/models/([^/]+))", [this](const Request& req, Response& res) {
        reply(res, card(find(req.matches[1].str()), remote(), true));
    });
    server.Post("/v1/models/load", [this](const Request& req, Response& res) {
        const bool previous = bool(current());
        reply(res, json::object{{"object", "model.load"},
                                {"model", load(payload(req))},
                                {"model_loaded", true},
                                {"previous_model_loaded", previous}});
    });
    server.Post("/v1/models/download", [this](const Request& req, Response& res) {
        const auto obj = payload(req);
        const auto& row = find(field(obj, "model"));
        std::lock_guard change(changes_);
        auto setting = remote();
        source(setting, obj);
        PymssDownloadResult result;
        if (download_pymss_models({row}, catalog_.directory, setting, &result))
            throw Error(500, "model_download_failed", "Download failed");
        reply(res, json::object{{"object", "model.download"},
                                {"model", card(row, setting)},
                                {"source", setting.source},
                                {"endpoint", setting.endpoint.empty() ? json::value(nullptr)
                                                                      : json::value(setting.endpoint)},
                                {"downloaded", std::move(result.downloaded)},
                                {"skipped", std::move(result.skipped)}});
    });
    auto sources = [this](const Request& req, Response& res) {
        auto setting = remote();
        if (req.method == "POST") {
            const auto obj = payload(req);
            std::lock_guard lock(state_);
            setting = options_.remote;
            source(setting, obj);
            options_.remote = setting;
        }
        reply(res, json::object{{"object", "download.source"},
                                {"source", setting.source},
                                {"endpoint", setting.endpoint.empty() ? json::value(nullptr)
                                                                      : json::value(setting.endpoint)},
                                {"sources", {"modelscope", "huggingface", "hf-mirror"}}});
    };
    server.Get("/v1/download-source", sources);
    server.Post("/v1/download-source", sources);
    server.Get("/v1/server/info", [this](const Request&, Response& res) {
        auto model = current();
        const auto setting = remote();
        reply(res, json::object{{"object", "server.info"},
                                {"webui",
                                 {{"enabled", options_.webui},
                                  {"path", options_.webui ? json::value("/ui/") : json::value(nullptr)}}},
                                {"auth", {{"api_key_required", !options_.api_key.empty()}}},
                                {"limits",
                                 {{"max_audio_seconds", options_.max_seconds},
                                  {"max_request_bytes", options_.max_bytes},
                                  {"max_queue_size", options_.max_queue},
                                  {"request_timeout_seconds", options_.timeout_seconds}}},
                                {"download_source",
                                 {{"source", setting.source},
                                  {"endpoint", setting.endpoint.empty() ? json::value(nullptr)
                                                                        : json::value(setting.endpoint)}}},
                                {"model", model ? json::value(model->card) : json::value(nullptr)}});
    });
    server.Post("/v1/audio/separations",
                [this](const Request& req, Response& res) { separate(req, res, false); });
    if (!options_.webui)
        return;
    server.Get("/ui", [](const Request&, Response& res) { res.set_redirect("/ui/"); });
    server.Get(R"(/ui/(?!assets(?:/|$)).*)", [this](const Request&, Response& res) {
        auto model = current();
        const auto key =
            options_.api_key.empty()
                ? ""
                : "<label>API key <input type=password name=key autocomplete=off required></label>";
        std::string body =
            "<!doctype html><html lang=zh-CN><meta charset=utf-8><title>PyMSS</title>"
            "<main><h1>PyMSS 音轨分离</h1><form method=post action=/ui/load><label>模型 <select name=model>";
        for (const auto& v : catalog_.rows) {
            const auto& row = v.as_object();
            const auto arch = catalog_.files(row).architecture;
            const auto name = field(row, "name");
            if (!rvc::models::supports_separation_architecture(arch, name))
                continue;
            body += "<option" + std::string(model && model->id == name ? " selected" : "") + ">" +
                    escape(name) + "</option>";
        }
        body += "</select></label> " + std::string(key) + " <button>加载模型</button></form>";
        if (model)
            body += "<p>当前模型 " + escape(model->id) + " · " + escape(model->device) +
                    "</p><form method=post enctype=multipart/form-data action=/ui/separate><label>输入 WAV "
                    "<input type=file name=audio accept=.wav required></label> " +
                    key + " <button>分离并下载 ZIP</button></form>";
        res.set_content(body + "</main></html>", "text/html; charset=utf-8");
    });
    const auto ui_auth = [this](const Request& req) {
        if (!options_.api_key.empty() &&
            req.get_header_value("Authorization") != "Bearer " + options_.api_key &&
            req.form.get_field("key") != options_.api_key && query(req, "key") != options_.api_key)
            throw Error(401, "invalid_api_key", "Invalid or missing API key");
    };
    server.Post("/ui/load", [this, ui_auth](const Request& req, Response& res) {
        ui_auth(req);
        load({{"model", req.get_param_value("model")}});
        res.set_redirect("/ui/", 303);
    });
    server.Post("/ui/separate", [this, ui_auth](const Request& req, Response& res) {
        ui_auth(req);
        separate(req, res, true);
    });
}
} // namespace
#endif

int run_pymss_server(std::span<const std::string> args) {
#ifdef RVC_PYMSS_HTTP
    Options options;
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& key = args[i];
        if (!key.starts_with('-') && options.model.empty()) {
            options.model = key;
            continue;
        }
        if (key == "--webui") {
            options.webui = true;
            continue;
        }
        if (key == "--debug") {
            options.debug = true;
            continue;
        }
        if (key == "--help" || key == "-h") {
            std::println(
                "pymss serve [--model NAME] [--model-dir DIR] [--catalog FILE] [--device auto|cpu|cuda[:N]|dml[:N]]");
            std::println("  [--host 127.0.0.1] [--port 8000] [--api-key KEY] [--webui] [--source SOURCE] "
                         "[--endpoint URL]");
            std::println("  [--device-id N]... [--param batch_size=1] [--max-audio-seconds 600] "
                         "[--max-request-bytes 536870912]");
            std::println("  [--max-queue-size 8] [--request-timeout-seconds 0] [--debug]");
            return 0;
        }
        if (++i == args.size())
            throw std::invalid_argument("Missing value: " + key);
        const auto& value = args[i];
        if (key == "--host")
            options.host = value;
        else if (key == "--port")
            options.port = number(value, 1, 65535);
        else if (key == "--model")
            options.model = value;
        else if (key == "--device")
            options.device = value;
        else if (key == "--device-id") {
            options.device_ids.push_back(number(value, 0, 127));
        } else if (key == "--param") {
            const auto sep = value.find('=');
            if (sep == value.npos)
                throw std::invalid_argument("Expected --param key=value");
            const auto name = value.substr(0, sep), v = value.substr(sep + 1);
            if (pymss_mps_parameter(name, v)) {
                if (name == "mps_mlx_clear_cache") options.defaults[name] = v == "true";
                else if (name == "mps_mlx_min_tokens") options.defaults[name] = std::stoi(v);
                else options.defaults[name] = v;
            }
            else if (name == "batch_size")
                options.defaults[name] = number(v, 1, 32);
            else if (name == "stem_batch_size")
                options.defaults[name] = number(v, std::numeric_limits<int>::min(), std::numeric_limits<int>::max());
            else if (name == "overlap_size")
                options.defaults[name] = number(v, 0, 2000000);
            else if (name == "chunk_size")
                options.defaults[name] = number(v, 1, 2000000);
            else if (name == "mask_mode" || name == "cuda_attention_backend" || name == "model_dtype")
                options.defaults[name] = v;
            else if (name == "shifts")
                options.defaults[name] = number(v, 0, std::numeric_limits<int>::max());
            else if (name == "overlap")
                options.defaults[name] = rvc::models::parse_demix_overlap(v);
            else if ((name == "use_tta" || name == "normalize" || name == "standardize" || name == "split") &&
                     (v == "true" || v == "false"))
                options.defaults[name] = v == "true";
            else {
                rvc::models::VrInferenceOptions vr;
                bool tta = false;
                if (!vr.set(name,v,tta)) throw std::invalid_argument("Unsupported --param: " + value);
                options.defaults[name] = json::parse(v);
            }
        } else if (key == "--api-key")
            options.api_key = value;
        else if (key == "--source")
            Service::source(options.remote, {{"source", value}});
        else if (key == "--endpoint")
            options.remote.endpoint = value;
        else if (key == "--catalog")
            options.catalog = rvc::core::utf8_path(value);
        else if (key == "--model-dir")
            options.directory = rvc::core::utf8_path(value);
        else if (key == "--max-audio-seconds" || key == "--request-timeout-seconds") {
            double v = 0;
            auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), v);
            if (ec != std::errc{} || end != value.data() + value.size() || !std::isfinite(v) || v < 0)
                throw std::invalid_argument("Invalid duration: " + value);
            (key == "--max-audio-seconds" ? options.max_seconds : options.timeout_seconds) = v;
        } else if (key == "--max-request-bytes")
            options.max_bytes = number(value, 1, INT_MAX);
        else if (key == "--max-queue-size")
            options.max_queue = number(value, 0, 128);
        else
            throw std::invalid_argument("Unknown serve option: " + key);
    }
    Service service(options);
    if (!options.model.empty())
        service.load({{"model", options.model}});
    httplib::Server server;
    if (options.debug)
        server.set_logger([](const Request& req, const Response& res) {
            std::println(stderr, "[pymss] {} {} {}", req.method, req.path, res.status);
        });
    service.routes(server);
    std::println("PyMSS http://{}:{}{}", options.host, options.port, options.webui ? "/ui/" : "/health");
    return server.listen(options.host, options.port) ? 0 : 1;
#else
    throw std::runtime_error("此构建缺少 cpp-httplib/miniz 原生服务头文件，请配置 RVC_TORCH_THIRD_PARTY");
#endif
}
