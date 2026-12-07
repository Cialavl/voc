#include "service.hpp"

#include "params.hpp"
#ifdef RVC_API_WITH_TRAIN
#include "training.hpp"
#endif

#include "rvc/core/audio.hpp"
#include "rvc/core/build_info.hpp"
#include "rvc/core/precision.hpp"
#include "rvc/core/utf8_path.hpp"
#include "rvc/index/index.hpp"
#include "rvc/index/index_match.hpp"
#include "rvc/io/audio_encoder.hpp"
#include "rvc/io/checkpoint.hpp"
#include "rvc/io/model_tools.hpp"
#include "rvc/models/fcpe.hpp"
#include "rvc/models/dml/ort_dml.hpp"
#include "rvc/models/hubert.hpp"
#include "rvc/models/rmvpe.hpp"
#include "rvc/models/synthesizer.hpp"
#include "rvc/models/synthesizer_config.hpp"
#include "rvc/pipeline/offline.hpp"
#include "rvc/pipeline/separation.hpp"

#include <boost/json.hpp>
#include <torch/torch.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <print>
#include <random>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace rvc::api {
namespace {

namespace fs = std::filesystem;
namespace json = boost::json;
using Clock = std::chrono::steady_clock;
using rvc::core::utf8_path;

// ============================================================================
// 基础工具
// ============================================================================

std::string path_text(const fs::path& path) {
    const auto text = path.u8string();
    return {reinterpret_cast<const char*>(text.data()), text.size()};
}

std::string now_text() {
    const auto seconds = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &seconds);
#else
    localtime_r(&seconds, &local);
#endif
    return std::format("{:04d}-{:02d}-{:02d} {:02d}:{:02d}:{:02d}", local.tm_year + 1900,
                       local.tm_mon + 1, local.tm_mday, local.tm_hour, local.tm_min, local.tm_sec);
}

void log_line(std::string_view message) {
    std::println("[rvc_api] {} {}", now_text(), message);
}

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

json::value jstr(std::string_view text) { return json::value(text); }
json::value jint(int64_t value) { return json::value(value); }
json::value jnum(double value) { return json::value(value); }
json::value jbool(bool value) { return json::value(value); }

ApiResponse json_response(int status, const json::value& value) {
    ApiResponse response;
    response.status = status;
    response.content_type = "application/json; charset=utf-8";
    response.body = json::serialize(value);
    return response;
}

ApiResponse json_message(int status, std::string_view message) {
    return json_response(status, json::object{{"message", message}});
}

std::string_view format_content_type(io::AudioFormat format) {
    switch (format) {
        case io::AudioFormat::Wav: return "audio/wav";
        case io::AudioFormat::Flac: return "audio/flac";
        case io::AudioFormat::Mp3: return "audio/mpeg";
        case io::AudioFormat::M4a: return "audio/mp4";
    }
    return "application/octet-stream";
}

std::string read_binary_file(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) fail(500, "无法读取临时输出文件：" + path_text(path));
    std::string data{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    if (!stream.good() && !stream.eof()) fail(500, "读取临时输出文件失败：" + path_text(path));
    return data;
}

/// 进程级唯一临时路径（上传/编码中转）。
fs::path make_temp_path(std::string_view extension) {
    std::error_code error;
    fs::path directory = fs::temp_directory_path(error);
    if (error || directory.empty()) directory = fs::current_path();
    static std::atomic<std::uint64_t> counter{0};
    std::random_device device;
    const auto serial = counter.fetch_add(1, std::memory_order_relaxed);
    return directory / std::format("rvc_api_{:08x}_{:08x}{}", device(),
                                   static_cast<std::uint32_t>(serial), extension);
}

/// 临时文件 RAII：请求结束（正常或异常）都删掉自己创建的文件。
class TempFile {
 public:
    explicit TempFile(fs::path path) : path_(std::move(path)) {}
    ~TempFile() { reset(); }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
    TempFile(TempFile&& other) noexcept : path_(std::move(other.path_)) { other.path_.clear(); }
    TempFile& operator=(TempFile&& other) noexcept {
        if (this != &other) {
            reset();
            path_ = std::move(other.path_);
            other.path_.clear();
        }
        return *this;
    }
    [[nodiscard]] const fs::path& path() const noexcept { return path_; }
    void reset() {
        if (path_.empty()) return;
        std::error_code ignored;
        fs::remove(path_, ignored);
        path_.clear();
    }
    void release() { path_.clear(); }

 private:
    fs::path path_;
};

std::optional<int64_t> parse_sample_rate_text(std::string text) {
    if (text.empty()) return std::nullopt;
    try {
        if (text.back() == 'k' || text.back() == 'K') {
            text.pop_back();
            return static_cast<int64_t>(std::stod(text) * 1000.0 + 0.5);
        }
        return static_cast<int64_t>(std::stoll(text));
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

std::optional<std::string> parse_version_text(std::string text) {
    std::ranges::transform(text, text.begin(),
                           [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (text == "v1" || text == "1") return std::string("v1");
    if (text == "v2" || text == "2") return std::string("v2");
    return std::nullopt;
}

bool is_supported_audio_input(const fs::path& path) {
    std::string extension = path.extension().string();
    std::ranges::transform(extension, extension.begin(),
                           [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return extension == ".wav" || extension == ".wave" || extension == ".flac" ||
           extension == ".mp3" || extension == ".m4a" || extension == ".aac" ||
           extension == ".wma" || extension == ".mp4";
}

// ============================================================================
// 模型摘要（GET /models、/set_model、/show-info 共用）
// ============================================================================

struct SpeakerEntryInfo {
    int64_t id = 0;
    std::string name;
};

struct ModelSummary {
    fs::path path;
    std::string version = "v1";
    int64_t sample_rate = 0;
    int64_t f0 = 1;
    std::optional<std::string> info;
    int64_t speaker_count = 0;
    int64_t config_items = 0;
    std::size_t tensor_count = 0;
    bool from_training_checkpoint = false;
    bool inferred = false;
    std::vector<SpeakerEntryInfo> declared_speakers;
};

int64_t speaker_count_from(const io::WeightMap& weight, const std::vector<io::Value>& config) {
    if (const auto it = weight.find("emb_g.weight"); it != weight.end() && it->second.defined()) {
        return it->second.dim() > 0 ? it->second.size(0) : 0;
    }
    if (config.size() > 15) {
        const auto& value = config[15];
        if (value.is_int()) return value.as_int();
        if (value.is_double()) return static_cast<int64_t>(value.as_double());
    }
    return 0;
}

ModelSummary summarize_model(const fs::path& path) {
    auto weights = io::load_model_weights(path);
    if (!weights) fail(400, "读取模型失败：" + weights.error());
    ModelSummary summary;
    summary.path = path;
    summary.speaker_count = speaker_count_from(weights->weight, weights->config);
    summary.config_items = static_cast<int64_t>(weights->config.size());
    summary.tensor_count = weights->weight.size();
    summary.from_training_checkpoint = weights->from_training_checkpoint;
    summary.info = weights->info;
    if (weights->version.has_value()) summary.version = *weights->version;
    else summary.version.clear();
    summary.sample_rate = weights->sr.value_or(0);
    summary.f0 = weights->f0.value_or(-1);
    if (summary.version.empty() || summary.sample_rate <= 0 || summary.f0 < 0) {
        if (auto inferred = io::infer_model_info(weights->weight); inferred) {
            if (summary.version.empty()) summary.version = inferred->version;
            if (summary.sample_rate <= 0) summary.sample_rate = inferred->sample_rate;
            if (summary.f0 < 0) summary.f0 = inferred->f0;
            summary.inferred = true;
        }
    }
    if (summary.version.empty()) summary.version = "v1";
    if (summary.f0 < 0) summary.f0 = 1;
    const io::Value normalized = io::normalize_speaker_info(
        weights->speaker_info.has_value() ? *weights->speaker_info : io::Value::list({}));
    if (normalized.is_sequence()) {
        for (const auto& item : normalized.as_sequence()) {
            const io::Value* id = item.find("id");
            const io::Value* name = item.find("name");
            if (id != nullptr && name != nullptr && id->is_int() && name->is_string()) {
                summary.declared_speakers.push_back({id->as_int(), name->as_string()});
            }
        }
    }
    return summary;
}

json::object speaker_json(const SpeakerEntryInfo& speaker) {
    return json::object{{"id", jint(speaker.id)}, {"name", jstr(speaker.name)}};
}

json::object summary_json(const ModelSummary& summary) {
    json::object object;
    object["path"] = jstr(path_text(summary.path));
    object["name"] = jstr(path_text(summary.path.filename()));
    object["version"] = jstr(summary.version);
    object["sr"] = jint(summary.sample_rate);
    object["f0"] = jint(summary.f0);
    object["info"] = summary.info.has_value() ? jstr(*summary.info) : json::value(nullptr);
    object["speaker_count"] = jint(summary.speaker_count);
    object["config_items"] = jint(summary.config_items);
    object["tensor_count"] = jint(static_cast<int64_t>(summary.tensor_count));
    json::array speakers;
    for (const auto& speaker : summary.declared_speakers) {
        speakers.push_back(speaker_json(speaker));
    }
    object["speakers"] = std::move(speakers);
    object["from_training_checkpoint"] = jbool(summary.from_training_checkpoint);
    object["inferred"] = jbool(summary.inferred);
    return object;
}

// ============================================================================
// 设备 / 精度 / 引擎会话
// ============================================================================

struct DevicePlan {
    torch::Device device = torch::kCPU;
    int index = 0;
    bool cuda = false;
    bool directml = false;
    std::string text = "cpu";
};

DevicePlan resolve_device(const std::string& requested) {
    const std::string text = requested.empty() ? "cpu" : requested;
    if (text == "cpu") return {};
    if (const auto adapter = models::dml::parse_adapter(text)) {
        DevicePlan plan;
        plan.directml = true;
        plan.index = *adapter;
        plan.text = std::format("dml:{}", *adapter);
        if (models::dml::adapter_name(*adapter).empty()) fail(400, "找不到适配器 " + plan.text);
        return plan;
    }
    torch::Device device(torch::kCPU);
    try {
        device = torch::Device(text);
    } catch (const std::exception&) {
        fail(400, std::format("无法解析 device {}（只支持 cpu / cuda[:N] / dml[:N]）", text));
    }
    if (!device.is_cuda()) {
        fail(400, std::format("device 只支持 cpu、cuda[:N] 或 dml[:N]（收到 {}）", text));
    }
    const int index = device.has_index() ? device.index() : 0;
    DevicePlan plan;
    plan.device = torch::Device(torch::kCUDA, index);
    plan.index = index;
    plan.cuda = true;
    plan.text = std::format("cuda:{}", index);
    // 真实分配探测：CUDA 构建未启用 / 无驱动 / 显存不足时给出明确错误。
    try {
        (void)torch::zeros({1}, torch::TensorOptions().dtype(torch::kFloat32).device(plan.device));
    } catch (const std::exception& error) {
        fail(503, std::format("CUDA 设备不可用（{}）：{}", plan.text, error.what()));
    }
    return plan;
}

struct PrecisionPlan {
    core::PrecisionMode mode = core::PrecisionMode::Auto;
    bool use_fp16 = false;
    std::string reason;
};

PrecisionPlan resolve_precision_plan(const std::string& requested, const DevicePlan& device) {
    const auto mode = core::parse_precision_mode(requested.empty() ? "auto" : requested);
    if (!mode.has_value()) fail(400, "fp16 只支持 auto / on / off");
    if (device.directml) {
        if (*mode == core::PrecisionMode::On) fail(400, "DirectML 图使用 FP32");
        return {*mode, false, "DirectML FP32"};
    }
    if (*mode == core::PrecisionMode::On && !device.cuda) {
        fail(400, "CPU 不支持 fp16：fp16=on 需要 device=cuda[:N]（官方 --half 同样要求 GPU）");
    }
    const auto decision = core::resolve_precision(*mode, device.cuda, device.index);
    return {*mode, decision.use_fp16, decision.reason};
}

/// 一次转换要加载的模型（已经过参数校验）。
struct EngineTarget {
    fs::path model;
    fs::path hubert_dir;
    fs::path rmvpe_path;
    fs::path fcpe_path;
    fs::path onnx_dir;
    DevicePlan device;
    PrecisionPlan precision;
    std::string f0_method = "rmvpe";
};

struct Session {
    fs::path model_path;
    std::string device;
    bool fp16 = false;
    std::string f0_method;
    int64_t sample_rate = 48000;
    bool if_f0 = true;
    std::string version;
    int64_t speaker_count = 0;
    std::vector<io::SpeakerEntry> speakers;
    std::shared_ptr<models::Synthesizer> synthesizer;
    std::unique_ptr<models::HubertModel> hubert;
    std::unique_ptr<models::Rmvpe> rmvpe;
    std::unique_ptr<models::Fcpe> fcpe;
    std::shared_ptr<models::dml::DmlBackend> dml;
    std::shared_ptr<const index::FaissIndex> index_handle;
    fs::path index_path;
};

std::string session_key(const EngineTarget& target) {
    return std::format("{}|{}|{}|{}|{}|{}|{}|{}", path_text(target.model), target.device.text,
                       target.precision.use_fp16 ? "fp16" : "fp32", target.f0_method,
                       path_text(target.hubert_dir), path_text(target.rmvpe_path),
                       path_text(target.fcpe_path), path_text(target.onnx_dir));
}

std::unique_ptr<Session> load_session(const EngineTarget& target) {
    if (!fs::is_regular_file(target.model)) fail(400, "模型不存在：" + path_text(target.model));
    log_line(std::format("加载模型：{}（device={} fp16={} f0={}）", path_text(target.model),
                         target.device.text, target.precision.use_fp16 ? "on" : "off",
                         target.f0_method));
    auto checkpoint = io::load_checkpoint(target.model);
    if (!checkpoint) fail(400, "读取模型失败：" + checkpoint.error());
    auto synthesizer = models::Synthesizer::load(*checkpoint);
    if (!synthesizer) fail(400, "初始化生成器失败：" + synthesizer.error());

    auto session = std::make_unique<Session>();
    session->model_path = target.model;
    session->device = target.device.text;
    session->fp16 = target.precision.use_fp16;
    session->f0_method = target.f0_method;
    session->sample_rate = (*synthesizer)->config().sr;
    session->if_f0 = (*synthesizer)->config().if_f0 != 0;
    session->version = (*synthesizer)->config().version;
    session->speaker_count = (*synthesizer)->config().spk_embed_dim;
    session->speakers = io::parse_speaker_info(*checkpoint, session->speaker_count);
    session->synthesizer = std::move(*synthesizer);
    if (target.device.directml) {
        models::dml::DmlOptions options;
        options.onnx_dir = target.onnx_dir;
        options.model_path = target.model;
        options.adapter_index = target.device.index;
        auto loaded = models::dml::DmlBackend::load(options, session->synthesizer);
        if (!loaded) fail(400, loaded.error());
        if ((*loaded)->info().execution_provider != "dml") fail(503, "DirectML 执行提供程序不可用");
        session->dml = std::move(*loaded);
    }

    if (!session->dml) {
        const auto path = target.hubert_dir / "pytorch_model.bin";
        auto weights = io::load_checkpoint(path);
        if (!weights) fail(500, "读取 HuBERT 失败：" + path_text(path) + " " + weights.error());
        auto hubert = models::HubertModel::load(*weights, target.hubert_dir / "config.json");
        if (!hubert) fail(500, "初始化 HuBERT 失败：" + hubert.error());
        session->hubert = std::move(*hubert);
    }

    if (session->if_f0 && target.f0_method == "rmvpe") {
        if (!fs::is_regular_file(target.rmvpe_path)) {
            fail(500, "缺少 RMVPE 权重：" + path_text(target.rmvpe_path) + "（用 --rmvpe 指定）");
        }
        auto rmvpe_weights = io::load_checkpoint(target.rmvpe_path);
        if (!rmvpe_weights) fail(500, "读取 RMVPE 失败：" + rmvpe_weights.error());
        auto rmvpe = models::Rmvpe::load(*rmvpe_weights);
        if (!rmvpe) fail(500, "初始化 RMVPE 失败：" + rmvpe.error());
        session->rmvpe = std::move(*rmvpe);
    } else if (session->if_f0 && target.f0_method == "fcpe") {
        if (!fs::is_regular_file(target.fcpe_path)) {
            fail(500, "缺少 FCPE 模型：" + path_text(target.fcpe_path) + "（用 --fcpe 指定）");
        }
        auto fcpe = models::Fcpe::load(target.fcpe_path, session->dml);
        if (!fcpe) fail(500, "初始化 FCPE 失败：" + fcpe.error());
        session->fcpe = std::move(*fcpe);
    }

    const auto dtype = target.precision.use_fp16 ? torch::kHalf : torch::kFloat32;
    try {
        session->synthesizer->to(target.device.device, dtype);
        if (session->hubert) session->hubert->to(target.device.device, dtype);
        if (session->rmvpe) session->rmvpe->to(target.device.device, dtype);
    } catch (const std::exception& error) {
        fail(500, std::format("模型迁移到 {} 失败：{}", target.device.text, error.what()));
    }
    log_line(std::format("模型就绪：version={} sr={} f0={} speakers={}", session->version,
                         session->sample_rate, session->if_f0, session->speaker_count));
    return session;
}

std::shared_ptr<const index::FaissIndex> load_index_file(const fs::path& path) {
    auto loaded = index::FaissIndex::load(path);
    if (!loaded) fail(400, "读取索引失败：" + loaded.error());
    return std::move(*loaded);
}

fs::path resolve_index_path(const EngineTarget& target, const Session& session, int64_t sid,
                            double index_rate, const fs::path& explicit_index,
                            const fs::path& explicit_index_root, const ServerOptions& options) {
    if (index_rate <= 0.0) {
        if (!explicit_index.empty()) log_line("索引率 0：忽略 index 参数（官方 resolve_index 语义）");
        return {};
    }
    if (!explicit_index.empty()) {
        const auto resolved = index::resolve_added_index_path(explicit_index);
        if (!fs::is_regular_file(resolved)) {
            fail(400, "索引不存在：" + path_text(resolved) +
                          "（index 需指向 added_*.index；trained 名会自动替换成 added）");
        }
        return resolved;
    }
    index::IndexMatchOptions match_options;
    if (!explicit_index_root.empty()) {
        match_options.roots.push_back(explicit_index_root);
    } else if (!options.index_root.empty()) {
        match_options.roots.push_back(options.index_root);
    } else {
        match_options.roots = index::default_index_roots(options.rvc_root, target.model);
    }
    match_options.speaker_id = sid;
    const auto match = index::find_matching_index(path_text(target.model), match_options);
    if (match.path.empty()) {
        // 官方 WebUI 语义（webui.py:249-254）：自动匹配无结果 → 不使用索引继续推理，仅提示；
        // 显式 index 路径不存在的情形已在上面 fail(400)。
        std::string searched;
        for (const auto& root : match_options.roots) {
            searched += (searched.empty() ? "" : "、") + path_text(root);
        }
        log_line(std::format(
            "[warn] 未找到与模型 {}（experiment={}）和说话人 {} 匹配的 added 索引，"
            "将不使用索引继续推理；已搜索：{}",
            path_text(target.model), match.experiment, sid, searched));
        return {};
    }
    std::string note = match.standard_match ? "standard-match" : "";
    if (match.exact_model_match) note += note.empty() ? "exact-model-match" : "+exact-model-match";
    if (match.index_speaker_id.has_value()) {
        note += (note.empty() ? "" : ",") + std::format("spkid={}", *match.index_speaker_id);
    }
    log_line(std::format("索引自动匹配：{}（experiment={}，{}）", path_text(match.path),
                         match.experiment, note));
    return match.path;
}

// ============================================================================
// 转换参数
// ============================================================================

struct ConvertParams {
    EngineTarget target;
    fs::path explicit_index;
    fs::path index_root;
    fs::path input;
    fs::path output;
    int64_t pitch = 0;
    double index_rate = 0.75;
    double protect = 0.33;
    double rms_mix = 1.0;
    int resample_sr = 0;
    int64_t sid = 0;
    bool sid_explicit = false;
    bool speaker_name_set = false;
    std::string speaker_name;
    int64_t seed = -1;
    std::string format;
    int wav_bits = 16;
    int bitrate = 192;
    int64_t x_pad = 0;
    int64_t x_query = 0;
    int64_t x_center = 0;
    int64_t x_max = 0;
};

/// 解析 /convert 与 /convert_batch 共用的推理参数（不含输入/输出）。
ConvertParams parse_convert_params(const Params& params, const ServerOptions& options) {
    ConvertParams result;
    result.target.model = utf8_path(params.string("model"));
    if (result.target.model.empty()) result.target.model = options.model;
    if (result.target.model.empty()) fail(400, "缺少 model 参数（或用 --model 指定启动默认模型）");
    result.target.hubert_dir = options.hubert_dir;
    if (const auto value = params.optional_string("hubert_dir"); value.has_value() && !value->empty()) {
        result.target.hubert_dir = utf8_path(*value);
    }
    result.target.rmvpe_path = options.rmvpe_path;
    if (const auto value = params.optional_string("rmvpe"); value.has_value() && !value->empty()) {
        result.target.rmvpe_path = utf8_path(*value);
    }
    result.target.fcpe_path = options.fcpe_path;
    result.target.onnx_dir = options.onnx_dir;
    if (const auto value = params.optional_string("onnx_dir"); value && !value->empty()) {
        result.target.onnx_dir = utf8_path(*value);
    }
    if (const auto value = params.optional_string("fcpe"); value.has_value() && !value->empty()) {
        result.target.fcpe_path = utf8_path(*value);
    }
    result.target.f0_method = params.string("f0_method", "rmvpe");
    if (result.target.f0_method != "rmvpe" && result.target.f0_method != "pm" &&
        result.target.f0_method != "fcpe") {
        fail(400, "f0_method 只支持 rmvpe / pm / fcpe");
    }
    result.target.device = resolve_device(params.string("device", options.device));
    result.target.precision =
        resolve_precision_plan(params.string("fp16", options.precision), result.target.device);

    result.explicit_index = utf8_path(params.string("index"));
    if (!params.contains("index")) result.explicit_index = options.index;
    result.index_root = utf8_path(params.string("index_root"));
    result.pitch = params.integer("pitch", 0);
    result.index_rate = params.number("index_rate", 0.75);
    result.protect = params.number("protect", 0.33);
    result.rms_mix = params.number("rms_mix", params.number("rms_mix_rate", 1.0));
    result.resample_sr = static_cast<int>(params.integer("resample_sr", 0));
    result.seed = params.integer("seed", -1);
    result.format = params.string("format");
    if (!result.format.empty()) {
        const auto parsed = io::parse_audio_format(result.format);
        if (!parsed) fail(400, "format 只支持 wav / flac / mp3 / m4a");
        result.format = std::string(io::audio_format_name(*parsed));
    }
    result.wav_bits = static_cast<int>(params.integer("wav_bits", 16));
    if (result.wav_bits != 16 && result.wav_bits != 24 && result.wav_bits != 32) {
        fail(400, "wav_bits 只支持 16 / 24 / 32（32 = IEEE float）");
    }
    result.bitrate = static_cast<int>(params.integer("bitrate", 192));
    if (result.bitrate < 32 || result.bitrate > 512) fail(400, "bitrate 必须在 32-512 kbps 之间");
    if (const auto value = params.optional_integer("sid"); value.has_value()) {
        result.sid = *value;
        result.sid_explicit = true;
    }
    if (const auto value = params.optional_integer("speaker"); value.has_value()) {
        result.sid = *value;
        result.sid_explicit = true;
    }
    if (const auto value = params.optional_string("speaker_name"); value.has_value() && !value->empty()) {
        result.speaker_name = *value;
        result.speaker_name_set = true;
    }
    result.x_pad = params.integer("x_pad", 0);
    result.x_query = params.integer("x_query", 0);
    result.x_center = params.integer("x_center", 0);
    result.x_max = params.integer("x_max", 0);

    // 参数范围校验（对齐官方 infer/cli.py:224-231）。
    if (!(result.index_rate >= 0.0 && result.index_rate <= 1.0)) {
        fail(400, std::format("index_rate 必须在 0..1 之间（收到 {}）", result.index_rate));
    }
    if (!(result.rms_mix >= 0.0 && result.rms_mix <= 1.0)) {
        fail(400, std::format("rms_mix 必须在 0..1 之间（收到 {}）", result.rms_mix));
    }
    if (!(result.protect >= 0.0 && result.protect <= 0.5)) {
        fail(400, std::format("protect 必须在 0..0.5 之间（收到 {}）", result.protect));
    }
    if (result.resample_sr != 0 && result.resample_sr < 16000) {
        fail(400, std::format("resample_sr 必须是 0 或 >=16000（收到 {}）", result.resample_sr));
    }
    return result;
}

int64_t resolve_speaker(const Session& session, const ConvertParams& params) {
    if (!session.speakers.empty()) {
        if (params.speaker_name_set) {
            const auto found = std::ranges::find_if(
                session.speakers, [&params](const io::SpeakerEntry& entry) {
                    return entry.name == params.speaker_name;
                });
            if (found == session.speakers.end()) {
                std::string available;
                for (const auto& entry : session.speakers) {
                    available += (available.empty() ? "" : ", ") +
                                 std::format("{}:{}", entry.id, entry.name);
                }
                fail(400, std::format("说话人名 {} 未被该模型声明，可用：{}", params.speaker_name,
                                      available));
            }
            return found->id;
        }
        if (params.sid_explicit) {
            const auto found = std::ranges::find_if(
                session.speakers, [&params](const io::SpeakerEntry& entry) {
                    return entry.id == params.sid;
                });
            if (found == session.speakers.end()) {
                std::string available;
                for (const auto& entry : session.speakers) available += std::format("{},", entry.id);
                fail(400, std::format("说话人 ID {} 未被该模型声明，可用 ID：{}", params.sid,
                                      available));
            }
            return params.sid;
        }
        return session.speakers.front().id;
    }
    if (session.speaker_count <= 0) {
        fail(400, "模型缺少说话人信息（emb_g.weight），无法校验 sid");
    }
    if (params.sid < 0 || params.sid >= session.speaker_count) {
        fail(400, std::format("说话人 ID {} 超出范围，该模型可用 ID：0..{}", params.sid,
                              session.speaker_count - 1));
    }
    return params.sid;
}

/// 单文件转换的公共流水线（对齐 rvc_cli convert 的核心路径）。
struct ConvertOutcome {
    double duration_sec = 0.0;
    int sample_rate = 0;
    double infer_ms = 0.0;
    double peak_before = 0.0;
    int64_t speaker_id = 0;
};

class Converter {
 public:
    Converter(Session& session, const ConvertParams& params, int64_t speaker_id)
        : options_([&session, &params, speaker_id] {
              pipeline::OfflineOptions options;
              options.device = session.synthesizer->device();
              options.dtype = session.synthesizer->dtype();
              options.index = session.index_handle;
              options.f0_up_key = params.pitch;
              options.protect = static_cast<float>(params.protect);
              options.rms_mix_rate = static_cast<float>(params.rms_mix);
              options.index_rate = static_cast<float>(params.index_rate);
              options.resample_sr = params.resample_sr;
              options.sid = speaker_id;
              options.f0_method = params.target.f0_method;
              if (session.dml) {
                  options.backend = pipeline::OfflineOptions::Backend::Dml;
                  options.dml = session.dml;
                  options.onnx_dir = session.dml->info().onnx_root;
              }
              pipeline::apply_device_chunk_profile(options);
              if (params.x_pad > 0) options.x_pad = params.x_pad;
              if (params.x_query > 0) options.x_query = params.x_query;
              if (params.x_center > 0) options.x_center = params.x_center;
              if (params.x_max > 0) options.x_max = params.x_max;
              return options;
          }()),
          pipeline_(session.dml
              ? pipeline::OfflinePipeline(session.dml, session.synthesizer->config(), options_,
                                          session.rmvpe.get(), session.fcpe.get())
              : pipeline::OfflinePipeline(*session.hubert, *session.synthesizer, session.rmvpe.get(),
                                          options_, session.fcpe.get())) {}

    ConvertOutcome run(const fs::path& input, const fs::path& output, io::AudioFormat format,
                       int wav_bits, int bitrate, int64_t seed) {
        if (!fs::is_regular_file(input)) fail(400, "输入音频不存在：" + path_text(input));
        auto loaded = core::load_audio(input);
        if (!loaded) fail(400, "读取输入失败：" + loaded.error());
        if (loaded->sample_rate != 16000) {
            auto resampled = core::resample_inference_input(*loaded);
            if (!resampled) fail(400, "输入重采样到 16 kHz 失败：" + resampled.error());
            loaded = std::move(resampled);
        }
        ConvertOutcome outcome;
        outcome.peak_before = loaded->samples.abs().max().item<double>();
        loaded->samples = core::normalize_input_peak(loaded->samples, 0.95);
        if (outcome.peak_before > 0.95) {
            log_line(std::format("输入峰值 {:.4f} > 0.95，已按官方口径归一化", outcome.peak_before));
        }
        if (seed >= 0) torch::manual_seed(static_cast<std::uint64_t>(seed));
        const auto started = Clock::now();
        auto converted = pipeline_.process(loaded->samples);
        outcome.infer_ms = ms_since(started);
        if (!converted) fail(500, "推理失败：" + converted.error());
        const int output_sr = options_.resample_sr >= 16000 ? options_.resample_sr
                                                            : pipeline_.target_sample_rate();
        outcome.sample_rate = output_sr;
        outcome.duration_sec = static_cast<double>(converted->numel()) / output_sr;
        io::AudioWriteOptions write_options;
        write_options.format = format;
        write_options.wav_bits = wav_bits;
        write_options.bitrate_kbps = bitrate;
        const auto parent = output.parent_path();
        if (!parent.empty()) {
            std::error_code error;
            fs::create_directories(parent, error);
        }
        auto saved = io::write_audio_file(output, *converted, output_sr, write_options);
        if (!saved) fail(500, "写输出失败：" + saved.error());
        return outcome;
    }

 private:
    pipeline::OfflineOptions options_;
    pipeline::OfflinePipeline pipeline_;
};

// ============================================================================
// 批量任务
// ============================================================================

struct BatchJob {
    fs::path input;
    fs::path output;
};

io::AudioFormat batch_format_of(const ConvertParams& convert) {
    return convert.format.empty() ? io::AudioFormat::Wav
                                  : *io::parse_audio_format(convert.format);
}

std::vector<BatchJob> collect_batch_jobs(const Params& params, const ConvertParams& convert,
                                         const fs::path& out_dir) {
    const auto format = batch_format_of(convert);
    const std::string extension = "." + std::string(io::audio_format_name(format));
    std::vector<BatchJob> jobs;
    // 形式 1：inputs 数组（显式文件列表）。
    if (const auto* inputs = params.raw().if_contains("inputs"); inputs != nullptr && !inputs->is_null()) {
        if (!inputs->is_array()) fail(400, "inputs 需要字符串数组");
        if (out_dir.empty()) fail(400, "convert_batch 需要 out_dir");
        for (const auto& item : inputs->as_array()) {
            if (!item.is_string()) fail(400, "inputs 需要字符串数组");
            const auto path = utf8_path(std::string(item.as_string().data(), item.as_string().size()));
            if (!fs::is_regular_file(path)) fail(400, "输入音频不存在：" + path_text(path));
            jobs.push_back({path, out_dir / (path.stem().string() + "_rvc" + extension)});
        }
        return jobs;
    }
    const auto input_dir = utf8_path(params.string("input"));
    if (input_dir.empty()) fail(400, "convert_batch 需要 input（目录）或 inputs（文件数组）");
    if (!fs::is_directory(input_dir)) fail(400, "input 目录不存在：" + path_text(input_dir));
    if (out_dir.empty()) fail(400, "convert_batch 需要 out_dir");
    if (fs::exists(out_dir) && !fs::is_directory(out_dir)) {
        fail(400, "out_dir 已存在且不是目录：" + path_text(out_dir));
    }
    const bool recursive = params.boolean("recursive", false);
    std::vector<std::pair<fs::path, fs::path>> files;  // (file, relative_parent)
    std::error_code error;
    if (recursive) {
        for (auto it = fs::recursive_directory_iterator(
                 input_dir, fs::directory_options::skip_permission_denied, error);
             it != fs::recursive_directory_iterator(); it.increment(error)) {
            if (error) break;
            if (!it->is_regular_file(error) || !is_supported_audio_input(it->path())) continue;
            const auto relative = fs::relative(it->path(), input_dir, error);
            files.emplace_back(it->path(), error ? fs::path{} : relative.parent_path());
        }
    } else {
        for (auto it = fs::directory_iterator(
                 input_dir, fs::directory_options::skip_permission_denied, error);
             it != fs::directory_iterator(); it.increment(error)) {
            if (error) break;
            if (it->is_regular_file(error) && is_supported_audio_input(it->path())) {
                files.emplace_back(it->path(), fs::path{});
            }
        }
    }
    if (files.empty()) {
        fail(400, "目录里没有受支持的音频文件（wav/flac/mp3/m4a/aac/wma/mp4）：" +
                      path_text(input_dir));
    }
    std::ranges::sort(files, [](const auto& lhs, const auto& rhs) {
        return lhs.first.generic_string() < rhs.first.generic_string();
    });
    // 命名与 rvc_cli convert 一致：<stem>_rvc.<ext>；同 stem 冲突时 <stem>_<ext>_rvc.<ext>。
    std::map<fs::path, int> name_counts;
    for (const auto& [file, relative_parent] : files) {
        name_counts[relative_parent / (file.stem().string() + "_rvc" + extension)] += 1;
    }
    std::map<fs::path, int> used_names;
    for (const auto& [file, relative_parent] : files) {
        fs::path name = file.stem().string() + "_rvc" + extension;
        if (name_counts[relative_parent / name] > 1) {
            std::string ext = file.extension().string();
            if (!ext.empty() && ext.front() == '.') ext.erase(ext.begin());
            name = file.stem().string() + "_" + ext + "_rvc" + extension;
        }
        auto& used = used_names[relative_parent / name];
        if (used > 0) name = file.stem().string() + "_" + std::to_string(used + 1) + "_rvc" + extension;
        ++used;
        jobs.push_back({file, out_dir / relative_parent / name});
    }
    return jobs;
}

}  // namespace

// ============================================================================
// Service::Impl（在 rvc::api 命名空间里定义，才能定义 Service 的嵌套类）
// ============================================================================

struct CachedModel {
    std::uintmax_t size = 0;
    fs::file_time_type write_time{};
    json::object info;
};

struct Service::Impl {
    ServerOptions options;
#ifdef RVC_API_WITH_TRAIN
    TrainingJobs training_jobs;
#endif
    mutable std::mutex mutex;
    std::unique_ptr<Session> session;
    std::string session_key_text;
    std::map<std::string, CachedModel> models_cache;
    bool exit_requested = false;
    bool restart_requested = false;
    Clock::time_point started = Clock::now();

    explicit Impl(ServerOptions input) : options(std::move(input)) {
        // 空路径 = 由 --rvc-root 推导默认值（官方 RVC 包布局）。
        if (options.rvc_root.empty()) options.rvc_root = fs::path(".");
        if (options.models_dir.empty()) options.models_dir = options.rvc_root / "assets/weights";
        if (options.hubert_dir.empty()) options.hubert_dir = options.rvc_root / "assets/hubert_base";
        if (options.rmvpe_path.empty()) options.rmvpe_path = options.rvc_root / "assets/rmvpe/rmvpe.pt";
        if (options.fcpe_path.empty()) options.fcpe_path = options.rvc_root / "assets/fcpe/fcpe.pt";
        if (options.onnx_dir.empty()) options.onnx_dir = options.rvc_root / "assets/onnx";
        if (options.pymss_models.empty()) {
            options.pymss_models = options.rvc_root / "assets/pymss_weights";
        }
        log_line(std::format("{} {} 启动配置", service_name, service_version));
        log_line(std::format("rvc_root={} models={}", path_text(options.rvc_root),
                             path_text(options.models_dir)));
        log_line(std::format("hubert={} rmvpe={} fcpe={}", path_text(options.hubert_dir),
                             path_text(options.rmvpe_path), path_text(options.fcpe_path)));
        log_line(std::format("默认 device={} fp16={} model={} index={}",
                             options.device.empty() ? "cpu" : options.device,
                             options.precision.empty() ? "auto" : options.precision,
                             options.model.empty() ? "(未设置)" : path_text(options.model),
                             options.index.empty() ? "(自动匹配)" : path_text(options.index)));
        // 启动时校验默认值（与 gsv_api_v2 的 set_*_weights 语义一致：坏默认值直接拒绝启动）。
        const auto device = resolve_device(options.device.empty() ? "cpu" : options.device);
        (void)resolve_precision_plan(options.precision.empty() ? "auto" : options.precision, device);
        if (!options.model.empty()) {
            if (!fs::is_regular_file(options.model)) {
                throw std::invalid_argument("默认模型不存在：" + path_text(options.model));
            }
            const auto summary = summarize_model(options.model);
            log_line(std::format("默认模型：version={} sr={} f0={} speakers={}", summary.version,
                                 summary.sample_rate, summary.f0, summary.speaker_count));
        }
        if (!options.index.empty()) {
            if (!fs::is_regular_file(options.index)) {
                throw std::invalid_argument("默认索引不存在：" + path_text(options.index));
            }
            (void)load_index_file(options.index);
        }
    }

    // ---------------- 端点实现 ----------------
    ApiResponse health() const {
        json::object body;
        body["status"] = "ok";
        body["service"] = jstr(service_name);
        body["version"] = jstr(service_version);
        body["uptime_sec"] = jnum(std::chrono::duration<double>(Clock::now() - started).count());
        return json_response(200, body);
    }

    json::array device_list() const {
        json::array devices;
        json::object cpu;
        cpu["type"] = "cpu";
        cpu["index"] = jint(-1);
        cpu["name"] = "CPU";
        devices.push_back(std::move(cpu));
        int count = 0;
        try {
            count = static_cast<int>(torch::cuda::device_count());
        } catch (const std::exception&) {
            count = 0;
        }
        for (int index = 0; index < count; ++index) {
            const auto info = core::query_cuda_device(index);
            if (!info.available) continue;
            json::object entry;
            entry["type"] = "cuda";
            entry["index"] = jint(index);
            entry["name"] = jstr(info.name);
            entry["sm"] = jnum(info.sm_version());
            entry["memory_gb"] = jnum(info.total_memory_gb);
            devices.push_back(std::move(entry));
        }
        for (int index = 0; ; ++index) {
            const auto name = models::dml::adapter_name(index);
            if (name.empty()) break;
            devices.push_back(json::object{{"type", "dml"}, {"index", index}, {"name", name}});
        }
        return devices;
    }

    ApiResponse info() const {
        json::object body;
        body["service"] = jstr(service_name);
        body["version"] = jstr(service_version);
        body["rvc"] = jstr(rvc::build_summary());
        body["devices"] = device_list();
        const auto device = resolve_device(options.device.empty() ? "cpu" : options.device);
        const auto precision =
            resolve_precision_plan(options.precision.empty() ? "auto" : options.precision, device);
        body["default_device"] = jstr(device.text);
        body["default_fp16"] = jstr(precision.use_fp16 ? "on" : "off");
        body["precision_reason"] = jstr(precision.reason);
        body["models_dir"] = jstr(path_text(options.models_dir));
        body["rvc_root"] = jstr(path_text(options.rvc_root));
        body["hubert_dir"] = jstr(path_text(options.hubert_dir));
        body["rmvpe"] = jstr(path_text(options.rmvpe_path));
        body["fcpe"] = jstr(path_text(options.fcpe_path));
        body["pymss_models"] = jstr(path_text(options.pymss_models));
        body["default_model"] =
            options.model.empty() ? json::value(nullptr) : jstr(path_text(options.model));
        body["default_index"] =
            options.index.empty() ? json::value(nullptr) : jstr(path_text(options.index));
        json::array index_roots;
        if (!options.index_root.empty()) {
            index_roots.push_back(jstr(path_text(options.index_root)));
        } else {
            for (const auto& root : index::default_index_roots(options.rvc_root, options.model)) {
                index_roots.push_back(jstr(path_text(root)));
            }
        }
        body["index_roots"] = std::move(index_roots);
        json::object engine;
        engine["loaded"] = session != nullptr;
        if (session) {
            engine["model"] = jstr(path_text(session->model_path));
            engine["device"] = jstr(session->device);
            if (session->dml) {
                const auto& info = session->dml->info();
                engine["execution_provider"] = info.execution_provider;
                engine["net_g_source"] = info.generated_net_g ? "checkpoint" : "onnx";
            }
            if (session->fcpe) engine["fcpe_execution_provider"] = session->fcpe->uses_directml() ? "dml" : "cpu";
            engine["precision"] = session->fp16 ? "fp16" : "fp32";
            engine["f0_method"] = jstr(session->f0_method);
            engine["sample_rate"] = jint(session->sample_rate);
            engine["speaker_count"] = jint(session->speaker_count);
            engine["index"] = session->index_path.empty() ? json::value(nullptr)
                                                          : jstr(path_text(session->index_path));
        }
        body["engine"] = std::move(engine);
        body["limits"] =
            json::object{{"max_body_bytes", jint(static_cast<int64_t>(options.max_body_bytes))}};
        json::array endpoints{"GET /health", "GET /info", "GET /models", "GET|POST /set_model",
                              "GET|POST /set_index", "GET|POST /unload", "GET|POST /convert",
                              "GET|POST /convert_batch", "GET|POST /merge",
                              "GET|POST /extract-small", "GET|POST /show-info",
                              "GET|POST /change-info", "POST /separate",
                              "GET /control?cmd=exit|restart"};
#ifdef RVC_API_WITH_TRAIN
        for (const auto* endpoint : {"POST /train_preprocess", "POST /train_extract_f0_feature",
                                     "POST /train_start", "POST /train_start_all",
                                     "POST /multispeaker_manifest_submit", "GET /train_status",
                                     "POST /train_cancel"}) {
            endpoints.emplace_back(endpoint);
        }
#endif
        body["endpoints"] = std::move(endpoints);
        return json_response(200, body);
    }

    json::object matching_index_json(const fs::path& model_path) const {
        index::IndexMatchOptions match;
        if (!options.index_root.empty()) match.roots.push_back(options.index_root);
        else match.roots = index::default_index_roots(options.rvc_root, model_path);
        const auto found = index::find_matching_index(path_text(model_path), match);
        json::object index_object;
        index_object["path"] =
            found.path.empty() ? json::value(nullptr) : jstr(path_text(found.path));
        index_object["experiment"] = jstr(found.experiment);
        index_object["standard_match"] = jbool(found.standard_match);
        index_object["exact_model_match"] = jbool(found.exact_model_match);
        index_object["speaker_id"] = found.index_speaker_id.has_value()
                                         ? jint(*found.index_speaker_id)
                                         : json::value(nullptr);
        return index_object;
    }

    ApiResponse models(const Params& params) {
        fs::path directory = options.models_dir;
        if (const auto value = params.optional_string("dir"); value.has_value() && !value->empty()) {
            directory = utf8_path(*value);
        }
        const bool refresh = params.boolean("refresh", false);
        if (!fs::is_directory(directory)) {
            fail(400, "模型目录不存在：" + path_text(directory));
        }
        json::array entries;
        std::vector<fs::path> files;
        std::error_code error;
        for (auto it = fs::directory_iterator(
                 directory, fs::directory_options::skip_permission_denied, error);
             it != fs::directory_iterator(); it.increment(error)) {
            if (error) break;
            if (!it->is_regular_file(error)) continue;
            auto extension = it->path().extension().string();
            std::ranges::transform(extension, extension.begin(), [](unsigned char ch) {
                return static_cast<char>(std::tolower(ch));
            });
            if (extension == ".pth") files.push_back(it->path());
        }
        std::ranges::sort(files);
        for (const auto& file : files) {
            std::error_code stat_error;
            const auto size = fs::file_size(file, stat_error);
            const auto write_time = fs::last_write_time(file, stat_error);
            const auto key = path_text(file);
            auto cached = models_cache.find(key);
            if (!refresh && cached != models_cache.end() && !stat_error &&
                cached->second.size == size && cached->second.write_time == write_time) {
                entries.push_back(cached->second.info);
                continue;
            }
            json::object entry;
            try {
                const auto summary = summarize_model(file);
                entry = summary_json(summary);
                entry["index"] = matching_index_json(file);
            } catch (const std::exception& exception) {
                entry["path"] = jstr(path_text(file));
                entry["name"] = jstr(path_text(file.filename()));
                entry["error"] = jstr(exception.what());
            }
            entry["size"] = jint(static_cast<int64_t>(size));
            models_cache[key] = CachedModel{size, write_time, entry};
            entries.push_back(entry);
        }
        json::array index_roots;
        if (!options.index_root.empty()) {
            index_roots.push_back(jstr(path_text(options.index_root)));
        } else {
            for (const auto& root : index::default_index_roots(options.rvc_root, {})) {
                index_roots.push_back(jstr(path_text(root)));
            }
        }
        return json_response(200,
                             json::object{{"models_dir", jstr(path_text(directory))},
                                          {"index_roots", std::move(index_roots)},
                                          {"count", jint(static_cast<int64_t>(entries.size()))},
                                          {"models", std::move(entries)}});
    }

    ApiResponse set_model(const Params& params) {
        const auto model_text = params.string("model");
        if (model_text.empty()) fail(400, "set_model 需要 model 参数");
        const auto model = utf8_path(model_text);
        if (!fs::is_regular_file(model)) fail(400, "模型不存在：" + path_text(model));
        const auto summary = summarize_model(model);
        bool index_explicit = false;
        fs::path index_path;
        if (params.contains("index")) {
            index_explicit = true;
            const auto index_text = params.string("index");
            if (!index_text.empty()) {
                index_path = index::resolve_added_index_path(utf8_path(index_text));
                if (!fs::is_regular_file(index_path)) {
                    fail(400, "索引不存在：" + path_text(index_path));
                }
                (void)load_index_file(index_path);
            }
        }
        options.model = model;
        // 官方 infer_change_voice 语义：换音色后索引按新模型/说话人重新自动匹配；
        // 只有显式传 index 才固定新索引。
        options.index = index_explicit ? index_path : std::filesystem::path{};
        session.reset();
        session_key_text.clear();
        log_line(std::format("默认模型切换为：{}（index={}）", path_text(model),
                             options.index.empty() ? "自动匹配" : path_text(options.index)));
        json::object body;
        body["message"] = "success";
        body["model"] = jstr(path_text(model));
        body["index"] = options.index.empty() ? json::value(nullptr) : jstr(path_text(options.index));
        body["summary"] = summary_json(summary);
        return json_response(200, body);
    }

    ApiResponse set_index(const Params& params) {
        if (!params.contains("index")) fail(400, "set_index 需要 index 参数（空字符串 = 自动匹配）");
        const auto index_text = params.string("index");
        if (index_text.empty()) {
            options.index.clear();
            if (session) {
                session->index_handle.reset();
                session->index_path.clear();
            }
            log_line("默认索引清空：恢复按模型/说话人自动匹配");
            return json_response(
                200, json::object{{"message", "success"}, {"index", json::value(nullptr)}});
        }
        const auto index_path = index::resolve_added_index_path(utf8_path(index_text));
        if (!fs::is_regular_file(index_path)) fail(400, "索引不存在：" + path_text(index_path));
        const auto loaded = load_index_file(index_path);
        options.index = index_path;
        if (session) session->index_path.clear();  // 下次转换按新默认索引重新加载
        log_line(std::format("默认索引切换为：{}（d={} ntotal={} nlist={} nprobe={}）",
                             path_text(index_path), loaded->dimension(), loaded->count(),
                             loaded->nlist(), loaded->nprobe()));
        return json_response(200, json::object{{"message", "success"},
                                               {"index", jstr(path_text(index_path))},
                                               {"dimension", jint(loaded->dimension())},
                                               {"count", jint(loaded->count())},
                                               {"nlist", jint(loaded->nlist())},
                                               {"nprobe", jint(loaded->nprobe())}});
    }

    ApiResponse unload() {
        session.reset();
        session_key_text.clear();
        models_cache.clear();
        log_line("已卸载引擎会话（官方 infer_clean 语义：释放模型/索引显存）");
        return json_response(200, json::object{{"message", "success"}, {"unloaded", jbool(true)}});
    }

    void ensure_session(const EngineTarget& target) {
        const auto key = session_key(target);
        if (session && key == session_key_text) return;
        session = load_session(target);
        session_key_text = key;
    }

    void ensure_index(const ConvertParams& params, int64_t speaker_id) {
        const auto resolved = resolve_index_path(params.target, *session, speaker_id,
                                                 params.index_rate, params.explicit_index,
                                                 params.index_root, options);
        if (session->index_path == resolved) return;
        if (resolved.empty()) {
            session->index_handle.reset();
            session->index_path.clear();
            return;
        }
        session->index_handle = load_index_file(resolved);
        session->index_path = resolved;
        log_line(std::format("索引加载：{}（d={} ntotal={} nlist={} nprobe={}）",
                             path_text(resolved), session->index_handle->dimension(),
                             session->index_handle->count(), session->index_handle->nlist(),
                             session->index_handle->nprobe()));
    }

    /// 校验参数、加载/复用引擎与索引，返回说话人 ID。
    int64_t prepare_convert(const ConvertParams& params) {
        ensure_session(params.target);
        const auto speaker_id = resolve_speaker(*session, params);
        ensure_index(params, speaker_id);
        return speaker_id;
    }

    ApiResponse convert(const Params& params, const std::optional<fs::path>& uploaded_file) {
        std::lock_guard lock(mutex);
        const auto convert_params = parse_convert_params(params, options);
        const fs::path input =
            uploaded_file.has_value() ? *uploaded_file : utf8_path(params.string("input"));
        if (input.empty()) fail(400, "convert 需要 input（本地路径）或 multipart 文件上传");
        if (!uploaded_file.has_value() && !fs::is_regular_file(input)) {
            fail(400, "输入音频不存在：" + path_text(input));
        }
        const auto output = utf8_path(params.string("output"));
        const auto speaker_id = prepare_convert(convert_params);
        auto& active = *session;
        io::AudioFormat format = io::AudioFormat::Wav;
        if (!convert_params.format.empty()) {
            format = *io::parse_audio_format(convert_params.format);
        }
        if (output.empty()) {
            const auto extension = std::string(".") + std::string(io::audio_format_name(format));
            TempFile temporary(make_temp_path(extension));
            Converter converter(active, convert_params, speaker_id);
            const auto outcome = converter.run(input, temporary.path(), format,
                                               convert_params.wav_bits, convert_params.bitrate,
                                               convert_params.seed);
            ApiResponse response;
            response.status = 200;
            response.content_type = std::string(format_content_type(format));
            response.body = read_binary_file(temporary.path());
            response.headers.emplace_back("X-RVC-Sample-Rate", std::to_string(outcome.sample_rate));
            response.headers.emplace_back("X-RVC-Duration",
                                          std::format("{:.3f}", outcome.duration_sec));
            response.headers.emplace_back("X-RVC-Dtype", active.fp16 ? "fp16" : "fp32");
            response.headers.emplace_back("X-RVC-Speaker-Id", std::to_string(speaker_id));
            log_line(std::format("convert 成功（内存返回）：{} {} {:.2f}s @ {} Hz {}ms",
                                 path_text(input), io::audio_format_name(format),
                                 outcome.duration_sec, outcome.sample_rate,
                                 static_cast<int>(outcome.infer_ms)));
            return response;
        }
        // 保存路径模式：format 为空时按输出扩展名推断。
        if (convert_params.format.empty()) {
            const auto extension = output.extension().string();
            if (extension.size() > 1 && extension.front() == '.') {
                if (const auto parsed = io::parse_audio_format(extension.substr(1)); parsed) {
                    format = *parsed;
                }
            }
        }
        Converter converter(active, convert_params, speaker_id);
        const auto outcome = converter.run(input, output, format, convert_params.wav_bits,
                                           convert_params.bitrate, convert_params.seed);
        json::object body;
        body["message"] = "success";
        body["output"] = jstr(path_text(output));
        body["format"] = jstr(io::audio_format_name(format));
        body["sample_rate"] = jint(outcome.sample_rate);
        body["duration_sec"] = jnum(outcome.duration_sec);
        body["infer_ms"] = jnum(outcome.infer_ms);
        body["rtf"] = jnum(outcome.infer_ms / 1000.0 / std::max(outcome.duration_sec, 1e-6));
        body["model"] = jstr(path_text(active.model_path));
        body["index"] = active.index_path.empty() ? json::value(nullptr)
                                                  : jstr(path_text(active.index_path));
        body["device"] = jstr(active.device);
        body["fp16"] = jbool(active.fp16);
        body["speaker_id"] = jint(speaker_id);
        body["seed"] = jint(convert_params.seed);
        log_line(std::format("convert 成功：{} -> {}（{:.2f}s @ {} Hz，{}ms）", path_text(input),
                             path_text(output), outcome.duration_sec, outcome.sample_rate,
                             static_cast<int>(outcome.infer_ms)));
        return json_response(200, body);
    }

    ApiResponse convert_batch(const Params& params) {
        std::lock_guard lock(mutex);
        const auto convert_params = parse_convert_params(params, options);
        const auto out_dir = utf8_path(params.string("out_dir", params.string("output")));
        auto jobs = collect_batch_jobs(params, convert_params, out_dir);
        const bool overwrite = params.boolean("overwrite", false);
        const auto speaker_id = prepare_convert(convert_params);
        auto& active = *session;
        const auto batch_format = batch_format_of(convert_params);
        std::error_code directory_error;
        fs::create_directories(out_dir, directory_error);

        int success = 0;
        int skipped = 0;
        int failed = 0;
        json::array results;
        for (std::size_t index = 0; index < jobs.size(); ++index) {
            const auto& job = jobs[index];
            json::object entry;
            entry["input"] = jstr(path_text(job.input));
            entry["output"] = jstr(path_text(job.output));
            if (fs::exists(job.output) && !overwrite) {
                ++skipped;
                entry["status"] = "skipped";
                entry["message"] = "输出已存在（overwrite=true 覆盖）";
                results.push_back(std::move(entry));
                continue;
            }
            try {
                Converter converter(active, convert_params, speaker_id);
                const auto outcome = converter.run(job.input, job.output, batch_format,
                                                   convert_params.wav_bits, convert_params.bitrate,
                                                   convert_params.seed);
                ++success;
                entry["status"] = "ok";
                entry["sample_rate"] = jint(outcome.sample_rate);
                entry["duration_sec"] = jnum(outcome.duration_sec);
                entry["infer_ms"] = jnum(outcome.infer_ms);
            } catch (const std::exception& exception) {
                ++failed;
                entry["status"] = "failed";
                entry["message"] = jstr(exception.what());
            }
            results.push_back(std::move(entry));
            log_line(std::format("convert_batch {}/{}：{} -> {}", index + 1, jobs.size(),
                                 path_text(job.input), path_text(job.output)));
        }
        json::object body;
        body["message"] = failed == 0 ? "success" : "partial_failure";
        body["total"] = jint(static_cast<int64_t>(jobs.size()));
        body["success"] = jint(success);
        body["skipped"] = jint(skipped);
        body["failed"] = jint(failed);
        body["out_dir"] = jstr(path_text(out_dir));
        body["format"] = jstr(io::audio_format_name(batch_format));
        body["model"] = jstr(path_text(active.model_path));
        body["index"] = active.index_path.empty() ? json::value(nullptr)
                                                  : jstr(path_text(active.index_path));
        body["speaker_id"] = jint(speaker_id);
        body["results"] = std::move(results);
        log_line(std::format("convert_batch 完成：共 {}，成功 {}，跳过 {}，失败 {}", jobs.size(),
                             success, skipped, failed));
        return json_response(200, body);
    }

    // ---------------- 模型工具端点 ----------------

    std::string first_string(const Params& params, std::initializer_list<std::string_view> keys,
                             std::string fallback = {}) const {
        for (const auto key : keys) {
            if (params.contains(key)) return params.string(key);
        }
        return fallback;
    }

    fs::path output_path_from(const Params& params) const {
        auto output = utf8_path(first_string(params, {"out", "output", "name_to_save", "save_name"}));
        if (output.empty()) fail(400, "缺少输出路径（out 或 name_to_save）");
        if (!output.has_extension()) output += ".pth";
        if (output.is_relative()) output = options.models_dir / output;
        return output;
    }

    json::object checkpoint_stats_json(const fs::path& path) const {
        auto weights = io::load_model_weights(path);
        if (!weights) fail(500, "读取产物失败：" + weights.error());
        int64_t half = 0;
        int64_t fp32 = 0;
        int64_t enc_q = 0;
        for (const auto& [name, tensor] : weights->weight) {
            if (name.rfind("enc_q", 0) == 0) ++enc_q;
            if (tensor.scalar_type() == torch::kHalf) ++half;
            else if (tensor.scalar_type() == torch::kFloat32) ++fp32;
        }
        json::object object;
        object["weight_tensors"] = jint(static_cast<int64_t>(weights->weight.size()));
        object["half_tensors"] = jint(half);
        object["fp32_tensors"] = jint(fp32);
        object["enc_q_tensors"] = jint(enc_q);
        object["config_items"] = jint(static_cast<int64_t>(weights->config.size()));
        object["sr"] = weights->sr.has_value() ? jint(*weights->sr) : json::value(nullptr);
        object["f0"] = weights->f0.has_value() ? jint(*weights->f0) : json::value(nullptr);
        object["version"] = weights->version.has_value() ? jstr(*weights->version)
                                                         : json::value(nullptr);
        object["info"] = weights->info.has_value() ? jstr(*weights->info) : json::value(nullptr);
        return object;
    }

    ApiResponse merge(const Params& params) const {
        const auto model_a_text = first_string(params, {"model_a", "ckpt_a", "path1", "model"});
        const auto model_b_text = first_string(params, {"model_b", "ckpt_b", "path2"});
        if (model_a_text.empty() || model_b_text.empty()) {
            fail(400, "merge 需要 model_a 与 model_b（别名 ckpt_a/ckpt_b）");
        }
        const auto model_a = utf8_path(model_a_text);
        const auto model_b = utf8_path(model_b_text);
        if (!fs::is_regular_file(model_a)) fail(400, "模型 A 不存在：" + path_text(model_a));
        if (!fs::is_regular_file(model_b)) fail(400, "模型 B 不存在：" + path_text(model_b));
        io::MergeOptions merge_options;
        merge_options.alpha = params.number("alpha", params.number("alpha_a", 0.5));
        if (!(merge_options.alpha >= 0.0 && merge_options.alpha <= 1.0)) {
            fail(400, "alpha 必须在 0..1 之间");
        }
        if (const auto version = params.optional_string("version"); version.has_value() && !version->empty()) {
            const auto parsed = parse_version_text(*version);
            if (!parsed) fail(400, "version 只支持 v1 / v2");
            merge_options.version = *parsed;
        }
        if (const auto sr = params.optional_string("sr"); sr.has_value() && !sr->empty()) {
            const auto parsed = parse_sample_rate_text(*sr);
            if (!parsed) fail(400, "无法解析 sr：" + *sr);
            merge_options.sr = *parsed;
        }
        if (const auto f0 = params.optional_string("f0"); f0.has_value() && !f0->empty()) {
            if (*f0 != "0" && *f0 != "1") fail(400, "f0 只支持 0 / 1");
            merge_options.f0 = *f0 == "1" ? 1 : 0;
        }
        merge_options.info = params.string("info");
        merge_options.force = params.boolean("force", false);
        const auto output = output_path_from(params);
        if (fs::exists(output) && !merge_options.force) {
            fail(400, "输出已存在（用 force=true 覆盖）：" + path_text(output));
        }
        auto merged = io::merge_models(model_a, model_b, output, merge_options);
        if (!merged) fail(400, "模型融合失败：" + merged.error());
        json::object body;
        body["message"] = "success";
        body["output"] = jstr(path_text(output));
        body["alpha"] = jnum(merge_options.alpha);
        body["summary"] = checkpoint_stats_json(output);
        log_line(std::format("merge 完成：{} + {}（alpha={}）-> {}", path_text(model_a),
                             path_text(model_b), merge_options.alpha, path_text(output)));
        return json_response(200, body);
    }

    ApiResponse extract_small(const Params& params) const {
        const auto model_text = first_string(params, {"model", "ckpt_path", "path"});
        if (model_text.empty()) fail(400, "extract-small 需要 model 参数");
        const auto model = utf8_path(model_text);
        if (!fs::is_regular_file(model)) fail(400, "模型不存在：" + path_text(model));
        io::ExtractOptions extract_options;
        if (const auto version = params.optional_string("version"); version.has_value() && !version->empty()) {
            const auto parsed = parse_version_text(*version);
            if (!parsed) fail(400, "version 只支持 v1 / v2");
            extract_options.version = *parsed;
        }
        if (const auto sr = params.optional_string("sr"); sr.has_value() && !sr->empty()) {
            const auto parsed = parse_sample_rate_text(*sr);
            if (!parsed) fail(400, "无法解析 sr：" + *sr);
            extract_options.sr = *parsed;
        }
        if (const auto f0 = params.optional_string("f0"); f0.has_value() && !f0->empty()) {
            if (*f0 != "0" && *f0 != "1") fail(400, "f0 只支持 0 / 1");
            extract_options.f0 = *f0 == "1" ? 1 : 0;
        }
        if (const auto info = params.optional_string("info"); info.has_value() && !info->empty()) {
            extract_options.info = *info;
        }
        extract_options.half = !params.boolean("no_half", false) && params.boolean("half", true);
        extract_options.force = params.boolean("force", false);
        const auto output = output_path_from(params);
        if (fs::exists(output) && !extract_options.force) {
            fail(400, "输出已存在（用 force=true 覆盖）：" + path_text(output));
        }
        auto extracted = io::extract_small_model(model, output, extract_options);
        if (!extracted) fail(400, "提取小模型失败：" + extracted.error());
        json::object body;
        body["message"] = "success";
        body["output"] = jstr(path_text(output));
        body["summary"] = checkpoint_stats_json(output);
        log_line(std::format("extract-small 完成：{} -> {}", path_text(model), path_text(output)));
        return json_response(200, body);
    }

    ApiResponse show_info(const Params& params) const {
        const auto model_text = first_string(params, {"model", "ckpt_path", "path"});
        if (model_text.empty()) fail(400, "show-info 需要 model 参数");
        const auto model = utf8_path(model_text);
        if (!fs::is_regular_file(model)) fail(400, "模型不存在：" + path_text(model));
        auto text = io::show_model_info(model);
        if (!text) fail(400, "读取模型信息失败：" + text.error());
        const auto summary = summarize_model(model);
        json::object body;
        body["message"] = "success";
        body["model"] = jstr(path_text(model));
        body["text"] = jstr(*text);
        body["info"] = summary.info.has_value() ? jstr(*summary.info) : json::value(nullptr);
        body["sr"] = jint(summary.sample_rate);
        body["f0"] = jint(summary.f0);
        body["version"] = jstr(summary.version);
        body["speaker_count"] = jint(summary.speaker_count);
        json::array speakers;
        for (const auto& speaker : summary.declared_speakers) {
            speakers.push_back(speaker_json(speaker));
        }
        body["speaker_info"] = std::move(speakers);
        return json_response(200, body);
    }

    ApiResponse change_info(const Params& params) const {
        const auto model_text = first_string(params, {"model", "ckpt_path", "path"});
        if (model_text.empty()) fail(400, "change-info 需要 model 参数");
        const auto model = utf8_path(model_text);
        if (!fs::is_regular_file(model)) fail(400, "模型不存在：" + path_text(model));
        if (!params.contains("info")) fail(400, "change-info 需要 info 参数");
        const auto info = params.string("info");
        bool force = params.boolean("force", false);
        auto output = utf8_path(first_string(params, {"out", "output"}));
        if (output.empty()) {
            auto name = utf8_path(first_string(params, {"name_to_save", "save_name", "name"}));
            if (name.has_parent_path() || name == "." || name == "..") fail(400, "需要权重文件名");
            output = options.models_dir / (name.empty() ? model.filename() : name);
            force = true;
        } else if (output.is_relative()) {
            output = options.models_dir / output;
        }
        auto changed = io::change_model_info(model, output, info, force);
        if (!changed) fail(400, "修改模型信息失败：" + changed.error());
        json::object body;
        body["message"] = "success";
        body["output"] = jstr(path_text(output));
        body["info"] = jstr(info);
        log_line(std::format("change-info 完成：{} -> {}", path_text(model), path_text(output)));
        return json_response(200, body);
    }

    // ---------------- PyMSS 分离 ----------------

    ApiResponse separate(const Params& params) const {
        std::lock_guard lock(mutex);
        pipeline::SeparationRequest request;
        request.preset_id = params.string("preset", params.string("preset_id"));
        request.input = utf8_path(params.string("input"));
        request.output = utf8_path(params.string("out_dir"));
        request.primary = utf8_path(params.string("primary", params.string("vocal_out")));
        request.secondary = utf8_path(params.string("secondary", params.string("instrument_out")));
        request.models = options.pymss_models;
        if (const auto value = params.optional_string("models_dir"); value.has_value() && !value->empty()) {
            request.models = utf8_path(*value);
        }
        request.device = params.string("device", options.device.empty() ? "cpu" : options.device);
        if (const auto value = params.optional_string("format"); value.has_value() && !value->empty()) {
            const auto parsed = io::parse_audio_format(*value);
            if (!parsed) fail(400, "format 只支持 wav / flac / mp3 / m4a");
            request.format = *parsed;
        } else {
            request.format = io::AudioFormat::Flac;  // 官方 WebUI 默认 flac
        }
        const auto number = [&](const char* key, int fallback) {
            const auto value = params.integer(key, fallback);
            if (!std::in_range<int>(value)) fail(400, std::format("{} 超出范围", key));
            return static_cast<int>(value);
        };
        request.bitrate = number("bitrate", 320);
        request.overlap = number("overlap_size", -1);
        request.batch = number("batch_size", 0);
        if (request.preset_id.empty()) {
            fail(400, "separate 需要 preset（5 个官方预设之一）");
        }
        const auto presets = pipeline::separation_presets();
        const auto found =
            std::ranges::find(presets, request.preset_id, &pipeline::SeparationPreset::id);
        if (found == presets.end()) {
            std::string available;
            for (const auto& preset : presets) {
                available += (available.empty() ? "" : ", ") + std::string(preset.id);
            }
            fail(400, std::format("未知 PyMSS 预设 {}，可用：{}", request.preset_id, available));
        }
        if (request.input.empty()) fail(400, "separate 需要 input（文件或目录）");
        if (!fs::exists(request.input)) fail(400, "输入路径不存在：" + path_text(request.input));
        if (request.primary.empty() && request.secondary.empty() && request.output.empty()) {
            fail(400, "separate 需要 out_dir 或 primary/secondary 输出目录");
        }
        log_line(std::format("separate：preset={} input={} models={} device={} format={}",
                             request.preset_id, path_text(request.input), path_text(request.models),
                             request.device, io::audio_format_name(request.format)));
        pipeline::SeparationResult result;
        try {
            result = pipeline::separate_audio(request, {}, [](const pipeline::SeparationProgress& event) {
                if (!event.message.empty()) {
                    log_line(std::format("separate {}: {}", event.error ? "错误" : "进度",
                                         event.message));
                }
            });
        } catch (const std::invalid_argument& error) {
            fail(400, error.what());
        }
        json::object body;
        body["message"] = result.failed == 0 ? "success" : "partial_failure";
        body["preset"] = jstr(request.preset_id);
        body["input"] = jstr(path_text(request.input));
        body["primary"] = jstr(path_text(request.primary.empty() ? request.output : request.primary));
        body["secondary"] =
            jstr(path_text(request.secondary.empty() ? request.output : request.secondary));
        body["format"] = jstr(io::audio_format_name(request.format));
        body["device"] = jstr(request.device);
        body["total"] = jint(static_cast<int64_t>(result.total));
        body["completed"] = jint(static_cast<int64_t>(result.completed));
        body["failed"] = jint(static_cast<int64_t>(result.failed));
        body["cancelled"] = jbool(result.cancelled);
        log_line(std::format("separate 完成：共 {}，成功 {}，失败 {}", result.total, result.completed,
                             result.failed));
        return json_response(200, body);
    }

    // ---------------- 控制 ----------------

    ApiResponse control(const Params& params) {
        std::lock_guard lock(mutex);
        std::string command = params.string("cmd");
        if (command.empty()) command = params.string("command");
        if (command != "exit" && command != "restart") {
            fail(400, "control 只支持 cmd=exit 或 cmd=restart");
        }
        restart_requested = command == "restart";
        exit_requested = command == "exit";
        log_line(std::format("收到 /control {}：处理完当前请求后{}", command,
                             command == "restart" ? "用原命令行重启" : "退出"));
        return json_response(200, json::object{{"message", "success"}, {"command", jstr(command)}});
    }

    ApiResponse dispatch(std::string_view method, std::string_view route,
                         const json::object& params_object,
                         const std::optional<fs::path>& uploaded_file) {
        const Params params(params_object);
        ApiResponse response;
        if (route == "/health") response = health();
        else if (route == "/info") response = info();
        else if (route == "/models") response = models(params);
        else if (route == "/set_model") response = set_model(params);
        else if (route == "/set_index") response = set_index(params);
        else if (route == "/unload") response = unload();
        else if (route == "/convert") response = convert(params, uploaded_file);
        else if (route == "/convert_batch") response = convert_batch(params);
        else if (route == "/merge") response = merge(params);
        else if (route == "/extract-small" || route == "/extract_small") response = extract_small(params);
        else if (route == "/show-info" || route == "/show_info") response = show_info(params);
        else if (route == "/change-info" || route == "/change_info") response = change_info(params);
        else if (route == "/separate") response = separate(params);
        else if (route == "/train_preprocess" || route == "/train_extract_f0_feature" ||
                 route == "/train_start" || route == "/train_start_all" ||
                 route == "/multispeaker_manifest_submit" ||
                 route == "/train_status" || route == "/train_cancel") {
#ifdef RVC_API_WITH_TRAIN
            response = training_jobs.handle(route, params, options);
#else
            fail(501, "当前构建未启用 RVC 训练");
#endif
        }
        else if (route == "/control") response = control(params);
        else fail(404, "未知端点：" + std::string(route));
        return response;
    }
};


// ============================================================================
// Service 外观（转发到 Impl；互斥由 Impl 内各端点自己加锁）
// ============================================================================

Service::Service(ServerOptions options) : impl_(std::make_unique<Impl>(std::move(options))) {}

Service::~Service() = default;

ApiResponse Service::handle(std::string_view method, std::string_view route,
                            const json::object& params,
                            const std::optional<fs::path>& uploaded_file) {
    const auto started = Clock::now();
    ApiResponse response = impl_->dispatch(method, route, params, uploaded_file);
    log_line(std::format("{} {} -> {}（{:.0f} ms）", method, route, response.status,
                         ms_since(started)));
    return response;
}

bool Service::exit_requested() const noexcept { return impl_->exit_requested; }

bool Service::restart_requested() const noexcept { return impl_->restart_requested; }

const ServerOptions& Service::options() const noexcept { return impl_->options; }

}  // namespace rvc::api
