#include "cli/pymss_parameters.hpp"
#include "cli/pymss_workflow.hpp"
#include "cli/pymss_audio.hpp"
#include "rvc/models/separation_model.hpp"
#include "rvc/core/audio.hpp"
#include "rvc/core/precision.hpp"
#include "rvc/core/utf8_path.hpp"
#include "rvc/io/audio_encoder.hpp"
#include "rvc/models/dml/roformer.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <print>
#include <regex>
#include <set>
#include <stdexcept>

#ifdef RVC_HAVE_WORKFLOW_YAML
#include <yaml-cpp/yaml.h>
namespace {
namespace fs = std::filesystem;
using rvc::core::Audio;
using rvc::core::utf8_path;
using rvc::models::RoformerOptions;

std::string lower(std::string value) {
    for (auto& c : value) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return value;
}

std::string field(const YAML::Node& map, const char* key, std::string fallback = {}) {
    if (!map.IsMap()) return fallback;
    const auto node = map[key];
    return node && !node.IsNull() ? node.as<std::string>() : fallback;
}

struct Arguments {
    fs::path config, catalog, models, input, output;
    std::string device, format;
    PymssDownloadOptions remote;
    bool flat = false, force = false, check = false, require = false, download = false, debug = false;
    int wav_bits = 32, flac_bits = 16, mp3 = 320, m4a = 512;
    rvc::io::M4aOptions m4a_options;
};

int rate(std::string value) {
    if (value.ends_with('k')) value.pop_back();
    size_t used = 0;
    const auto n = std::stoi(value, &used);
    if (used != value.size() || n < 32 || n > 1024) throw std::invalid_argument("无效码率");
    return n;
}

Arguments parse(std::span<const std::string> args) {
    Arguments a;
    a.output = args.front() == "init" ? "workflow.yaml" : "results";
    for (size_t i = 1; i < args.size(); ++i) {
        const auto& k = args[i];
        if (k == "--force") { a.force = true; continue; }
        if (k == "--download") { a.download = true; continue; }
        if (k == "--debug" && args.front() == "run") { a.debug = true; continue; }
        if (k == "--check-models") { a.check = true; continue; }
        if (k == "--require-files") { a.require = true; continue; }
        if (++i == args.size()) throw std::invalid_argument("缺少参数值 " + k);
        const auto& v = args[i];
        if (k == "-c" || k == "--config") a.config = utf8_path(v);
        else if (k == "-o" || k == "--output") a.output = utf8_path(v);
        else if (k == "-i" || k == "--input") a.input = utf8_path(v);
        else if (k == "--catalog") a.catalog = utf8_path(v);
        else if (k == "--model-dir") a.models = utf8_path(v);
        else if (k == "--source") a.remote.source = v;
        else if (k == "--endpoint") a.remote.endpoint = v;
        else if (k == "--index") a.remote.index = utf8_path(v);
        else if (k == "--device") a.device = v;
        else if (k == "--format") a.format = lower(v);
        else if (k == "--output-layout" && (v == "folders" || v == "flat")) a.flat = v == "flat";
        else if (k == "--mp3-bit-rate") a.mp3 = rate(v);
        else if (k == "--m4a-bit-rate") a.m4a = rate(v);
        else if (k == "--m4a-codec") a.m4a_options.codec = v;
        else if (k == "--m4a-aac-at-quality") a.m4a_options.aac_at_quality = pymss_aac_at_quality(v);
        else if (k == "--wav-bit-depth" && v == "FLOAT") a.wav_bits = 32;
        else if (k == "--wav-bit-depth" && v == "PCM_16") a.wav_bits = 16;
        else if (k == "--wav-bit-depth" && v == "PCM_24") a.wav_bits = 24;
        else if (k == "--flac-bit-depth" && v == "PCM_16") a.flac_bits = 16;
        else if (k == "--flac-bit-depth" && v == "PCM_24") a.flac_bits = 24;
        else throw std::invalid_argument("无效的 workflow 参数 " + k + " " + v);
    }
    return a;
}

struct Step {
    std::string id, input, format, device;
    PymssModelFiles model;
    RoformerOptions inference;
    std::set<std::string> stems;
    std::map<std::string, std::vector<fs::path>> saves;
};

void read_inference(Step& step, const YAML::Node& settings, bool run) {
    if (!settings || settings.IsNull()) return;
    if (!settings.IsMap()) throw std::invalid_argument("inference_params 需要映射");
    for (const auto& entry : settings) {
        const auto key = entry.first.as<std::string>();
        if (entry.second.IsScalar() && pymss_mps_parameter(key, entry.second.Scalar())) continue;
        if (key == "overlap_size") step.inference.overlap_samples = entry.second.as<int>();
        else if (key == "batch_size") step.inference.batch_size = entry.second.as<int>();
        else if (key == "stem_batch_size") step.inference.stem_batch_size = entry.second.as<int>();
        else if (key == "mask_mode") step.inference.mask_mode = entry.second.as<std::string>();
        else if (key == "cuda_attention_backend") step.inference.cuda_attention_backend = entry.second.as<std::string>();
        else if (key == "model_dtype") step.inference.model_dtype = entry.second.as<std::string>();
        else if (key == "chunk_size") step.inference.chunk_samples = entry.second.as<int>();
        else if (key == "normalize") step.inference.normalize_outputs = entry.second.as<bool>();
        else if (key == "standardize") step.inference.standardize = entry.second.as<bool>();
        else if (key == "split") step.inference.legacy.split = entry.second.as<bool>();
        else if (key == "shifts") step.inference.legacy.shifts = entry.second.as<int>();
        else if (key == "overlap") step.inference.legacy.overlap = rvc::models::parse_demix_overlap(entry.second.as<std::string>());
        else if ((!entry.second.IsScalar() || !step.inference.vr.set(key,entry.second.Scalar(),step.inference.tta)) && run)
            throw std::invalid_argument("尚未支持的工作流推理参数 " + key);
    }
}

std::vector<Step> read_steps(const Arguments& a, bool run) {
    std::ifstream file(a.config, std::ios::binary);
    if (!file) throw std::invalid_argument("无法打开 workflow 配置文件");
    const YAML::Node document = YAML::Load(file);
    if (!document.IsMap() || document["version"].as<int>(0) != 1)
        throw std::invalid_argument("workflow 需要 version: 1");
    const auto defs = document["defaults"], rows = document["steps"];
    if ((defs && !defs.IsNull() && !defs.IsMap()) || !rows.IsSequence() || !rows.size())
        throw std::invalid_argument("defaults 应为映射，steps 应为非空列表");
    const YAML::Node defaults = defs && defs.IsMap() ? defs : YAML::Node(YAML::NodeType::Map);
    std::map<std::string, std::set<std::string>> produced;
    std::vector<Step> steps;
    static const std::regex identifier("[A-Za-z_][A-Za-z0-9_-]*");
    for (const auto& row : rows) {
        Step s;
        s.inference.pymss_config=true;
        s.id = field(row, "id");
        if (!std::regex_match(s.id, identifier) || produced.contains(s.id))
            throw std::invalid_argument("无效或重复的步骤 ID " + s.id);
        s.input = field(row, "input", "input");
        if (s.input != "input") {
            const auto dot = s.input.find('.');
            const auto previous = produced.find(s.input.substr(0, dot));
            if (dot == s.input.npos || dot + 1 == s.input.size() || previous == produced.end())
                throw std::invalid_argument("找不到前置步骤 " + s.input);
            auto stem = lower(s.input.substr(dot + 1));
            if (!previous->second.empty() && !previous->second.contains(stem))
                throw std::invalid_argument("前置步骤未选择音轨 " + s.input);
            s.input = previous->first + "." + stem;
        }
        const auto selection = row["stems"];
        if (selection && !selection.IsNull()) {
            if (selection.IsScalar()) s.stems.insert(lower(selection.as<std::string>()));
            else for (const auto& stem : selection.as<std::vector<std::string>>()) s.stems.insert(lower(stem));
            if (s.stems.empty() || s.stems.contains("")) throw std::invalid_argument("stems 不能为空");
        }
        const auto save = row["save"];
        if (save && !save.IsNull() && !save.IsMap()) throw std::invalid_argument("save 需要映射");
        for (const auto& entry : save) {
            const auto stem = lower(entry.first.as<std::string>());
            if (!s.stems.empty() && !s.stems.contains(stem)) throw std::invalid_argument("save 未选择 " + stem);
            auto& paths = s.saves[stem];
            const auto& value = entry.second;
            if (value.IsNull()) continue;
            std::vector<std::string> dirs;
            if (value.IsSequence()) dirs = value.as<std::vector<std::string>>();
            else {
                auto name = value.as<std::string>();
                if (value.Tag() != "!" && lower(name) == "false") continue;
                if (value.Tag() != "!" && lower(name) == "true") name = s.id;
                dirs.push_back(name);
            }
            for (const auto& dir : dirs) {
                if (dir.empty()) continue;
                auto path = utf8_path(dir);
                if (path.has_root_path() || std::ranges::find(path, fs::path("..")) != path.end())
                    throw std::invalid_argument("save 路径须在输出目录内");
                paths.push_back(std::move(path));
            }
        }
        if (s.stems.empty()) for (const auto& [stem, dirs] : s.saves) s.stems.insert(stem);
        produced.emplace(s.id, s.stems);
        const auto name = field(row, "model");
        auto explicit_path = utf8_path(field(row, "model_path"));
        if (name.empty() == explicit_path.empty()) throw std::invalid_argument("需要 model 或 model_path 其中之一");
        if (!explicit_path.empty()) {
            s.model = {explicit_path, utf8_path(field(row, "config_path")), field(row, "model_type")};
            if (s.model.architecture.empty()) throw std::invalid_argument("model_path 需要 model_type");
            s.model.cached = fs::is_regular_file(explicit_path) &&
                (s.model.config.empty() || fs::is_regular_file(s.model.config));
        } else if (run || a.check || a.require) {
            const auto dir = utf8_path(field(row, "model_dir"));
            s.model = resolve_workflow_model(name, a.catalog, dir.empty() ?
                (a.models.empty() ? utf8_path(field(defaults,"model_dir")) : a.models) : dir,
                run && a.download ? &a.remote : nullptr);
        }
        if ((run || a.require) && !s.model.cached) throw std::invalid_argument("步骤缺少权重或配置 " + s.id);
        const auto filename = s.model.weights.filename().u8string();
        if (run && !(s.model.architecture == "demucs" && !explicit_path.empty()) &&
            !rvc::models::supports_separation_architecture(s.model.architecture,
                std::string(filename.begin(), filename.end())))
            throw std::invalid_argument("步骤的架构尚未接入原生推理 " + s.model.architecture);
        s.format = lower(field(row, "output_format", a.format.empty() ? field(defaults,"output_format","wav") : a.format));
        if (!rvc::io::parse_audio_format(s.format)) throw std::invalid_argument("无效输出格式 " + s.format);
        s.device = field(row, "device", a.device.empty() ? field(defaults,"device","auto") : a.device);
        if (run && s.device == "auto") {
            auto index = rvc::core::select_cuda_inference_device();
            s.device = index ? "cuda:" + std::to_string(*index) : "cpu";
        }
        s.inference.tta = row["use_tta"].as<bool>(defaults["use_tta"].as<bool>(false));
        read_inference(s, defaults["inference_params"], run);
        read_inference(s, row["inference_params"], run);
        steps.push_back(std::move(s));
    }
    return steps;
}

torch::Tensor stereo_at(const Audio& audio, int rate) {
    auto channels = audio.samples.unbind(0);
    if (channels.empty() || channels.size() > 2) throw std::invalid_argument("workflow 需要单声道或立体声音频");
    for (auto& channel : channels) {
        if (rate == audio.sample_rate) continue;
        auto converted = rvc::core::resample({audio.sample_rate, channel}, rate);
        if (!converted) throw std::runtime_error(converted.error());
        channel = std::move(converted->samples);
    }
    if (channels.size() == 1) channels.push_back(channels.front());
    return torch::stack(channels);
}

void execute(const Arguments& a, const std::vector<Step>& steps) {
    struct Track { fs::path name; std::map<std::string, Audio> audio; };
    std::vector<fs::path> files;
    if (fs::is_regular_file(a.input)) files.push_back(a.input);
    else for (const auto& e : fs::directory_iterator(a.input)) if (e.is_regular_file()) files.push_back(e.path());
    if (files.empty()) throw std::invalid_argument("workflow 输入目录为空");
    std::ranges::sort(files);
    std::vector<Track> tracks;
    std::set<fs::path> original, used;
    for (const auto& file : files) original.insert(file.stem());
    for (const auto& file : files) {
        auto name = file.stem();
        if (used.contains(name)) {
            int n = 2;
            do { name = file.stem().wstring() + L"_" + std::to_wstring(n++); }
            while (used.contains(name) || original.contains(name));
        }
        used.insert(name);
        auto audio = rvc::core::load_audio_channels(file);
        if (!audio) throw std::runtime_error(audio.error());
        tracks.push_back({name, {{"input", std::move(*audio)}}});
    }
    const torch::InferenceMode no_grad;
    for (const auto& s : steps) {
        auto inference = s.inference;
        const auto device = rvc::models::roformer_device(s.device, inference);
        if (a.debug) std::println(stderr, "PyMSS step={} device={} inputs={}", s.id, s.device, tracks.size());
        rvc::models::SeparationModel engine(s.model.weights, s.model.config, device, inference);
        for (auto& track : tracks) {
            const auto in = track.audio.find(s.input);
            if (in == track.audio.end()) throw std::invalid_argument("缺少音轨 " + s.input);
            auto stems = engine.separate(stereo_at(in->second, engine.sample_rate()));
            for (const auto& requested : s.stems) {
                if (std::ranges::none_of(stems, [&](const auto& stem) { return lower(stem.name) == requested; }))
                    throw std::runtime_error(s.id + " 缺少所选音轨 " + requested);
            }
            for (auto& stem : stems) {
                auto key = lower(stem.name);
                if (!s.stems.empty() && !s.stems.contains(key)) continue;
                track.audio[s.id + "." + key] = {engine.sample_rate(), stem.audio};
                const auto saves = s.saves.find(key);
                if (saves == s.saves.end()) continue;
                auto safe = stem.name;
                for (char& c : safe) if (c == '/' || c == '\\' || c == ':' || !c) c = '_';
                for (const auto& dir : saves->second) {
                    auto target = (a.flat ? a.output : a.output / track.name) / dir /
                        (track.name.wstring() + L"_" + utf8_path(safe + "." + s.format).wstring());
                    if (fs::exists(target) && std::ranges::any_of(files, [&](const fs::path& f){return fs::equivalent(f,target);}))
                        throw std::invalid_argument("workflow 输出与输入文件重名");
                    write_pymss_audio(target, stem.audio, engine.sample_rate(), s.format, a.wav_bits,
                        a.flac_bits, a.mp3, a.m4a, a.m4a_options);
                }
            }
        }
        std::println("{}: {} track(s)", s.id, tracks.size());
    }
}
} // namespace
#endif

int run_pymss_workflow(std::span<const std::string> args) {
    if (args.empty() || std::ranges::find(args, "--help") != args.end()) {
        std::println("workflow init [-o workflow.yaml] [--force]\nworkflow validate -c FILE [--check-models|--require-files]\nworkflow run -c FILE -i AUDIO -o DIR [--output-layout folders|flat] [--model-dir DIR] [--download]\n    [--m4a-bit-rate RATE] [--m4a-codec NAME] [--m4a-aac-at-quality N]");
        return 0;
    }
#ifdef RVC_HAVE_WORKFLOW_YAML
    auto a = parse(args);
    if (args.front() == "init") {
        if (a.output.has_parent_path()) fs::create_directories(a.output.parent_path());
        std::ofstream file(a.output, std::ios::binary | (a.force ? std::ios::trunc : std::ios::noreplace));
        if (!file) throw std::runtime_error("无法创建 workflow 文件，已有文件可显式使用 --force");
        file << "version: 1\ndefaults:\n  device: auto\nsteps:\n"
                "  - id: split\n    model: model_bs_roformer_ep_368_sdr_12.9628\n    stems: [vocals]\n    save: {vocals: vocals}\n"
                "  - id: dry\n    model: dereverb_mel_band_roformer_anvuew_sdr_19.1729\n    input: split.vocals\n    save: {noreverb: dry}\n";
        file.close();
        if (!file) throw std::runtime_error("写入 workflow 文件失败");
        return 0;
    }
    const bool run = args.front() == "run";
    if (!run && args.front() != "validate") throw std::invalid_argument("未知工作流命令");
    auto steps = read_steps(a, run);
    if (run) execute(a, steps);
    else std::println("Valid workflow: {} steps", steps.size());
    return 0;
#else
    throw std::runtime_error("此构建未包含 yaml-cpp 工作流解析器");
#endif
}
