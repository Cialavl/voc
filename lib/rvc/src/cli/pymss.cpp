#include "cli/pymss.hpp"
#include "cli/pymss_parameters.hpp"
#include "cli/pymss_audio.hpp"
#include "cli/pymss_download.hpp"
#include "cli/pymss_workflow.hpp"
#include "cli/pymss_server.hpp"

#include "cli/separate.hpp"
#include "rvc/core/precision.hpp"
#include "rvc/models/separation_model.hpp"
#include "rvc/core/utf8_path.hpp"

#include <boost/json.hpp>
#include <windows.h>

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <print>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace fs = std::filesystem;
namespace json = boost::json;

using rvc::core::utf8_path;

constexpr std::string_view catalog_relative = "tools/pymss/resources/model_catalog.json";

std::string text(const json::object& model, std::string_view key) {
    const auto* value = model.if_contains(key);
    return value && value->is_string() ? std::string(value->as_string().c_str()) : std::string{};
}

std::string folded(std::string result) {
    for (char& value : result) {
        if (value >= 'A' && value <= 'Z') value = static_cast<char>(value - 'A' + 'a');
    }
    return result;
}

std::string model_architecture(const json::object& model) {
    const auto name=text(model,"architecture");
    return name.empty() || name=="unknown" ? text(model,"model_type") : name;
}
std::string category_path(const json::object& model, bool chinese = false) {
    const auto primary = text(model, chinese ? "primary_category_cn" : "primary_category");
    const auto secondary = text(model, chinese ? "secondary_category_cn" : "secondary_category");
    if (primary.empty()) return secondary;
    if (secondary.empty()) return primary;
    return primary + (chinese ? " / " : "/") + secondary;
}
bool native_supported(const json::object& model) {
    const auto architecture = model_architecture(model);
    return rvc::models::supports_separation_architecture(architecture, text(model, "name"));
}

fs::path default_catalog() {
    std::wstring executable(32768, L'\0');
    const auto length = GetModuleFileNameW(nullptr, executable.data(), static_cast<DWORD>(executable.size()));
    if (length && length < executable.size()) {
        executable.resize(length);
        const auto packaged = fs::path(executable).parent_path() / "pymss" / "model_catalog.json";
        if (fs::is_regular_file(packaged)) return packaged;
    }
    for (auto root = fs::current_path(); !root.empty();) {
        for (const auto& candidate : {root / utf8_path(catalog_relative),
                                      root / "Retrieval-based-Voice-Conversion-WebUI" / utf8_path(catalog_relative)}) {
            if (fs::is_regular_file(candidate)) return candidate;
        }
        if (root == root.parent_path()) break;
        root = root.parent_path();
    }
    throw std::invalid_argument("未找到 PyMSS model_catalog.json，请指定 --catalog");
}

json::array load_catalog(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::invalid_argument("无法读取 PyMSS 模型目录");
    std::string bytes{std::istreambuf_iterator<char>(input), {}};
    if (bytes.starts_with("\xEF\xBB\xBF")) bytes.erase(0, 3);
    auto root = json::parse(bytes).as_object();
    const auto* models = root.if_contains("models");
    if (!models || !models->is_array()) throw std::invalid_argument("PyMSS 模型目录缺少 models 数组");
    return std::move(root.at("models").as_array());
}

const json::object& resolve_model(const json::array& models, const std::string& name) {
    const auto first = name.find_first_not_of(" \t\r\n\f\v");
    const auto key = first == name.npos ? std::string{} :
        folded(name.substr(first, name.find_last_not_of(" \t\r\n\f\v") - first + 1));
    for (const auto& row : models) {
        const auto& model = row.as_object();
        const auto* aliases = model.if_contains("aliases");
        const bool aliases_match = aliases && aliases->is_array() && std::ranges::any_of(aliases->as_array(),
            [&](const auto& alias) { return alias.is_string() && folded(std::string(alias.as_string().c_str())) == key; });
        const auto filename = folded(text(model, "name"));
        const auto suffix = filename.rfind('.');
        if (aliases_match || filename == key || (suffix != std::string::npos && suffix > 0 &&
                                                 filename.substr(0, suffix) == key)) return model;
    }
    throw std::invalid_argument("PyMSS 模型目录没有该模型: " + name);
}

fs::path resolve_asset(const fs::path& root, const std::string& asset) {
    if (asset.empty()) return {};
    const auto relative = utf8_path(asset);
    if (relative.has_root_path() || std::ranges::any_of(relative, [](const auto& part) { return part == ".."; })) {
        throw std::invalid_argument("PyMSS 模型目录含无效的资源路径");
    }
    const auto nested = root / relative;
    const auto flat = root / relative.filename();
    return fs::is_regular_file(nested) || !fs::is_regular_file(flat) ? nested : flat;
}

std::string utf8(const fs::path& path) {
    const auto bytes = path.u8string();
    return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

fs::path cache_root(const fs::path& catalog, const fs::path& requested) {
    if (!requested.empty()) return requested;
    if (const wchar_t* env = _wgetenv(L"PYMSS_MODEL_DIR"); env && *env) return env;
    const auto parent = fs::absolute(catalog).parent_path();
    const auto root = parent.filename() == L"pymss" ? parent.parent_path()
                                                    : parent.parent_path().parent_path().parent_path();
    if (fs::is_directory(root / "all_models")) return root / "all_models";
    if (fs::is_directory(root / "assets/pymss_weights")) return root / "assets/pymss_weights";
    if (const wchar_t* profile = _wgetenv(L"USERPROFILE"); profile && *profile)
        return fs::path(profile) / ".cache/pymss/models";
    throw std::invalid_argument("请用 --model-dir 指定 PyMSS 缓存位置");
}

PymssModelFiles files_for(const json::object& model, const fs::path& root) {
    PymssModelFiles files{resolve_asset(root, text(model, "relpath")),
        resolve_asset(root, text(model, "config_relpath")), model_architecture(model)};
    files.cached = fs::is_regular_file(files.weights) && (files.config.empty() || fs::is_regular_file(files.config));
    if (const auto* aux = model.if_contains("auxiliary_relpaths"); aux && aux->is_array()) {
        for (const auto& path : aux->as_array())
            files.cached = files.cached && fs::is_regular_file(resolve_asset(root, std::string(path.as_string())));
    }
    return files;
}

void usage() {
    std::println("rvc_cli pymss workflow init|validate|run [--help]");
    std::println("rvc_cli pymss serve [--model MODEL] [--model-dir DIR] [--device auto|cpu|cuda[:N]|dml[:N]] [--webui]");
    std::println("rvc_cli pymss download MODEL|all [--model-dir DIR] [--source modelscope|huggingface|hf-mirror] [--endpoint URL] [--index FILE] [--supported-only] [--force]");
    std::println("rvc_cli pymss list [--catalog FILE] [--category NAME] [--all] [--json]");
    std::println("rvc_cli pymss info MODEL [--catalog FILE] [--model-dir DIR]");
    std::println("rvc_cli pymss infer MODEL --input FILE [--output DIR] [--device auto|cpu|cuda[:N]|dml[:N]] [--device-id N]... [--debug]");
    std::println("      [--param batch_size=N] [--param cuda_attention_backend=NAME] [--param model_dtype=auto|float16|float32]");
    std::println("      [--catalog FILE] [--model-dir DIR] [--format wav|flac|mp3|m4a]");
    std::println("      [--m4a-bit-rate RATE] [--m4a-codec NAME] [--m4a-aac-at-quality N]（与源版相同，infer 输出 AAC）");
    std::println("      使用 pymss list --json 查看各模型的架构和原生支持状态。");
    std::println("rvc_cli pymss ensemble FILE FILE... --output FILE [--algorithm avg_wave|median_wave|min_wave|max_wave|avg_fft|median_fft|min_fft|max_fft]");
}

} // namespace

PymssCatalog open_pymss_catalog(const fs::path& path, const fs::path& directory) {
    const auto catalog = path.empty() ? default_catalog() : path;
    return {load_catalog(catalog), cache_root(catalog, directory)};
}

const json::object& PymssCatalog::find(const std::string& name) const { return resolve_model(rows, name); }
PymssModelFiles PymssCatalog::files(const json::object& row) const { return files_for(row, directory); }
fs::path PymssCatalog::asset(const std::string& path) const { return resolve_asset(directory, path); }

PymssModelFiles resolve_workflow_model(const std::string& name, const fs::path& catalog,
        const fs::path& model_dir, const PymssDownloadOptions* download) {
    const auto file = catalog.empty() ? default_catalog() : catalog;
    const auto models = load_catalog(file);
    const auto& model = resolve_model(models, name);
    const auto root = cache_root(file, model_dir);
    if (download && download_pymss_models(json::array{model}, root, *download))
        throw std::runtime_error("无法下载 " + name);
    return files_for(model, root);
}

int run_pymss_cli(std::span<const std::string> arguments) try {
    if (arguments.empty() || arguments[0] == "--help" || arguments[0] == "-h") {
        usage();
        return 0;
    }
    const auto& command = arguments[0];
    if (command == "serve") return run_pymss_server(arguments.subspan(1));
    if (command == "ensemble") return run_pymss_ensemble_cli(arguments.subspan(1));
    if (command == "workflow") return run_pymss_workflow(arguments.subspan(1));
    if (command != "list" && command != "info" && command != "infer" && command != "download") {
        throw std::invalid_argument("未知 PyMSS 子命令: " + command);
    }
    fs::path catalog, model_dir;
    std::string filter, model_name;
    std::string output = "results";
    std::string device = "auto";
    std::vector<int> device_ids;
    std::string format = "wav", mp3_rate = "320", m4a_rate = "512";
    std::vector<std::string> infer_args{"--flac-bit-depth", "PCM_16"};
    bool as_json = false, all = false;
    PymssDownloadOptions download;
    bool check_download = false, has_input = false;
    bool debug = false;
    for (std::size_t index = 1; index < arguments.size(); ++index) {
        const auto& key = arguments[index];
        if (key == "--help" || key == "-h") {
            usage();
            return 0;
        }
        if (command != "list" && !key.starts_with('-') && model_name.empty()) {
            model_name = key;
            continue;
        }
        if (command == "list" && key == "--json") { as_json = true; continue; }
        if (command == "list" && key == "--all") { all = true; continue; }
        if (command == "download" && key == "--force") { download.force = true; continue; }
        if (command == "download" && key == "--supported-only") { download.supported_only = true; continue; }
        if (command == "infer" && key == "--download") { check_download = true; continue; }
        if (command == "infer" && key == "--debug") { debug = true; continue; }
        if (command == "infer" && (key == "--tta" || key == "--save-as-folder")) {
            infer_args.push_back(key);
            continue;
        }
        if (++index == arguments.size()) throw std::invalid_argument("参数缺少值: " + key);
        const auto& value = arguments[index];
        if (key == "--catalog") catalog = utf8_path(value);
        else if ((command == "download" || command == "infer") && key == "--source") download.source = value;
        else if ((command == "download" || command == "infer") && key == "--endpoint") download.endpoint = value;
        else if ((command == "download" || command == "infer") && key == "--index") download.index = utf8_path(value);
        else if (command == "list" && key == "--category") filter = folded(value);
        else if (command != "list" && key == "--model-dir") model_dir = utf8_path(value);
        else if (command == "infer" && (key == "--input" || key == "-i" || key == "--format" ||
                                        key == "--wav-bit-depth" || key == "--flac-bit-depth")) {
            if (key == "--input" || key == "-i") has_input = true;
            if (key == "--format") format = value;
            infer_args.emplace_back(key == "-i" ? "--input" : key);
            infer_args.push_back(value);
        } else if (command == "infer" && (key == "--mp3-bit-rate" || key == "--m4a-bit-rate")) {
            auto& target = key == "--mp3-bit-rate" ? mp3_rate : m4a_rate;
            target = value.ends_with('k') ? value.substr(0, value.size() - 1) : value;
        } else if (command == "infer" && key == "--param") {
            const auto split = value.find('=');
            const auto parameter = value.substr(0, split);
            if (split == std::string::npos) throw std::invalid_argument("--param 需要 key=value");
            if (pymss_mps_parameter(parameter, value.substr(split + 1))) continue;
            std::string flag;
            if (parameter == "batch_size") flag = "--batch-size";
            else if (parameter == "stem_batch_size") flag = "--stem-batch-size";
            else if (parameter == "mask_mode") flag = "--mask-mode";
            else if (parameter == "cuda_attention_backend") flag = "--cuda-attention-backend";
            else if (parameter == "model_dtype") flag = "--model-dtype";
            else if (parameter == "overlap_size") flag = "--overlap-size";
            else if (parameter == "chunk_size") flag = "--chunk-size";
            else if (parameter == "normalize") flag = "--normalize";
            else if (parameter == "standardize") flag = "--standardize";
            else if (parameter == "split" || parameter == "shifts" || parameter == "overlap") flag = "--" + parameter;
            else {
                infer_args.insert(infer_args.end(), {"--vr-param", value});
                continue;
            }
            infer_args.insert(infer_args.end(), {flag, value.substr(split + 1)});
        } else if (command == "infer" && key == "--m4a-codec") {
            // The source infer CLI parses this flag, but always passes the default AAC codec to its separator.
            continue;
        } else if (command == "infer" && key == "--m4a-aac-at-quality") {
            (void)pymss_aac_at_quality(value);
        } else if (command == "infer" && (key == "--output" || key == "-o")) output = value;
        else if (command == "infer" && key == "--device") device = value;
        else if (command == "infer" && key == "--device-id") {
            int id = -1;
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), id);
            if (error != std::errc{} || end != value.data() + value.size() || id < 0 || id > 127)
                throw std::invalid_argument("--device-id 需要 0 至 127 的整数");
            device_ids.push_back(id);
        }
        else throw std::invalid_argument("未知 PyMSS 参数: " + key);
    }
    if (catalog.empty()) catalog = default_catalog();
    const auto models = load_catalog(catalog);
    if (command == "list") {
        json::array listed;
        for (const auto& row : models) {
            const auto& model = row.as_object();
            const auto* supported = model.if_contains("supported");
            if (!all && supported && supported->is_bool() && !supported->as_bool()) continue;
            const auto primary = text(model, "primary_category");
            const auto secondary = text(model, "secondary_category");
            const auto category = category_path(model);
            if (!filter.empty() && filter != folded(primary) && filter != folded(secondary) &&
                filter != folded(category)) continue;
            if (as_json) {
                auto entry = model;
                entry["native_architecture_supported"] = native_supported(model);
                listed.emplace_back(std::move(entry));
            } else {
                const auto type = text(model, "model_type");
                std::println("{}\t{}\t{}\t{}\t{}", text(model, "name"), type.empty() ? text(model,"architecture") : type,
                             category, text(model, "target_stem"), supported && supported->as_bool() ? "ok" : text(model,"unsupported_reason"));
            }
        }
        if (as_json) std::println("{}", json::serialize(listed));
        return 0;
    }

    if (model_name.empty()) throw std::invalid_argument("请指定 PyMSS 模型名称");
    model_dir = cache_root(catalog, model_dir);
    if (command == "download" && model_name == "all") return download_pymss_models(models, model_dir, download);
    const auto& model = resolve_model(models, model_name);
    if (command == "download") {
        download.supported_only = false;
        return download_pymss_models(json::array{model}, model_dir, download);
    }
    auto [weights, config, architecture, cached] = files_for(model, model_dir);
    if (command == "info") {
        auto entry = model;
        entry["native_architecture_supported"] = native_supported(model);
        entry["category"] = category_path(model);
        entry["category_cn"] = category_path(model, true);
        entry["model_path"] = utf8(fs::path(weights).make_preferred());
        if (config.empty()) entry["config_path"] = nullptr;
        else entry["config_path"] = utf8(fs::path(config).make_preferred());
        entry["cached"] = cached;
        std::println("{}", json::serialize(entry));
        return 0;
    }
    if (!native_supported(model)) throw std::invalid_argument("该 PyMSS 架构尚未接入原生推理");
    if (!has_input) throw std::invalid_argument("infer 需要 --input");
    if (check_download || !cached) {
        if (download_pymss_models(json::array{model}, model_dir, download)) return 1;
        weights = resolve_asset(model_dir, text(model, "relpath"));
        config = resolve_asset(model_dir, text(model, "config_relpath"));
    }
    if (device == "auto") {
        const auto adapter = rvc::core::select_cuda_inference_device();
        device = adapter ? "cuda:" + std::to_string(device_ids.empty() ? *adapter : device_ids.front()) : "cpu";
    } else if (device == "cuda" && !device_ids.empty()) {
        device += ":" + std::to_string(device_ids.front());
    }
    if (device.starts_with("cuda"))
        for (int id : device_ids) infer_args.insert(infer_args.end(), {"--device-id", std::to_string(id)});
    if (debug) std::println(stderr, "PyMSS model={} architecture={} device={} weights={} config={} output={}",
        model_name, architecture, device, utf8(weights), utf8(config), output);
    infer_args.insert(infer_args.end(), {"--out-dir", output, "--model", utf8(weights), "--device", device});
    if (format == "mp3" || format == "m4a")
        infer_args.insert(infer_args.end(), {"--bitrate", format == "m4a" ? m4a_rate : mp3_rate});
    if (!config.empty()) infer_args.insert(infer_args.end(), {"--config", utf8(config)});
    return run_separate_cli(infer_args,true);
} catch (const std::exception& error) {
    std::println(stderr, "PyMSS: {}", error.what());
    return 2;
}
