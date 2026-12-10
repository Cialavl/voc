#include "cli/pymss_download.hpp"
#include "rvc/core/utf8_path.hpp"
#include "lib/workflows/assets/models/asr_download.h"

#include <windows.h>
#include <algorithm>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <print>
#include <stdexcept>
#include <vector>
#ifdef RVC_HAVE_WORKFLOW_YAML
#include <yaml-cpp/yaml.h>
#endif

namespace {
namespace fs = std::filesystem;
namespace json = boost::json;

struct Metadata {
    std::optional<std::uint64_t> size;
    std::string hash;
};

std::string endpoint(const PymssDownloadOptions& options) {
    if (!options.endpoint.empty()) {
        auto url = options.endpoint;
        while (url.ends_with('/')) url.pop_back();
        return url;
    }
    if (options.source == "modelscope") return "https://www.modelscope.cn/models/baicai1145/pymss/resolve/master";
    if (options.source == "huggingface") return "https://huggingface.co/baicai1145/pymss/resolve/main";
    if (options.source == "hf-mirror") return "https://hf-mirror.com/baicai1145/pymss/resolve/main";
    throw std::invalid_argument("未知模型下载源: " + options.source);
}

std::string encode_path(std::string_view path) {
    static constexpr char hex[] = "0123456789ABCDEF";
    std::string result;
    for (unsigned char c : path) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
            c == '-' || c == '_' || c == '.' || c == '~' || c == '/') result += static_cast<char>(c);
        else { result += '%'; result += hex[c >> 4]; result += hex[c & 15]; }
    }
    return result;
}

std::map<std::string, Metadata> read_index(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("无法读取 ModelScope 文件索引");
    const auto data = json::parse(std::string{std::istreambuf_iterator<char>(stream), {}});
    std::map<std::string, Metadata> result;
    for (const auto& entry : data.at("Data").at("Files").as_array()) {
        if (entry.at("Type").as_string() != "blob") continue;
        result.emplace(std::string(entry.at("Path").as_string()), Metadata{
            entry.at("Size").to_number<std::uint64_t>(), std::string(entry.at("Sha256").as_string())});
    }
    if (result.empty()) throw std::runtime_error("ModelScope 文件索引为空");
    return result;
}

std::map<std::string, Metadata> file_index(const PymssDownloadOptions& options) {
    if (!options.index.empty()) return read_index(options.index);
    if (!options.endpoint.empty()) return {};
    wchar_t temporary[MAX_PATH]{};
    if (!GetTempFileNameW(fs::temp_directory_path().c_str(), L"mss", 0, temporary))
        throw std::runtime_error("无法创建 ModelScope 临时索引");
    struct IndexFile {
        fs::path path;
        ~IndexFile() { std::error_code ec; fs::remove(path, ec); fs::remove(path.wstring() + L".part", ec); }
    } file{temporary};
    voc::vocsp::download_model_file(file.path,
        L"https://www.modelscope.cn/api/v1/models/baicai1145/pymss/repo/files?Revision=master&Recursive=true",
        std::nullopt, {}, true);
    return read_index(file.path);
}
} // namespace

std::string pymss_remote_url(const std::string& path, const PymssDownloadOptions& options) {
    return endpoint(options) + "/" + encode_path(path);
}

int download_pymss_models(const json::array& models, const fs::path& directory,
                          const PymssDownloadOptions& options, PymssDownloadResult* result) {
    const auto base = endpoint(options);
    const auto index = file_index(options);
    int failed = 0;
    for (const auto& model : models) {
        if (options.supported_only && !model.at("supported").as_bool()) continue;
        try {
            const std::string weights(model.at("relpath").as_string());
            std::vector<std::string> paths{weights};
            const auto& config = model.at("config_relpath");
            if (config.is_string() && !config.as_string().empty()) paths.emplace_back(config.as_string());
            if (const auto* aux = model.as_object().if_contains("auxiliary_relpaths")) {
                for (const auto& item : aux->as_array()) paths.emplace_back(item.as_string());
            }
            for (size_t i = 0; i < paths.size(); ++i) {
                const auto item = paths[i];
                const auto relative = rvc::core::utf8_path(item);
                if (item.empty() || item.find_first_of(":\\") != item.npos || relative.has_root_path() ||
                    std::ranges::any_of(relative, [](const auto& part) { return part == ".." || part == "."; }))
                    throw std::runtime_error("模型目录含无效资源路径");
                Metadata meta;
                if (!index.empty()) {
                    const auto it = index.find(item);
                    if (it == index.end()) throw std::runtime_error("索引缺少 " + item);
                    meta = it->second;
                } else if (item == weights) {
                    if (auto* size = model.as_object().if_contains("size_bytes"); size && size->is_number())
                        meta.size = size->to_number<std::uint64_t>();
                    if (auto* hash = model.as_object().if_contains("sha256"); hash && hash->is_string())
                        meta.hash = std::string(hash->as_string());
                }
                const auto url = rvc::core::utf8_path(base + "/" + encode_path(item)).wstring();
                const bool written = voc::vocsp::download_model_file(directory / relative, url,
                    meta.size, meta.hash, options.force);
                if (result) (written ? result->downloaded : result->skipped).emplace_back(item);
                std::println("{} {} ({} bytes)", written ? "downloaded" : "cached", item,
                             fs::file_size(directory / relative));
#ifdef RVC_HAVE_WORKFLOW_YAML
                // Several published Demucs configs list bag members that the
                // catalog omits from auxiliary_relpaths. Fetch them alongside
                // the YAML so that a freshly downloaded preset runs by itself.
                const auto* type = model.as_object().if_contains("model_type");
                if (type && *type == "legacy_demucs" && config.is_string() && item == config.as_string().c_str()) {
                    std::ifstream stream(directory / relative);
                    const auto bag = YAML::Load(stream);
                    if (!bag.IsMap()) continue;
                    const auto members = bag["models"];
                    if (!members || !members.IsSequence()) continue;
                    for (const auto& member : members) {
                        const auto name = member.as<std::string>();
                        if (name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.") != name.npos)
                            throw std::invalid_argument("Demucs 模型组成员名无效");
                        const auto prefix = (relative.parent_path() / name).generic_string();
                        auto path = prefix + ".th";
                        if (!index.empty()) {
                            auto found = index.lower_bound(prefix);
                            while (found != index.end() && found->first.starts_with(prefix) &&
                                   (!found->first.ends_with(".th") || fs::path(found->first).parent_path() != relative.parent_path()))
                                ++found;
                            if (found == index.end() || !found->first.starts_with(prefix))
                                throw std::runtime_error("索引缺少 Demucs 模型组成员 " + name);
                            path = found->first;
                        }
                        if (std::ranges::find(paths, path) == paths.end()) paths.push_back(std::move(path));
                    }
                }
#endif
            }
        } catch (const std::exception& error) {
            std::println(stderr, "{}: {}", std::string(model.at("name").as_string()), error.what());
            ++failed;
        }
    }
    return failed ? 1 : 0;
}
