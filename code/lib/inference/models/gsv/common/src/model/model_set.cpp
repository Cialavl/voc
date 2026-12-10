// ============================================================================
// gsv_cpp —— src/model/model_set.cpp
//
// 除 8 个必需模块外，这里还负责解析模型目录的 meta.json（只读本项目导出的简单结构，
// 不引入第三方 JSON 库）：读取 cfm（默认变体的 steps/cfg_rate）与 cfm_variants 数组，
// 并校验变体文件存在。解析失败/字段缺失一律降级为「无变体信息」，不影响旧模型目录。
// ============================================================================
#include "model/model_set.hpp"

#include "core/log.hpp"
#include "core/utf8.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace gsv::model {
namespace {

std::optional<std::string> read_text_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return std::nullopt;
    }
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::size_t skip_space(const std::string& text, std::size_t pos) {
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])) != 0) {
        ++pos;
    }
    return pos;
}

// "key" 之后冒号后面的第一个非空白字符位置；找不到返回 npos
std::size_t field_value_pos(const std::string& object, std::string_view key) {
    const std::string quoted = "\"" + std::string(key) + "\"";
    const std::size_t key_pos = object.find(quoted);
    if (key_pos == std::string::npos) {
        return std::string::npos;
    }
    const std::size_t colon = object.find(':', key_pos + quoted.size());
    if (colon == std::string::npos) {
        return std::string::npos;
    }
    return skip_space(object, colon + 1);
}

std::optional<std::string> json_string_field(const std::string& object, std::string_view key) {
    const std::size_t pos = field_value_pos(object, key);
    if (pos == std::string::npos || pos >= object.size() || object[pos] != '"') {
        return std::nullopt;
    }
    std::string value;
    for (std::size_t i = pos + 1; i < object.size(); ++i) {
        const char c = object[i];
        if (c == '\\' && i + 1 < object.size()) {
            value.push_back(object[++i]);
            continue;
        }
        if (c == '"') {
            return value;
        }
        value.push_back(c);
    }
    return std::nullopt;
}

std::optional<double> json_number_field(const std::string& object, std::string_view key) {
    const std::size_t pos = field_value_pos(object, key);
    if (pos == std::string::npos || pos >= object.size()) {
        return std::nullopt;
    }
    const char* begin = object.c_str() + pos;
    char* end = nullptr;
    const double value = std::strtod(begin, &end);
    if (end == begin) {
        return std::nullopt;
    }
    return value;
}

std::optional<bool> json_bool_field(const std::string& object, std::string_view key) {
    const std::size_t pos = field_value_pos(object, key);
    if (pos == std::string::npos) {
        return std::nullopt;
    }
    if (object.compare(pos, 4, "true") == 0) {
        return true;
    }
    if (object.compare(pos, 5, "false") == 0) {
        return false;
    }
    return std::nullopt;
}

// key 对应的顶层对象 { ... } 子串（meta.json 里 cfm 字段）
std::optional<std::string> json_object_for_key(const std::string& text, std::string_view key) {
    const std::size_t pos = field_value_pos(text, key);
    if (pos == std::string::npos || pos >= text.size() || text[pos] != '{') {
        return std::nullopt;
    }
    int depth = 0;
    bool in_string = false;
    bool escape = false;
    for (std::size_t i = pos; i < text.size(); ++i) {
        const char c = text[i];
        if (in_string) {
            if (escape) {
                escape = false;
            } else if (c == '\\') {
                escape = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
            continue;
        }
        if (c == '{') {
            ++depth;
            continue;
        }
        if (c == '}') {
            --depth;
            if (depth == 0) {
                return text.substr(pos, i - pos + 1);
            }
        }
    }
    return std::nullopt;
}

// key 对应的数组里每个顶层对象 { ... } 的子串（meta.json 里 cfm_variants 数组）
std::vector<std::string> json_object_array(const std::string& text, std::string_view key) {
    std::vector<std::string> objects;
    const std::string quoted = "\"" + std::string(key) + "\"";
    const std::size_t key_pos = text.find(quoted);
    if (key_pos == std::string::npos) {
        return objects;
    }
    std::size_t pos = text.find('[', key_pos + quoted.size());
    if (pos == std::string::npos) {
        return objects;
    }
    int brace = 0;
    bool in_string = false;
    bool escape = false;
    std::size_t object_start = std::string::npos;
    for (std::size_t i = pos + 1; i < text.size(); ++i) {
        const char c = text[i];
        if (in_string) {
            if (escape) {
                escape = false;
            } else if (c == '\\') {
                escape = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
            continue;
        }
        if (c == '{') {
            if (brace == 0) {
                object_start = i;
            }
            ++brace;
            continue;
        }
        if (c == '}') {
            if (brace > 0) {
                --brace;
                if (brace == 0 && object_start != std::string::npos) {
                    objects.push_back(text.substr(object_start, i - object_start + 1));
                    object_start = std::string::npos;
                }
            }
            continue;
        }
        if (c == ']' && brace == 0) {
            break;
        }
    }
    return objects;
}

// 读取 meta.json 的 cfm / cfm_variants；任何解析问题都降级为「无变体信息」
void load_cfm_metadata(ModelFiles& files) {
    const std::filesystem::path meta_path = files.dir / kMetaFile;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(meta_path, ec)) {
        return;
    }
    const auto text = read_text_file(meta_path);
    if (!text) {
        return;
    }
    files.version = json_string_field(*text, "version").value_or("");
    files.cfm_temperature = json_number_field(*text, "temperature").value_or(files.cfm_temperature);

    if (const auto cfm_object = json_object_for_key(*text, "cfm")) {
        files.cfm_temperature = json_number_field(*cfm_object, "temperature").value_or(files.cfm_temperature);
        if (const auto steps = json_number_field(*cfm_object, "steps")) {
            files.cfm_default_steps = static_cast<std::int64_t>(*steps);
            files.cfm_default_known = true;
        }
        if (const auto cfg_rate = json_number_field(*cfm_object, "cfg_rate")) {
            files.cfm_default_cfg_rate = *cfg_rate;
            files.cfm_default_known = true;
        }
    }

    for (const std::string& object : json_object_array(*text, "cfm_variants")) {
        const auto file = json_string_field(object, "file");
        const auto steps = json_number_field(object, "steps");
        const auto cfg_rate = json_number_field(object, "cfg_rate");
        if (!file || !steps || !cfg_rate) {
            continue;
        }
        CfmVariant variant;
        variant.file = *file;
        variant.path = files.dir / variant.file;
        variant.steps = static_cast<std::int64_t>(*steps);
        variant.cfg_rate = *cfg_rate;
        variant.is_default = json_bool_field(object, "default").value_or(false);
        if (!std::filesystem::is_regular_file(variant.path, ec)) {
            gsv::log::warn("meta.json 记录的 CFM 变体文件不存在，忽略: {}", variant.file);
            continue;
        }
        if (variant.is_default && !files.cfm_default_known) {
            files.cfm_default_steps = variant.steps;
            files.cfm_default_cfg_rate = variant.cfg_rate;
            files.cfm_default_known = true;
        }
        files.cfm_variants.push_back(std::move(variant));
    }

    if (!files.cfm_variants.empty() && !files.cfm_default_known) {
        // 没有 default 标记时把第一条当默认（export_v5.py 总是把默认条目放首位）
        files.cfm_default_steps = files.cfm_variants.front().steps;
        files.cfm_default_cfg_rate = files.cfm_variants.front().cfg_rate;
        files.cfm_default_known = true;
    }
    // Earlier V5 exports recorded their single CFM schedule at the top level.
    if (!files.cfm_default_known && (files.version == "v5dev" || files.version == "v5turbo")) {
        const auto steps = json_number_field(*text, "steps");
        const auto cfg_rate = json_number_field(*text, "cfg_rate");
        if (steps && cfg_rate && *steps >= 1 && *steps <= 1024 &&
            std::floor(*steps) == *steps && std::isfinite(*cfg_rate)) {
            files.cfm_default_steps = static_cast<std::int64_t>(*steps);
            files.cfm_default_cfg_rate = *cfg_rate;
            files.cfm_default_known = true;
        }
    }
    if (!files.cfm_variants.empty()) {
        gsv::log::info("CFM 变体: {} 个（默认 steps={} cfg={:.3f}）", files.cfm_variants.size(),
                       files.cfm_default_steps, files.cfm_default_cfg_rate);
        for (const CfmVariant& variant : files.cfm_variants) {
            gsv::log::info("  {:<20} steps={:<3} cfg={:<6.3g}{}", variant.file, variant.steps, variant.cfg_rate,
                           variant.is_default ? " (默认)" : "");
        }
    }
}

}  // namespace

ModelFiles ModelFiles::resolve(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        throw std::runtime_error("模型目录不存在: " + utf8::to_utf8(dir));
    }
    ModelFiles files;
    files.dir = dir;
    files.ssl = dir / kSslFile;
    files.bert = dir / kBertFile;
    files.vq = dir / kVqFile;
    files.refprep = dir / kRefPrepFile;
    files.encp = dir / kEncpFile;
    files.t2s = dir / kT2sFile;
    files.cfm = dir / kCfmFile;
    files.vocoder = dir / kVocoderFile;
    // 可选 split 模块（用于 speed != 1；缺失时退回 encp.pt 且 speed 只能为 1）
    for (const auto& [key, target] :
         {std::pair{kEncpS1File, &files.encp_s1}, std::pair{kEncpBridgeFile, &files.encp_bridge},
          std::pair{kEncpS2File, &files.encp_s2}}) {
        if (std::filesystem::is_regular_file(dir / key, ec)) {
            *target = dir / key;
        }
    }
    // 可选 GPU 默认图（CPU 构建不会用到；GPU 版会话在缺它时才回退 CPU cfm）
    if (std::filesystem::is_regular_file(dir / kCfmCudaFile, ec)) {
        files.cfm_cuda = dir / kCfmCudaFile;
    }
    // 可选 device-safe 变体：refprep/bert 的 window/mel 基/mask 为 buffer/动态构造，
    // 可 .to(cuda)（bert 还可 .half()）；缺失时 CUDA 会话回退 CPU 图并 warn。
    for (const auto& [key, target] : {std::pair{kRefPrepGpuFile, &files.refprep_gpu},
                                      std::pair{kBertGpuFile, &files.bert_gpu}}) {
        if (std::filesystem::is_regular_file(dir / key, ec)) {
            *target = dir / key;
        }
    }
    if (!files.refprep_gpu.empty()) {
        gsv::log::info("device-safe 变体: refprep_gpu.pt 可用（CUDA 会话优先）");
    }
    if (!files.bert_gpu.empty()) {
        gsv::log::info("device-safe 变体: bert_gpu.pt 可用（CUDA 会话优先，fp16 时尝试 half）");
    }

    std::vector<std::string> missing;
    for (const std::filesystem::path* path : {&files.ssl, &files.bert, &files.vq, &files.refprep, &files.encp, &files.t2s,
                                              &files.cfm, &files.vocoder}) {
        if (!std::filesystem::is_regular_file(*path, ec)) {
            missing.push_back(utf8::to_utf8(path->filename()));
        }
    }
    if (!missing.empty()) {
        std::string joined;
        for (const std::string& name : missing) {
            joined += (joined.empty() ? "" : ", ") + name;
        }
        throw std::runtime_error("模型目录 " + utf8::to_utf8(dir) + " 缺少: " + joined);
    }

    load_cfm_metadata(files);
    return files;
}

const CfmVariant* ModelFiles::find_cfm_variant(std::int64_t steps, double cfg_rate) const {
    for (const CfmVariant& variant : cfm_variants) {
        if (variant.steps == steps && std::abs(variant.cfg_rate - cfg_rate) <= kCfmCfgTolerance) {
            return &variant;
        }
    }
    return nullptr;
}

std::uintmax_t ModelFiles::file_size(const std::filesystem::path& path) {
    std::error_code ec;
    const std::uintmax_t size = std::filesystem::file_size(path, ec);
    return ec ? 0 : size;
}

}  // namespace gsv::model
