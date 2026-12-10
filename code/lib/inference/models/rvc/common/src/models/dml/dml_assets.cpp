// RVC DirectML ONNX 资产路径解析 + net_g.meta.json 校验（对应 include/rvc/models/dml/dml_assets.hpp）。
//
// 只做文件系统与 JSON 解析，不加载 ONNX Runtime —— CLI 可以在没装 ORT 的机器上先做资产预检，
// 给出「缺哪个文件/跑哪条导出命令」的可读错误（对齐 wave1_dml-proto.md §8.2 的回退 UX）。

#include "rvc/models/dml/dml_assets.hpp"

#include <boost/json.hpp>

#include <algorithm>
#include <charconv>
#include <format>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace rvc::models::dml {

std::optional<int> parse_adapter(std::string_view device) {
    if (device == "dml") return 0;
    if (!device.starts_with("dml:")) return std::nullopt;
    device.remove_prefix(4);
    int index = -1;
    const auto end = device.data() + device.size();
    const auto parsed = std::from_chars(device.data(), end, index);
    if (parsed.ec != std::errc{} || parsed.ptr != end || index < 0) return std::nullopt;
    return index;
}

namespace {

namespace fs = std::filesystem;
namespace json = boost::json;

constexpr const char* kExportHint =
    "请先在 RVC 参考环境导出 ONNX（本工程 tools/dml/export_rvc_onnx.py）：\n"
    "  python code/lib/rvc/tools/dml/export_rvc_onnx.py --rvc-root <RVC 包根> --models hubert,rmvpe,net_g "
    "--variants v1-48k-f0,v2-48k-f0 --net-g-checkpoints <本次要转换的模型.pth>\n"
    "或：--models net_g --net-g-checkpoint <模型.pth>（共享图已导出时可只补 net_g）\n"
    "也可以用 rvc_cli convert --onnx-dir <已有资产目录> 指定导出的 onnx 根目录。";

// 名字刻意不叫 is_regular_file：path 实参的 ADL 会把 std::filesystem::is_regular_file
// 一并带进重载集，导致二义性（rvc-http 首次构建时的 C2668）。
bool is_file(const fs::path& path) {
    std::error_code error;
    return fs::is_regular_file(path, error);
}

/// 查找共享图（hubert/rmvpe）：先模型目录，再资产根，最后资产根的上一级（自定义 --onnx-dir 时的兜底）。
fs::path find_shared_file(const fs::path& model_dir, const fs::path& onnx_root, const char* name) {
    const fs::path candidates[] = {model_dir / name, onnx_root / name,
                                   onnx_root.parent_path() / name};
    for (const auto& candidate : candidates) {
        if (is_file(candidate)) {
            return candidate;
        }
    }
    return onnx_root / name;  // 未找到：返回规范位置（错误信息里列出）
}

const json::value* member(const json::object& object, std::string_view key) {
    const auto* found = object.if_contains(key);
    return found;
}

std::expected<std::int64_t, std::string> require_int(const json::object& object,
                                                     std::string_view key) {
    const auto* value = member(object, key);
    if (value == nullptr) {
        return std::unexpected(std::format("net_g.meta.json 缺少 model.{} 字段", key));
    }
    if (!value->is_int64() && !value->is_uint64()) {
        return std::unexpected(std::format("net_g.meta.json 的 model.{} 不是整数", key));
    }
    return value->to_number<std::int64_t>();
}

std::expected<std::string, std::string> require_string(const json::object& object,
                                                       std::string_view key) {
    const auto* value = member(object, key);
    if (value == nullptr) {
        return std::unexpected(std::format("net_g.meta.json 缺少 model.{} 字段", key));
    }
    if (!value->is_string()) {
        return std::unexpected(std::format("net_g.meta.json 的 model.{} 不是字符串", key));
    }
    return std::string(value->as_string());
}

std::string optional_string(const json::object& object, std::string_view key) {
    const auto* value = member(object, key);
    if (value == nullptr || !value->is_string()) {
        return {};
    }
    return std::string(value->as_string());
}

}  // namespace

fs::path default_onnx_root(const fs::path& rvc_root) {
    return rvc_root / "assets" / "onnx";
}

std::expected<DmlAssetPaths, std::string> resolve_assets(const AssetResolveOptions& options) {
    if (options.model_path.empty()) {
        return std::unexpected("DML 资产解析需要模型路径（--model <file.pth>）");
    }
    DmlAssetPaths paths;
    if (!options.onnx_dir.empty()) {
        paths.onnx_root = options.onnx_dir;
    } else if (!options.rvc_root.empty()) {
        paths.onnx_root = default_onnx_root(options.rvc_root);
    } else {
        // 没有 RVC 包根（自定义 --hubert-dir）：退化为模型目录旁的 onnx/。
        paths.onnx_root = options.model_path.parent_path() / "onnx";
    }

    const auto stem = options.model_path.stem();
    paths.model_dir = paths.onnx_root / stem;
    if (!is_file(paths.model_dir / kNetGOnnxFile)) {
        // 单模型布局（--onnx-dir 直接指向含 net_g.onnx 的目录）兜底。
        if (is_file(paths.onnx_root / kNetGOnnxFile)) {
            paths.model_dir = paths.onnx_root;
        }
    }
    paths.hubert_onnx = find_shared_file(paths.model_dir, paths.onnx_root, kHubertOnnxFile);
    paths.hubert_meta = find_shared_file(paths.model_dir, paths.onnx_root, kHubertMetaFile);
    paths.rmvpe_onnx = find_shared_file(paths.model_dir, paths.onnx_root, kRmvpeOnnxFile);
    paths.rmvpe_meta = find_shared_file(paths.model_dir, paths.onnx_root, kRmvpeMetaFile);
    paths.net_g_onnx = paths.model_dir / kNetGOnnxFile;
    paths.net_g_meta = paths.model_dir / kNetGMetaFile;

    std::vector<std::string> missing;
    const auto check = [&missing](const fs::path& path, const std::string& what) {
        if (!is_file(path)) {
            missing.push_back(std::format("  - {}（{}）", path.string(), what));
        }
    };
    check(paths.hubert_onnx, "HuBERT 图");
    check(paths.rmvpe_onnx, "RMVPE 图");
    if (options.allow_generated_net_g && !fs::exists(paths.net_g_onnx) && !fs::exists(paths.net_g_meta)) {
        paths.net_g_onnx.clear();
        paths.net_g_meta.clear();
    } else {
        check(paths.net_g_onnx, "net_g 图");
        check(paths.net_g_meta, "net_g 签名 meta（必须与模型一起导出）");
    }
    if (!missing.empty()) {
        std::string message =
            std::format("DirectML ONNX 资产缺失（onnx 根目录：{}）：\n", paths.onnx_root.string());
        for (const auto& line : missing) {
            message += line;
            message += "\n";
        }
        message += kExportHint;
        return std::unexpected(message);
    }
    return paths;
}

std::expected<NetGSignature, std::string> load_net_g_signature(const fs::path& meta_path) {
    std::ifstream stream(meta_path, std::ios::binary);
    if (!stream) {
        return std::unexpected(std::format("无法打开 net_g.meta.json：{}", meta_path.string()));
    }
    const std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    json::value parsed;
    try {
        parsed = json::parse(text);
    } catch (const std::exception& error) {
        return std::unexpected(
            std::format("net_g.meta.json 解析失败（{}）：{}", meta_path.string(), error.what()));
    }
    if (!parsed.is_object()) {
        return std::unexpected(std::format("net_g.meta.json 不是 JSON 对象：{}", meta_path.string()));
    }
    const auto& root = parsed.as_object();
    const auto* model_value = member(root, "model");
    if (model_value == nullptr || !model_value->is_object()) {
        return std::unexpected("net_g.meta.json 缺少 model 对象（不是 export_rvc_onnx.py 生成的 meta）");
    }
    const auto& model = model_value->as_object();

    NetGSignature signature;
    const auto assign_string = [&model](std::string_view key, std::string& target) {
        auto value = require_string(model, key);
        if (!value) {
            return value.error();
        }
        target = std::move(*value);
        return std::string{};
    };
    const auto assign_int = [&model](std::string_view key, std::int64_t& target) {
        auto value = require_int(model, key);
        if (!value) {
            return value.error();
        }
        target = *value;
        return std::string{};
    };
    if (const auto error = assign_string("version", signature.version); !error.empty()) {
        return std::unexpected(error);
    }
    if (const auto error = assign_int("f0", signature.f0); !error.empty()) {
        return std::unexpected(error);
    }
    if (const auto error = assign_int("sr", signature.sample_rate); !error.empty()) {
        return std::unexpected(error);
    }
    if (const auto error = assign_int("n_spk", signature.n_spk); !error.empty()) {
        return std::unexpected(error);
    }
    if (const auto error = assign_int("inter_channels", signature.inter_channels); !error.empty()) {
        return std::unexpected(error);
    }
    if (const auto error = assign_int("text_channels", signature.text_channels); !error.empty()) {
        return std::unexpected(error);
    }
    if (const auto error = assign_int("upsample_rate_product", signature.upsample_rate_product);
        !error.empty()) {
        return std::unexpected(error);
    }
    signature.checkpoint = optional_string(model, "checkpoint");
    signature.checkpoint_sha256 = optional_string(model, "checkpoint_sha256");
    if (const auto* size = member(model, "checkpoint_size_bytes");
        size != nullptr && (size->is_int64() || size->is_uint64())) {
        signature.checkpoint_size_bytes = size->to_number<std::int64_t>();
    }
    return signature;
}

std::string signature_mismatch(const NetGSignature& actual, const ExpectedSignature& expected) {
    std::vector<std::string> mismatches;
    const auto compare = [&mismatches](const char* field, const auto& got, const auto& want) {
        if (got != want) {
            if constexpr (std::is_same_v<std::decay_t<decltype(got)>, std::string>) {
                mismatches.push_back(std::format("  - {}: ONNX={} / 模型={}", field, got, want));
            } else {
                mismatches.push_back(std::format("  - {}: ONNX={} / 模型={}", field, got, want));
            }
        }
    };
    compare("version", actual.version, expected.version);
    compare("f0", actual.f0, expected.f0);
    compare("sr", actual.sample_rate, expected.sample_rate);
    compare("n_spk", actual.n_spk, expected.n_spk);
    compare("inter_channels", actual.inter_channels, expected.inter_channels);
    compare("text_channels", actual.text_channels, expected.text_channels);
    compare("upsample_rate_product", actual.upsample_rate_product,
            expected.upsample_rate_product);
    if (mismatches.empty()) {
        return {};
    }
    std::string message =
        "net_g.onnx 与该模型不匹配（ONNX 图必须从同一个 .pth 导出）：\n";
    for (const auto& line : mismatches) {
        message += line;
        message += "\n";
    }
    if (!actual.checkpoint.empty()) {
        message += std::format("ONNX 导出自：{}（{} 字节）\n", actual.checkpoint,
                               actual.checkpoint_size_bytes);
    }
    message +=
        "请对该模型重新导出：python code/lib/rvc/tools/dml/export_rvc_onnx.py "
        "--rvc-root <RVC 包根> --models net_g --net-g-checkpoint <模型.pth>";
    return message;
}

}  // namespace rvc::models::dml
