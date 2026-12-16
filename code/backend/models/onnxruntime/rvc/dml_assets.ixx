export module rvc.models.dml.dml_assets;
import std;

export extern "C++" {

// RVC DirectML ONNX 资产布局与 meta.json 解析（C++ 侧唯一约定点）。
//
// 与 Python 导出工具 code/backend/models/torch/rvc/common/tools/dml/dml_assets.py 严格对应：文件名、目录布局、
// meta.json 字段改动必须两边同步，并在 docs/audit/wave2_dml-integration.md 记录。
//
// 布局（onnx_root 默认 <rvc_root>/assets/onnx）：
//
//   <onnx_root>/hubert.onnx         + hubert.meta.json   （共享，一次前向给 v1/v2）
//   <onnx_root>/rmvpe.onnx          + rmvpe.meta.json    （共享，mel 与 decode 留 CPU）
//   <onnx_root>/manifest.json                            （可选索引，加载不依赖）
//   <onnx_root>/<model_stem>/net_g.onnx + net_g.meta.json（每个 .pth 一张图）
//
// net_g 图把 emb_g 权重/说话人行数烘焙进图，因此必须从要转换的同一个 .pth 导出；
// meta.json 记录 checkpoint 路径/大小/sha256 与六项签名，加载时与 .pth config 对拍。
//
// 本头文件不依赖 torch / ONNX Runtime，可单独使用（CLI 资产预检）。

namespace rvc::models::dml {

std::optional<int> parse_adapter(std::string_view device);

// ---- 文件名常量（与 tools/dml/dml_assets.py 一致）----
inline constexpr const char* kHubertOnnxFile = "hubert.onnx";
inline constexpr const char* kHubertMetaFile = "hubert.meta.json";
inline constexpr const char* kRmvpeOnnxFile = "rmvpe.onnx";
inline constexpr const char* kRmvpeMetaFile = "rmvpe.meta.json";
inline constexpr const char* kNetGOnnxFile = "net_g.onnx";
inline constexpr const char* kNetGMetaFile = "net_g.meta.json";
inline constexpr const char* kManifestFile = "manifest.json";

// ---- 图输入/输出名（导出脚本 input_names/output_names 的镜像）----
inline constexpr const char* kHubertInputName = "input_values";
inline constexpr const char* kHubertV1OutputName = "feat_v1";
inline constexpr const char* kHubertV2OutputName = "feat_v2";
inline constexpr const char* kRmvpeInputName = "mel";
inline constexpr const char* kRmvpeOutputName = "salience";
inline constexpr const char* kNetGOutputName = "audio";

// net_g 输入名（有 f0 / 无 f0 两套；顺序与导出脚本一致）。
inline constexpr const char* kNetGPhone = "phone";
inline constexpr const char* kNetGPhoneLengths = "phone_lengths";
inline constexpr const char* kNetGPitch = "pitch";
inline constexpr const char* kNetGPitchf = "pitchf";
inline constexpr const char* kNetGSid = "sid";
inline constexpr const char* kNetGZNoise = "z_noise";
inline constexpr const char* kNetGSrcNoise = "src_noise";

// RMVPE mel 前端的 32 帧对齐（官方 infer/rmvpe.py:541-562 / C++ models/rmvpe.cpp）。
inline constexpr std::int64_t kRmvpeFrameAlign = 32;

/// 默认 ONNX 资产根：<rvc_root>/assets/onnx。
std::filesystem::path default_onnx_root(const std::filesystem::path& rvc_root);

/// 资产路径集合（只做路径解析；是否齐全由 resolve_assets 负责检查）。
struct DmlAssetPaths {
    std::filesystem::path onnx_root;   ///< 资产根
    std::filesystem::path model_dir;   ///< 含 net_g.onnx 的目录（<onnx_root>/<stem> 或 onnx_root）
    std::filesystem::path hubert_onnx;
    std::filesystem::path hubert_meta;
    std::filesystem::path rmvpe_onnx;
    std::filesystem::path rmvpe_meta;
    std::filesystem::path net_g_onnx;
    std::filesystem::path net_g_meta;
};

struct AssetResolveOptions {
    /// 显式 --onnx-dir（空 = 默认 <rvc_root>/assets/onnx；rvc_root 也为空时用模型目录旁 onnx/）。
    std::filesystem::path onnx_dir;
    /// 由 --hubert-dir 推导的 RVC 包根（可为空）。
    std::filesystem::path rvc_root;
    /// 目标模型 .pth（决定走 <stem>/net_g.onnx）。
    std::filesystem::path model_path;
    bool allow_generated_net_g = false;
    bool require_rmvpe = true;
};

/// 解析并检查必需资产（hubert、按需加载的 rmvpe、net_g 的 onnx 与 net_g.meta.json）是否存在。
/// 失败时返回可读错误（列出缺失路径 + 导出脚本提示）；hubert/rmvpe 的 meta 只提示不报错。
std::expected<DmlAssetPaths, std::string> resolve_assets(const AssetResolveOptions& options);

/// net_g.meta.json 中的模型签名（六项 + 记录信息）。
struct NetGSignature {
    std::string version;                    ///< "v1" / "v2"
    std::int64_t f0 = -1;                   ///< 1 = 使用音高，0 = nono
    std::int64_t sample_rate = 0;
    std::int64_t n_spk = 0;                 ///< emb_g 行数（= .pth config[-3]）
    std::int64_t inter_channels = 0;
    std::int64_t text_channels = 0;         ///< v1=256 / v2=768
    std::int64_t upsample_rate_product = 0; ///< NSF 上采样乘积（48k 通常 480）
    std::string checkpoint;                 ///< 导出时的 .pth 路径（仅记录）
    std::int64_t checkpoint_size_bytes = 0; ///< 导出时 .pth 大小（provenance 记录）
    std::string checkpoint_sha256;          ///< 导出时 .pth sha256（provenance 记录）
};

/// 解析 net_g.meta.json。文件缺失 / JSON 错误 / 必需字段缺失时返回错误。
std::expected<NetGSignature, std::string> load_net_g_signature(
    const std::filesystem::path& meta_path);

/// 期望签名（由 .pth config 构造；用于 DmlBackend::load 校验）。
struct ExpectedSignature {
    std::string version;
    std::int64_t f0 = -1;
    std::int64_t sample_rate = 0;
    std::int64_t n_spk = 0;
    std::int64_t inter_channels = 0;
    std::int64_t text_channels = 0;
    std::int64_t upsample_rate_product = 0;
};

/// 逐字段对比；一致返回空串，否则返回一条可读的不匹配说明（含"重新导出"提示）。
std::string signature_mismatch(const NetGSignature& actual, const ExpectedSignature& expected);

}  // namespace rvc::models::dml

}
