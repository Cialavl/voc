export module voc.inference.longcat.assets;
import std;
export import voc.longcat.profile;

// LongCat 资产身份/音色包文件检查（服务实现共享，也可被轻量 CLI 检查直接测试）。
//
// 目的（审查 R15）：普通复用在命中前比较“文件身份”，识别同一路径被覆盖或原子替换：
//   * 模型资产：模型目录下与加载相关的文件 + 所有 dit_lt*_pkg 包内文件；
//   * 参考资产：只用 profile.pt 与 source.txt（引擎加载/参考音编码的输入）。
// 仅更换试听 WAV 不属于参考资产，不应触发引擎重载。
// 身份 = 存在性 + 大小 + 修改时间 + 内容摘要（小文件全量 FNV-1a，大文件首尾采样 + 大小）；
// 内容摘要用于识别“大小与时间戳都被保留”的同路径覆盖。

export namespace voc::inference::longcat::assets {

inline constexpr std::size_t kSampleBytes = 64 * 1024;              // 大文件首尾各采样 64 KiB
inline constexpr std::uintmax_t kFullHashLimit = 8 * 1024 * 1024;   // 不超过该大小则全量哈希

struct FileStamp {
    std::string path;          // 集合内为相对路径（UTF-8）；单文件为传入的路径
    bool present = false;
    std::uintmax_t size = 0;
    std::int64_t modified_ns = 0;
    std::uint64_t digest = 0;  // FNV-1a（见文件头说明）
    bool operator==(const FileStamp&) const = default;
};

struct AssetStamp {
    std::vector<FileStamp> files;
    bool operator==(const AssetStamp&) const = default;
    bool empty() const { return files.empty(); }
};

// 纯函数：FNV-1a 64 位；seed 允许接着上一段结果继续计算（默认 offset basis）。
std::uint64_t fnv1a64(std::span<const std::byte> bytes, std::uint64_t seed = 0xcbf29ce484222325ull);

// 单文件身份；文件不存在或不可读时 present=false。full=true 强制全量哈希（小文件默认已全量）。
FileStamp stamp_file(const std::string& utf8_path, bool full = false);

// 模型资产身份。与 voc_foundation::model_files 的区别：LongCat 的加载输入包含
// umt5_spiece.model 与 dit_lt*_pkg 目录内的权重 blob，需要按目录递归收集。
AssetStamp stamp_model_assets(const std::string& models_dir);

// 参考资产身份：profile.pt + source.txt（全量哈希）。source.wav / from.txt 明确排除。
AssetStamp stamp_voice_assets(const std::string& voice_dir);

// 音色包文件事实（I/O）；可合成/可试听规则见 voc.longcat.profile::assess_voice_assets
// （audio 层纯契约，工作台/CLI/模型入口共享同一份规则）。
// profile_readable：普通文件、非空且可打开；source_text_empty：去首尾空白后为空（读不到按空处理）。
voc::longcat::profile::VoiceAssetFacts inspect_voice_assets(const std::string& voice_dir);

} // namespace voc::inference::longcat::assets
