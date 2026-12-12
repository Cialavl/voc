export module rvc.index;
import std;

export extern "C++" {

// 官方 RVC 推理侧的「索引自动匹配」（infer/vc/utils.py::get_index_path_from_model 的 C++ 等价）。
//
// 官方语义（infer/vc/utils.py:7-57）：
//   1. experiment = 模型文件名去扩展名后剥掉 _e<N>_s<N> 后缀（大小写不敏感）；
//   2. 在 outside_index_root（assets/indices）、index_root（logs）两侧递归扫描 *.index；
//   3. 跳过名字含 "trained" 的（只用 added_*.index），解析名字末尾的 _spkid<N>；
//   4. 说话人过滤：target 为 None 时只收无 _spkid 的；有 target 时跳过 _spkid 不等的；
//   5. standard_match = 名字以 "{experiment}_added_" 开头，或含 "_{experiment}_v1|v2"；
//      exact_model_match = 模型 stem 出现在索引名里；
//   6. 命中者按 score 元组 (说话人匹配, standard 优先, 根优先级, 最新 mtime, 路径小写) 取最小。
//
// infer/cli.py:138-157 再叠一层：显式 --index 时把文件名里的 "trained" 换成 "added"。

namespace rvc::index {

/// 官方 experiment 名：模型名去目录/扩展名，剥掉 _e<N>_s<N> 后缀（大小写不敏感）。
/// 空输入 / 无文件名 / 剥完为空时返回空串（官方此时直接返回 ""）。
std::string experiment_name_from_model(std::string_view model_path);

/// 官方 resolve_index / modules.py 的 trained→added 替换（只在文件名里替换，大小写敏感）。
std::filesystem::path resolve_added_index_path(const std::filesystem::path& path);

struct IndexMatchOptions {
    /// 候选根目录，按优先级排列（官方 roots = [outside_index_root, index_root]）。
    /// 不存在 / 不是目录的根跳过；目录递归扫描（不跟随符号链接）。
    std::vector<std::filesystem::path> roots;
    /// 目标说话人 ID（官方 target_speaker_id）；nullopt = 官方 None 语义。
    std::optional<std::int64_t> speaker_id;
};

struct IndexMatch {
    std::filesystem::path path;   // 空 = 未找到（官方返回 ""）
    std::string experiment;       // experiment_name_from_model 的结果
    bool standard_match = false;
    bool exact_model_match = false;
    std::optional<std::int64_t> index_speaker_id;
};

/// 官方 get_index_path_from_model 语义；未命中返回 path 为空的 IndexMatch（experiment 仍填）。
IndexMatch find_matching_index(std::string_view model_path, const IndexMatchOptions& options);

/// 由 RVC 根目录 + 模型路径推导默认索引根（按优先级）：
///   <rvc_root>/assets/indices（官方 outside_index_root）→ <rvc_root>/logs（官方 index_root）
///   → 模型所在目录（C++ 便利回退，官方没有；用于索引与模型放一起的社区包）。
/// rvc_root 为空时只用模型目录。返回的根可能不存在（扫描时跳过，便于调用方打印）。
std::vector<std::filesystem::path> default_index_roots(const std::filesystem::path& rvc_root,
                                                       const std::filesystem::path& model_path);

}  // namespace rvc::index

namespace rvc::index {

/// 官方 train/train_index.py 的索引文件名分量。
///
/// 官方命名（train_index.py 的 trained_pattern / added_pattern / added_name）：
///   {trained|added}_IVF{nlist}_Flat_nprobe_{nprobe}_{experiment}_{version}[_spkid{id}].index
/// 其中 experiment 是模型名去掉 _e<N>_s<N> 后缀（见 infer/vc/utils.py 的
/// get_index_path_from_model），version 只有 v1 / v2；speaker_id 只在官方
/// multispeaker_manifest.json 提供说话人 id 时追加。
struct IvfIndexNameParts {
    /// true = trained_*.index（只有 quantizer），false = added_*.index（含全部向量）。
    bool trained = false;
    /// 倒排表数（官方 n_ivf = max(1, min(16*sqrt(N), N//39))）。
    std::int64_t nlist = 0;
    /// 写进文件的 nprobe（官方固定 1）。
    std::int64_t nprobe = 1;
    /// 实验名（官方 experiment_name）。允许包含下划线。
    std::string experiment;
    /// 版本 "v1" / "v2"（解析时归一化为小写）。
    std::string version;
    /// 官方 _spkid<N> 后缀；单说话人（官方 speaker_id is None）时为空。
    std::optional<std::int64_t> speaker_id;
};

/// 按官方命名拼出文件名（不含目录）。experiment / version 为空时省略对应段，
/// speaker_id 有值时追加 _spkid<N>。
std::string make_ivf_index_name(const IvfIndexNameParts& parts);

/// 解析官方命名；不是 added_/trained_ IVF 名称、版本不是 v1|v2、experiment
/// 为空时返回 nullopt。关键字（added/trained/IVF/Flat/nprobe/spkid/v1/v2）
/// 大小写不敏感（对齐官方 re.IGNORECASE），experiment 原样保留；解析从右侧
/// 开始（先剥 _spkid<N>，再取版本，剩下的是可含下划线的 experiment）。
std::optional<IvfIndexNameParts> parse_ivf_index_name(std::string_view file_name);

/// 判断文件名是否是对应 experiment + version 的 IVF 索引（trained/added 都算，
/// 与官方 get_index_path_from_model 的 standard_match 语义一致）。
/// experiment / version 比较大小写不敏感；无法解析时返回 false。
bool matches_index_for_experiment(std::string_view file_name,
                                  std::string_view experiment,
                                  std::string_view version);

}  // namespace rvc::index

}
