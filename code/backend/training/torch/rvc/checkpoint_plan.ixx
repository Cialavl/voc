export module voc.training.rvc.checkpoint_plan;
import std;

// RVC 训练检查点目录决策（纯规则模块，仅依赖 std，不链接 Torch / 业务会话实现）。
//
// 不变量（与 docs/backend-refactor-iteration-1.md 2.6 一致）：
//   1. resume=false：永远返回空目录（即使调用方传了显式 checkpoint_dir），后端不读也不写
//      G_/D_ 检查点；本模块不删除任何既有文件。
//   2. resume=true 且显式目录非空：原样使用显式目录；不读取、不被 ckpt_latest.txt 改写，
//      也不产生写指针副作用。
//   3. 仅自动续训（resume=true 且显式目录为空）读取 ckpt_latest.txt（三行：ckpt 目录 /
//      素材路径 / 底模路径）。仅当指针可解析且三行非空、素材与底模都匹配、且指针目录里
//      已有 G_*.pth 时沿用指针目录；否则派生 <输出目录>/ckpt_<stamp>。
//   4. 只有自动续训（resume=true 且未显式指定目录）的决策 should_write_pointer=true；
//      是否真正写指针由调用层（training_session）按训练阶段决定。plan_checkpoint_dir 与
//      choose_checkpoint_dir 都只读、从不写文件。
//
// 决策分两层：plan_checkpoint_dir 是纯函数（输入请求 + 已观察到的指针/目录状态），
// choose_checkpoint_dir 是只读文件系统适配器（读取指针与 G_*.pth 后交给纯函数）。

export extern "C++" {

namespace rvc::train {

/// ckpt_latest.txt 的三行内容（已去掉每行末尾 CR；三行都必须非空）。
struct CheckpointPointer {
    std::string directory;   ///< 上次自动检查点目录（原样使用，不解析为绝对路径）
    std::string media_path;  ///< 训练素材路径
    std::string base_model;  ///< 底模路径
};

/// 指针读取结果；Corrupt 表示文件存在但内容不是合法的三行非空指针。
enum class CheckpointPointerReadStatus { Missing, Unreadable, Corrupt, Parsed };

/// 目录决策所需的请求快照（由 RvcTrainOptions 映射而来）。
struct CheckpointDirRequest {
    bool resume = true;
    std::string explicit_checkpoint_dir;  ///< 非空 = 用户显式指定
    std::string output_model;
    std::string media_path;
    std::string base_model;
};

/// 纯决策观察到的事实（由调用层/只读适配器填充，plan 不再访问文件系统）。
struct CheckpointDirObservation {
    CheckpointPointerReadStatus pointer_status = CheckpointPointerReadStatus::Missing;
    CheckpointPointer pointer;  ///< 仅 Parsed 时参与匹配
    bool generator_checkpoint_present = false;  ///< 指针目录（media/base 匹配时）已有 G_*.pth
};

/// 决策来源。
enum class CheckpointDirOrigin {
    Disabled,       ///< resume=false，不交给后端目录
    Explicit,       ///< 使用显式目录
    ReusedPointer,  ///< 自动续训沿用指针目录
    Derived,        ///< 自动续训回退派生的 ckpt_<stamp>
};

/// 自动续训未沿用指针目录的原因（非 Derived 时恒为 None）。
enum class CheckpointDirFallback {
    None,
    PointerMissing,    ///< ckpt_latest.txt 不存在
    PointerUnreadable, ///< 指针存在但无法打开/读取（如被目录占用、权限不足）
    PointerCorrupt,    ///< 指针不是三行非空文本
    MediaMismatch,     ///< 指针素材与本次请求不同
    BaseModelMismatch, ///< 指针底模与本次请求不同
    GeneratorMissing,  ///< 指针目录不存在或没有 G_*.pth
};

/// 目录决策结果。
struct CheckpointDirDecision {
    std::string directory;  ///< 交给训练后端的目录；仅 Disabled 为空
    CheckpointDirOrigin origin = CheckpointDirOrigin::Disabled;
    CheckpointDirFallback fallback = CheckpointDirFallback::None;
    bool resume_enabled = false;
    bool explicit_directory = false;
    /// 仅自动续训为 true：调用层据此写 ckpt_latest.txt。plan/choose 自身绝不写文件。
    bool should_write_pointer = false;
};

/// 解析指针文本：读取前三行并去掉每行末尾 CR；要求三行齐全且都非空，否则 nullopt。
/// 空行/截断/乱码（如把二进制当文本）返回 nullopt；第三行之后的额外行忽略。
std::optional<CheckpointPointer> parse_checkpoint_pointer(std::string_view text);

/// 序列化指针为写入 ckpt_latest.txt 的三行文本（每行以 LF 结尾）。
std::string format_checkpoint_pointer(const CheckpointPointer& pointer);

/// 自动续训的派生目录：<输出目录>/ckpt_<stamp>，stamp 取输出模型词干并去掉前导 "rvc_"；
/// 词干为空/去掉后为空时用 "run"；输出模型没有父目录时父目录用 "."。
/// 与旧 training_session 的 path_stem/path_parent/path_join 语义一致（分隔符统一为反斜杠）。
std::string derive_checkpoint_dir(const std::string& output_model);

/// ckpt_latest.txt 路径：<输出模型父目录>/ckpt_latest.txt（无父目录时即当前目录下文件名）。
std::string checkpoint_pointer_path(const std::string& output_model);

/// 只读检查目录里是否已有 G_*.pth：忽略目录项与其它文件名；目录不存在/不可遍历返回 false。
bool has_generator_checkpoint(const std::string& dir);

/// 纯决策函数：不访问文件系统、不写任何文件；完整实现上述不变量。
CheckpointDirDecision plan_checkpoint_dir(const CheckpointDirRequest& request,
                                          const CheckpointDirObservation& observation);

/// 只读适配器：仅在自动续训时读取指针与指针目录的 G_*.pth，再调用 plan_checkpoint_dir。
/// resume=false 或显式目录时完全不触碰文件系统；本函数不创建/改写/删除任何文件。
CheckpointDirDecision choose_checkpoint_dir(const CheckpointDirRequest& request);

// ============================================================================
// R06：RVC GAN 训练检查点（G/D）成对记录与恢复选择（纯规则，仅依赖 std）
//
// 背景：G_<step>.pth 与 D_<step>.pth 是分别写出的两个文件；旧逻辑恢复时独立找最新 G、
// 再独立找最新 D，G 写成功而 D 失败（或 D 损坏）时会把不同训练步的 G/D 拼在一起。
//
// 约定：
//   * 训练器每成功发布一次检查点保存，就把本次的 G（以及启用 GAN 时的 D）记录追加到
//     <dir>/train_pairs.txt：每条记录含 save_id（同次保存标识）、kind、global_step、
//     iteration、本次是否启用 GAN（gan_enabled）、文件名、文件字节大小与 FNV-1a 64 摘要。
//     索引只在两个文件都已发布后写入，因此“新 G 落盘、D 写失败”时索引里要么没有新记录，
//     要么只有 G 记录而没有配对的 D 记录。
//   * 恢复时 select_train_checkpoint_pair 从最新记录向旧记录查找第一组“G 文件存在且
//     摘要一致、且（要求 GAN 时）同一 save_id 的 D 元数据匹配且文件摘要一致”的完整对；
//     更新的记录不完整/损坏/不匹配时回退到上一组完整对（FallbackPrevious + note）。
//   * 缺 D 的记录若保存时未启用 GAN（gan_enabled=false，或旧检查点未记录且无 D）：
//     属于“历史非 GAN 转 GAN”，只恢复 G，判别器由调用方明确从随机初始化/判别器底模开始
//     （LegacyNonGan + note），绝不混用任何旧 D。
//   * 要求 GAN 但所有启用 GAN 的 G 都没有完整 D → MissingDiscriminator（调用方报错或回退）。
//   * 没有 train_pairs.txt 的旧目录返回 NoIndex：调用方用 judge_checkpoint_pair 对从
//     G/D 文件元数据读出的记录做同口径判定（旧检查点无 save_id/gan_enabled 字段时兼容）。
// ============================================================================

/// 一次检查点保存的成对索引记录（G 或 D）。
struct TrainPairRecord {
    std::string save_id;         ///< 同次保存标识：同一次保存的 G 与 D 相同
    std::string kind;            ///< "G" / "D"
    std::int64_t global_step = 0;
    std::int64_t iteration = 0;  ///< 保存时的 epoch
    bool gan_enabled = false;    ///< 保存时训练是否启用 GAN（D 恒为 true）
    std::string filename;        ///< 与 train_pairs.txt 同目录的文件名（仅文件名，不含路径）
    std::uint64_t size = 0;      ///< 检查点文件字节数
    std::uint64_t fnv1a64 = 0;   ///< 检查点文件内容 FNV-1a 64 摘要
};

/// 检查点文件的大小与内容摘要。
struct CheckpointFileDigest {
    std::uint64_t size = 0;
    std::uint64_t fnv1a64 = 0;
};

/// 单行成对索引记录的序列化/解析（制表符分隔；解析失败返回 nullopt）。
std::string format_train_pair_record(const TrainPairRecord& record);
std::optional<TrainPairRecord> parse_train_pair_record(std::string_view line);

/// 计算文件的字节数与 FNV-1a 64 摘要；文件不存在/读失败返回 nullopt。
std::optional<CheckpointFileDigest> digest_checkpoint_file(const std::filesystem::path& file);

/// 追加完整记录到 <dir>/train_pairs.txt（逐条写入并 flush；任何写失败返回 false）。
/// 只追加、不改写已有记录；本函数不删除任何检查点文件。
bool append_train_pair_records(const std::filesystem::path& dir, const std::vector<TrainPairRecord>& records);

/// 读取 <dir>/train_pairs.txt 中所有可解析的完整记录（按写入顺序；损坏/截断行跳过）。
std::vector<TrainPairRecord> read_train_pair_records(const std::filesystem::path& dir);

/// 恢复选择结果种类。
enum class TrainPairSelectionStatus {
    NoIndex,               ///< 目录没有 train_pairs.txt（旧目录：调用方走旧逻辑 + judge_checkpoint_pair）
    NoCheckpoint,          ///< 索引存在但没有可用的 G 检查点
    LatestGenerator,       ///< 未要求 GAN：取最新可用 G（不关心 D）
    MatchedPair,           ///< 最新一组完整且元数据匹配的 G/D 对（要求 GAN）
    FallbackPrevious,      ///< 最新记录不完整/损坏/不匹配，已回退到更早的完整状态（note 说明）
    LegacyNonGan,          ///< 最新可用 G 保存时未启用 GAN：只恢复 G，判别器随机/底模初始化
    MissingDiscriminator,  ///< 要求 GAN，但所有启用 GAN 的 G 都没有完整匹配的 D（调用方必须报错）
};

struct TrainPairSelection {
    TrainPairSelectionStatus status = TrainPairSelectionStatus::NoIndex;
    std::filesystem::path generator;      ///< 选中的 G 检查点路径（空 = 无）
    std::filesystem::path discriminator;  ///< 配对的 D 检查点路径（仅 MatchedPair/FallbackPrevious 且要求 GAN）
    std::int64_t global_step = 0;
    std::int64_t iteration = 0;
    std::string save_id;
    std::string note;  ///< 回退/拒绝/历史非 GAN 的可读原因（供日志，不参与逻辑）
};

/// 只读选择最后一组完整且元数据匹配的 G/D 对；不创建/修改/删除任何文件。
/// gan_requested=false 时不要求 D（只取最新可用 G）。
TrainPairSelection select_train_checkpoint_pair(const std::filesystem::path& dir, bool gan_requested);

/// 旧目录（无 train_pairs.txt）时由训练器从 G/D 检查点元数据读出的记录。
struct CheckpointPairMeta {
    bool generator_loadable = false;             ///< G 文件可读且解析成功
    std::optional<bool> g_gan_enabled;           ///< G 的 cpp_meta.gan_enabled；nullopt = 旧格式未记录
    std::int64_t g_global_step = 0;
    std::int64_t g_iteration = 0;
    std::string g_save_id;                       ///< 空 = 旧格式无 save_id
    bool discriminator_present = false;          ///< 目录里存在候选 D 文件
    bool discriminator_loadable = false;         ///< D 文件可读且解析成功
    std::int64_t d_global_step = 0;
    std::int64_t d_iteration = 0;
    std::string d_save_id;
};

enum class LegacyPairVerdict {
    MatchedPair,           ///< G/D 均可读且 global_step/iteration（及非空 save_id）一致
    LegacyNonGan,          ///< D 缺失，且 G 未启用 GAN（或旧格式未记录）：允许随机/底模初始化 D
    DiscriminatorMissing,  ///< D 缺失，但 G 明确记录保存时启用了 GAN（或旧格式无法证明非 GAN）
    DiscriminatorCorrupt,  ///< D 文件存在但损坏不可读
    MetadataMismatch,      ///< G/D 元数据不一致（如新 G 配旧 D）：不得混用
    GeneratorUnreadable,   ///< G 不可读
};

/// 纯判定：旧目录/无索引时对 G/D 元数据做一致性判定（规则与索引选择一致）。
LegacyPairVerdict judge_checkpoint_pair(const CheckpointPairMeta& meta);

} // namespace rvc::train

} // export extern "C++"
