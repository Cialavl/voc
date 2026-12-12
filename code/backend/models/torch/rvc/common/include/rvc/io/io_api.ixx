module;
#include <torch/types.h>

export module rvc.io;
import std;

export extern "C++" {

// RVC 输出音频格式（官方 infer/cli.py --format wav/flac/mp3/m4a 的 C++ 等价）。
//
// WAV：纯 C++ 写出 16-bit PCM / 24-bit PCM / 32-bit float；
// FLAC / MP3 / M4A：Windows Media Foundation（SinkWriter）转码，**不新增链接依赖**
// （mfplat.dll/mfreadwrite.dll 动态加载，GUID 本地 constexpr 定义，接口只走虚表）。

namespace rvc::io {

enum class AudioFormat { Wav, Flac, Mp3, M4a };

/// "wav"/"flac"/"mp3"/"m4a"（大小写不敏感）；未知返回 nullopt。
std::optional<AudioFormat> parse_audio_format(std::string_view text);

/// 小写扩展名（wav/flac/mp3/m4a）。
std::string_view audio_format_name(AudioFormat format);

struct AudioWriteOptions {
    AudioFormat format = AudioFormat::Wav;
    /// WAV 位深：16（PCM，默认，口径与 core::save_wav_pcm16 一致）/ 24（PCM）/ 32（IEEE float）。
    int wav_bits = 16;
    /// MP3/M4A 目标码率（kbps）；FLAC 忽略。默认 192。
    int bitrate_kbps = 192;
};

/// 写单声道音频（samples 为任意 shape 的 float 张量，CPU/GPU 均可）。
///   16-bit PCM：完全复用 core::save_wav_pcm16 的「peak/0.99 缩放 + 向零截断」量化口径；
///   24-bit PCM：同口径 × 2^23；32-bit float：原始 float32（不缩放，避免精度损失）；
///   FLAC：16-bit PCM 输入（无损，解码与 WAV16 逐位一致）；MP3/M4A：16-bit PCM 输入（有损）。
std::expected<void, std::string> write_audio_file(const std::filesystem::path& path,
                                                  const torch::Tensor& samples,
                                                  int sample_rate,
                                                  const AudioWriteOptions& options);

/// 编码已量化的交织 PCM16。保留输入声道与整数值，支持 FLAC、MP3 和 M4A。
std::expected<void, std::string> encode_pcm16_file(const std::filesystem::path& path,
                                                  std::span<const std::int16_t> pcm,
                                                  int sample_rate, int channels,
                                                  AudioFormat format, int bitrate_kbps);

/// Encode interleaved signed 24-bit samples held in int32 containers.
std::expected<void, std::string> encode_flac_pcm24_file(const std::filesystem::path& path,
    std::span<const std::int32_t> pcm, int sample_rate, int channels);

std::expected<void, std::string> write_float_wave_file(const std::filesystem::path& path,
                                                      const torch::Tensor& interleaved,
                                                      int sample_rate, int channels);

std::expected<void, std::string> write_pcm_wave_file(const std::filesystem::path& path,
    const torch::Tensor& interleaved, int sample_rate, int channels, int bits);

/// Media Foundation 编码能力探测：对 flac/mp3/m4a 各试写 0.05s 静音，返回成功格式列表
/// （按失败原因另附 `probe_media_foundation_encoders()` 的明细）。
struct FormatProbeResult {
    std::string format;
    bool available = false;
    std::string detail;
};
std::vector<FormatProbeResult> probe_media_foundation_encoders();

}  // namespace rvc::io

namespace rvc::io {

/// torch.save 反序列化后的通用值。
///
/// pickle 支持的对象都在这里：None/bool/int/float/str/bytes/list/tuple/dict/tensor/global。
/// 容器用 shared_ptr 表示，拷贝 Value 是浅拷贝（与 Python 对象引用语义一致），
/// 因此 unpickler 里的 APPEND/SETITEM 可以直接原地修改。
class Value {
 public:
    enum class Kind { Null, Bool, Int, Double, String, Bytes, List, Tuple, Dict, Tensor, Global, Path };

    Value() = default;

    static Value null() { return Value{}; }
    static Value boolean(bool v) { Value x; x.kind_ = Kind::Bool; x.bool_ = v; return x; }
    static Value integer(std::int64_t v) { Value x; x.kind_ = Kind::Int; x.int_ = v; return x; }
    static Value real(double v) { Value x; x.kind_ = Kind::Double; x.double_ = v; return x; }
    static Value string(std::string v) { Value x; x.kind_ = Kind::String; x.str_ = std::move(v); return x; }
    static Value path(std::string v) { Value x; x.kind_ = Kind::Path; x.str_ = std::move(v); return x; }
    static Value bytes(std::string v) { Value x; x.kind_ = Kind::Bytes; x.str_ = std::move(v); return x; }
    static Value global(std::string module, std::string name) {
        Value x;
        x.kind_ = Kind::Global;
        x.module_ = std::move(module);
        x.name_ = std::move(name);
        return x;
    }
    static Value list(std::vector<Value> items) {
        Value x;
        x.kind_ = Kind::List;
        x.list_ = std::make_shared<std::vector<Value>>(std::move(items));
        return x;
    }
    static Value tuple(std::vector<Value> items) {
        Value x;
        x.kind_ = Kind::Tuple;
        x.list_ = std::make_shared<std::vector<Value>>(std::move(items));
        return x;
    }
    static Value dict() {
        Value x;
        x.kind_ = Kind::Dict;
        x.dict_ = std::make_shared<std::vector<std::pair<Value, Value>>>();
        return x;
    }
    static Value dict(std::vector<std::pair<Value, Value>> items) {
        Value x;
        x.kind_ = Kind::Dict;
        x.dict_ = std::make_shared<std::vector<std::pair<Value, Value>>>(std::move(items));
        return x;
    }
    static Value tensor(torch::Tensor t) { Value x; x.kind_ = Kind::Tensor; x.tensor_ = std::move(t); return x; }

    Kind kind() const { return kind_; }
    bool is_null() const { return kind_ == Kind::Null; }
    bool is_bool() const { return kind_ == Kind::Bool; }
    bool is_int() const { return kind_ == Kind::Int; }
    bool is_double() const { return kind_ == Kind::Double; }
    bool is_string() const { return kind_ == Kind::String; }
    bool is_bytes() const { return kind_ == Kind::Bytes; }
    bool is_list() const { return kind_ == Kind::List; }
    bool is_tuple() const { return kind_ == Kind::Tuple; }
    bool is_dict() const { return kind_ == Kind::Dict; }
    bool is_tensor() const { return kind_ == Kind::Tensor; }
    bool is_global() const { return kind_ == Kind::Global; }
    bool is_sequence() const { return kind_ == Kind::List || kind_ == Kind::Tuple; }

    bool as_bool() const { check(Kind::Bool, "bool"); return bool_; }
    std::int64_t as_int() const;
    double as_double() const;
    const std::string& as_string() const { check(Kind::String, "string"); return str_; }
    const std::string& as_path() const { check(Kind::Path, "path"); return str_; }
    const std::string& as_bytes() const { check(Kind::Bytes, "bytes"); return str_; }
    const std::string& global_module() const { check(Kind::Global, "global"); return module_; }
    const std::string& global_name() const { check(Kind::Global, "global"); return name_; }
    const torch::Tensor& as_tensor() const { check(Kind::Tensor, "tensor"); return tensor_; }
    const std::vector<Value>& as_sequence() const;
    std::vector<Value>& as_sequence_mut();
    const std::vector<std::pair<Value, Value>>& as_dict() const;
    std::vector<std::pair<Value, Value>>& as_dict_mut();

    /// 容器操作（仅 List 的 append 与 Dict 的 set 在 unpickler 中使用）。
    void append(Value item);
    void set(Value key, Value item);
    const Value* find(std::string_view key) const;

    std::string debug(int depth = 0) const;

 private:
    void check(Kind expected, const char* what) const;

    Kind kind_ = Kind::Null;
    bool bool_ = false;
    std::int64_t int_ = 0;
    double double_ = 0.0;
    std::string str_;
    std::string module_;
    std::string name_;
    torch::Tensor tensor_;
    std::shared_ptr<std::vector<Value>> list_;
    std::shared_ptr<std::vector<std::pair<Value, Value>>> dict_;
};

}  // namespace rvc::io

namespace rvc::io {

/// RVC 的 .pth 检查点（Python torch.save 的 dict）。
///
/// 结构（见 train/process_ckpt.py::savee 与 infer/vc/modules.py）：
///   weight    : OrderedDict[str, Tensor]  生成器 state_dict（可能含 weight_g/weight_v）
///   config    : list                      [spec_channels, segment_size, inter_channels, ...]
///   f0        : int                       是否使用音高
///   version   : str                       "v1" / "v2"
///   sr        : int                       采样率
///   info      : str                       训练信息
struct Checkpoint {
    std::unordered_map<std::string, torch::Tensor> weight;
    std::vector<Value> config;
    std::unordered_map<std::string, Value> metadata;
    std::vector<std::string> top_level_keys;
    std::filesystem::path path;
};

/// 读取 .pth（zip + pickle，自实现，不依赖 Python，也不需要 TorchScript 格式）。
std::expected<Checkpoint, std::string> load_checkpoint(const std::filesystem::path& path);

/// 读取任意 torch.save dict 为通用 Value 树（不做 savee 字段解释）。
///
/// 用于官方训练检查点（train/utils.py::save_checkpoint）这类嵌套结构：
///   {model: {name: Tensor}, iteration: int, optimizer: {state, param_groups}, learning_rate: float}
/// 以及任意 dict/list/tuple/标量/Tensor 嵌套。张量统一读成 CPU（保留 dtype）。
std::expected<Value, std::string> load_checkpoint_value(const std::filesystem::path& path);
/// Read a torch ZIP whose first two signature bytes were replaced by a verified format marker.
std::expected<Value, std::string> load_checkpoint_value_with_zip_prefix(
    const std::filesystem::path& path, std::string_view marker);

/// 张量形状的短字符串，如 "(1, 768, 120)"。
std::string format_shape(const torch::Tensor& tensor);

// ============================================================================
// speaker_info（多说话人模型）
//
// 官方 train/process_ckpt.py::savee 在 .pth 里写 "speaker_info"：
//   speaker_info = [{"id": int, "name": str}, ...]     # normalize_speaker_info 过滤后
// 推理侧 infer/vc/modules.py::normalized_speaker_info / infer/cli.py::load_model_metadata
// 用它把说话人 ID 映射成名字；没有该字段时回退到 0..n_spk-1 的滑条。
// ============================================================================
struct SpeakerEntry {
    std::int64_t id = 0;
    std::string name;
};

/// 生成器说话人数：weight["emb_g.weight"] 的行数；缺失时退回 config[15]（spk_embed_dim）。
/// 都没有时返回 0。
std::int64_t speaker_count(const Checkpoint& checkpoint);

/// 解析并规范化 metadata["speaker_info"]（官方语义）：
///   - 逐项要求能取出 {"id": <int-like>, "name": <str-like>}；
///   - 过滤 id < 0 / id >= min(speaker_count, 110) / 空名字 / 重复 id；
///   - 按 id 升序返回。
/// 字段缺失或类型不符时返回空列表（官方同样静默跳过，不报错）。
std::vector<SpeakerEntry> parse_speaker_info(const Checkpoint& checkpoint, std::int64_t speaker_count);

}  // namespace rvc::io

namespace rvc::io {

/// 可直接写出的 RVC 检查点（savee 格式，Python torch.save 兼容）。
struct WritableCheckpoint {
    std::unordered_map<std::string, torch::Tensor> weight;
    std::vector<Value> config;
    std::string info;
    std::string version = "v2";
    std::int64_t sr = 48000;
    std::int64_t f0 = 1;
    /// 可选 sr 覆盖值：官方 merge/extract_small_model 把 UI 的 "48k"/"40k"/"32k" 字符串
    /// 原样写进 sr 字段（官方 savee/trainer 写 int）；需要逐字段对齐官方模型工具时设置。
    /// nullopt = 写整数 sr（savee 规范）。
    std::optional<Value> sr_override;
    /// 可选 speaker_info（官方 savee 顶层字段：list[dict{"id": int, "name": str}]）。
    /// nullopt = 不写该键（单说话人/旧行为）；有值时写在 version 之后（官方字段顺序）。
    std::optional<Value> speaker_info;
};

/// 写 zip + pickle（torch.save 格式）：
///   <stem>/data.pkl、<stem>/byteorder、<stem>/data/<key>
/// 与 io::load_checkpoint 读取的格式一致；Python torch.load 也能直接读。
/// 张量以 CPU contiguous 存储；写失败返回错误字符串。
std::expected<void, std::string> save_checkpoint(const std::filesystem::path& path,
                                                 const WritableCheckpoint& checkpoint);

/// 写任意 torch.save 兼容的嵌套结构（dict/list/tuple/标量/Tensor，Tensor 可出现在任意层级）。
///
/// 用于官方训练检查点格式（{model, iteration, optimizer, learning_rate}，Python torch.load 可读、
/// Python AdamW.load_state_dict 可用）。Tensor 统一 detach 到 CPU contiguous 后写入
/// data/<key>；dict 插入顺序即 pickle 输出顺序（Python 读取后仍是 dict）。
std::expected<void, std::string> save_value_checkpoint(const std::filesystem::path& path,
                                                       const Value& root);
void write_value_checkpoint(std::ostream& stream, const Value& root);

}  // namespace rvc::io

// RVC 模型工具：官方 train/process_ckpt.py 的 C++ 等价实现。
//
//   - merge_models        ：两个 savee 检查点按 alpha 线性插值（官方 webui「模型融合」）
//   - extract_small_model ：从训练检查点 / savee 提取推理权重（去 enc_q、half、官方 config 表）
//
// 工具复用 torch.save 兼容的检查点读写，
// 不依赖 Python / TorchScript。

namespace rvc::io {

/// 权重表：名字 → 张量（CPU，保留原 dtype；可能含训练态 weight_g/weight_v）。
using WeightMap = std::unordered_map<std::string, torch::Tensor>;

/// 读取任意 RVC .pth 的权重与元数据。
///
/// 支持两种官方布局：
///   - savee/webui：{"weight": {...}, "config": [...], "info", "sr", "f0", "version"}
///   - 训练检查点  ：{"model": {...}, "iteration", "optimizer", "learning_rate"}（无 config/metadata）
struct ModelWeights {
    WeightMap weight;
    std::vector<Value> config;
    std::optional<std::int64_t> sr;
    std::optional<std::int64_t> f0;
    std::optional<std::string> version;
    std::optional<std::string> info;
    std::optional<Value> speaker_info;   // 原始 Value（savee 顶层 speaker_info）
    bool from_training_checkpoint = false;
};

std::expected<ModelWeights, std::string> load_model_weights(const std::filesystem::path& path);

/// 官方 show_info 的四个展示字段，保留源检查点写入的采样率和版本格式。
std::expected<std::string, std::string> show_model_info(const std::filesystem::path& path);

/// 修改顶层 info 后写出完整检查点，保留模型权重和其他字段。
std::expected<void, std::string> change_model_info(const std::filesystem::path& path,
                                                  const std::filesystem::path& output,
                                                  std::string info, bool force = false);

/// 从权重推断生成器结构（训练检查点无 config 时用）：
///   版本：enc_p.emb_phone 输入通道 256=v1 / 768=v2；
///   采样率：prod(dec.ups.N 的 kernel 乘积) = sr/100（320→32k、400→40k、480→48k）；
///   f0：是否存在 dec.m_source.l_linear.weight（NSF）。
struct InferredModelInfo {
    std::string version;
    std::int64_t sample_rate = 48000;
    std::int64_t f0 = 1;
};
std::expected<InferredModelInfo, std::string> infer_model_info(const WeightMap& weight);

/// 官方 process_ckpt.extract_small_model 的硬编码 config（18 项，savee 顺序）。
/// sr 只接受 32000/40000/48000；40k 与官方一致、不区分 v1/v2。
std::expected<std::vector<Value>, std::string> official_inference_config(std::int64_t sample_rate,
                                                                          std::string_view version);

/// 官方 normalize_speaker_info：id∈[0,109]、名字非空、去重、按 id 升序；
/// 字段缺失/类型不符的项静默跳过（与官方一致）。返回 list 形式的 Value（可能为空 list）。
Value normalize_speaker_info(const Value& speaker_info);

struct MergeOptions {
    double alpha = 0.5;                  // 官方 webui：alpha × A + (1-alpha) × B
    std::optional<std::string> version;  // 校验/覆盖（默认取 A 的 metadata 或结构推断）
    std::optional<std::int64_t> sr;
    std::optional<std::int64_t> f0;
    std::string info;                    // 官方 merge 的 info 原样写入（可为空）
    bool force = false;                  // out 已存在时是否覆盖
};

std::expected<void, std::string> merge_models(const std::filesystem::path& model_a,
                                              const std::filesystem::path& model_b,
                                              const std::filesystem::path& out_path,
                                              const MergeOptions& options);

struct ExtractOptions {
    std::optional<std::string> version;  // 默认从权重推断/输入 metadata
    std::optional<std::int64_t> sr;
    std::optional<std::int64_t> f0;
    /// 官方默认（中文 i18n 文案，见 process_ckpt.extract_small_model）。
    std::string info = "从训练检查点提取的模型";
    bool half = true;                    // 官方固定 half；false 仅调试用（fp32 权重）
    bool force = false;
};

std::expected<void, std::string> extract_small_model(const std::filesystem::path& model_path,
                                                     const std::filesystem::path& out_path,
                                                     const ExtractOptions& options);

}  // namespace rvc::io

namespace rvc::io {
struct M4aOptions {
    std::string codec = "aac";
    int aac_at_quality = 2;
};
// False allows existing installations without the optional AAC encoder to use Media Foundation.
bool write_pymss_m4a(const std::filesystem::path& path, const torch::Tensor& interleaved,
                     int sample_rate, int kbps, const M4aOptions& options = {});
}

namespace rvc::io {

/// Python 参考导出的张量集合（rvc_cpp/out/ref）。
///
/// 目录里是 manifest.json + 每个张量一个裸 little-endian .bin，
/// 由 tools/ref/dump_reference.py 生成。
struct ReferenceSet {
    std::filesystem::path dir;
    std::unordered_map<std::string, torch::Tensor> tensors;

    bool contains(std::string_view name) const;
    /// 找不到时报错（返回空张量会让测试静默通过，必须显式失败）。
    const torch::Tensor& at(std::string_view name) const;
};

std::expected<ReferenceSet, std::string> load_reference_set(const std::filesystem::path& dir);

}  // namespace rvc::io

}
