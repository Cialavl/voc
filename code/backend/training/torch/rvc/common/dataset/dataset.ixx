module;
#include <torch/types.h>

export module rvc.training.dataset;
import std;
import rvc.train;
import rvc.training.features;

export extern "C++" {

// RVC 纯 C++ 训练链：数据集构建器（rvc_train 公共 API）。
//
// 流程（build_dataset）：
//   输入 WAV（任意采样率、单声道/多声道；多声道在 core::load_wav 里平均成单声道）
//   多说话人：options.speaker_root 非空时扫描 <名称>_<id>_<repeat> 子目录（官方
//   tools/multispeaker.py 语义），每个样本带 speaker_id、repeat 作为过采样倍数
//   → 重采样到 options.sample_rate
//   → RVC preprocess.py 预处理（可选，默认开）：
//       48Hz 5 阶 Butterworth 高通（在目标采样率上，scipy 系数离线内嵌；单向 IIR）
//       → 峰值归一化（norm_write 公式：x/peak*(0.9*0.75) + 0.25*x；peak 无效则丢弃该 wav）
//   → 切段（两种模式）：
//       official_slicer=false（默认/旧行为）：按 10ms RMS 能量在低能量点切 3~10s 段；
//       official_slicer=true（官方对齐）：只做高通、不整段归一化 → Slicer2 切片
//         （threshold=-42dB, min_length=1500ms, min_interval=400ms, hop=15ms, max_sil_kept=500ms）
//         → 每个 slice 按 preprocess.py 的 chunk 循环（per=3.7s, overlap=0.3s, tail=4.0s）
//         → 每个 chunk 单独 norm_write（peak 校验 + 峰值归一化），一个 chunk 一个训练样本。
//   → 每段/chunk：
//       16k 重采样 → HuBERT 特征（v2=768 / v1=256，50 Hz）
//                   → RMVPE f0（100 Hz，Hz）→ pitch/pitchf（100 Hz）
//                   → 目标采样率的对数 mel（[n_mels, T100]，官方 mel_processing.py 口径：
//                     center=False + reflect pad (n_fft-hop)/2、sqrt(re²+im²+2e-7)、
//                     ln(clamp(x,2e-6))；n_mels 32k=80 / 40k=125 / 48k=128。
//                     T100 = floor(音频采样数 / hop)，再与 HuBERT×2 / f0 长度取 min 并截到偶数帧）
//   → 对齐：hubert 帧数 × 2 == T100（不足截断到偶数帧）
//   → 二进制写入 <dataset_dir>/feats/，索引写入 <dataset_dir>/manifest.json。
//
// 二进制格式（每段一个文件，little-endian）：
//   magic "RVCFEAT1"(8B) | u32 version=1 | u32 tensor_count
//   每个张量：u16 name_len | name(UTF-8) | u8 ndim | u8 dtype(0=float32, 1=int64)
//             | i64 shape[ndim] | 连续 CPU 裸数据
//
// manifest.json 主要字段：
//   format="rvc_train_dataset", version=1, sample_rate, if_f0, feature_version,
//   hubert_dim, highpass, normalize,
//   mel={n_fft, hop_length, win_length, n_mels, fmin, fmax, center:false}（P0-3 起记录；
//         缺该字段的旧数据集 spec 口径不同，load_sample 会拒绝并提示重建）,
//   official_slicer, official_per_seconds, official_overlap_seconds, official_tail_seconds,
//   multispeaker:true, speakers=[{id,name}]（多说话人时才写）,
//   samples=[{ feats, src, duration, rms, audio_shape, hubert_frames, spec_frames[, speaker_id] }]
//   （多说话人时每条样本额外写 speaker_id；数据集目录同时落官方 multispeaker_manifest.json）
//   （rms = 该段预处理后音频的 RMS，sqrt(mean(x^2))，float64 计算后存 double；
//    audio_shape = 该段预处理后 48k 波形长度 [N]；段特征文件里多存一个 "audio" float32 [N] 张量，
//    供 GAN 判别器的 real 输入。旧 manifest 无 audio_shape 时 load_sample 返回空 audio + has_audio=false）
//
// 注：official_slicer=false 时按旧约定“整段高通+整段归一化再切段”（与官方 preprocess.py
// 的每切片 norm_write 有差异）；official_slicer=true 时严格对齐官方 preprocess.py +
// train/dataset/slicer2.py：整段高通（不整段归一化）→ Slicer2 → 每 chunk norm_write。
// manifest 记录 highpass/normalize/official_* 以便复现。
//
// 设备/精度：device 只用于 HuBERT/RMVPE 推理；特征与落盘统一为 CPU float32/int64。
// 线程安全：build_dataset 内部单线程；load_sample / sample_count 只读，可并发调用。

namespace rvc::train {

class DatasetDirectoryLock;

/// 从数据集 manifest 读逐样本 speaker_id（索引按说话人分组/审计用；
/// 单说话人/旧 manifest 全部返回 0）。
std::expected<std::vector<std::int64_t>, std::string> load_sample_speakers(const std::string& manifest_path);
std::expected<std::vector<SpeakerInfo>, std::string> load_dataset_speakers(const std::string& manifest_path);

struct IndexFeatureGroup {
    std::optional<std::int64_t> speaker_id;
    torch::Tensor features;
};

std::vector<IndexFeatureGroup> group_index_features(
    const std::vector<torch::Tensor>& sample_features, const std::vector<std::int64_t>& sample_speaker_ids);

// A single-speaker experiment has one unsuffixed index, regardless of the training ID.
std::vector<IndexFeatureGroup> group_index_features(
    const std::vector<torch::Tensor>& sample_features, const std::vector<std::int64_t>& sample_speaker_ids,
    bool multispeaker);

enum class DatasetStage { All, Preprocess, Pitch, Hubert, Assemble };

struct DatasetOptions {
    /// 输出目录（不存在则创建；overwrite 时清空旧的 manifest.json 与 feats/）。
    std::string dataset_dir;
    /// 输入 WAV（任意采样率；多声道自动平均成单声道；路径为 UTF-8）。
    std::vector<std::string> wavs;
    /// 多说话人训练集总文件夹（对齐官方 train/preprocess.py --manifest / tools/multispeaker.py）：
    /// 非空时忽略 wavs，改为扫描该目录下的直接子文件夹 <名称>_<id>_<重复次数>（id 0~109，
    /// 重复次数 >=1，同一 id 的名称必须一致），生成 multispeaker_manifest.json，
    /// 每个样本带 speaker_id；repeat 语义 = 该说话人音频在采样中的过采样倍数
    /// （构建时对每个 entry 处理 repeat 次；官方训练侧当前无参考实现，此处按清单字段语义实现）。
    std::string speaker_root;
    /// Explicit upstream-format manifest, mutually exclusive with the other inputs.
    std::string speaker_manifest;
    /// 单说话人素材目录（官方 webui.py:2262-2266「输入训练文件夹路径」的等价物；
    /// 官方 train/preprocess.py:137-194 pipeline_mp_inp_dir 只看目录下直接文件）。
    /// 非空时忽略 wavs；与 speaker_root/wavs 三选一（同时给多个 → 报错）。
    std::string input_dir;
    int single_speaker_id = 0;
    std::string mute_dir;
    /// input_dir 是否递归子目录：false（默认）= 官方 os.listdir 语义；true = C++ 便利超集。
    bool input_dir_recursive = false;
    std::string hubert_weights;  // assets/hubert_base/pytorch_model.bin
    std::string hubert_config;   // assets/hubert_base/config.json
    std::string rmvpe_weights;   // assets/rmvpe/rmvpe.pt（含 f0 且使用 RMVPE 时必需）
    int sample_rate = 48000;     // 目标采样率（spec/mel 用，必须是 100 的整数倍）
    bool if_f0 = true;           // 是否提取 f0/pitch/pitchf（nono 模型可关）
    std::string f0_method = "rmvpe";  // rmvpe / pm
    /// 48Hz 5 阶 Butterworth 高通（RVC preprocess.py；在目标采样率上做）。
    /// 系数的内置采样率：16000/24000/32000/40000/44100/48000；其它采样率请设 false
    /// 或用 tools/ref/dump_dataset_preprocess_ref.py 生成系数后加入 dataset.cpp。
    bool highpass = true;
    /// 峰值归一化（RVC preprocess.py::norm_write：x/peak*(0.9*0.75) + 0.25*x；
    /// peak 非 finite / <=0 / >2.5 时整段丢弃）。
    bool normalize = true;
    std::string version = "v2";  // "v1"(256) / "v2"(768)
    double min_seconds = 3.0;    // 最短段长，更短的丢弃（official_slicer=true 时忽略）
    double max_seconds = 10.0;   // 最长段长，超过 max 自动切（official_slicer=true 时忽略）
    /// 官方 RVC 预处理模式（严格对齐 train/preprocess.py + train/dataset/slicer2.py）：
    ///   解码 → 目标采样率 → 48Hz 高通（options.highpass，不做整段归一化）
    ///   → Slicer2（threshold=-42dB, min_length=1500ms, min_interval=400ms, hop=15ms,
    ///      max_sil_kept=500ms）→ 每个 slice 按 preprocess.py chunk 循环
    ///   → 每个 chunk norm_write（peak 无效则丢弃）→ 一个 chunk 一个训练样本。
    /// true 时忽略 min_seconds/max_seconds；max_seconds_total 仍然生效；
    /// options.normalize 仅对旧路径生效（官方路径固定做逐 chunk norm_write）。
    bool official_slicer = false;
    /// preprocess.py: per。官方 configs/config.py:179 初始默认 3.7；device_config() 在
    /// CPU / 非 fp16（fp32）CUDA / 显存<=4G 时改成 3.0（config.py:238-248）。
    /// 本机 GPU 满足官方 fp16 规则（RTX 50 系、8G），官方 webui 预处理用 3.7，故默认保持 3.7；
    /// 纯 CPU/显存很小的机器可显式传 3.0。
    double official_per_seconds = 3.7;      // preprocess.py: per
    double official_overlap_seconds = 0.3;  // preprocess.py: overlap
    double official_tail_seconds = 4.0;     // preprocess.py: tail = per + overlap
    int max_seconds_total = 0;   // 数据集总时长上限（秒）；0 = 不限制
    torch::Device device = torch::kCPU;  // HuBERT/RMVPE 推理设备
    int directml_adapter = -1;          // >=0 使用指定 DirectML 适配器提取特征
    std::string feature_devices;        // 分阶段提取按清单下标在这些设备间轮转，如 cuda:0,dml:1。
    std::string pitch_devices;          // 可单独指定 RMVPE 设备，对应上游 gpus_rmvpe。
    std::string directml_onnx_dir;       // 可选。默认从 HuBERT 资产位置推导 assets/onnx。
    bool overwrite = false;      // 允许重新发布生成的阶段目录，或重建一键模式的 manifest/feats
    bool publish_snapshot = false; // 一键模式将完整快照发布到 dataset_dir/dataset。
    std::stop_token stop;
    std::int64_t seed = 1234;         // 预留（当前构建过程无随机步骤）
    /// 预处理 / F0 / HuBERT 阶段的并行线程数（官方 webui.py:2207-2214 np7 的等价物）：
    ///   0 = 自动 ceil(hardware_concurrency / 1.5)（官方 slider 默认值 int(ceil(n_cpu/1.5))），1 = 串行。
    ///   - 预处理阶段按输入音频并行（官方 preprocess.py:137-194 multiprocessing n_p）；
    ///   - F0 阶段按样本并行：pm 恒可并行（纯 C++），rmvpe 仅 CPU 设备并行
    ///     （官方 CPU 模式 compute f0.py:198-216 用 n_p 进程；CUDA 按卡起进程，单卡=1）；
    ///   - HuBERT 阶段：官方 extract_hubert_feature.py:79-90 按 n_part（GPU 数）切分，单卡=1，
    ///     故 CUDA 设备强制单线程；CPU 设备允许并行（结果与串行逐位一致，测试覆盖）。
    /// 仅影响分离阶段（Preprocess/Pitch/Hubert）；一键 All 阶段用同口径的分窗口并行预处理。
    int n_process = 0;
    /// Optional settings supplied by a staged feature extraction caller.
    /// A staged F0 method of "none" disables F0.
    std::optional<std::string> staged_f0_method;
    std::optional<std::string> staged_feature_version;
    /// 组装阶段额外写出官方实验目录布局（0_gt_wavs/1_16k_wavs/2a_f0/2b-f0nsf/3_feature*/
    /// + filelist.txt + 可选 config.json），与 C++ 私有 manifest/feats 并存；
    /// 官方口径见 rvc/train/official_dataset.hpp。默认 false = 保持旧产物布局。
    bool emit_official_layout = false;
    /// emit_official_layout 的 config.json 模板（<rvc_root>/configs/<v1|v2>/<32k|40k|48k>.json）。
    /// 非空时按官方 webui.py:1282-1307 复制模板并写 spk_embed_dim/speaker_info；空 = 不写 config.json。
    std::string official_config_template;
};

/// 调用方给的进度快照（只读）；实际进度通过 DatasetLog 上报。
struct DatasetProgress {
    std::string stage;
    int done = 0;
    int total = 0;
    float fraction = 0.0F;
};

struct DatasetSummary {
    int segments = 0;           // 成功写入的段数
    double seconds = 0.0;       // 成功段的总时长
    int skipped = 0;            // 跳过的 wav 数 + 无效段数 + 过短尾段数
    std::string manifest_path;  // UTF-8
    /// 多说话人：说话人数与清单（单说话人时 speakers 为空、speaker_count=1）。
    int speaker_count = 1;
    std::vector<SpeakerInfo> speakers;
    /// 多说话人清单落盘路径（单说话人为空）。
    std::string multispeaker_manifest_path;
    /// Keeps a validated dataset stable while a caller reads its samples.
    std::shared_ptr<const DatasetDirectoryLock> read_lock;
    /// 官方布局产物目录（emit_official_layout=true 时的 filelist.txt 所在目录；否则为空）。
    std::string official_layout_dir;
    /// 官方 filelist.txt 路径（emit_official_layout=true 时）。
    std::string official_filelist_path;
};

/// level: 0=error, 1=warn, 2=info, 3=verbose（逐段进度）。
using DatasetLog = std::function<void(int level, const std::string&)>;

/// 在 options.dataset_dir 中运行一个阶段。预处理记录数据集配置，后续阶段读取该配置并在成功后发布产物。
std::expected<DatasetSummary, std::string> run_dataset_stage(
    const DatasetOptions& options, DatasetStage stage, const DatasetLog& log = {});
std::expected<bool, std::string> preprocessed_dataset_uses_f0(const std::string& dataset_dir);
/// Validates the prepared manifest and the presence of each referenced training feature.
std::expected<DatasetSummary, std::string> validate_prepared_dataset(const std::string& manifest_path,
                                                                    bool staged = false);
/// 构建数据集；失败返回错误字符串（已写入的部分文件保留，便于排查）。
std::expected<DatasetSummary, std::string> build_dataset(const DatasetOptions& options,
                                                         const DatasetProgress& progress,
                                                         const DatasetLog& log);

/// 一段训练样本（均由 load_sample 从磁盘读回，CPU）。
///   hubert: [T50, 768/256] float32（50 Hz，未 ×2）
///   f0:     [T100] float32（Hz，浊音插值后无 0；if_f0=false 时为空）
///   pitch:  [T100] int64（1..255 粗量化；if_f0=false 时为空）
///   pitchf: [T100] float32（Hz；if_f0=false 时为空）
///   spec:   [n_mels, T100] float32（对数 mel；n_mels 32k=80 / 40k=125 / 48k=128）
///   rms:    该段预处理后音频的 RMS（与 manifest 的 rms 字段一致；旧 manifest 缺字段时为 0）
///   audio:  该段预处理后的 48k 单声道 float32 [N]（整段，供 GAN 判别器 real 输入；
///           旧 manifest 无 audio_shape 时为空张量且 has_audio=false，trainer 必须先检查 has_audio）
/// 对齐保证：hubert.size(0) * 2 == spec.size(1) == T100；audio 长度 N == round(duration * sample_rate)。
struct Sample {
    torch::Tensor hubert;
    torch::Tensor f0;
    torch::Tensor pitch;
    torch::Tensor pitchf;
    torch::Tensor spec;
    torch::Tensor audio;
    float rms = 0.0F;
    /// 兼容标记：false = 旧数据集没有存波形（audio 为空张量）。
    bool has_audio = false;
    /// 说话人 id（单说话人数据集恒 0；旧 manifest 无该字段时按 0 读取）。
    std::int64_t speaker_id = 0;
    bool training_repeat = false;
};

/// 预处理单个 WAV（与 build_dataset 内部对整段音频的处理完全一致，供测试/调试用）：
/// 读取 → 重采样到 options.sample_rate（单声道）→ 可选 48Hz 高通 → 可选峰值归一化。
/// 返回 CPU float32 [N]；预处理被拒绝（如归一化 peak 无效）时返回错误。
std::expected<torch::Tensor, std::string> preprocess_audio(const DatasetOptions& options,
                                                           const std::string& wav_path);

/// 读取 manifest 的第 index 段；索引/文件/形状校验失败返回错误。
std::expected<Sample, std::string> load_sample(const std::string& manifest_path, std::size_t index);

/// manifest 里的段数；读不到/解析失败返回 0。
std::size_t sample_count(const std::string& manifest_path);

}  // namespace rvc::train

// RVC 官方训练数据格式互操作（参考仓库 commit 81eed5e；"更新多说话人训练webui，提供cli命令"）。
//
// 官方训练链的目录/文件契约（全部逐行核对过）：
//
//   logs/<exp>/                                     ← 实验目录（webui.py:1170；train/utils.py:372-401）
//   ├─ 0_gt_wavs/<name>.wav                         目标采样率、48Hz 高通+逐 chunk norm_write 后的 float32 WAV
//   │                                               （train/preprocess.py:62-86 norm_write；wavfile.write = IEEE float32）
//   ├─ 1_16k_wavs/<name>.wav                        上面重采样到 16k（preprocess.py:78-85 librosa.resample）
//   ├─ 2a_f0/<name>.wav.npy                         粗音高 int 1..255（extract_f0.py:109-123,146-156）
//   ├─ 2b-f0nsf/<name>.wav.npy                      细音高 Hz float32（同上；先写 nsf 再写 coarse）
//   ├─ 3_feature256/<name>.npy 或 3_feature768/     HuBERT 特征 float32 [T50, C]（extract_hubert_feature.py:56-61,136-138）
//   ├─ config.json                                  train/utils.py:372-401 读取；webui.py:1282-1307 生成
//   │                                               多说话人：model.spk_embed_dim=110 + 顶层 speaker_info（webui.py:1291-1296）
//   ├─ multispeaker_manifest.json                   多说话人清单（tools/multispeaker.py；由 webui 写进实验目录）
//   └─ filelist.txt                                 webui.py:1169-1273 组装；train/utils.py:298-299 解析
//
// filelist.txt 每条记录（train/utils.py:298-299 split("|")；train/data_utils.py:44-97 字段语义）：
//   带 f0（5 字段 / 多说话人 6 字段）：
//     <0_gt_wavs>/<name>.wav | <3_feature*>/<name>.npy | <2a_f0>/<name>.wav.npy | <2b-f0nsf>/<name>.wav.npy | <sid> [| <speaker_name>]
//   不带 f0（3 字段 / 多说话人 4 字段）：
//     <0_gt_wavs>/<name>.wav | <3_feature*>/<name>.npy | <sid> [| <speaker_name>]
//   - 路径是绝对路径，且官方把每个路径里的单个反斜杠写成双写（webui.py:1218-1237 的
//     .replace("\\", "\\\\")）。Windows 接受双分隔符，所以读取时不做反转义（保持原样即可打开）；
//     写盘时按官方同样双写，保证官方 train.py 能解析。
//   - repeat 语义：webui.py:1242 opt.extend([line] * repeat) —— 同一条记录在 filelist 里重复出现，
//     读取侧每一行都是独立样本（不要按路径去重）。
//   - 排序：webui.py:1207 sorted(names) 后按 repeat 展开，最后 shuffle(opt)（webui.py:1271）；
//     读取侧保持文件里的顺序（官方 DataLoader 按行号取样本）。
//
// 本模块只做"读官方产物 / 写官方产物"，不训练官方模型；数值口径与 C++ 私有 manifest 路径完全一致
// （mel 用 training_mel_params_for_sample_rate，hubert 50Hz、pitch/f0 100Hz、对齐规则同 dataset.cpp）。

namespace rvc::train {

// ============================================================================
// filelist.txt
// ============================================================================

/// 官方 filelist 的一条记录（字段位置见文件头注释）。
struct OfficialFilelistEntry {
    std::string wav;           ///< 第 1 字段：0_gt_wavs/<name>.wav
    std::string hubert;        ///< 第 2 字段：3_feature*/<name>.npy
    std::string f0;            ///< 第 3 字段（if_f0）：2a_f0/<name>.wav.npy（粗）
    std::string f0nsf;         ///< 第 4 字段（if_f0）：2b-f0nsf/<name>.wav.npy（细）
    std::int64_t speaker_id = 0;    ///< 带 f0 的第 5 字段 / 不带 f0 的第 3 字段
    std::string speaker_name;  ///< 多说话人才有（带 f0 第 6 字段 / 不带 f0 第 4 字段）
};

struct OfficialFilelist {
    bool if_f0 = true;
    bool multispeaker = false;
    std::vector<SpeakerInfo> speakers;  ///< 多说话人声明（按 id 升序；单说话人为空）
    std::vector<OfficialFilelistEntry> entries;
    std::string path;                   ///< 来源/目标 filelist 路径
};

/// 读官方 filelist.txt：一行一条；空行跳过（官方写入时无结尾换行）；CRLF 兼容。
/// 校验：字段数只能是 3/4/5/6 且全文件一致；sid 必须是非负整数（官方 0~109，但读取侧不强制
/// 上界以免旧数据/单说话人自定义 id 被拒）；多说话人 speaker_name 非空且同一个 id 名字一致。
std::expected<OfficialFilelist, std::string> read_official_filelist(const std::string& path);
std::expected<OfficialFilelist, std::string> load_training_mute_rows(const std::string& manifest_path);

/// 写官方 filelist.txt（字段顺序/双写反斜杠/多说话人 speaker_name 与官方 webui.py:1214-1242 一致）。
std::expected<void, std::string> write_official_filelist(const std::string& path,
                                                        const OfficialFilelist& list);

// ============================================================================
// 官方布局产物（0_gt_wavs / 1_16k_wavs / 2a_f0 / 2b-f0nsf / 3_feature* / filelist.txt / config.json）
// ============================================================================

/// 写 IEEE float32 单声道 WAV（官方 preprocess.py 用 scipy.io.wavfile.write(float32)，
/// 生成 format=3 的 32-bit float WAV；C++ 侧 core::load_audio 可读回）。
std::expected<void, std::string> write_wav_float32(const std::string& path,
                                                   const torch::Tensor& samples,
                                                   int sample_rate);

/// 官方实验目录布局写出选项。
struct OfficialLayoutOptions {
    std::string experiment_dir;   ///< 输出目录（= 官方 logs/<exp>）
    /// filelist.txt 里记录的路径根目录（默认 = experiment_dir）。
    /// 分阶段执行时产物先写在工作目录、最后整体 rename 到目标目录，filelist 必须记目标路径，
    /// 所以这里允许和 experiment_dir 不同。
    std::string filelist_root;
    int sample_rate = 48000;      ///< 目标采样率（0_gt_wavs 的采样率；官方 32k/40k/48k）
    std::string version = "v2";   ///< v1 → 3_feature256；v2 → 3_feature768
    bool if_f0 = true;            ///< 是否写 2a_f0/2b-f0nsf 与 filelist 的 f0 字段
    bool multispeaker = false;    ///< 多说话人：filelist 带 speaker_name；config.json 写 spk_embed_dim=110 + speaker_info
    std::vector<SpeakerInfo> speakers;  ///< 多说话人声明（按 id 升序）
    /// 官方 config_json 模板（<rvc_root>/configs/v1|v2/<32k|40k|48k>.json）。非空时写出
    /// config.json（照 webui.py:1282-1307：复制模板 + 多说话人改 spk_embed_dim/speaker_info）。
    std::string config_template;
    /// 已有多说话人清单（webui.py 会写进实验目录，train_index.py:91-103 读它做逐说话人分组）。
    /// 非空时原样复制到 experiment_dir/multispeaker_manifest.json。
    std::string multispeaker_manifest;
};

/// 一条官方产物（一个 0_gt_wavs chunk 及其全部特征）。
struct OfficialArtifact {
    std::string name;         ///< 文件名主体（不含扩展名），如 "0_0"（单说话人=输入序号_chunk序号）
                              ///< 或 "ms0001_s000_<sha1前10>_0"（多说话人=output_key_chunk序号）
    torch::Tensor audio;      ///< [N] float32 目标采样率（0_gt_wavs；必填）
    torch::Tensor audio16k;   ///< [M] float32 16k（1_16k_wavs；未定义时由 audio 重采样）
    torch::Tensor hubert;     ///< [T50, C] float32（3_feature*）
    torch::Tensor pitch;      ///< [T100] int64 粗音高（if_f0；2a_f0）
    torch::Tensor f0;         ///< [T100] float32 细音高 Hz（if_f0；2b-f0nsf）
    std::int64_t speaker_id = 0;
    std::string speaker_name;
    std::int64_t repeat = 1;       ///< filelist 中该行重复次数（官方 webui.py:1242；默认 1）
};

struct OfficialLayoutSummary {
    std::string filelist_path;
    std::string config_path;
    std::string multispeaker_manifest_path;
    int artifacts = 0;      ///< 写出的 chunk 数
    int filelist_lines = 0; ///< filelist 行数（= artifacts × repeat）
};

/// 流式写出官方布局：create() → 逐条 add() → finish()（finish 写 filelist.txt/config.json）。
/// 线程安全：单线程（调用方串行 add）。同名 name 重复 → 报错（官方按 name 去重/覆盖，这里拒绝）。
class OfficialLayoutWriter {
public:
    static std::expected<std::unique_ptr<OfficialLayoutWriter>, std::string> create(
        const OfficialLayoutOptions& options);
    std::expected<void, std::string> add(const OfficialArtifact& artifact);
    std::expected<OfficialLayoutSummary, std::string> finish(const std::vector<OfficialFilelistEntry>& mute = {});
    ~OfficialLayoutWriter();
    OfficialLayoutWriter(const OfficialLayoutWriter&) = delete;
    OfficialLayoutWriter& operator=(const OfficialLayoutWriter&) = delete;

private:
    struct Impl;
    explicit OfficialLayoutWriter(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// 官方 filelist → 训练样本（等价 train/data_utils.py TextAudioLoader / TextAudioLoaderMultiNSFsid）
// ============================================================================

/// load_official_sample 的口径参数。
struct OfficialSampleOptions {
    int sample_rate = 48000;             ///< 官方 config.data.sampling_rate（wav 采样率必须一致）
    MelParams mel_params;                ///< 与训练循环一致（默认 48k 口径；用 make_official_sample_options 覆盖）
    std::int64_t hubert_dim = 0;              ///< 0 = 不校验；否则校验 3_feature*.npy 的列数（v1=256/v2=768）
    bool require_wav_sample_rate = true; ///< true = wav 采样率必须等于 sample_rate（官方 register 会 raise）
};

/// sample_rate 对应的官方口径（mel 参数按 training_mel_params_for_sample_rate）。
OfficialSampleOptions make_official_sample_options(int sample_rate);

/// 读官方 filelist 的第 index 条 → Sample（CPU）。数值口径：
///   hubert = 3_feature*.npy [T50, C]（不做 ×2；训练前向内部 ×2）
///   f0     = 2b-f0nsf*.npy（Hz），pitch = 2a_f0*.npy（1..255 粗量化），pitchf = f0
///   spec   = 0_gt_wavs wav 按 training_mel_params 算对数 mel [n_mels, T100]（center=False）
///   audio  = 0_gt_wavs wav 原样 float32 [N]（GAN/KL 的 real 输入）
///   对齐：T100 = min(spec 帧数, 2×T50)，向下取偶数（官方 data_utils.py:67-82 取 min 后截断；
///   2×T50 恒为偶数，故与官方等价）。
std::expected<Sample, std::string> load_official_sample(const OfficialFilelist& list,
                                                        std::size_t index,
                                                        const OfficialSampleOptions& options);

// ============================================================================
// 官方 3_feature*.npy 目录 → FAISS 索引特征（train/train_index.py:105-119）
// ============================================================================

/// 从官方 3_feature*.npy 目录收集特征并按说话人分组：
///   - 目录下 *.npy 按文件名排序（train_index.py:105-109 sorted(os.listdir)）；
///   - multispeaker_manifest_path 非空时读清单，stem 命中 output_key 直接取 speaker_id，
///     否则取 stem.rsplit("_", 1)[0]（train_index.py:110-119）；再按 speaker_id 分组；
///   - 清单为空/无匹配 → 单组（speaker_id=nullopt，文件名不带 _spkid 后缀）；
///   - 每个文件都是 [T, 256|768] float32 npy，拼接为 [N, C]（train_index.py:128-129 np.concatenate）。
std::expected<std::vector<IndexFeatureGroup>, std::string> load_official_feature_groups(
    const std::string& feature_dir,
    const std::string& multispeaker_manifest_path = "");

}  // namespace rvc::train

}
