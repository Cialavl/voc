#pragma once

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

#include "rvc/train/dataset.hpp"
#include "rvc/train/features.hpp"

#include <torch/torch.h>

#include <expected>
#include <memory>
#include <string>
#include <vector>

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
    int64_t speaker_id = 0;    ///< 带 f0 的第 5 字段 / 不带 f0 的第 3 字段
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
    int64_t speaker_id = 0;
    std::string speaker_name;
    int64_t repeat = 1;       ///< filelist 中该行重复次数（官方 webui.py:1242；默认 1）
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
    int64_t hubert_dim = 0;              ///< 0 = 不校验；否则校验 3_feature*.npy 的列数（v1=256/v2=768）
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
                                                        size_t index,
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
