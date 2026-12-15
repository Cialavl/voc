export module gsv.training.dataset;
import std;
import gsv.training.control;
import gsv.training.data;

export extern "C++" {

namespace gsv::train {

std::vector<std::string> dataset_device_names(const PrepareDatasetOptions &options);
PrepareDatasetResult prepare_dataset(const PrepareDatasetOptions &options, const std::function<bool()> &cancelled,
                                     const std::function<void(const DatasetProgress &)> &progress);

}  // namespace gsv::train

// ============================================================================
// gsv_cpp —— src/train/s1_data.hpp
//
// S1（GPT/AR）微调：训练数据特征构建（真实音频 -> 训练张量）
//
// 入口 A（推荐，口官方预处理产物）：--train-s1-data --exp-dir <exp> --out <dir>
//   读 2-name2text.txt（phones）+ 3-bert/<name>.pt（音素级 BERT）+ 6-name2semantic.tsv
//   （25Hz 语义 token），并完整复刻官方 AR/data/dataset.py::Text2SemanticDataset 的过滤：
//     * semantic 帧数 > max_sec*hz（54s*25Hz=1350）丢弃
//     * phoneme 数 > max_sec*hz/2.5（=540）丢弃
//     * phoneme/sec 不在 [min_ps_ratio=3, max_ps_ratio=25] 丢弃
//     * 过滤后 <100 条时按 max(2, int(100/n)) 复制（dataset.py:179-188）
//     * 3-bert 缺失 -> BERT 特征置零（dataset.py:224-231 + collate 零填充）
//
// 入口 B（fallback）：--train-s1-data --manifest <manifest.tsv> --out <dir>
//   manifest.tsv 每行：name<TAB>text<TAB>wav16k_path（前端就地出 phones/bert，ssl.pt+vq.pt 出语义）
//   —— 除 BERT/语义的来源不同外，过滤规则与入口 A 完全一致。
//
// 产物：
//   features.pt   平铺 tensor 序列 [phones_i, bert_i, semantic_i] * N
//                   phones     int64 [Lx]
//                   bert       fp32  [1024, Lx]（已按 word2ph 展开到音素级；缺失时全 0）
//                   semantic   int64 [Ly]（VQ 语义 token，25 Hz）
//   index.tsv     name<TAB>val_flag<TAB>phones_len<TAB>semantic_len
// ============================================================================

namespace gsv::train {

struct S1DataOptions {
    // 二选一：exp_dir 优先；为空时走 manifest
    std::filesystem::path exp_dir;      // 官方预处理产物（2-name2text / 3-bert / 6-name2semantic）
    std::filesystem::path manifest;     // fallback manifest.tsv
    std::filesystem::path base_models;  // ssl.pt / vq.pt / bert.pt 所在目录（默认 v5turbo）
    std::filesystem::path data_dir;     // 前端数据目录（默认 out/models/frontend；symbols.bin 也在这里）
    std::filesystem::path out_dir;      // features.pt + index.tsv
    bool cuda = false;                  // SSL/VQ 是否放 GPU（bert 固定 CPU；exp-dir 模式不使用模型）
    int val_every = 10;                 // 每 N 条取 1 条做验证集（0 = 不取；本地便利，官方无 val split）

    // 官方 AR/data/dataset.py 过滤参数（GPT_SoVITS/configs/s1longer-v2.yaml: max_sec=54；
    // hz=25 来自 webui 设置的 os.environ["hz"]="25hz"）
    double max_sec = 54.0;
    double hz = 25.0;
    double min_ps_ratio = 3.0;
    double max_ps_ratio = 25.0;
    std::filesystem::path phoneme_path, semantic_path;
};

int run_s1_build_data(const S1DataOptions& options, const TrainingControl& control = {});

}  // namespace gsv::train
// ============================================================================
// gsv_cpp —— src/train/s2_data.hpp
//
// S2（SoVITS v5turbo / SynthesizerTrnV3）训练特征构建：
//   A) 官方预处理产物入口（推荐，与官方 loader 逐环节一致）：
//      --train-s2-data --exp-dir <官方 exp 目录> --out <dir>
//      读 2-name2text.txt / 4-cnhubert/<name>.pt / 5-wav32k/<name>.wav，
//      与 module/data_utils.py::TextAudioSpeakerLoaderV4 完全同口径（谱/ mel/时长过滤）
//   B) manifest fallback（无官方产物时）：
//      --train-s2-data --manifest <manifest_s2.tsv> [--models v5turbo] --out <dir>
//      manifest_s2.tsv：name<TAB>text<TAB>wav16k<TAB>wav24k<TAB>wav32k
//      （v4 profile 只用 16k/32k；v3 profile 额外用 24k）
//
// mel 口径（官方 module/data_utils.py:603-608,634-646；TTS.py:159-171）：
//   v4（默认，v4/v5 训练与 v5 推理 mel2 同源）：
//       mel  = 32k / n_fft=1280 / hop=320 / win=1280 / 100 mels / fmin=0 / fmax=None -> 100Hz
//       spec = 32k / n_fft=2048 / hop=640  / win=2048   -> 50Hz（ref_enc 输入 y）
//   v3（历史兼容，TextAudioSpeakerLoaderV3 / TTS.py::mel_fn）：
//       mel  = 24k / n_fft=1024 / hop=256 / win=1024 / 100 mels -> 93.75Hz
//       spec 仍是 32k/2048/640（y 用于 ref_enc，与版本无关）
//   mel = log(clamp(mel_basis @ |STFT|, 1e-5))，再 norm_spec: (x+12)/14*2-1
//
// 产物 features.pt：平铺 [ssl, y(spec), mel, text] * N
//   ssl   [1,768,T]   50Hz（exp-dir：4-cnhubert 原样；manifest：ssl.pt 前向）
//   y     [1,1025,T]  32k 线性频谱（n_fft=2048 / hop=640，raw magnitude）
//   mel   [1,100,Tm]  v4=100Hz（32k/320）或 v3=93.75Hz（24k/256），norm 到 [-1,1]
//   text  [L]         int64 音素 id（symbols2）
// index.tsv 的前五列为 name、val_flag、T、Tm、L。官方实验目录另存复制次数及采样桶长度。
// ============================================================================

namespace gsv::train {

// mel 口径（对应官方两个 loader）
enum class S2MelProfile {
    v4_32k,  // 默认：TextAudioSpeakerLoaderV4 / TTS.py::mel_fn_v4（v5 训练 + 推理 mel2）
    v3_24k,  // 历史兼容：TextAudioSpeakerLoaderV3 / TTS.py::mel_fn
};

struct S2MelConfig {
    std::int64_t sample_rate = 32000;
    std::int64_t n_fft = 1280;
    std::int64_t hop = 320;
    std::int64_t win = 1280;
    std::int64_t n_mels = 100;
    double fmin = 0.0;
    double fmax = 0.0;  // 0 = None（nyquist）；官方 librosa.filters.mel(fmax=None)
};

const S2MelConfig& s2_mel_config(S2MelProfile profile);
const char* s2_mel_profile_name(S2MelProfile profile);
std::optional<S2MelProfile> parse_s2_mel_profile(std::string_view text);
// mel 基矩阵的 bin 数（n_fft/2+1）：v4=641、v3=513
std::int64_t s2_mel_bins(S2MelProfile profile);
// C++ tools/py/export_mel_basis.py 生成的默认文件名
const char* s2_mel_basis_filename(S2MelProfile profile);

struct S2DataOptions {
    // 二选一：exp_dir 优先；为空时走 manifest
    std::filesystem::path exp_dir;   // 官方预处理产物目录
    std::filesystem::path manifest;  // fallback manifest_s2.tsv
    std::filesystem::path base_models;  // ssl.pt 所在目录（manifest 模式用）
    std::filesystem::path data_dir;     // 前端数据目录（symbols.bin 也在这里）
    std::filesystem::path out_dir;
    std::filesystem::path mel_basis;    // [100, bins] fp32 raw bin（export_mel_basis.py 生成）
    S2MelProfile profile = S2MelProfile::v4_32k;
    bool cuda = false;
    int val_every = 10;
    // 官方 loader 时长过滤：0.6 < duration < 54（TextAudioSpeakerLoaderV4:580-593）
    double min_sec = 0.6;
    double max_sec = 54.0;
};

int run_s2_build_data(const S2DataOptions& options, const TrainingControl& control = {});

// 口径对拍用：把同一 wav 的 spec / mel 中间量 dump 成 torch 存档（Python 官方实现逐位对比）
//   输出 dict 顺序：spec [1025,T] / mel_spec [bins,Tm]（matmul 前线性幅度）/
//                   mel_log [100,Tm]（log 压缩后）/ mel_norm [100,Tm]（norm_spec 后）
struct S2ParityDumpOptions {
    std::filesystem::path wav;
    std::filesystem::path out;
    std::filesystem::path mel_basis;
    S2MelProfile profile = S2MelProfile::v4_32k;
};

int run_s2_parity_dump(const S2ParityDumpOptions& options);

}  // namespace gsv::train

}
