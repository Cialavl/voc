export module voc.compute.rvc;
import std;
export import rvc.train;
export import rvc.index;

export extern "C++" {
namespace rvc::train {
class DatasetDirectoryLock;

enum class DatasetStage { All, Preprocess, Pitch, Hubert, Assemble };

struct DatasetPlan {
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

std::expected<bool, std::string> preprocessed_dataset_uses_f0(const std::string& dataset_dir);
/// Validates the prepared manifest and the presence of each referenced training feature.
std::expected<DatasetSummary, std::string> validate_prepared_dataset(const std::string& manifest_path,
                                                                    bool staged = false);

/// 官方文件名：<prefix>_<global_step>.pth；if_latest 时固定 <prefix>_2333333.pth。
std::filesystem::path train_checkpoint_path(const std::filesystem::path& dir,
                                            const std::string& prefix,
                                            std::int64_t global_step,
                                            bool if_latest);

/// 在 dir 里找 <prefix>_<数字>.pth 中数字最大者（文件名数字解析失败/无匹配 → nullopt）。
/// 目录不存在也返回 nullopt（不报错）；只有文件系统错误才返回 unexpected。
std::expected<std::optional<std::filesystem::path>, std::string> find_latest_train_checkpoint(
    const std::filesystem::path& dir, const std::string& prefix);

/// 断点续训模式（官方 train/train.py:246-258 的自动 resume 语义）。
enum class TrainResumeMode {
    Off,   ///< 不读检查点（默认，保持 P0-1 之前的训练行为）
    Auto,  ///< 检查点目录里有 G_*.pth 就续训，没有则从头训练（官方默认行为）
    On,    ///< 必须续训：找不到检查点直接报错
};

/// 训练 AMP（fp16 autocast + GradScaler）三态。
/// 官方没有显式开关：train/train.py:45-46 用 get_training_dtype() 由 configs/config.py:21-66
/// 的 GPU 规则自动决定（CUDA 且 SM>6.1、非 GTX 16 系、显存 >=4GiB -> fp16，否则 fp32；无 CUDA -> fp32）。
/// 本实现在 lib 层等价于 rvc::core::precision 的 PrecisionMode。
enum class TrainAmpMode {
    Auto,  ///< 默认：按官方 GPU 规则自动（= configs/config.py::get_training_dtype 口径）
    On,    ///< 强制 fp16 autocast + GradScaler（仅 CUDA 有效；CPU 上回退 fp32 并 warn）
    Off,   ///< 强制 fp32（旧行为）
};


struct TrainPlan {
    /// C++ 私有数据集清单（build_dataset 产出的 manifest.json）。
    /// 与 filelist_path 二选一（filelist_path 非空时优先；两者都空直接报错）。
    std::string manifest_path;
    /// 官方实验目录产物的 filelist.txt（官方 train.py:428-441 / train/utils.py:298-299）。
    /// 非空时按官方字段直接训练（0_gt_wavs + 3_feature* + 2a_f0 + 2b-f0nsf；sample_rate/if_f0/version
    /// 从底模推断，hubert 维度按 version 校验）。见 rvc/train/official_dataset.hpp。
    std::string filelist_path;
    std::string base_model;      // 初始权重（savee .pth，如 assets/weights/f0G48k_infer.pth）
    std::string discriminator_base; // 可选的官方 D 底模，续训优先使用本实验的 D 检查点
    std::string output_model;    // 导出 .pth（savee 格式，torch.save 兼容）
    // —— 多说话人训练（官方 81eed5e 已有：webui.py:1291-1296 spk_embed_dim=110 + filelist 第 sid 字段；
    //    train/train.py:428-441 sid 传入 net_g；train/data_utils.py:44-53,187-208 sid 入 batch）——
    /// emb_g 行数（= 官方 config.spk_embed_dim）：
    ///   0（默认）= 自动：数据集声明了多说话人（manifest speakers / filelist 带 speaker_name）->
    ///      官方固定 110 行（webui.py:1291-1296，见 rvc::train::kOfficialSpkEmbedDim）；
    ///      单说话人 -> 保持底模 emb_g 行数（与旧行为逐位一致）；
    ///   >0 = 显式覆盖（旧 max(id)+1 行为可用它复现）。
    int n_spk = 0;
    /// 导出 savee 的 speaker_info（id,name）；为空时 trainer 从数据集自动读取（多说话人时）。
    /// 非空且 n_spk>0 时按调用方给的列表校验（旧调用点兼容）。
    std::vector<std::pair<std::int64_t, std::string>> speakers;
    int epochs = 10;
    int batch_size = 2;
    double learning_rate = 1e-4;
    double weight_decay = 0.01;
    /// 梯度裁剪阈值（L2 norm）。默认 0 = **不裁剪**，与官方 train.py:510,525
    /// `commons.clip_grad_value_(params, None)`（只统计 gradient norm，不裁剪）一致；
    /// >0 时沿用旧的 clip_grad_norm_ 行为（保留开关）。
    double grad_clip = 0.0;

    // —— 断点续训（官方 train/utils.py::save_checkpoint + train.py:246-258）——
    /// 官方格式检查点目录（写 G_<global_step>.pth / D_<global_step>.pth）。
    /// 空 = 不写检查点、也不读（默认，保持旧行为）；resume != Off 时若为空则默认用
    /// output_model 所在目录（相当于官方的 logs/<exp>/model_dir）。
    std::string checkpoint_dir;
    /// Off（默认）/ Auto（有 ckpt 就续）/ On（必须续）。
    TrainResumeMode resume = TrainResumeMode::Off;
    /// true：固定文件名 G_2333333.pth / D_2333333.pth（官方 if_latest=1），否则 G_<global_step>.pth。
    bool if_latest = false;
    /// 每 N 个 epoch 写一次官方检查点；0 = 跟随 options.save_every。
    int save_every_epoch = 1;
    /// true：保存检查点时另存 savee 推理模型（<output stem>_e<epoch>_s<global_step>.pth）。
    /// 默认 false = 维持原有「每 save_every epoch 覆盖写 output_model」的行为。
    bool save_every_weights = false;
    // —— P1-8 性能：AMP(fp16) 与 GPU 数据缓存 ——
    /// AMP 三态；默认 Auto = 官方 GPU 规则（train/train.py:45-46 get_training_dtype）。
    /// 仅 CUDA 设备可能启用；CPU 上 Auto/On 都回退 fp32 并打 warning。
    TrainAmpMode amp_mode = TrainAmpMode::Auto;
    /// 兼容旧字段：true 等价 amp_mode=On（显式开启）。false 时以 amp_mode 为准。
    bool use_amp = false;
    /// AMP GradScaler 初始 loss scale（官方默认 65536，默认值保持不变）。极短训练（<~8 step）
    /// 在 65536 下可能全部被跳过；可调低（如 512）让短训练也能产生有效 step。仅 use_amp 时生效。
    float amp_init_scale = 65536.0F;
    /// 把数据集张量一次性搬到训练 device（官方 if_cache_data_in_gpu），每 epoch 只搬一次；
    /// 默认关。缓存字节数超过 cache_data_max_mb 时自动回退 CPU 并打 warning。
    bool cache_data_on_device = false;
    /// device 数据缓存预算（MB）；0 = 不限制（仍受显存自然限制）。默认 2048MB。
    int cache_data_max_mb = 2048;
    double lr_decay = 0.999875;  // 官方 train.lr_decay（ExponentialLR，每 epoch 一次）
    float lambda_mel = 45.0F;    // RVC 常用 c_mel
    int max_segments = 0;        // 0 = 全部；MVP 可限制（内存/时间）
    /// 每步随机裁剪的 spec 帧数；0 = 按官方 configs 的 train.segment_size 换算
    /// （32k=12800/320=40 帧、40k=12800/400=32 帧、48k v1=11520/480=24 帧、48k v2=17280/480=36 帧，
    /// 见 rvc::train::training_segment_size_samples；版本取底模 metadata 的 "version"）。
    int segment_frames = 0;
    int save_every = 1;          // 每 N 个 epoch 存一次
    std::int64_t seed = 1234;
    float mel_loss_scale = 1.0F; // 输出 loss 的显示缩放（不影响优化）
    // GAN 微调（移植 RVC 官方 MPD/MSD；判别器权重不落盘，只在训练期用）
    bool use_gan = true;
    float lambda_adv = 1.0F;     // 生成器对抗损失权重（RVC c_adv 通常 1）
    float lambda_fm = 1.0F;      // 特征匹配权重（RVC c_fm=2? 以官方 train.py 为准，集成时校正）
    float disc_lr = 1e-4F;       // 判别器学习率
    int gan_warmup_epochs = 1;   // 前 N 个 epoch 只做 L1（判别器随机初始化，先让生成器稳一下）
    float lambda_rms = 0.5F;     // 响度（RMS）辅助损失权重，抑制训练后音量漂移
    bool use_kl = true;          // 底模含 enc_q 时启用 RVC 官方 KL 损失
    float lambda_kl = 1.0F;      // KL 权重（RVC configs: c_kl=1.0）
    // 高频保持：冻结底模(teacher)对同一输入的输出做高频 mel 蒸馏，防止微调把 12k+ 高频学没
    float lambda_hf = 0.0F;      // 0 = 关闭；建议 1~3
    double hf_cutoff_hz = 0.0;   // 0 = 自动（>=48k: 10000，32k: 8000）
    /// Capture bounded mel previews for progress consumers. Zero disables the copies.
    int mel_preview_interval = 0;
    /// TensorBoard summaries are recorded at steps 0, N, 2N…; zero disables the writer.
    int log_interval = 200;
    std::string tensorboard_dir; // 默认写入检查点目录，没有检查点时写模型同名目录。
};

struct TrainProgress {
    int epoch = 1;       // 1 起
    int epochs = 1;
    int step = 0;        // 当前 epoch 内已完成的 batch 数（1 起）
    int steps = 0;       // 当前 epoch 的 batch 总数
    float loss = 0.0F;        // 当前 step 的 loss
    float mel_loss = 0.0F;    // 当前 step 的 mel L1
    float epoch_loss = 0.0F;  // 当前 epoch 目前为止的平均 loss
    float fraction = 0.0F;    // 总进度 0..1
    std::string stage;        // 阶段文案（"加载数据集" / "训练" / "导出模型"）
    std::int64_t global_step = 0;  // Only nonzero for a completed training batch.
    std::shared_ptr<const TrainMelPreview> preview;
};

/// level: 0=error, 1=warn, 2=info, 3=verbose
using TrainLog = std::function<void(int level, const std::string&)>;
using TrainProgressFn = std::function<void(const TrainProgress&)>;

struct TrainSummary {
    int epochs_done = 0;
    int steps_done = 0;
    float last_loss = 0.0F;
    float last_mel_loss = 0.0F;
    std::string out_path;
    double seconds = 0.0;
    /// 0 = 从头训练；>0 = 从该 epoch 的检查点续训（本次从 epoch+1 开始）。
    int resumed_from_epoch = 0;
    /// 实际使用的检查点目录（为空 = 未启用检查点）。
    std::string checkpoint_dir;
    /// 本次训练是否实际启用了 AMP（CUDA fp16 autocast + GradScaler）。
    bool amp_enabled = false;
    /// 本次实际缓存到 device 的数据量（MB）；0 = 未启用/回退 CPU。
    std::int64_t cached_data_mb = 0;
    /// AMP GradScaler 因非有限梯度跳过的 optimizer step 次数。
    std::int64_t amp_skipped_steps = 0;
    /// 实际执行 optimizer.step() 的生成器步数（被 GradScaler 跳过的步不计入；
    /// 非 AMP 时等于 steps_done）。
    std::int64_t generator_steps_applied = 0;
    /// AMP 决策依据（官方 GPU 规则 / 显式覆盖 / CPU 回退；写日志与 [audit] 用）。
    std::string amp_reason;
    /// 本次训练 emb_g 行数与是否多说话人（savee config[-3] 同口径；runner 审计用）。
    int speaker_rows = 1;
    bool multispeaker = false;
    /// 实际样本来源（"manifest" / "official_filelist"）。
    std::string dataset_source;
};

} // namespace rvc::train
}

export namespace voc::compute {
struct ModelMeta {
    int sample_rate = 48000;
    int if_f0 = 1;
    std::string version = "v2";
    std::string layout_note;   // 官方 download 布局推断说明（savee 布局时为空）
    bool download_layout = false;
};

ModelMeta read_model_meta(const std::string& path);

class RvcSession {
public:
    RvcSession(bool cuda, bool all_devices) : cuda_(cuda), all_devices_(all_devices) {}
    std::expected<rvc::train::DatasetSummary, std::string> prepare(
        const rvc::train::DatasetPlan&, rvc::train::DatasetStage, const rvc::train::DatasetLog&) const;
    std::expected<rvc::train::TrainSummary, std::string> train(
        const rvc::train::TrainPlan&, const rvc::train::TrainProgressFn&,
        const rvc::train::TrainLog&, std::stop_token) const;
private:
    bool cuda_;
    bool all_devices_;
};

// One group owns the feature matrix and trained centroids. Only dimensions and
// file names cross the boundary. Moves transfer ownership within the same binary.
class IndexGroup {
public:
    static std::vector<IndexGroup> load(const std::string& manifest, bool multispeaker, std::stop_token stop);
    IndexGroup(IndexGroup&&) noexcept;
    ~IndexGroup();
    std::optional<std::int64_t> speaker_id;
    std::int64_t rows() const;
    std::int64_t centers() const;
    std::expected<void, std::string> save(const std::filesystem::path&, std::stop_token);
    std::expected<bool, std::string> precluster(const rvc::index::PreclusterOptions&, const rvc::index::BuildLog&);
    std::expected<void, std::string> restore(const std::filesystem::path&);
    std::expected<void, std::string> train(const rvc::index::IvfBuildOptions&, const std::filesystem::path&,
                                          const rvc::index::BuildLog&);
    std::expected<void, std::string> build(const std::filesystem::path&, const rvc::index::IvfBuildOptions&,
                                          const rvc::index::BuildLog&) const;
private:
    struct State;
    explicit IndexGroup(std::unique_ptr<State>);
    std::unique_ptr<State> state_;
};
}
