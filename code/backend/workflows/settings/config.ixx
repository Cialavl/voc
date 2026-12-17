export module voc.workflows.settings.config;
import std;

export extern "C++" {

// 应用配置：工作区路径发现 + 生成参数 + 轻量持久化（<工作区>\config\settings.ini，跟随工作区，便携）。

namespace voc {

struct AppConfig {
	std::string root;
	std::string models_dir;
	std::string voices_dir;
	std::string output_dir;
	std::string raw_dir;          // 音色工厂素材目录（每个角色一个子目录）
	// RVC 变声（backend/models/torch/rvc/common）：RVC 包资源路径与默认推理参数
	std::string rvc_root;         // RVC 包根目录（含 assets/hubert_base、assets/rmvpe）
	std::string rvc_model;        // 默认 .pth
	std::string rvc_index;        // 可选 .index
	std::string rvc_batch_output_dir; // 空时使用通用输出目录
	int   rvc_pitch = 0;          // 半音
	float rvc_index_rate = 0.75f; // 索引混合率 0..1（官方 WebUI/CLI 默认 0.75）
	float rvc_protect = 0.33f;    // 清辅音保护
	float rvc_rms_mix = 1.0f;     // RMS 混合
	int   rvc_resample_sr = 0;    // 0 = 不重采样
	int   rvc_sid = 0;            // 说话人 id
	int   rvc_f0_method = 0;      // f0 提取方法：0 = rmvpe（默认）, 1 = pm（Praat AC 移植）, 2 = fcpe（torchfcpe 导出图）
	// 输出格式：0=WAV 16-bit（默认，旧行为）/1=WAV 24-bit/2=WAV 32-bit float/3=FLAC/4=MP3/5=M4A
	// （非 WAV 由 Windows Media Foundation 编码）
	int   rvc_output_format = 0;
	int   rvc_bitrate = 192;      // MP3/M4A 码率 kbps（32-512）
	// 半精度三态（对齐官方 get_device_dtype_sm 规则；持久化）：
	//   "auto"（默认）= CUDA 且满足官方规则才开；"on" = 强制开；"off" = 强制关。CPU 恒 fp32。
	std::string rvc_use_fp16 = "auto";
	int   rvc_device = 2;         // 0 = CPU, 1 = CUDA, 2 = 自动, 3 = DirectML（离线）
	int   rvc_device_index = 0;   // 显式 CUDA 或 DirectML 设备编号
	// —— RVC 实时变声页（对齐官方 realtime_gui.py::GUIConfig:46-65；rt_ 前缀避免与离线页冲突）——
	//   设备名沿用官方「友好名」语义（找不到时回退系统默认设备）；独占 = sd.WasapiSettings(exclusive=True)。
	std::string rt_model;             // 实时页 .pth（空 = 沿用变声页 rvc_model）
	std::string rt_index;             // 实时页 .index（空 = 按官方规则自动匹配 added 索引）
	std::string rt_hostapi = "WASAPI";// 音频主机接口
	bool  rt_wasapi_exclusive = false;// WASAPI 独占
	std::string rt_input_device;      // 输入设备标识，兼容旧名称（空 = 默认录音设备）
	std::string rt_output_device;     // 输出设备标识，兼容旧名称（空 = 默认播放设备）
	int   rt_sr_mode = 0;             // 0 = 使用模型采样率（sr_model）/ 1 = 使用设备采样率（sr_device）
	int   rt_pitch = 0;               // 音高 -16..16 半音
	float rt_formant = 0.0f;          // 共振峰 -2..2（官方 formant）
	int   rt_f0_method = 0;           // 0 = rmvpe（官方实时默认）/ 1 = pm / 2 = fcpe
	float rt_index_rate = 0.0f;       // 0..1（官方实时默认 0；离线页默认 0.75）
	float rt_rms_mix = 0.0f;          // 0..1（官方实时默认 0）
	float rt_protect = 0.33f;         // 保留键：实时引擎无 protect 参数（官方 realtime_gui 也没有），与离线页对齐
	double rt_block_time = 0.25;      // 采样长度 0.02..1.5 s（官方 block_time）
	float rt_threshold = -60.0f;      // 响应阈值 -60..0（官方 threhold）
	double rt_crossfade = 0.05;       // 淡入淡出 0.01..0.15 s（官方 crossfade_length）
	double rt_extra_time = 2.5;       // 额外推理时长 0.05..5.0 s（官方 extra_time）
	bool  rt_i_noise_reduce = false;  // 输入降噪（TorchGate）
	bool  rt_o_noise_reduce = false;  // 输出降噪（TorchGate）
	int   rt_mode = 0;                // 0 = 输出变声（vc）/ 1 = 输入监听（im）
	int   rvc_seed = -1;          // 推理复现种子（自加参数，对齐 CLI --seed）；-1 = 不固定
	// 低显存切段覆盖（官方内部 device_config：4GiB 档 1/5/30/32，8GiB 档 3/10/60/65）：
	//   -1 = 自动档（按显存）；>=1 显式覆盖（对应 CLI --x-pad/--x-query/--x-center/--x-max）
	int   rvc_x_pad = -1;
	int   rvc_x_query = -1;
	int   rvc_x_center = -1;
	int   rvc_x_max = -1;
	// RVC 训练页（纯 C++/LibTorch 训练链；首版只微调 net_g + 导出 .pth）
	std::string rvc_train_media;      // 输入素材（mp4/mkv/m4a/wav）
	std::string rvc_train_base_model; // 空时使用 RVC 包中的官方 v2 40k 底模
	std::string rvc_train_discriminator_base;
	std::string rvc_train_dataset;    // 数据集输出目录
	std::string rvc_train_output;     // 模型输出目录
	int   rvc_train_epochs = 3;
	int   rvc_train_batch = 2;
	float rvc_train_lr = 1e-4f;
	int   rvc_train_max_minutes = 2;  // 训练集总时长上限（分钟）；0 = 全量
	int   rvc_train_max_segments = 60;// 0 = 全部
	int   rvc_train_device = 1;       // 0 = CPU, 1 = CUDA, 2 = 所有 CUDA 显卡同步训练
	int   rvc_train_f0_method = 0;    // 0 = RMVPE, 1 = PM
	std::string rvc_train_feature_devices;
	std::string rvc_train_pitch_devices;
	bool  rvc_train_use_gan = true;     // 判别器 GAN 微调（MPD/MSD）
	bool  rvc_train_build_index = true; // 训练后自动构建 faiss IVF index
	bool  rvc_train_hf_teacher = false; // 高频保持：冻结底模对高频 mel 做蒸馏
	float rvc_train_hf_weight = 2.0f;   // 高频蒸馏权重
	bool  rvc_train_official_slicer = true; // 官方 Slicer2 + 每切片 norm_write 预处理
	bool  rvc_train_resume = true;       // 断点续训（默认开；持久化到 settings.ini）
	bool  rvc_train_grad_clip = false;   // 梯度裁剪（默认关 = 官方口径；持久化到 settings.ini）
	float rvc_train_grad_clip_value = 1.0f; // 梯度裁剪阈值（仅在 rvc_train_grad_clip=true 时生效）
	// —— P1-8 训练性能（task-27；默认关 = 旧行为；仅 CUDA 训练生效，CPU 自动回退/置灰）——
	bool  rvc_train_use_amp = false;       // AMP：CUDA fp16 autocast + 手写 GradScaler
	bool  rvc_train_cache_device = false;  // 把数据集张量一次性缓存到训练 device（GPU）
	int   rvc_train_cache_max_mb = 2048;   // GPU 数据缓存预算 MB（0 = 不限制）
	// —— 官方 webui 训练高级参数（INTEGRATION R30/R39 + RVC audit #80/#86/#90）——
	int   rvc_train_save_every = 5;        // save_every_epoch（官方 webui.py:2389-2396，1..50，默认 5）
	bool  rvc_train_save_latest = false;
	bool  rvc_train_save_weights = false;
	float rvc_train_amp_init_scale = 65536.0f;  // AMP GradScaler 初始 scale（官方 65536）
	int   rvc_train_amp_mode = 0;          // 0=自动（官方 get_training_dtype 规则）/ 1=强制开 / 2=强制关
	int   rvc_train_dataset_mode = 0;      // 训练集类型：0=自动 / 1=单说话人目录 / 2=多说话人根 / 3=编辑清单
	int   rvc_train_speaker_id = 0;
	std::string whisper_model;    // ASR 模型（ggml-*.bin）；空 = 不用 ASR
	std::string vad_model;        // Silero VAD（silero_vad.jit）；空 = 能量法
	std::string ctc_model;        // CTC 强制对齐模型（wav2vec2 TorchScript）；空 = 不精修
	std::string ctc_vocab;        // 对应 vocab.json
	bool        segment_asr = true;    // 逐段转写（文本证据）
	bool        recover_missed = true; // 未匹配行回收
	std::string aligner = "v5";          // v5 = 多特征 DP；v4 = 旧对齐（A/B 对照）
	bool        asr_gpu = true;          // ASR 优先用 GPU 模块（voc_ggml_gpu.dll；不可用自动回退 CPU）
	bool        strict_quality = false;  // true = 只收 accepted（质量优先，数量减少）
	double      vad_padding = 0.02;      // 语音岛两端外扩（秒）
	double      vad_min_gap = 0.10;      // 静音合并阈值（秒）
	double      vad_min_speech = 0.25;   // 最短语音岛（秒）
	double      min_confidence = 0.30;
	std::string slice_preset = "standard";  // 切片预设：quick / standard / high（仅记录，参数在下方独立字段）
	std::string vad_preset = "standard";    // 语音段预设：loose / standard / strict（只对应下面 vad_* 三个数；custom = 手调过）
	std::string gen_preset = "standard";    // 生成预设：quick / standard / high

	int   steps = 32;
	float guidance = 4.0f;
	int   method = 0;    // 0 = APG（推荐）, 1 = CFG
	int   encoder = 0;   // 0 = vae_encoder.pt, 1 = vae_encoder_mean.pt
	// GPT-SoVITS v5 语音合成（lib 来自 gsv_cpp 的 gsv_engine）
	std::string gsv_root;        // 开发期 gsv_cpp 工程根；部署无此目录时回退工作区根，模型从 models/gsv 解析
	std::string gsv_models;      // 模型目录（models/gsv/v5turbo 或 v5dev）
	// —— 模型加载：程序目录模型根下的各区块目录（空 = 自动探测）——
	std::string gsv_frontend;      // GSV 文本前端目录（en/ja/ko/zh/g2pw…）
	std::string gsv_uvr;           // GSV/PyMSS 分离模型根（含 roformer/ 等预设子目录）
	std::string gsv_training_base; // GSV 微调底模目录（s2Gv5turbo.pth / s2Gv5dev.pth / vocoder.pth）
	std::string gsv_gpt_weights;
	std::string gsv_sovits_weights;
	std::string gsv_sovits_base;
	std::string gsv_ref_wav;     // 参考音频（3~10 秒 WAV）
	std::string gsv_ref_text;    // 参考音频转录
	std::string gsv_text;        // 待合成文本
	std::string gsv_lang = "zh"; // 待合成文本语言
	std::string gsv_ref_lang;    // 空时沿用 gsv_lang
	std::string gsv_split = "cut5";   // 文本切分方式（cut0..cut5）
	int   gsv_version = 0;       // 0 = v5turbo，1 = v5dev
	int   gsv_seed = 42;
	float gsv_speed = 1.0f;      // 语速（1.0 原速）
	// T2S/CFM 采样参数（与 gsv::Request 对应；官方 WebUI 同款语义）
	int   gsv_top_k = 15;                 // top-k 采样（1..100）
	float gsv_top_p = 1.0f;               // 核采样阈值（0.1..1.0；1.0 = 关闭）
	float gsv_temperature = 1.0f;         // 采样温度（0.5..2.0）
	float gsv_repetition_penalty = 1.35f; // 重复惩罚（1.0..2.0）
	float gsv_fragment_interval = 0.3f;   // 片段间静音（秒；0..1）
	// CFM 采样参数。0 步和负数 CFG 表示使用模型默认值。
	int   gsv_sample_steps = 0;
	float gsv_cfg_rate = -1.0f;
	std::string gsv_use_fp16 = "auto";   // fp16 三态："auto"（默认）/ "on" / "off"（持久化；CPU 恒 fp32）
	int   gsv_device = 1;        // 0 = CPU，1 = CUDA（通过 voc_torch_gpu.dll 执行；不可用回退 CPU）
	int   uvr_device = 2;        // 0 = CPU，1 = CUDA，2 = 自动（GPU 优先，失败回退 CPU）
	int   denoise_device = 2;    // 同上：UVR5 / FRCRN 预处理设备
	// —— 官方 TTS.run / WebUI 高级参数（INTEGRATION G19/G20/G23/G24/G25）——
	int   gsv_batch_size = 1;             // batch T2S：文本 chunk 分组批采样（官方默认 1）
	float gsv_batch_threshold = 0.75f;    // 批分组阈值（官方默认 0.75）
	bool  gsv_split_bucket = true;        // 按长度分桶（官方默认 true）
	bool  gsv_semantic_streaming = false;
	bool  gsv_return_fragment = false;    // 逐文本段返回（官方 TTS.run return_fragment，默认关）
	std::string gsv_cache_dit_mode = "off";  // DiT 缓存：off/auto/f4/f8/f16（官方默认 off）
	int   gsv_cache_dit_fn = -1;          // 只算前 fn 个 block；-1 = 跟随模式
	float gsv_cache_dit_threshold = 0.02f;// 残差阈值 thr
	int   gsv_cache_dit_warmup = 8;       // warmup 步数
	int   gsv_cache_dit_downsample = 4;   // 下采样 ds
	bool  gsv_use_flash_attention = true; // CUDA T2S attention：false 走 LibTorch 数学实现（官方默认 true）
	bool  gsv_use_cuda_graph = true;      // CUDA T2S 单 token 解码图复用（官方 api 默认 true；CPU 无效）
	bool  light_theme = false;
	float font_scale = 1.0f;

	std::string script;
	std::string selected_voice;

	// —— 模型加载：自动探测解析器 ——
	// 约定：手选路径 > 工作区 > 便携包 > 旧布局。
	static std::string program_models_root();          // 工作区或程序目录的 models（不存在返回空）
	static std::string auto_models_dir();              // 龙猫 longcat_3.5b
	static std::string auto_voices_dir();
	static std::string auto_gsv_root();
	static std::string auto_gsv_models(int version);   // 0=v5turbo 1=v5dev
	static std::string auto_gsv_frontend();
	static std::string auto_gsv_uvr();
	static std::string auto_denoise_model(const std::string& gsv_root);
	static std::string auto_asr_dir(const std::string& relative);
	static std::string auto_gsv_training_base();
	static std::string auto_gsv_train_graphs();   // models\gsv\train 优先
	static std::string auto_rvc_root();
	static std::string auto_rvc_model();
	static std::string auto_rvc_index();
	// RVC 推理权重默认查找目录（按优先级）：<rvc_root>/models、<rvc_root>/assets/weights。
	// root 为空或未配置时返回空列表。
	static std::vector<std::string> rvc_model_scan_dirs(const std::string& rvc_root);
	// RVC 推理权重的默认导出目录：当前 RVC 根下优先加载的 models 目录。
	std::string rvc_model_output_dir() const;
	static std::string auto_whisper_model();
	static std::string auto_vad_model();
	static std::string auto_ctc_model();
	static std::string auto_ctc_vocab();

	static AppConfig defaults();      // 仅按工作区推导默认路径（不读设置文件）
	static AppConfig load();          // 发现路径 → 读取设置覆盖
	bool save() const;
	std::string settings_path() const;                          // <root>/config/settings.ini（跟随工作区，便携）
	static std::string settings_path_for(const std::string& root);

	// 预设：只改对应字段，界面负责刷新与提示
	static void apply_gen_preset(AppConfig& c, const std::string& preset);    // steps / guidance / method
	static void apply_slice_preset(AppConfig& c, const std::string& preset);  // 严格 / 置信度 / 段级转写 / 回收
	static void apply_vad_preset(AppConfig& c, const std::string& preset);    // 留白 / 合并 / 最短
	static const char* gen_preset_label(const std::string& preset);
	static const char* slice_preset_label(const std::string& preset);
	static const char* vad_preset_label(const std::string& preset);

	static const char* method_name(int method);       // "apg" / "cfg"
	static const char* encoder_file(int encoder);     // 文件名
	static const char* method_label(int method);      // 界面文案
	static const char* encoder_label(int encoder);
};

} // namespace voc

}
