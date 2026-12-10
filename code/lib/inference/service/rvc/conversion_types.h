#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace voc {

struct RvcOptions {
	std::string input_wav;
	std::string output_wav;
	std::string rvc_root;     // 含 assets/hubert_base、assets/rmvpe
	std::string model_path;   // RVC .pth
	std::string index_path;   // 可空：空 = 按官方 get_index_path_from_model 规则自动匹配
	int pitch = 0;            // 半音
	// 索引检索比例，官方 WebUI 单次推理默认 0.75（webui.py:1916-1922）；0 = 不检索。
	float index_rate = 0.75F;
	float protect = 0.33F;
	float rms_mix = 1.0F;
	int resample_sr = 0;      // 0 = 不重采样
	int sid = 0;              // 说话人 id
	std::string f0_method = "rmvpe";   // f0 提取方法："rmvpe"（默认）/ "pm"（Praat AC 移植）
	// 输出格式（默认 0 = WAV 16-bit，与旧行为一致）：
	//   0=WAV 16-bit / 1=WAV 24-bit / 2=WAV 32-bit float / 3=FLAC / 4=MP3 / 5=M4A
	// 非 WAV 走 Media Foundation（系统缺编码器时给出可读错误）；mp3/m4a 用 bitrate_kbps。
	int output_format = 0;
	int bitrate_kbps = 192;            // MP3/M4A 码率（32-512 kbps）
	bool use_cuda = false;
	bool automatic_device = false;
	bool use_directml = false;
	int device_index = 0;            // CUDA 卡号（torch::Device(torch::kCUDA, device_index)）
	// 半精度推理：仅 CUDA 生效（CPU 不支持 fp16）；CUDA 分配探测失败回退 CPU 时强制 fp32。
	bool use_fp16 = false;           // 旧语义（保留兼容）：true = 强制 fp16（等价 fp16_mode="on"）
	// fp16 三态（对齐官方 configs/config.py:21-44::get_device_dtype_sm）：
	//   "auto"（默认）= 按 GPU 规则自动判定（sm>6.1 且显存+0.4>=4GiB → fp16；sm==6.1/GTX16 系 → fp32；
	//                    CPU 恒 fp32）；"on" = 强制 fp16；"off" = 强制 fp32。
	//   空串 = 只按旧 bool use_fp16 / 进程偏好决定（旧调用方语义）。旧调用方把 use_fp16 设 true 仍视为 on。
	std::string fp16_mode = "auto";
	// 显式切段分档覆盖：-1 = 自动（按精度/显存档位）；>=1 时在自动档位之后逐项覆盖。
	int x_pad = -1;
	int x_query = -1;
	int x_center = -1;
	int x_max = -1;
	// —— 目录批处理（task-32）：input_wav 为目录时生效，语义对齐 CLI 的
	//    `rvc_cli convert --input <dir> --out-dir <dir> --recursive --overwrite` ——
	bool batch = false;         // 强制按批量模式（否则由 input 是否为目录自动判断）
	bool recursive = false;     // 递归子目录（输出保留相对子目录结构）
	bool overwrite = true;      // 桌面批量默认覆盖同名产物
	std::string output_dir;     // 批处理输出目录（自动创建；为空则报错）
	// >=0：每个文件推理前 torch::manual_seed（与 CLI --seed 一致，批量/单文件结果可逐字节对拍）
	int64_t seed = -1;
	std::vector<std::string> input_files;
};

struct RvcLogLine {
	std::string text;
	int level = 0;   // 与日志页一致：0 普通 1 阶段 3 警告 4 错误 5 成功
};

struct RvcProgress {
	float fraction = 0.0F;
	std::string stage;
};

struct RvcOutcome {
	bool ok = false;
	bool cancelled = false;
	std::string error;
	std::string out_path;            // 单文件产物 / 批量时第一个产物
	float audio_seconds = 0.0F;      // 单文件：输出音频时长；批量：所有产物时长之和
	double elapsed_seconds = 0.0;
	// —— 批量结果（单文件模式下 batch_total=1）——
	bool batch = false;
	int batch_total = 0;
	int batch_ok = 0;
	int batch_skipped = 0;
	int batch_failed = 0;
	std::vector<std::string> out_paths;    // 全部产物（成功写出的）
	std::vector<std::string> failures;     // "<输入文件>：<错误>"
};

} // namespace voc
