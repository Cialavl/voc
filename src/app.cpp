#include "gsv/i18n.hpp"
#include "app.h"

#include <sstream>

#include <imgui_mk/ui/wg2/platform.h>

#include "core/fsutil.h"
#include "core/text.h"
#include "gpu/gsv_gpu_client.h"
#include "rvc/core/precision.hpp"
#include "rvc/io/audio_encoder.hpp"
#include "tools/vocsp/audio_source.h"
#include "tools/vocsp/gpu_whisper.h"
#include "tools/vocsp/wav_io.h"

#include <windows.h>

#include <imgui_mk/ui/wg2/canvas.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <cctype>
#include <format>
#include <fstream>
#include <functional>
#include <limits>
#include <system_error>

namespace voc {
namespace {

double g_epoch = 0.0;

// 读取环境变量并以 UTF-8 返回：CRT 的 getenv 会把中文按 ANSI（GBK）转成窄字节，
// 直接当 UTF-8 用会打不开中文路径；这里统一用宽字符读取再转 UTF-8。
std::string env_utf8(const char* name) {
	const std::wstring wide_name = utf8_to_wide(name);
	wchar_t buffer[32768];
	const DWORD length =
		GetEnvironmentVariableW(wide_name.c_str(), buffer, static_cast<DWORD>(std::size(buffer)));
	if (length == 0 || length >= std::size(buffer)) return {};
	return wide_to_utf8(std::wstring_view(buffer, length));
}

bool is_audio_extension(const std::string& ext) {
	static constexpr const char* kExtensions[] = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".wma"};
	for (const char* item : kExtensions)
		if (ext == item) return true;
	return false;
}

std::string audio_format_label(const std::string& path) {
	std::string ext = path_extension(path);
	if (!ext.empty() && ext.front() == '.') ext.erase(0, 1);
	std::transform(ext.begin(), ext.end(), ext.begin(),
		[](unsigned char c) { return static_cast<char>(std::toupper(c)); });
	return ext;
}

// 非 WAV 试听：解码后的 24k 单声道临时 WAV（按源路径哈希命名，覆盖写）
std::string preview_temp_path(const std::string& source) {
	wchar_t dir[MAX_PATH]{};
	const DWORD length = GetTempPathW(MAX_PATH, dir);
	const std::string base = length > 0 ? wide_to_utf8(std::wstring_view(dir, length)) : std::string(".");
	char name[64];
	const std::size_t hash = std::hash<std::string>{}(source);
	std::snprintf(name, sizeof(name), "voc_preview_%08llx.wav", static_cast<unsigned long long>(hash));
	return path_join(base, name);
}

double now_since_start() {
	if (g_epoch <= 0.0) {
		g_epoch = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
	}
	const double t = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
	return t - g_epoch;
}

// —— 生成进度区间 ——
// 切分完成（plan 事件）6%，采样结束 96%，保存前 98%，完成后 100%。
// 采样占绝大部分耗时，且每段帧数固定（DiT 上下文恒定）→ 每段耗时基本相同，
// 所以总进度 = (已完成段数 + 当前段步进) / 总段数，多段长文本也不会提前跑到 95%。
constexpr float kProgressPlan = 0.06f;
constexpr float kProgressSamplingEnd = 0.96f;

float sampling_progress(const RunState& run, int step) {
	if (run.chunks <= 0) return 0.0f;
	const int done_chunks = std::clamp(run.chunk > 0 ? run.chunk - 1 : 0, 0, run.chunks);
	const float in_chunk = run.steps > 0
		? std::clamp(static_cast<float>(step) / static_cast<float>(run.steps), 0.0f, 1.0f)
		: 0.0f;
	const float overall = std::clamp((static_cast<float>(done_chunks) + in_chunk) / static_cast<float>(run.chunks),
		0.0f, 1.0f);
	return kProgressPlan + (kProgressSamplingEnd - kProgressPlan) * overall;
}

// 日志级别与 LogLine::level 一一对应（0 普通 … 5 成功）
int log_level(tvlib::Level level) {
	switch (level) {
	case tvlib::Level::Info: return 0;
	case tvlib::Level::Stage: return 1;
	case tvlib::Level::Step: return 2;
	case tvlib::Level::Warning: return 3;
	case tvlib::Level::Error: return 4;
	case tvlib::Level::Success: return 5;
	}
	return 0;
}

} // namespace

const char* phase_title(Phase p) {
	switch (p) {
	case Phase::Idle: return "待命";
	case Phase::Starting: return "启动引擎";
	case Phase::Loading: return "加载模型";
	case Phase::Encoding: return "编码参考音";
	case Phase::LoadingDit: return "载入 DiT";
	case Phase::Sampling: return "扩散采样";
	case Phase::Decoding: return "解码波形";
	case Phase::Saving: return "写入文件";
	case Phase::Done: return "完成";
	case Phase::Failed: return "失败";
	case Phase::Cancelled: return "已取消";
	}
	return "";
}

double RunState::now_seconds() { return now_since_start(); }
double GsvState::now_seconds() { return now_since_start(); }

void App::init() {
	cfg = AppConfig::load();
	slice_input = cfg.raw_dir;
	slice_output = path_join(path_join(cfg.output_dir, "longcat"), "slices");
	// 冒烟钩子：指定侧栏入口（模块输出过滤 / GSV 视图 / RVC 页签），便于无头截图验证
	if (const std::string filter = env_utf8("VOC_GUI_RESULTS_FILTER"); !filter.empty()) results_filter = filter;
	if (const std::string view = env_utf8("VOC_GUI_GSV_VIEW"); !view.empty()) gsv_view_request = std::atoi(view.c_str());
	if (const std::string tab = env_utf8("VOC_GUI_RVC_TAB"); !tab.empty()) rvc_tab_request = std::atoi(tab.c_str());
	script = cfg.script.empty() ? std::string() : cfg.script;
	if (script.size() > 14000) script.resize(14000);

	// 选中的 VAE 编码器文件缺失时回退到默认，避免生成阶段才失败
	if (cfg.encoder == 1 && !path_exists(path_join(cfg.models_dir, AppConfig::encoder_file(1)))) {
		cfg.encoder = 0;
		append_log("提示：未找到 vae_encoder_mean.pt，已改用默认编码器 vae_encoder.pt", 3);
	}

	if (!cfg.selected_voice.empty() && path_exists(cfg.selected_voice)) {
		selected_voice = cfg.selected_voice;
	} else {
		cfg.selected_voice.clear();
	}

	rescan_library();
	rescan_results();
	// 冒烟钩子：VOC_GUI_SELECT_RESULT=1 选中第一条输出；也可填文件名片段，选中匹配项
	if (const std::string pick = env_utf8("VOC_GUI_SELECT_RESULT"); !pick.empty()) {
		const auto matches_filter = [&](const ResultItem& item) {
			return results_filter.empty() || item.module == results_filter;
		};
		const ResultItem* target = nullptr;
		if (pick != "1") {
			for (const ResultItem& item : results)
				if (matches_filter(item) && item.name.find(pick) != std::string::npos) { target = &item; break; }
		}
		if (target == nullptr) {
			for (const ResultItem& item : results)
				if (matches_filter(item)) { target = &item; break; }
		}
		if (target != nullptr) select_result(target->path);
	}
	// 冒烟钩子：VOC_GUI_PLAY_RESULT=1 时对当前选中的结果走一次「试听」路径（校验非 WAV 解码 + 临时 WAV）
	if (std::getenv("VOC_GUI_PLAY_RESULT") != nullptr && !selected_result.empty()) {
		std::string play_error;
		if (start_result_playback(play_error)) {
			append_log("试听启动：" + path_filename(clip_path), 0);
		} else {
			append_log("试听失败：" + play_error, 3);
		}
	}
	// RVC 变声页的自动化钩子（与 VOC_GUI_AUTORUN 同思路，便于无人工 GUI 冒烟）
	if (const std::string input = env_utf8("VOC_RVC_INPUT"); !input.empty()) rvc_input = input;
	if (const std::string files = env_utf8("VOC_RVC_INPUTS"); !files.empty()) {
		std::istringstream lines(files);
		for (std::string path; std::getline(lines, path);) {
			if (!path.empty()) rvc_inputs.push_back(std::move(path));
		}
		if (!rvc_inputs.empty()) rvc_input.clear();
	}
	if (!env_utf8("VOC_RVC_AUTORUN").empty()) {
		pending_rvc_autorun = true;
		append_log("RVC 冒烟钩子：VOC_RVC_AUTORUN=1，参数齐备后自动转换", 1);
	}
	// 目录批量冒烟钩子：VOC_RVC_INPUT 指向目录时走批量（VOC_RVC_RECURSIVE / VOC_RVC_OVERWRITE 控制选项）
	if (!env_utf8("VOC_RVC_RECURSIVE").empty()) rvc_batch_recursive = true;
	if (const auto overwrite = env_utf8("VOC_RVC_OVERWRITE"); !overwrite.empty())
		rvc_batch_overwrite = overwrite != "0";
	// 推理进阶参数冒烟钩子（仅测试用；正常使用走 settings.ini 持久化值）
	if (const std::string value = env_utf8("VOC_RVC_SEED"); !value.empty()) cfg.rvc_seed = std::atoi(value.c_str());
	if (const std::string value = env_utf8("VOC_RVC_DEVICE_INDEX"); !value.empty())
		cfg.rvc_device_index = std::atoi(value.c_str());
	if (const std::string value = env_utf8("VOC_RVC_X_PAD"); !value.empty()) cfg.rvc_x_pad = std::atoi(value.c_str());
	if (const std::string value = env_utf8("VOC_RVC_X_QUERY"); !value.empty()) cfg.rvc_x_query = std::atoi(value.c_str());
	if (const std::string value = env_utf8("VOC_RVC_X_CENTER"); !value.empty()) cfg.rvc_x_center = std::atoi(value.c_str());
	if (const std::string value = env_utf8("VOC_RVC_X_MAX"); !value.empty()) cfg.rvc_x_max = std::atoi(value.c_str());
	// 模型工具冒烟钩子：VOC_RVC_TOOL_AUTORUN=merge|extract|show-info|change-info。
	if (const std::string tool = env_utf8("VOC_RVC_TOOL_AUTORUN"); !tool.empty()) {
		pending_rvc_tool_autorun = tool;
		append_log("RVC 模型工具冒烟钩子：VOC_RVC_TOOL_AUTORUN=" + tool, 1);
	}
	// RVC 训练冒烟钩子（仅供自动化验证；正常使用不设置）
	if (const std::string media = env_utf8("VOC_TRAIN_MEDIA"); !media.empty()) cfg.rvc_train_media = media;
	if (const std::string base = env_utf8("VOC_TRAIN_BASE"); !base.empty()) cfg.rvc_train_base_model = base;
	// 自动化钩子：数据集/模型输出目录（避免测试改写用户 settings.ini）
	if (const std::string dataset = env_utf8("VOC_TRAIN_DATASET"); !dataset.empty())
		cfg.rvc_train_dataset = dataset;
	if (const std::string output = env_utf8("VOC_TRAIN_OUTPUT"); !output.empty())
		cfg.rvc_train_output = output;
	if (const std::string epochs = env_utf8("VOC_TRAIN_EPOCHS"); !epochs.empty())
		cfg.rvc_train_epochs = std::max(1, std::atoi(epochs.c_str()));
	if (const std::string minutes = env_utf8("VOC_TRAIN_MINUTES"); !minutes.empty())
		cfg.rvc_train_max_minutes = std::max(0, std::atoi(minutes.c_str()));
	if (const std::string segments = env_utf8("VOC_TRAIN_SEGMENTS"); !segments.empty())
		cfg.rvc_train_max_segments = std::max(0, std::atoi(segments.c_str()));
	if (const std::string device = env_utf8("VOC_TRAIN_DEVICE"); device == "cpu") cfg.rvc_train_device = 0;
	if (!env_utf8("VOC_TRAIN_HF").empty()) cfg.rvc_train_hf_teacher = true;
	if (const std::string w = env_utf8("VOC_TRAIN_HF_WEIGHT"); !w.empty())
		cfg.rvc_train_hf_weight = static_cast<float>(std::atof(w.c_str()));
	if (const std::string slicer = env_utf8("VOC_TRAIN_OFFICIAL_SLICER"); !slicer.empty())
		cfg.rvc_train_official_slicer = std::atoi(slicer.c_str()) != 0;
	if (const std::string value = env_utf8("VOC_TRAIN_SAVE_EVERY"); !value.empty())
		cfg.rvc_train_save_every = std::max(1, std::atoi(value.c_str()));
	if (const std::string value = env_utf8("VOC_TRAIN_AMP_INIT_SCALE"); !value.empty())
		cfg.rvc_train_amp_init_scale = static_cast<float>(std::atof(value.c_str()));
	if (const std::string value = env_utf8("VOC_TRAIN_AMP_MODE"); !value.empty())
		cfg.rvc_train_amp_mode = std::atoi(value.c_str());
	if (const std::string value = env_utf8("VOC_TRAIN_DATASET_MODE"); !value.empty())
		cfg.rvc_train_dataset_mode = std::atoi(value.c_str());
	if (!env_utf8("VOC_TRAIN_AUTORUN").empty()) {
		std::istringstream stages(env_utf8("VOC_TRAIN_STAGE"));
		for (std::string stage; std::getline(stages, stage, ',');) {
			if (stage == "preprocess") rvc_train_autorun_stages.push_back(RvcTrainStage::Preprocess);
			else if (stage == "features") rvc_train_autorun_stages.push_back(RvcTrainStage::Features);
			else if (stage == "model") rvc_train_autorun_stages.push_back(RvcTrainStage::Model);
			else if (stage == "index") rvc_train_autorun_stages.push_back(RvcTrainStage::Index);
		}
		if (rvc_train_autorun_stages.empty()) rvc_train_autorun_stages.push_back(RvcTrainStage::All);
		append_log("RVC 训练冒烟钩子：VOC_TRAIN_AUTORUN=1，参数齐备后自动训练", 1);
	}
	// 实时变声 GUI 接线冒烟钩子：VOC_REALTIME_AUTORUN=1 → 应用启动后自动 start_realtime()
	if (!env_utf8("VOC_REALTIME_AUTORUN").empty()) {
		pending_realtime_autorun = true;
		append_log("RVC 实时变声冒烟钩子：VOC_REALTIME_AUTORUN=1，参数齐备后自动启动", 1);
	}
	// —— GPT-SoVITS v5 合成页（gsv_engine）——
	// 冒烟钩子（仅供自动化验证）：VOC_GSV_* 覆盖参数；VOC_GSV_AUTORUN=1 启动后自动生成一次。
	if (const std::string value = env_utf8("VOC_GSV_MODELS"); !value.empty()) cfg.gsv_models = value;
	if (const std::string value = env_utf8("VOC_GSV_GPT_WEIGHTS"); !value.empty()) cfg.gsv_gpt_weights = value;
	if (const std::string value = env_utf8("VOC_GSV_SOVITS_WEIGHTS"); !value.empty()) cfg.gsv_sovits_weights = value;
	if (const std::string value = env_utf8("VOC_GSV_SOVITS_BASE"); !value.empty()) cfg.gsv_sovits_base = value;
	if (const std::string value = env_utf8("VOC_GSV_REF"); !value.empty()) cfg.gsv_ref_wav = value;
	if (const std::string value = env_utf8("VOC_GSV_TEXT"); !value.empty()) cfg.gsv_text = value;
	if (const std::string value = env_utf8("VOC_GSV_LANG"); !value.empty()) cfg.gsv_lang = value;
	if (const std::string value = env_utf8("VOC_GSV_REF_LANG"); !value.empty()) cfg.gsv_ref_lang = value;
	if (const std::string value = env_utf8("VOC_GSV_SPLIT"); !value.empty()) cfg.gsv_split = value;
	if (const std::string value = env_utf8("VOC_GSV_SPEED"); !value.empty()) cfg.gsv_speed = static_cast<float>(std::atof(value.c_str()));
	if (const std::string value = env_utf8("VOC_GSV_SEED"); !value.empty()) cfg.gsv_seed = std::atoi(value.c_str());
	if (const std::string value = env_utf8("VOC_GSV_DEVICE"); !value.empty()) cfg.gsv_device = value == "cuda" ? 1 : 0;
	// 官方 TTS.run / WebUI 高级参数冒烟钩子（仅测试用；正常使用走 settings.ini 持久化值）
	if (const std::string value = env_utf8("VOC_GSV_BATCH"); !value.empty())
		cfg.gsv_batch_size = std::max(1, std::atoi(value.c_str()));
	if (const std::string value = env_utf8("VOC_GSV_BATCH_THRESHOLD"); !value.empty())
		cfg.gsv_batch_threshold = static_cast<float>(std::atof(value.c_str()));
	if (!env_utf8("VOC_GSV_SPLIT_BUCKET_OFF").empty()) cfg.gsv_split_bucket = false;
	if (!env_utf8("VOC_GSV_SEMANTIC_STREAMING").empty()) cfg.gsv_semantic_streaming = true;
	if (!env_utf8("VOC_GSV_RETURN_FRAGMENT").empty()) cfg.gsv_return_fragment = true;
	if (const std::string value = env_utf8("VOC_GSV_CACHE_DIT"); !value.empty()) cfg.gsv_cache_dit_mode = value;
	if (const std::string value = env_utf8("VOC_GSV_CACHE_DIT_FN"); !value.empty())
		cfg.gsv_cache_dit_fn = std::atoi(value.c_str());
	if (const std::string value = env_utf8("VOC_GSV_CACHE_DIT_THR"); !value.empty())
		cfg.gsv_cache_dit_threshold = static_cast<float>(std::atof(value.c_str()));
	if (const std::string value = env_utf8("VOC_GSV_CACHE_DIT_WARMUP"); !value.empty())
		cfg.gsv_cache_dit_warmup = std::atoi(value.c_str());
	if (const std::string value = env_utf8("VOC_GSV_CACHE_DIT_DS"); !value.empty())
		cfg.gsv_cache_dit_downsample = std::atoi(value.c_str());
	if (!env_utf8("VOC_GSV_FLASH_OFF").empty()) cfg.gsv_use_flash_attention = false;
	if (!env_utf8("VOC_GSV_GRAPH_OFF").empty()) cfg.gsv_use_cuda_graph = false;
	if (cfg.gsv_ref_text.empty()) {
		const std::string ref_text_path =
			path_join(path_join(path_join(cfg.gsv_root, "input"), "ref"), "ref_text.txt");
		if (path_exists(ref_text_path)) cfg.gsv_ref_text = trim_copy(read_text_file(ref_text_path));
	}
	append_log("GPT-SoVITS：模型 " + cfg.gsv_models + (gsv_models_ready() ? "（就绪）" : "（未就绪）"), 0);
	append_log("GPT-SoVITS：参考音 " + cfg.gsv_ref_wav, 0);
	append_log(std::string("GPT-SoVITS：设备 ") + (cfg.gsv_device == 1 ? "CUDA" : "CPU"), 0);
	if (const std::string value = env_utf8("VOC_GSV_AUTORUN"); !value.empty()) {
		gsv_autorun_remaining = std::max(1, std::atoi(value.c_str()));
		pending_gsv_autorun = true;
		append_log("GPT-SoVITS 冒烟钩子：VOC_GSV_AUTORUN=" + std::to_string(gsv_autorun_remaining) +
			"，参数齐备后自动生成", 1);
	}

	// —— task-22：持久化开关（settings.ini）→ 后台 runner 的进程级会话镜像 ——
	// 页面切换时也会同步；这里保证 headless（AUTORUN/无页面绘制）路径也按设置生效。
	set_rvc_fp16_preference(cfg.rvc_use_fp16 == "on" && (cfg.rvc_device == 1 || cfg.rvc_device == 2));
	set_rvc_train_resume_enabled(cfg.rvc_train_resume);
	set_rvc_train_grad_clip_enabled(cfg.rvc_train_grad_clip);
	append_audit("开关回读（settings.ini）：RVC fp16=" + cfg.rvc_use_fp16 +
		" · 训练续训=" + (cfg.rvc_train_resume ? "开" : "关") +
		" · 梯度裁剪=" + (cfg.rvc_train_grad_clip ? "开" : "关") +
		" · GSV fp16=" + cfg.gsv_use_fp16);

	if (selected_voice.empty() && !library.voices.empty()) {
		for (const auto& v : library.voices) {
			if (v.usable()) { select_voice(v.dir); break; }
		}
	} else if (!selected_voice.empty()) {
		select_voice(selected_voice);
	}
	// 音色确定后再选结果：两者共用同一份 clip 缓存，后选者加载波形（显式选中时重新按结果加载）
	if (!selected_result.empty()) {
		select_result(selected_result);
	} else if (!results.empty()) {
		select_result(results.front().path);
	}
	out_name = suggested_out_name();
	read_model_info();

	if (library.voices.empty()) set_status("音色库为空，请检查 " + cfg.voices_dir);
	else set_status("就绪 · 音色库 " + std::to_string(library.voices.size()) + " · "
		+ (engine_ready() ? "点击「加载模型」后开始生成" : "缺模型"));
	append_log("工作区：" + cfg.root, 0);
	append_log("推理引擎：进程内 LibTorch（无需子进程）", 0);
	if (engine_ready()) append_log("模型：" + model_summary() + "（点击「加载模型」后开始生成）", 0);
	else append_log("模型目录缺失：" + cfg.models_dir, 4);
}

void App::shutdown() {
	save_settings();
	stop_realtime();
	runner.cancel();
	factory_runner.cancel();
	slice_runner.cancel();
	rvc_runner.cancel();
	rvc_train_runner.cancel();
	gsv_runner.cancel();
	stop_gsv_gpu();
	if (gsv_gpu_handle != nullptr) {
		gpu::gsv_gpu_client().destroy(gsv_gpu_handle);
		gsv_gpu_handle = nullptr;
	}
}

void App::save_settings() {
	cfg.script = script;
	cfg.selected_voice = selected_voice;
	cfg.save();
}

bool App::open_path(const std::string& path) {
	std::string error;
	if (Mk::wg2::revealInExplorer(path, &error)) return true;
	const std::string detail = error.empty() ? path : error;
	// 受限环境（沙箱/启动器作业）里系统会拒绝访问资源管理器：把路径放进剪贴板，至少能手动粘贴
	const bool copied = Mk::wg2::setClipboardText(path);
	append_log("打开目录失败：" + path + "（" + detail + "）" + (copied ? "；路径已复制到剪贴板" : ""), 3);
	toast(std::string("打开失败") + (copied ? "（路径已复制）" : "") + "：" + detail);
	return false;
}

void App::set_status(std::string text) {
	status = std::move(text);
}

void App::log_ui(std::string text, int level) {
	append_log(std::move(text), level);
}

void App::toast(std::string text) {
	pending_toast_ = text;
	set_status(text);
}

std::string App::take_toast() {
	std::string s;
	s.swap(pending_toast_);
	return s;
}

void App::append_log(std::string text, int level) {
	// 无控制台窗口时的排查手段：VOC_LOG_FILE=<路径> 把运行日志同步落到文件
	static const std::string log_path = [] {
		const char* env = std::getenv("VOC_LOG_FILE");
		return env ? std::string(env) : std::string();
	}();
	if (!log_path.empty()) {
		std::ofstream f(to_path(log_path), std::ios::app);
		if (f) f << text << '\n';
	}

	LogLine l;
	l.text = std::move(text);
	l.level = level;
	l.at = now_since_start();
	log_lines.push_back(std::move(l));
	while (log_lines.size() > 600) log_lines.pop_front();
}

void App::append_audit(std::string text) { append_log("[audit] " + std::move(text), 3); }

void App::append_audit_once(const std::string& key, std::string text) {
	if (std::find(audit_keys_.begin(), audit_keys_.end(), key) != audit_keys_.end()) return;
	audit_keys_.push_back(key);
	append_audit(std::move(text));
}

const VoiceProfile* App::voice() const {
	return library.find(selected_voice);
}

const ResultItem* App::result() const {
	for (const auto& r : results)
		if (r.path == selected_result) return &r;
	return nullptr;
}

bool App::engine_ready() const {
	return is_directory(cfg.models_dir) && path_exists(path_join(cfg.models_dir, "text_encoder.pt"));
}

void App::read_model_info() {
	model_pkg_name_.clear();
	model_lt_ = 0;
	model_tl_ = 0;
	if (!is_directory(cfg.models_dir)) return;
	for (const auto& e : list_directory(cfg.models_dir)) {
		if (!e.directory) continue;
		if (e.name.rfind("dit_lt", 0) != 0 || e.name.find("_pkg") == std::string::npos) continue;
		model_pkg_name_ = e.name;
		std::ifstream f(to_path(path_join(e.path, "shape.txt")));
		std::int64_t lt = 0, tl = 0;
		if (f >> lt >> tl) {
			model_lt_ = static_cast<int>(lt);
			model_tl_ = static_cast<int>(tl);
		}
		break;
	}
}

std::string App::model_summary() const {
	std::string s = model_pkg_name_.empty() ? path_filename(cfg.models_dir) : model_pkg_name_;
	if (model_lt_ > 0 && model_tl_ > 0) s += std::format(" · LT={} TL={}", model_lt_, model_tl_);
	return s;
}

ModelStatus App::model_status() const {
	ModelStatus st;
	st.dir = cfg.models_dir;
	st.dir_exists = is_directory(st.dir);

	// 文件清单：4 个必需项 + 另一个 VAE 编码器（非当前编码器仅展示，required=false）。
	// 顺序固定（text encoder → 两个 VAE 编码器 → VAE 解码器 → sentencepiece），设置页按行展示。
	auto add_file = [&st](const char* name, bool required) {
		ModelFileInfo info;
		info.name = name;
		info.required = required;
		if (!st.dir.empty()) {
			const std::string full = path_join(st.dir, name);
			info.present = path_exists(full);
			if (info.present) {
				// 中文路径必须经 to_path 转宽字符，否则 file_size 会按 ANSI 解读
				std::error_code ec;
				const auto bytes = std::filesystem::file_size(to_path(full), ec);
				info.bytes = ec ? 0 : static_cast<std::uint64_t>(bytes);
			}
		}
		st.files.push_back(std::move(info));
	};
	add_file("text_encoder.pt", true);
	add_file("vae_encoder.pt", cfg.encoder == 0);
	add_file("vae_encoder_mean.pt", cfg.encoder == 1);
	add_file("vae_decoder.pt", true);
	add_file("umt5_spiece.model", true);

	if (!st.dir_exists) {
		st.issues.push_back("模型目录不存在：" + st.dir);
		st.ready = false;
		return st;
	}

	for (const ModelFileInfo& info : st.files) {
		if (info.required && !info.present) st.issues.push_back("缺少文件：" + info.name);
	}

	// DiT 是 AOTInductor 包：找 dit_lt*_pkg 目录并读 shape.txt 的 LT/TL
	for (const auto& e : list_directory(st.dir)) {
		if (!e.directory) continue;
		if (e.name.rfind("dit_lt", 0) != 0 || e.name.find("_pkg") == std::string::npos) continue;
		st.package = e.name;
		std::ifstream shape(to_path(path_join(e.path, "shape.txt")));
		std::int64_t lt = 0, tl = 0;
		if (shape >> lt >> tl) {
			st.lt = static_cast<int>(lt);
			st.tl = static_cast<int>(tl);
		}
		break;
	}
	if (st.package.empty()) {
		st.issues.push_back("没找到 dit_lt*_pkg 模型包");
	} else {
		// 尺寸必须与 lib/tvlib 内编的 AOT 静态模型一致（固定 LT=TL=256）；
		// 不符说明模型包是别的导出尺寸，需按 aoti_static/README.md 重新生成源码并重编。
		st.package_ok = st.lt == 256 && st.tl == 256;
		if (!st.package_ok) {
			st.issues.push_back("模型包尺寸不符：" + st.package + " · LT=" + std::to_string(st.lt) + " TL=" +
				std::to_string(st.tl) + "（内编静态模型要求 LT=256 TL=256）");
		}
	}

	const bool required_ok = std::all_of(st.files.begin(), st.files.end(),
		[](const ModelFileInfo& info) { return !info.required || info.present; });
	st.ready = st.dir_exists && required_ok && st.package_ok;
	return st;
}

bool App::engine_loaded_current() const {
	if (!engine.ready()) return false;
	const VoiceProfile* v = voice();
	return engine.models_dir == cfg.models_dir && engine.encoder == AppConfig::encoder_file(cfg.encoder) &&
	       engine.voice_dir == (v ? v->dir : std::string());
}

bool App::can_load() const {
	return !runner.busy() && !factory.active() && engine_ready() && voice() && voice()->usable();
}

bool App::can_unload() const {
	// 只卸载「已就绪 + 引擎空闲」的模型：加载中/生成中由 runner 线程持有引擎，join 会卡 UI
	return engine.ready() && !runner.busy() && !factory.active();
}

bool App::unload_engine() {
	if (!can_unload()) {
		// 不可卸载的三种原因：未加载 / 加载或生成中 / 音色工厂占用
		if (!engine.ready()) toast("模型尚未加载，无需卸载");
		else if (runner.busy()) toast("正在加载或生成，请稍候再卸载模型");
		else toast("音色工厂运行中，结束后再卸载模型");
		return false;
	}
	runner.reset();
	engine = EngineState{};
	append_log("模型已卸载（释放内存）", 1);
	set_status("模型已卸载");
	toast("模型已卸载");
	return true;
}

bool App::load_engine() {
	if (runner.busy()) {
		toast("正在加载或生成，请稍候");
		return false;
	}
	if (factory.active()) {
		toast("音色工厂运行中，等它结束再加载模型");
		return false;
	}
	if (!engine_ready()) {
		toast("找不到模型：" + cfg.models_dir);
		return false;
	}
	const VoiceProfile* v = voice();
	if (!v || !v->usable()) {
		toast("请先选择一个可用的音色（加载时会编码参考音）");
		return false;
	}
	// 编码器文件缺失时回退默认
	if (cfg.encoder == 1 && !path_exists(path_join(cfg.models_dir, AppConfig::encoder_file(1)))) {
		cfg.encoder = 0;
		append_log("提示：未找到 vae_encoder_mean.pt，已改用默认编码器 vae_encoder.pt", 3);
	}

	tvlib::Request req;
	req.models_dir = cfg.models_dir;
	req.voice_dir = v->dir;
	req.encoder = AppConfig::encoder_file(cfg.encoder);

	engine = EngineState{};
	engine.state = EngineState::State::Loading;
	engine.started_at = RunState::now_seconds();
	engine.progress = 0.02f;
	engine.stage_text = "准备加载";
	read_model_info();
	append_log("--- 加载模型 ---", 1);
	append_log("模型：" + model_summary(), 0);
	append_log("音色：" + v->name, 0);

	// DiT GPU 模块通过进程环境变量开关（tvlib 只 LoadLibrary，不链 CUDA）

	if (!runner.load(req)) {
		engine.state = EngineState::State::Failed;
		engine.error = "加载线程启动失败";
		engine.stage_text = "加载失败";
		toast("加载线程启动失败");
		return false;
	}
	set_status("正在加载模型 · " + v->name);
	return true;
}

bool App::reload_engine() {
	if (runner.busy()) {
		toast("正在加载或生成，请稍候");
		return false;
	}
	runner.reset();
	engine = EngineState{};
	return load_engine();
}

void App::invalidate_engine(std::string reason) {
	if (engine.state == EngineState::State::Idle && !invalidate_pending_) return;
	invalidate_pending_ = true;
	invalidate_reason_ = std::move(reason);
	if (runner.busy()) {
		runner.cancel();
		append_log("模型状态已变化（" + invalidate_reason_ + "），正在停止当前任务…", 3);
		set_status("模型状态已变化，正在停止…");
	} else {
		flush_invalidate();
	}
}

void App::flush_invalidate() {
	invalidate_pending_ = false;
	runner.reset();
	engine = EngineState{};
	append_log("模型已卸载：" + invalidate_reason_ + "；请重新点击「加载模型」", 1);
	set_status("模型需重新加载：" + invalidate_reason_);
}

void App::apply_loaded(bool ok, bool cancelled, const std::string& error) {
	engine.done_at = RunState::now_seconds();

	if (ok) {
		const VoiceProfile* v = voice();
		engine.state = EngineState::State::Ready;
		engine.progress = 1.0f;
		engine.stage_text = "已就绪";
		engine.models_dir = cfg.models_dir;
		engine.voice_dir = v ? v->dir : std::string();
		engine.encoder = AppConfig::encoder_file(cfg.encoder);
		engine.error.clear();
		read_model_info();
		append_log("模型已就绪 · " + model_summary(), 5);
		toast("模型已就绪，可以开始生成");
		set_status("模型已就绪 · " + (v ? v->name : std::string("已加载")));
		return;
	}

	engine.progress = 0.0f;
	if (cancelled) {
		engine.state = EngineState::State::Idle;
		engine.stage_text = "已取消";
		append_log("模型加载已取消", 3);
		set_status("模型加载已取消");
		return;
	}
	if (invalidate_pending_) {
		flush_invalidate();
		return;
	}
	engine.state = EngineState::State::Failed;
	engine.error = error.empty() ? "加载失败" : error;
	engine.stage_text = "加载失败";
	pending_autorun = false;
	append_log("模型加载失败：" + engine.error, 4);
	toast("模型加载失败：" + engine.error);
	set_status("模型加载失败");
}

std::string App::text_trimmed() const {
	const std::string raw = script;
	return trim_copy(raw);
}

float App::estimate_seconds(const std::string& text) const {
	return static_cast<float>(tvlib::estimate_seconds(text));
}

// 不加载模型时的粗略段数：按模型包尺寸 + 「参考音最多 88 帧（7.5s）」估算单段容量。
// 实际段数以生成开始时的 plan 事件为准（那个用真实参考音帧数与分词器算）。
int App::estimate_chunks(const std::string& text) const {
	const int chars = static_cast<int>(utf8_count(text));
	if (chars <= 0) return 1;
	const int lt = model_lt_ > 0 ? model_lt_ : 256;
	const int prompt_frames = std::clamp(88, 0, std::max(0, lt - 24));
	const double capacity = static_cast<double>(lt - prompt_frames) * (2048.0 / 24000.0) * 0.95;
	const int per = std::max(1, static_cast<int>(capacity / 0.21));
	return std::max(1, (chars + per - 1) / per);
}

double App::eta_seconds() const {
	if (!run.active()) return -1.0;
	if (run.phase == Phase::Sampling && run.steps > 0 && run.step_seconds > 0.0f) {
		const double step = run.step_seconds;
		const double decode = 1.0;   // 每段 VAE 解码约 0.8~1.2s
		// step == 0 表示刚切到新一段（还没跑第一步）→ 本段按满步数算
		const int steps_left = run.step > 0 ? std::max(0, run.steps - run.step) : run.steps;
		const int chunks_left = std::max(0, run.chunks - run.chunk);
		// 剩余 = 本段剩余步 + 本段解码 + 之后每段（全部步 + 解码）
		return steps_left * step + decode + chunks_left * (run.steps * step + decode);
	}
	if (run.phase == Phase::LoadingDit) return 12.0;
	if (run.phase == Phase::Loading) return 18.0;
	return -1.0;
}

std::string App::suggested_out_name() const {
	const VoiceProfile* v = voice();
	std::string base = v ? v->name : std::string("output");
	std::time_t t = std::time(nullptr);
	std::tm tm{};
	localtime_s(&tm, &t);
	char stamp[32];
	std::strftime(stamp, sizeof(stamp), "%H%M%S", &tm);
	return base + "_" + stamp + ".wav";
}

bool App::can_run() const {
	return !run.active() && !engine.loading() && engine.ready() && engine_loaded_current() && !text_trimmed().empty() &&
	       voice() && voice()->usable() && engine_ready();
}

void App::rescan_library() {
	library.scan(cfg.voices_dir);
	if (!selected_voice.empty() && !library.find(selected_voice)) {
		selected_voice.clear();
		clip.clear();
		clip_path.clear();
		invalidate_engine("音色库已变化");
	}
}

void App::rescan_results() {
	results.clear();
	const auto scan = [&](const std::string& dir, const char* module) {
		if (!is_directory(dir)) return;
		for (const auto& e : list_directory(dir)) {
			if (e.directory) continue;
			const std::string ext = path_extension(e.name);
			if (!is_audio_extension(ext)) continue;
			ResultItem r;
			r.path = e.path;
			r.name = e.name;
			r.module = module;
			r.format = audio_format_label(e.path);
			r.bytes = e.size;
			r.write_time = e.write_time;
			if (ext == ".wav") {
				WavInfo info;
				if (wav_info(e.path, info)) {
					r.seconds = info.seconds;
					r.sample_rate = info.sample_rate;
					r.channels = info.channels;
				}
			}
			results.push_back(std::move(r));
		}
	};
	// 模块子目录（新布局）：out\longcat、out\gsv、out\rvc
	scan(path_join(cfg.output_dir, "longcat"), "longcat");
	scan(path_join(cfg.output_dir, "gsv"), "gsv");
	scan(path_join(cfg.output_dir, "rvc"), "rvc");
	// 旧布局：输出根目录的历史文件按龙猫克隆归档
	scan(cfg.output_dir, "longcat");
	std::sort(results.begin(), results.end(), [](const ResultItem& a, const ResultItem& b) {
		return a.write_time > b.write_time;
	});
	if (!selected_result.empty() && !result()) selected_result.clear();
}

void App::load_clip(const std::string& path) {
	if (path == clip_path && clip.valid()) return;
	clip.clear();
	clip_peaks = Peaks{};
	clip_path = path;
	if (path.empty()) return;
	if (clip.load(path)) {
		clip_peaks = compute_peaks(clip.samples, 240);
		return;
	}
	// 非 WAV（FLAC/MP3/M4A…）：Media Foundation 解码为 24 kHz 单声道，供波形与试听用
	if (path_extension(path) == ".wav") return;
	try {
		vocsp::AudioBuffer decoded = vocsp::decode_audio(path, 24000);
		if (decoded.empty()) return;
		clip.sample_rate = decoded.sample_rate;
		clip.source_channels = 1;
		clip.samples = std::move(decoded.mono);
		clip_peaks = compute_peaks(clip.samples, 240);
	} catch (...) {
		clip.clear();
	}
}

void App::select_voice(const std::string& dir) {
	selected_voice = dir;
	cfg.selected_voice = dir;
	load_clip(path_join(dir, "source.wav"));
	const VoiceProfile* v = voice();
	if (v) {
		out_name = suggested_out_name();
		if ((engine.ready() || engine.loading()) && engine.voice_dir != dir) {
			invalidate_engine("音色已切换");
		} else {
			set_status("已选音色 · " + v->name);
		}
	}
}

void App::select_result(const std::string& path) {
	selected_result = path;
	load_clip(path);
	if (const ResultItem* r = result()) set_status("结果 · " + r->name);
}

bool App::start_result_playback(std::string& error) {
	const ResultItem* item = result();
	if (item == nullptr) {
		error = "请先选择一条记录";
		return false;
	}
	stop_playback();
	clip_playing = false;
	if (path_extension(item->path) == ".wav") {
		if (!start_playback(item->path, item->seconds)) {
			error = "无法播放该文件";
			return false;
		}
		clip_playing = true;
		clip_path = item->path;
		return true;
	}
	if (clip_path != item->path || !clip.valid()) load_clip(item->path);
	if (!clip.valid()) {
		error = "无法解码该格式（系统 Media Foundation 不支持）";
		return false;
	}
	const std::string temp = preview_temp_path(item->path);
	try {
		vocsp::write_wav(temp, clip.samples, clip.sample_rate);
	} catch (const std::exception& e) {
		error = std::string("无法生成试听文件：") + e.what();
		return false;
	}
	if (!start_playback(temp, clip.duration())) {
		error = "无法播放该文件";
		return false;
	}
	clip_playing = true;
	clip_path = item->path;
	return true;
}

bool App::start_run() {
	if (run.active()) return false;
	if (engine.loading()) {
		toast("模型正在加载，请稍候");
		return false;
	}
	if (!engine.ready()) {
		toast("请先点击「加载模型」");
		return false;
	}
	if (!engine_loaded_current()) {
		invalidate_engine("模型 / 音色 / 编码器已变化");
		toast("模型 / 音色 / 编码器已变化，请重新加载模型");
		return false;
	}
	const std::string text = text_trimmed();
	if (text.empty()) {
		toast("台词为空，写点什么再生成吧");
		return false;
	}
	const VoiceProfile* v = voice();
	if (!v || !v->usable()) {
		toast("请选择一个可用的音色（需 profile.pt 与 source.wav）");
		return false;
	}
	if (!engine_ready()) {
		toast("找不到模型：" + cfg.models_dir);
		return false;
	}
	const std::string longcat_dir = path_join(cfg.output_dir, "longcat");
	ensure_directory(longcat_dir);

	std::string name = trim_copy(out_name);
	if (name.empty()) name = suggested_out_name();
	if (path_extension(name) != ".wav") name += ".wav";
	const std::string out_path = path_join(longcat_dir, name);

	// 保险：编码器文件缺失时回退默认（start_run 之前用户可能删掉过文件）
	if (cfg.encoder == 1 && !path_exists(path_join(cfg.models_dir, AppConfig::encoder_file(1)))) {
		cfg.encoder = 0;
		toast("未找到 vae_encoder_mean.pt，已改用默认编码器");
	}

	tvlib::Request req;
	req.models_dir = cfg.models_dir;
	req.voice_dir = v->dir;
	req.text = text;
	req.out_wav = out_path;
	req.encoder = AppConfig::encoder_file(cfg.encoder);
	req.steps = cfg.steps;
	req.guidance = cfg.guidance;
	req.use_apg = cfg.method == 0;

	run = RunState{};
	run.phase = Phase::Starting;
	run.started_at = RunState::now_seconds();
	run.progress = 0.02f;
	run.steps = cfg.steps;
	run.out_path = out_path;
	append_log("--- 开始生成 ---", 1);
	append_log("音色：" + v->name, 1);
	append_log("步数 " + std::to_string(req.steps) + " · 引导 " + std::to_string(req.guidance) + " · "
		+ AppConfig::method_label(cfg.method), 1);
	append_log("输出：" + out_path, 0);

	if (!runner.start(req)) {
		run.phase = Phase::Failed;
		run.error = "推理线程启动失败";
		toast("推理线程启动失败");
		return false;
	}
	cfg.save();
	set_status("生成中 · " + v->name);
	return true;
}

void App::cancel_run() {
	if (engine.loading()) {
		runner.cancel();
		engine.stage_text = "正在取消…";
		append_log("已请求取消模型加载", 3);
		set_status("正在取消加载");
		return;
	}
	if (!run.active()) return;
	runner.cancel();
	run.phase = Phase::Cancelled;
	run.ended_at = RunState::now_seconds();
	append_log("已请求取消，当前采样步结束后停止", 3);
	set_status("已取消");
}

bool App::start_factory() {
	if (factory.running) return false;
	if (slice.running) {
		toast("语音切片正在运行，等它结束再生成音色");
		return false;
	}
	if (!is_directory(cfg.raw_dir)) {
		toast("素材目录不存在：" + cfg.raw_dir);
		return false;
	}
	if (!is_directory(cfg.voices_dir)) {
		toast("音色库目录不存在：" + cfg.voices_dir);
		return false;
	}
	const bool use_asr = !cfg.whisper_model.empty() && path_exists(cfg.whisper_model);
	if (!use_asr && !cfg.whisper_model.empty()) toast("找不到 ASR 模型，将退回启发式分割（质量较差）");

	vocsp::Options options;
	options.raw_dir = cfg.raw_dir;
	options.voices_dir = cfg.voices_dir;
	options.use_cuda = true;
	options.asr_gpu = cfg.asr_gpu;
	options.min_confidence = static_cast<float>(cfg.min_confidence);
	options.whisper_model = use_asr ? cfg.whisper_model : std::string();
	options.vad_model = path_exists(cfg.vad_model) ? cfg.vad_model : std::string();
	const bool use_ctc = path_exists(cfg.ctc_model) && path_exists(cfg.ctc_vocab);
	options.ctc_model = use_ctc ? cfg.ctc_model : std::string();
	options.ctc_vocab = use_ctc ? cfg.ctc_vocab : std::string();
	options.segment_asr = cfg.segment_asr;
	options.recover_missed = cfg.recover_missed;
	options.aligner = cfg.aligner;
	options.strict_quality = cfg.strict_quality;
	options.vad_padding = cfg.vad_padding;
	options.vad_min_gap = cfg.vad_min_gap;
	options.vad_min_speech = cfg.vad_min_speech;

	factory = FactoryState{};
	factory.running = true;
	factory.phase = use_asr ? "转写 + 对齐" : "启发式分割";
	append_log("--- 音色工厂开始 ---", 1);
	append_log("素材：" + cfg.raw_dir, 0);
	append_log(use_asr ? "对齐：Whisper 全局单调对齐" : "对齐：启发式（未启用 ASR）", 0);
	if (use_asr) append_log("ASR 加速：" + vocsp::gpu_whisper_status(), 0);
	append_log(use_ctc ? "对齐：CTC 强制对齐精修（wav2vec2）" : "对齐：仅岛级 DP（未找到 CTC 模型）", 0);
	if (use_asr) append_log(std::string("文本证据：") + (cfg.segment_asr ? "逐段转写" : "全档切片") +
	                        (cfg.recover_missed ? " + 未匹配回收" : ""), 0);

	if (!factory_runner.start(options)) {
		factory.running = false;
		toast("工厂线程启动失败");
		return false;
	}
	set_status("音色工厂运行中");
	return true;
}

void App::cancel_factory() {
	if (!factory.running) return;
	factory_runner.cancel();
	factory.phase = "已请求取消";
	append_log("已请求取消音色工厂", 3);
}

void App::poll_factory() {
	for (const auto& line : factory_runner.drain_lines()) {
		LogLine l;
		l.text = line.text;
		l.level = line.level;
		l.at = now_since_start();
		factory.lines.push_back(std::move(l));
		while (factory.lines.size() > 400) factory.lines.pop_front();
		if (line.level >= 3) append_log(line.text, line.level);
	}

	if (FactoryProgress progress; factory_runner.take_progress(progress)) {
		factory.done = progress.done;
		factory.total = progress.total;
		factory.character = progress.character;
	}

	if (vocsp::Summary summary; factory_runner.take_summary(summary)) {
		factory.running = false;
		factory.voices = summary.voices;
		factory.blocks = summary.blocks;
		factory.skipped_confidence = summary.skipped_low_confidence;
		factory.skipped_short = summary.skipped_short;
		factory.skipped_quality = summary.skipped_quality;
		factory.failed = summary.failed;
		factory.mean_confidence = summary.mean_confidence;
		factory.median_confidence = summary.median_confidence;
		factory.phase = summary.failed > 0 ? "有失败" : "完成";
		rescan_library();
		if (!selected_voice.empty()) select_voice(selected_voice);
		toast("音色工厂完成 · 新增 " + std::to_string(summary.voices) + " 个音色");
		append_log("--- 音色工厂完成：音色 " + std::to_string(summary.voices) + " · 置信度中位数 " +
					   std::to_string(static_cast<int>(summary.median_confidence * 100)) + "% ---",
				   5);
		for (const auto& error : summary.errors) append_log("  " + error, 4);
	}
}

bool App::start_slicing() {
	if (slice.running) return false;
	if (factory.running) {
		toast("音色工厂正在运行，等它结束再切片");
		return false;
	}
	const std::string input = slice_input.empty() ? cfg.raw_dir : slice_input;
	const std::string output = slice_output.empty()
		? path_join(path_join(cfg.output_dir, "longcat"), "slices")
		: slice_output;
	if (!is_directory(input)) {
		toast("原始素材目录不存在：" + input);
		return false;
	}
	ensure_directory(output);

	const bool use_asr = !cfg.whisper_model.empty() && path_exists(cfg.whisper_model);
	if (!use_asr && !cfg.whisper_model.empty()) toast("找不到 ASR 模型，将退回启发式分割（质量较差）");

	vocsp::Options options;
	options.raw_dir = input;
	options.voices_dir = output;
	options.slice_only = true;
	options.use_cuda = true;
	options.asr_gpu = cfg.asr_gpu;
	options.min_confidence = static_cast<float>(cfg.min_confidence);
	options.whisper_model = use_asr ? cfg.whisper_model : std::string();
	options.vad_model = path_exists(cfg.vad_model) ? cfg.vad_model : std::string();
	const bool use_ctc = path_exists(cfg.ctc_model) && path_exists(cfg.ctc_vocab);
	options.ctc_model = use_ctc ? cfg.ctc_model : std::string();
	options.ctc_vocab = use_ctc ? cfg.ctc_vocab : std::string();
	options.segment_asr = cfg.segment_asr;
	options.recover_missed = cfg.recover_missed;
	options.aligner = cfg.aligner;
	options.strict_quality = cfg.strict_quality;
	options.vad_padding = cfg.vad_padding;
	options.vad_min_gap = cfg.vad_min_gap;
	options.vad_min_speech = cfg.vad_min_speech;

	slice = FactoryState{};
	slice.running = true;
	slice.phase = use_asr ? "转写 + 对齐" : "启发式分割";
	append_log("--- 语音切片开始 ---", 1);
	append_log("素材：" + input, 0);
	append_log("输出：" + output, 0);
	if (!slice_runner.start(options)) {
		slice.running = false;
		toast("切片线程启动失败");
		return false;
	}
	set_status("语音切片运行中");
	return true;
}

void App::cancel_slicing() {
	if (!slice.running) return;
	slice_runner.cancel();
	slice.phase = "已请求取消";
	append_log("已请求取消语音切片", 3);
}

void App::poll_slicing() {
	for (const auto& line : slice_runner.drain_lines()) {
		LogLine l;
		l.text = line.text;
		l.level = line.level;
		l.at = now_since_start();
		slice.lines.push_back(std::move(l));
		while (slice.lines.size() > 400) slice.lines.pop_front();
		if (line.level >= 3) append_log(line.text, line.level);
	}
	if (FactoryProgress progress; slice_runner.take_progress(progress)) {
		slice.done = progress.done;
		slice.total = progress.total;
		slice.character = progress.character;
	}
	if (auto partials = slice_runner.take_partials(); !partials.empty()) {
		slice.partial_cuts.insert(slice.partial_cuts.end(), partials.begin(), partials.end());
		if (slice.partial_cuts.size() > 2000)
			slice.partial_cuts.erase(slice.partial_cuts.begin(), slice.partial_cuts.begin() + 500);
		const auto& last_partial = partials.back();
		if (last_partial.stage >= 2) {
			slice.done = last_partial.done;
			slice.total = last_partial.total;
		}
	}
	if (vocsp::Summary summary; slice_runner.take_summary(summary)) {
		slice.running = false;
		slice.voices = summary.voices;
		slice.blocks = summary.blocks;
		slice.skipped_confidence = summary.skipped_low_confidence;
		slice.skipped_short = summary.skipped_short;
		slice.skipped_quality = summary.skipped_quality;
		slice.failed = summary.failed;
		slice.mean_confidence = summary.mean_confidence;
		slice.median_confidence = summary.median_confidence;
		slice.phase = summary.failed > 0 ? "有失败" : "完成";
		toast("语音切片完成 · 新增 " + std::to_string(summary.voices) + " 个切片");
		append_log("--- 语音切片完成：切片 " + std::to_string(summary.voices) + " 个 ---", 5);
		for (const auto& error : summary.errors) append_log("  " + error, 4);
	}
}

bool App::rvc_can_run() const {
	if (rvc.running || rvc_runner.busy()) return false;
	if (rvc_inputs.empty() && (rvc_input.empty() || !path_exists(rvc_input))) return false;
	if (cfg.rvc_root.empty() || !is_directory(cfg.rvc_root)) return false;
	if (cfg.rvc_model.empty() || !path_exists(cfg.rvc_model)) return false;
	if (!cfg.rvc_index.empty() && !path_exists(cfg.rvc_index)) return false;
	// 索引留空 = 按「模型名 + 说话人」自动匹配 added 索引（官方 infer/cli.py 语义，runner 内实现）
	return true;
}

bool App::start_rvc() {
	if (!rvc_can_run()) {
		if (rvc_inputs.empty() && (rvc_input.empty() || !path_exists(rvc_input)))
			toast("请先选择输入音频（WAV/FLAC/MP3/M4A…）");
		else if (cfg.rvc_root.empty() || !is_directory(cfg.rvc_root))
			toast("请先选择 RVC 包根目录（含 assets）");
		else if (cfg.rvc_model.empty() || !path_exists(cfg.rvc_model))
			toast("请先选择 RVC 模型（.pth）");
		else
			toast("RVC 转换参数不完整");
		return false;
	}

	const std::string rvc_dir = path_join(cfg.output_dir, "rvc");
	ensure_directory(rvc_dir);
	// —— 单文件 / 目录批量：输入是目录时走批处理（模型只加载一次，失败不中断整批）——
	const bool selected_files = !rvc_inputs.empty();
	const bool batch = selected_files || is_directory(rvc_input);
	const auto input_label = selected_files ? std::to_string(rvc_inputs.size()) + " 个文件" : rvc_input;
	std::string out_path;
	RvcOptions options;
	options.input_wav = rvc_input;
	options.input_files = rvc_inputs;
	if (batch) {
		options.batch = true;
		options.output_dir = cfg.rvc_batch_output_dir.empty() ? rvc_dir : cfg.rvc_batch_output_dir;
		options.recursive = !selected_files && rvc_batch_recursive;
		options.overwrite = rvc_batch_overwrite;
	} else {
		std::string stem = path_stem(rvc_input);
		if (stem.empty()) stem = "rvc";
		// 输出扩展名跟随 AppConfig::rvc_output_format（0/1/2 = WAV 三种位深，3=FLAC，4=MP3，5=M4A）
		const std::string output_ext = cfg.rvc_output_format == 3   ? ".flac"
									   : cfg.rvc_output_format == 4 ? ".mp3"
									   : cfg.rvc_output_format == 5 ? ".m4a"
																	: ".wav";
		out_path = path_join(rvc_dir, stem + "_rvc" + output_ext);
		for (int i = 2; path_exists(out_path) && i < 100; ++i)
			out_path = path_join(rvc_dir, stem + "_rvc" + std::to_string(i) + output_ext);
		options.output_wav = out_path;
	}
	options.rvc_root = cfg.rvc_root;
	options.model_path = cfg.rvc_model;
	options.index_path = cfg.rvc_index;
	options.pitch = cfg.rvc_pitch;
	options.index_rate = cfg.rvc_index_rate;
	options.protect = cfg.rvc_protect;
	options.rms_mix = cfg.rvc_rms_mix;
	options.resample_sr = cfg.rvc_resample_sr;
	options.sid = cfg.rvc_sid;
	options.f0_method = cfg.rvc_f0_method == 1 ? "pm" : (cfg.rvc_f0_method == 2 ? "fcpe" : "rmvpe");
	options.output_format = cfg.rvc_output_format;
	options.bitrate_kbps = cfg.rvc_bitrate;
	options.use_cuda = cfg.rvc_device == 1;
	options.automatic_device = cfg.rvc_device == 2;
	options.use_directml = cfg.rvc_device == 3;
	options.device_index = cfg.rvc_device_index;
	// 精度三态（auto/on/off）：实际决策在 runner/lib 内按官方 GPU 规则执行并打 [audit] 行；
	// 不再写旧 bool use_fp16，避免覆盖 auto 语义。
	options.fp16_mode = cfg.rvc_use_fp16;
	// 切段覆盖：-1 = 自动档（lib 按显存/精度分档）；>=1 显式覆盖（对应 CLI --x-pad/--x-query/...）
	options.x_pad = cfg.rvc_x_pad;
	options.x_query = cfg.rvc_x_query;
	options.x_center = cfg.rvc_x_center;
	options.x_max = cfg.rvc_x_max;
	// 复现种子：GUI 持久化值（-1 = 不固定；对齐 CLI --seed，自加参数）；env 钩子仅测试用
	options.seed = cfg.rvc_seed >= 0 ? static_cast<std::int64_t>(cfg.rvc_seed) : -1;
	if (const std::string seed = env_utf8("VOC_RVC_SEED"); !seed.empty())
		options.seed = std::atoll(seed.c_str());
	set_rvc_fp16_preference(cfg.rvc_use_fp16 == "on" && (options.use_cuda || options.automatic_device));

	rvc = RvcState{};
	rvc.running = true;
	rvc.phase = "准备";
	rvc.progress = 0.02F;
	rvc.out_path = out_path;
	rvc.batch = batch;
	append_log("--- RVC 变声开始 ---", 1);
	append_log("输入：" + input_label, 0);
	append_log("模型：" + cfg.rvc_model, 0);
	if (batch) {
		append_log("输出目录：" + options.output_dir, 0);
		append_log(std::string("批量选项：递归=") + (options.recursive ? "是" : "否")
			+ " · 覆盖已存在=" + (options.overwrite ? "是" : "否"), 0);
	} else {
		append_log("输出：" + out_path, 0);
	}
	const char* device = options.automatic_device ? "自动" : options.use_directml ? "DirectML" :
		options.use_cuda ? "CUDA" : "CPU";
	append_audit("RVC 精度请求：" + cfg.rvc_use_fp16 + " · 设备 " + device);
	append_audit("RVC 进阶参数：设备编号=" + std::to_string(cfg.rvc_device_index) +
		" · 切段覆盖 x_pad/x_query/x_center/x_max=" + std::to_string(cfg.rvc_x_pad) + "/" +
		std::to_string(cfg.rvc_x_query) + "/" + std::to_string(cfg.rvc_x_center) + "/" +
		std::to_string(cfg.rvc_x_max) + "（-1=自动档）· 种子=" +
		(options.seed >= 0 ? std::to_string(options.seed) : std::string("不固定")));
	append_audit("RVC f0 方法请求：" + options.f0_method);
	if (!rvc_runner.start(std::move(options))) {
		rvc.running = false;
		rvc.failed = true;
		rvc.error = "RVC 工作线程启动失败";
		toast("RVC 工作线程启动失败");
		return false;
	}
	cfg.save();
	if (batch) {
		set_status("RVC 批量转换中 · " + (selected_files ? input_label : path_filename(rvc_input)));
	} else {
		set_status("RVC 转换中 · " + path_filename(rvc_input));
	}
	return true;
}

void App::cancel_rvc() {
	if (!rvc.running) return;
	rvc_runner.cancel();
	rvc.phase = "正在取消…（推理阶段需等当前音频处理完）";
	append_log("已请求取消 RVC 转换", 3);
	set_status("正在取消 RVC 转换");
}

void App::poll_rvc() {
	for (const auto& line : rvc_runner.drain_lines()) {
		LogLine l;
		l.text = line.text;
		l.level = line.level;
		l.at = now_since_start();
		rvc.lines.push_back(std::move(l));
		while (rvc.lines.size() > 400) rvc.lines.pop_front();
		if (line.level >= 3) append_log(line.text, line.level);
	}

	if (RvcProgress progress; rvc_runner.take_progress(progress)) {
		rvc.progress = progress.fraction;
		rvc.phase = progress.stage;
	}

	if (RvcOutcome outcome; rvc_runner.take_outcome(outcome)) {
		rvc.running = false;
		rvc.elapsed_seconds = outcome.elapsed_seconds;
		rvc.batch = outcome.batch;
		rvc.batch_total = outcome.batch_total;
		rvc.batch_ok = outcome.batch_ok;
		rvc.batch_skipped = outcome.batch_skipped;
		rvc.batch_failed = outcome.batch_failed;
		rvc.batch_outputs = std::move(outcome.out_paths);
		rvc.batch_failures = outcome.failures;
		rvc.out_path = outcome.out_path;
		rvc.audio_seconds = outcome.audio_seconds;
		if (!rvc.out_path.empty()) {
			rescan_results();
			select_result(rvc.out_path);
		}
		if (outcome.cancelled) {
			rvc.phase = "已取消";
			rvc.summary = "RVC 转换已取消";
			if (outcome.batch_total > 0) {
				const int processed = outcome.batch_ok + outcome.batch_failed + outcome.batch_skipped;
				rvc.progress = static_cast<float>(processed) / outcome.batch_total;
				rvc.summary = std::format("批量转换已取消 · 已处理 {} / {} · 成功 {} · 跳过 {} · 失败 {}",
					processed, outcome.batch_total, outcome.batch_ok, outcome.batch_skipped, outcome.batch_failed);
			}
			toast(rvc.summary);
			append_log(rvc.summary, 3);
			return;
		}
		if (!outcome.ok) {
			rvc.failed = true;
			rvc.phase = "失败";
			if (outcome.batch) {
				const int processed = outcome.batch_ok + outcome.batch_failed + outcome.batch_skipped;
				rvc.progress = outcome.batch_total > 0 ? static_cast<float>(processed) / outcome.batch_total : 0.0F;
				char line[256];
				std::snprintf(line, sizeof(line),
					"批量转换部分失败：成功 %d，跳过 %d，失败 %d（共 %d 个文件，明细见日志）",
					outcome.batch_ok, outcome.batch_skipped, outcome.batch_failed, outcome.batch_total);
				rvc.summary = line;
				rvc.error = line;
				toast("RVC 批量转换部分失败（详见日志）");
				append_log(line, 4);
				for (const auto& failure : outcome.failures) append_log("  " + failure, 4);
			} else {
				rvc.progress = 0.0F;
				rvc.error = outcome.error.empty() ? "未知错误" : outcome.error;
				toast("RVC 转换失败：" + rvc.error);
				append_log("RVC 转换失败：" + rvc.error, 4);
			}
			return;
		}
		rvc.done = true;
		rvc.failed = false;
		rvc.progress = 1.0F;
		rvc.phase = "完成";
		if (outcome.batch) {
			char line[256];
			std::snprintf(line, sizeof(line), "RVC 批量完成 · 成功 %d，跳过 %d，失败 %d（共 %d 个文件）",
				outcome.batch_ok, outcome.batch_skipped, outcome.batch_failed, outcome.batch_total);
			rvc.summary = line;
			toast(line);
			append_log(line, outcome.batch_failed > 0 ? 4 : 5);
			for (const auto& failure : outcome.failures) append_log("  " + failure, 4);
		} else {
			char line[192];
			std::snprintf(line, sizeof(line), "RVC 完成 · %.1f 秒音频 · 用时 %s",
				static_cast<double>(outcome.audio_seconds), format_clock(outcome.elapsed_seconds).c_str());
			toast(line);
			append_log(line, 5);
		}
	}
}

// ============================================================================
// RVC 模型工具（merge / extract-small）：后台线程 + 日志；产物与 CLI 完全一致
// ============================================================================

bool App::start_rvc_model_tool(RvcModelToolOptions options) {
	if (rvc_tool_runner.busy()) {
		toast("模型工具正在运行，请稍候");
		return false;
	}
	const std::string tool = model_tool_name(options.kind);
	const bool writes_model = options.kind != RvcModelToolKind::ShowInfo;
	if (options.model_a.empty() || !path_exists(options.model_a)) {
		toast(tool + "：请选择模型 A（.pth）");
		return false;
	}
	if (options.kind == RvcModelToolKind::Merge &&
		(options.model_b.empty() || !path_exists(options.model_b))) {
		toast("模型融合：请选择模型 B（.pth）");
		return false;
	}
	if (writes_model && options.output.empty()) {
		toast(tool + "：请选择输出 .pth 路径");
		return false;
	}
	if (writes_model && path_exists(options.output) && !options.force) {
		toast("输出已存在：" + path_filename(options.output) +
			"（勾选「覆盖已存在文件」后再执行）");
		return false;
	}
	rvc_tool = RvcToolState{};
	rvc_tool.running = true;
	rvc_tool.phase = "准备";
	rvc_tool.progress = 0.02F;
	rvc_tool.out_path = writes_model ? options.output : options.model_a;
	append_log("--- RVC " + tool + " 开始 ---", 1);
	append_log("模型 A：" + options.model_a, 0);
	if (options.kind == RvcModelToolKind::Merge) {
		append_log("模型 B：" + options.model_b, 0);
		char alpha[64];
		std::snprintf(alpha, sizeof(alpha), "alpha=%.3f", options.alpha);
		append_log(alpha, 0);
	} else if (options.kind == RvcModelToolKind::ExtractSmall) {
		append_log("目标：采样率=" + (options.sr.empty() ? "自动" : options.sr) + " · f0="
			+ (options.f0 < 0 ? "自动" : std::to_string(options.f0)) + " · version="
			+ (options.version.empty() ? "自动" : options.version), 0);
	}
	if (writes_model) append_log("输出：" + options.output, 0);
	append_audit("RVC " + tool + "：A=" + path_filename(options.model_a)
		+ (options.kind == RvcModelToolKind::Merge ? " B=" + path_filename(options.model_b) : ""));
	if (!rvc_tool_runner.start(std::move(options))) {
		rvc_tool.running = false;
		rvc_tool.failed = true;
		rvc_tool.error = "模型工具工作线程启动失败";
		toast("模型工具工作线程启动失败");
		return false;
	}
	set_status("RVC " + tool + "中 · " + path_filename(rvc_tool.out_path));
	return true;
}

void App::cancel_rvc_model_tool() {
	if (!rvc_tool.running) return;
	rvc_tool_runner.cancel();
	rvc_tool.phase = "正在取消…（写盘阶段不可中断）";
	append_log("已请求取消模型工具", 3);
}

void App::poll_rvc_model_tool() {
	for (const auto& line : rvc_tool_runner.drain_lines()) {
		LogLine l;
		l.text = line.text;
		l.level = line.level;
		l.at = now_since_start();
		rvc_tool.lines.push_back(std::move(l));
		while (rvc_tool.lines.size() > 400) rvc_tool.lines.pop_front();
		if (line.level >= 3) append_log(line.text, line.level);
	}
	if (RvcProgress progress; rvc_tool_runner.take_progress(progress)) {
		rvc_tool.progress = progress.fraction;
		rvc_tool.phase = progress.stage;
	}
	if (RvcModelToolOutcome outcome; rvc_tool_runner.take_outcome(outcome)) {
		rvc_tool.running = false;
		rvc_tool.elapsed_seconds = outcome.elapsed_seconds;
		if (outcome.cancelled) {
			rvc_tool.phase = "已取消";
			toast("模型工具已取消");
			append_log("模型工具已取消", 3);
			return;
		}
		if (!outcome.ok) {
			rvc_tool.failed = true;
			rvc_tool.error = outcome.error.empty() ? "未知错误" : outcome.error;
			rvc_tool.phase = "失败";
			rvc_tool.progress = 0.0F;
			toast("模型工具失败：" + rvc_tool.error);
			append_log("模型工具失败：" + rvc_tool.error, 4);
			return;
		}
		rvc_tool.done = true;
		rvc_tool.failed = false;
		rvc_tool.progress = 1.0F;
		rvc_tool.phase = "完成";
		rvc_tool.out_path = outcome.out_path;
		rvc_tool.summary = outcome.summary;
		char line[256];
		std::snprintf(line, sizeof(line), "RVC 模型工具完成 · %s · 用时 %s",
			path_filename(outcome.out_path).c_str(), format_clock(outcome.elapsed_seconds).c_str());
		toast(line);
		append_log(line, 5);
		if (!outcome.summary.empty()) append_log(outcome.summary, 0);
	}
}

void App::probe_rvc_output_formats() {
	// 与 rvc_cli --probe-formats 完全相同：对 flac/mp3/m4a 各试写 0.05s 静音，报告本机 MF 编码器能力。
	// 纯只读探测（临时文件由 lib/rvc 实现自行清理），不加载模型、不进入后台线程。
	const auto probe = rvc::io::probe_media_foundation_encoders();
	append_log("--- 输出格式编码器探测（Media Foundation；WAV 为纯 C++ 不依赖 MF）---", 1);
	int available = 0;
	for (const auto& entry : probe) {
		append_log("  " + entry.format + "：" + (entry.available ? "可用" : "不可用") + " · " + entry.detail,
			entry.available ? 0 : 3);
		if (entry.available) ++available;
	}
	append_audit("输出格式探测：可用 " + std::to_string(available) + "/" + std::to_string(probe.size()) +
		"（" + (probe.empty() ? std::string("无数据") : probe.front().format) + "…）");
	toast(available > 0 ? "编码器探测完成：本机有可用压缩格式（明细见运行日志）"
						: "本机 Media Foundation 无可用 FLAC/MP3/M4A 编码器（可用 WAV）");
}

std::string App::rvc_train_base_path() const {
	if (!cfg.rvc_train_base_model.empty()) return cfg.rvc_train_base_model;
	if (cfg.rvc_root.empty()) return {};
	return path_join(cfg.rvc_root, "assets/pretrained_v2/f0G40k.pth");
}

bool App::rvc_train_can_run(RvcTrainStage stage) const {
	if (rvc_train.running || rvc_train_runner.busy()) return false;
	if (cfg.rvc_train_dataset.empty()) return false;
	const bool raw_input = stage == RvcTrainStage::All || stage == RvcTrainStage::Preprocess;
	const auto input = cfg.rvc_train_dataset_mode == 3 ? rvc_speaker_source_path(cfg.rvc_train_dataset)
	                                                  : cfg.rvc_train_media;
	if (raw_input && (input.empty() || !path_exists(input))) return false;
	if ((stage == RvcTrainStage::All || stage == RvcTrainStage::Features) &&
		(cfg.rvc_root.empty() || !is_directory(cfg.rvc_root))) return false;
	const std::string base = rvc_train_base_path();
	if (base.empty() || !path_exists(base)) return false;
	if (stage == RvcTrainStage::Features)
		return path_exists(path_join(cfg.rvc_train_dataset, "preprocessed/manifest.json"));
	if (stage == RvcTrainStage::Model || stage == RvcTrainStage::Index)
		return !cfg.rvc_train_output.empty() && path_exists(rvc_prepared_manifest(cfg.rvc_train_dataset));
	if (stage == RvcTrainStage::All && cfg.rvc_train_output.empty()) return false;
	return true;
}

std::string App::rvc_train_discriminator_path() const {
	if (!cfg.rvc_train_discriminator_base.empty()) return cfg.rvc_train_discriminator_base;
	if (cfg.rvc_train_base_model.empty() && !cfg.rvc_root.empty()) return path_join(cfg.rvc_root, "assets/pretrained_v2/f0D40k.pth");
	return {};
}

bool App::start_rvc_train(RvcTrainStage stage) {
	if (!rvc_train_can_run(stage)) {
		if ((stage == RvcTrainStage::All || stage == RvcTrainStage::Preprocess) && cfg.rvc_train_dataset_mode == 3 &&
			(cfg.rvc_train_dataset.empty() || !path_exists(rvc_speaker_source_path(cfg.rvc_train_dataset)))) {
			toast("请先设置数据集目录并保存多说话人清单");
			return false;
		}
		if (stage != RvcTrainStage::All) {
			toast("请检查当前阶段所需的目录、底模及前一阶段产物");
			return false;
		}
		if (cfg.rvc_train_dataset_mode != 3 && (cfg.rvc_train_media.empty() || !path_exists(cfg.rvc_train_media)))
			toast("请先选择训练素材（mp4/wav）");
		else if (cfg.rvc_root.empty() || !is_directory(cfg.rvc_root))
			toast("请先在「变声」页设置 RVC 包根目录");
		else if (const auto base = rvc_train_base_path(); base.empty() || !path_exists(base))
			toast("训练底模不存在：" + base);
		else
			toast("训练参数不完整");
		return false;
	}
	ensure_directory(cfg.rvc_train_dataset);
	if (!cfg.rvc_train_output.empty()) ensure_directory(cfg.rvc_train_output);

	char stamp[64] = {};
	const std::time_t now = std::time(nullptr);
	std::tm local{};
	localtime_s(&local, &now);
	std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", &local);
	std::string out_path;
	if (stage == RvcTrainStage::Index) {
		out_path = path_join(cfg.rvc_train_output, path_filename(cfg.rvc_train_dataset) + ".pth");
	} else if (stage == RvcTrainStage::All || stage == RvcTrainStage::Model) {
		out_path = path_join(cfg.rvc_train_output, std::string("rvc_") + stamp + ".pth");
	}

	RvcTrainOptions options;
	options.stage = stage;
	options.media_path = cfg.rvc_train_dataset_mode == 3 ? rvc_speaker_source_path(cfg.rvc_train_dataset)
	                                                    : cfg.rvc_train_media;
	options.dataset_dir = cfg.rvc_train_dataset;
	options.assets_root = cfg.rvc_root;
	options.base_model = rvc_train_base_path();
	options.discriminator_base = rvc_train_discriminator_path();
	options.output_model = out_path;
	options.epochs = cfg.rvc_train_epochs;
	options.batch_size = cfg.rvc_train_batch;
	options.learning_rate = cfg.rvc_train_lr;
	options.max_segments = cfg.rvc_train_max_segments;
	options.max_minutes = cfg.rvc_train_max_minutes;
	options.use_cuda = cfg.rvc_train_device != 0;
	options.all_cuda_devices = cfg.rvc_train_device == 2;
	options.f0_method = cfg.rvc_train_f0_method == 1 ? "pm" : "rmvpe";
	options.feature_devices = cfg.rvc_train_feature_devices;
	options.pitch_devices = cfg.rvc_train_pitch_devices;
	options.use_gan = cfg.rvc_train_use_gan;
	options.build_index = cfg.rvc_train_build_index;
	options.hf_teacher = cfg.rvc_train_hf_teacher;
	options.hf_weight = cfg.rvc_train_hf_weight;
	options.official_slicer = cfg.rvc_train_official_slicer;
	options.resume = cfg.rvc_train_resume;
	options.grad_clip = cfg.rvc_train_grad_clip ? cfg.rvc_train_grad_clip_value : 0.0;
	// —— 官方 webui 训练高级参数（R30/R39 + audit #80/#86/#90）：GUI 滑条/下拉持久化值 ——
	options.save_every_epoch = cfg.rvc_train_save_every;
	options.save_latest = cfg.rvc_train_save_latest;
	options.save_weights = cfg.rvc_train_save_weights;
	options.amp_init_scale = cfg.rvc_train_amp_init_scale;
	options.amp_mode = cfg.rvc_train_amp_mode;
	options.dataset_mode = cfg.rvc_train_dataset_mode;
	options.single_speaker_id = cfg.rvc_train_speaker_id;
	// P1-8 训练性能（task-27）：默认关 = 旧行为；runner 会在非 CUDA 时自动回退并审计
	options.use_amp = cfg.rvc_train_use_amp;
	options.cache_data_on_device = cfg.rvc_train_cache_device;
	options.cache_data_max_mb = cfg.rvc_train_cache_max_mb;
	// 会话级镜像同步（runner 内部仍做一次守卫；页面切换也会更新）
	set_rvc_train_resume_enabled(cfg.rvc_train_resume);
	set_rvc_train_grad_clip_enabled(cfg.rvc_train_grad_clip);

	RvcTrainDiagnostics previous_diagnostics;
	std::string previous_model;
	if (stage == RvcTrainStage::Index && rvc_train.dataset_manifest == rvc_prepared_manifest(cfg.rvc_train_dataset)) {
		std::error_code error;
		const auto modified = std::filesystem::last_write_time(to_path(rvc_train.dataset_manifest), error);
		if (!error && modified == rvc_train.dataset_modified) {
			previous_diagnostics = std::move(rvc_train.diagnostics);
			previous_model = std::move(rvc_train.model_path);
		}
	}
	rvc_train = RvcTrainState{};
	rvc_train.diagnostics = std::move(previous_diagnostics);
	rvc_train.model_path = std::move(previous_model);
	rvc_train.running = true;
	rvc_train.phase = "准备";
	rvc_train.progress = 0.01F;
	rvc_train.epochs = options.epochs;
	append_log(std::string("--- RVC ") + rvc_train_stage_name(stage) + "开始 ---", 1);
	append_log("素材：" + options.media_path, 0);
	append_log("底模：" + rvc_train_base_path(), 0);
	append_log("输出：" + (out_path.empty() ? cfg.rvc_train_dataset : out_path), 0);
	append_audit(std::string("RVC 训练参数：断点续训=") + (cfg.rvc_train_resume ? "开" : "关") +
		" · 梯度裁剪=" + (cfg.rvc_train_grad_clip
			? "开（" + std::format("{:.2f}", static_cast<double>(cfg.rvc_train_grad_clip_value)) + "）"
			: std::string("关")));
	append_audit("RVC 训练夹带检查：设备 " + std::string(cfg.rvc_train_device != 0 ? "CUDA" : "CPU") +
		" · GAN=" + (cfg.rvc_train_use_gan ? "开" : "关") + " · index=" + (cfg.rvc_train_build_index ? "开" : "关"));
	append_audit(std::string("RVC 训练性能：AMP=") +
		(cfg.rvc_train_amp_mode == 1 ? "强制开" : (cfg.rvc_train_amp_mode == 2 ? "强制关" : "自动（官方 dtype 规则）")) +
		" · amp_init_scale=" + std::format("{:.0f}", static_cast<double>(cfg.rvc_train_amp_init_scale)) +
		" · GPU数据缓存=" + (cfg.rvc_train_cache_device ? "开" : "关") +
		"（预算 " + std::to_string(cfg.rvc_train_cache_max_mb) + " MB）");
	append_audit("RVC 训练工作流：save_every_epoch=" + std::to_string(cfg.rvc_train_save_every) +
		" · 仅最新检查点=" + (options.save_latest ? "开" : "关") +
		" · 保存小模型=" + (options.save_weights ? "开" : "关") +
		" · 训练集类型=" +
		(cfg.rvc_train_dataset_mode == 1 ? "单说话人目录"
			: cfg.rvc_train_dataset_mode == 2 ? "多说话人根目录"
			: cfg.rvc_train_dataset_mode == 3 ? "多说话人清单" : "自动识别") +
		" · 素材=" + options.media_path);
	if (((cfg.rvc_train_amp_mode != 2) || cfg.rvc_train_use_amp || cfg.rvc_train_cache_device) &&
		(cfg.rvc_train_device == 0 || !rvc_train_cuda_available())) {
		append_audit("RVC 训练性能：训练设备非 CUDA（或构建无 CUDA），AMP/GPU 缓存将回退 fp32/不缓存");
	}
	if (!rvc_train_runner.start(std::move(options))) {
		rvc_train.running = false;
		rvc_train.failed = true;
		rvc_train.error = "训练线程启动失败";
		toast("训练线程启动失败");
		return false;
	}
	cfg.save();
	set_status("RVC 训练中 · " + path_filename(cfg.rvc_train_media));
	return true;
}

void App::cancel_rvc_train() {
	if (!rvc_train.running) return;
	rvc_train_runner.cancel();
	rvc_train.phase = "正在取消…（等待当前操作结束）";
	append_log("已请求取消 RVC 训练", 3);
	set_status("正在取消 RVC 训练");
}

void App::poll_rvc_train() {
	for (const auto& line : rvc_train_runner.drain_lines()) {
		LogLine entry;
		entry.text = line.text;
		entry.level = line.level;
		entry.at = now_since_start();
		rvc_train.lines.push_back(std::move(entry));
		while (rvc_train.lines.size() > 300) rvc_train.lines.pop_front();
		if (line.level >= 3) append_log(line.text, line.level);
	}

	if (RvcTrainProgress progress; rvc_train_runner.take_progress(progress)) {
		rvc_train.progress = progress.fraction;
		rvc_train.phase = progress.stage;
		if (progress.epochs > 0) {
			rvc_train.epoch = progress.epoch;
			rvc_train.epochs = progress.epochs;
		}
	}
	RvcTrainOutcome outcome;
	const bool finished = rvc_train_runner.take_outcome(outcome);
	auto diagnostics = rvc_train_runner.drain_diagnostics();
	if (!diagnostics.points.empty()) {
		const auto& last = diagnostics.points.back();
		rvc_train.loss = last.loss;
		rvc_train.mel_loss = last.mel_loss;
		auto& history = rvc_train.diagnostics.points;
		history.insert(history.end(), diagnostics.points.begin(), diagnostics.points.end());
		while (history.size() > kRvcLossHistory) history.pop_front();
	}
	if (diagnostics.mel) rvc_train.diagnostics.mel = std::move(diagnostics.mel);

	if (finished) {
		rvc_train.running = false;
		rvc_train.elapsed_seconds = outcome.seconds;
		if (outcome.stage != RvcTrainStage::Index) rvc_train.model_path = outcome.model_path;
		rvc_train.index_path = outcome.index_path;
		rvc_train.dataset_manifest = outcome.dataset_manifest;
		rvc_train.checkpoint_dir = outcome.checkpoint_dir;
		rvc_train.dataset_modified = outcome.dataset_modified;
		rvc_train.segments = outcome.segments;
		if (!outcome.ok || outcome.cancelled) rvc_train_autorun_stages.clear();
		if (outcome.cancelled) {
			rvc_train.cancelled = true;
			rvc_train.phase = "已取消";
			toast("RVC 训练已取消");
			append_log("RVC 训练已取消", 3);
			return;
		}
		if (!outcome.ok) {
			rvc_train.failed = true;
			rvc_train.error = outcome.error.empty() ? "未知错误" : outcome.error;
			rvc_train.phase = "失败";
			rvc_train.progress = 0.0F;
			toast("RVC 训练失败：" + rvc_train.error);
			append_log("RVC 训练失败：" + rvc_train.error, 4);
			return;
		}
		rvc_train.done = true;
		rvc_train.failed = false;
		rvc_train.progress = 1.0F;
		rvc_train.phase = "完成";
		char line[256];
		const auto& artifact = !outcome.model_path.empty() ? outcome.model_path
			: !outcome.index_path.empty() ? outcome.index_path : outcome.dataset_manifest;
		const auto stage_name = outcome.stage == RvcTrainStage::All ? "训练" : rvc_train_stage_name(outcome.stage);
		std::snprintf(line, sizeof(line), "RVC %s完成 · %d 段 · %s · 用时 %s", stage_name,
			outcome.segments, path_filename(artifact).c_str(), format_clock(outcome.seconds).c_str());
		toast(line);
		append_log(line, 5);
	}
}

// ---------------------------------------------------------------------------
// GPT-SoVITS v5 合成（gsv_engine）：状态机 = load → prepare_reference → generate
// ---------------------------------------------------------------------------
namespace {

int gsv_level_value(gsv::Level level) {
	switch (level) {
	case gsv::Level::Stage: return 1;
	case gsv::Level::Warning: return 3;
	case gsv::Level::Error: return 4;
	case gsv::Level::Success: return 5;
	default: return 0;
	}
}

const char* gsv_phase_name(gsv::Stage stage) {
	switch (stage) {
	case gsv::Stage::Loading: return gsv::i18n::gsv_caption("加载模型");
	case gsv::Stage::PreparingReference: return gsv::i18n::gsv_caption("编码参考音");
	case gsv::Stage::Synthesizing: return gsv::i18n::gsv_caption("合成中");
	case gsv::Stage::Saving: return gsv::i18n::gsv_caption("保存结果");
	case gsv::Stage::Done: return gsv::i18n::gsv_caption("完成");
	case gsv::Stage::Failed: return gsv::i18n::gsv_caption("失败");
	case gsv::Stage::Cancelled: return gsv::i18n::gsv_caption("已取消");
	default: return gsv::i18n::gsv_caption("待命");
	}
}

bool gsv_model_files_ready(const std::string& dir) {
	if (!is_directory(dir)) return false;
	for (const char* name : {"ssl.pt", "bert.pt", "vq.pt", "refprep.pt", "t2s.pt", "cfm.pt", "vocoder.pt"}) {
		if (!path_exists(path_join(dir, name))) return false;
	}
	const bool split_encp = path_exists(path_join(dir, "encp_s1.pt")) && path_exists(path_join(dir, "encp_s2.pt")) &&
		path_exists(path_join(dir, "encp_bridge.pt"));
	return split_encp || path_exists(path_join(dir, "encp.pt"));
}

gsv::WeightSources configured_gsv_weights(const AppConfig& cfg) {
	return {cfg.gsv_gpt_weights, cfg.gsv_sovits_weights, cfg.gsv_sovits_base};
}

std::string gsv_weight_path_error(const gsv::WeightSources& weights) {
	if (!weights.sovits_base.empty() && weights.sovits.empty()) return gsv::i18n::gsv_caption("请先选择 SoVITS S2 适配器");
	for (const auto* path : {&weights.gpt, &weights.sovits, &weights.sovits_base}) {
		if (path->empty()) continue;
		std::error_code error;
		if (!std::filesystem::is_regular_file(to_path(*path), error)) return gsv::i18n::gsv_caption("权重文件不存在：") + *path;
	}
	return {};
}

std::string gsv_reference_signature(const gsv::Request& request) {
	return request.ref_wav + "\n" + request.ref_lang + "\n" + request.ref_text;
}

// 持久化设置字符串（auto/on/off）→ gsv 引擎三态。
gsv::Fp16Mode gsv_fp16_mode_from_config(const std::string& value) {
	if (value == "on") return gsv::Fp16Mode::On;
	if (value == "off") return gsv::Fp16Mode::Off;
	return gsv::Fp16Mode::Auto;
}

// 旧版 DLL 只接收 top_k/speed/seed，记录用户设置中无法传入的选项。
std::string gsv_gpu_ignored_params(const AppConfig& cfg) {
	std::string ignored;
	auto add = [&ignored](const char* name) {
		if (!ignored.empty()) ignored += "、";
		ignored += name;
	};
	if (cfg.gsv_top_p != 1.0f) add("top_p");
	if (cfg.gsv_temperature != 1.0f) add("temperature");
	if (cfg.gsv_repetition_penalty != 1.35f) add("repetition_penalty");
	if (cfg.gsv_fragment_interval != 0.3f) add("fragment_interval");
	if (cfg.gsv_sample_steps != 0) add("sample_steps");
	if (cfg.gsv_cfg_rate >= 0.0f) add("cfg_rate");
	if (cfg.gsv_use_fp16 != "auto") add("fp16");
	return ignored;
}

std::string gsv_output_name() {
	const std::time_t now = std::time(nullptr);
	std::tm tm{};
	localtime_s(&tm, &now);
	char buf[64];
	std::snprintf(buf, sizeof(buf), "gsv_%04d%02d%02d_%02d%02d%02d.wav", tm.tm_year + 1900, tm.tm_mon + 1,
		tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
	return buf;
}

} // namespace

// ---------------------------------------------------------------------------
// RVC 实时变声（WASAPI 设备链路 + lib/rvc RealtimeEngine + TorchGate）
// 状态机：start_realtime() 起 worker 线程（加载模型/打开设备/推理循环）；
//         poll_realtime() 每帧把主机统计镜像到 realtime，并把可热更新参数推回主机；
//         stop_realtime() 请求停止并 join（阻塞约 0.1~0.5 s，官方 stop_stream 同口径）。
// ---------------------------------------------------------------------------

bool App::realtime_can_run() const {
	if (realtime_host.busy()) return false;
	const std::string model = cfg.rt_model.empty() ? cfg.rvc_model : cfg.rt_model;
	if (cfg.rvc_root.empty() || !is_directory(cfg.rvc_root)) return false;
	if (model.empty() || !path_exists(model)) return false;
	if (!cfg.rt_index.empty() && !path_exists(cfg.rt_index)) return false;
	return true;
}

audio::RealtimeHostConfig App::make_realtime_config() const {
	audio::RealtimeHostConfig config;
	config.rvc_root = cfg.rvc_root;
	config.model_path = cfg.rt_model.empty() ? cfg.rvc_model : cfg.rt_model;
	config.index_path = cfg.rt_index;
	config.host_api = cfg.rt_hostapi.empty() ? "WASAPI" : cfg.rt_hostapi;
	config.wasapi_exclusive = cfg.rt_wasapi_exclusive;
	config.input_device = cfg.rt_input_device;
	config.output_device = cfg.rt_output_device;
	config.use_model_sample_rate = cfg.rt_sr_mode == 0;
	config.pitch = cfg.rt_pitch;
	config.formant = cfg.rt_formant;
	config.index_rate = cfg.rt_index_rate;
	config.rms_mix = cfg.rt_rms_mix;
	config.threshold = cfg.rt_threshold;
	config.f0_method = cfg.rt_f0_method;
	// AppConfig 存秒（官方 realtime_gui 的 GUI 单位：block_time/crossfade_length/extra_time），
	// RealtimeHostConfig/RealtimeEngine 用毫秒。
	config.block_ms = cfg.rt_block_time * 1000.0;
	config.crossfade_ms = cfg.rt_crossfade * 1000.0;
	config.extra_ms = cfg.rt_extra_time * 1000.0;
	config.input_denoise = cfg.rt_i_noise_reduce;
	config.output_denoise = cfg.rt_o_noise_reduce;
	config.mode = cfg.rt_mode;
	const auto auto_cuda = cfg.rvc_device == 2 ? rvc::core::select_cuda_inference_device() : std::nullopt;
	config.use_cuda = cfg.rvc_device == 1 || cfg.rvc_device == 2;   // 自动 = 先尝试 GPU 运行时模块，失败回退 CPU
	config.use_directml_features = cfg.rvc_device == 3;
	config.device_index = auto_cuda.value_or(cfg.rvc_device_index);
	config.fp16_mode = cfg.rvc_use_fp16;
	config.use_cuda_graphs = true;              // 官方实时路径默认启用 CUDA Graph
	return config;
}

bool App::start_realtime() {
	if (!realtime_can_run()) {
		const std::string model = cfg.rt_model.empty() ? cfg.rvc_model : cfg.rt_model;
		if (cfg.rvc_root.empty() || !is_directory(cfg.rvc_root))
			toast("请先设置 RVC 包根目录（含 assets/hubert_base、assets/rmvpe）");
		else if (model.empty() || !path_exists(model))
			toast("请先选择实时变声 RVC 模型（.pth）");
		else
			toast("实时变声参数不完整");
		return false;
	}
	const audio::RealtimeHostConfig config = make_realtime_config();
	realtime = RealtimeState{};
	realtime.running = true;
	realtime.loading = true;
	realtime.phase = "启动中：加载模型 / 打开音频设备";
	realtime_failure_logged_ = false;
	ensure_directory(cfg.output_dir);
	append_log("--- RVC 实时变声开始 ---", 1);
	append_log("模型：" + config.model_path, 0);
	append_log("输入设备：" + (config.input_device.empty() ? std::string("系统默认录音设备")
														    : config.input_device), 0);
	append_log("输出设备：" + (config.output_device.empty() ? std::string("系统默认播放设备")
														    : config.output_device), 0);
	const char* f0 = config.f0_method == 1 ? "pm" : (config.f0_method == 2 ? "fcpe" : "rmvpe");
	append_audit("RVC 实时：WASAPI " + std::string(config.wasapi_exclusive ? "独占" : "共享") +
		" · 采样率类型=" + (config.use_model_sample_rate ? "模型" : "设备") +
		" · 块=" + std::to_string(static_cast<int>(config.block_ms + 0.5)) + "ms" +
		" · 交叉淡化=" + std::to_string(static_cast<int>(config.crossfade_ms + 0.5)) + "ms" +
		" · extra=" + std::to_string(static_cast<int>(config.extra_ms)) + "ms" +
		" · f0=" + f0 +
		" · 降噪 I/O=" + std::string(config.input_denoise ? "开" : "关") + "/" +
		std::string(config.output_denoise ? "开" : "关") +
		" · 模式=" + (config.mode == 1 ? "输入监听" : "输出变声"));
	if (!realtime_host.start(config)) {
		realtime.running = false;
		realtime.loading = false;
		realtime.failed = true;
		realtime.error = "实时主机启动失败（可能已在运行）";
		toast(realtime.error);
		return false;
	}
	append_audit(std::string("RVC 实时宿主：") + (realtime_host.using_gpu_backend() ? "GPU 运行时模块" : "CPU"));
	set_status("RVC 实时变声启动中…");
	return true;
}

void App::stop_realtime() {
	if (!realtime_host.busy()) {
		realtime.running = false;
		realtime.loading = false;
		realtime.ready = false;
		if (realtime.phase != "失败") realtime.phase = "已停止";
		return;
	}
	realtime.phase = "正在停止…";
	set_status("正在停止实时变声…");
	realtime_host.stop();
	realtime.running = false;
	realtime.loading = false;
	realtime.ready = false;
	realtime.phase = "已停止";
	append_log("RVC 实时变声已停止", 0);
	toast("实时变声已停止");
}

void App::poll_realtime() {
	const audio::RealtimeHostStats stats = realtime_host.stats();
	realtime.running = realtime_host.busy();
	realtime.loading = stats.loading;
	realtime.ready = stats.ready;
	realtime.failed = stats.failed;
	realtime.phase = stats.status;
	realtime.error = stats.error;
	realtime.input_device = stats.input_device;
	realtime.output_device = stats.output_device;
	realtime.device_label = stats.device_label;
	// 主机未启动时 stats 里是空串：用配置口径回填，避免右卡「模式」行空白
	realtime.f0_name = stats.f0_name.empty()
		? std::string(cfg.rt_f0_method == 1 ? "pm" : (cfg.rt_f0_method == 2 ? "fcpe" : "rmvpe"))
		: stats.f0_name;
	realtime.mode_name = stats.mode_name.empty() ? std::string(cfg.rt_mode == 1 ? "输入监听" : "输出变声")
												 : stats.mode_name;
	realtime.index_path = stats.index_path;
	realtime.sample_rate = stats.sample_rate;
	realtime.block_frames = stats.block_frames;
	realtime.buffer_frames = stats.buffer_frames;
	realtime.exclusive = stats.exclusive;
	realtime.cuda = stats.cuda;
	realtime.fp16 = stats.fp16;
	realtime.cuda_graphs = stats.cuda_graphs;
	realtime.captured_blocks = stats.captured_blocks;
	realtime.processed_blocks = stats.processed_blocks;
	realtime.rendered_blocks = stats.rendered_blocks;
	realtime.dropped_blocks = stats.dropped_blocks;
	realtime.underrun_blocks = stats.underrun_blocks;
	realtime.last_infer_ms = stats.last_infer_ms;
	realtime.avg_infer_ms = stats.avg_infer_ms;
	realtime.max_infer_ms = stats.max_infer_ms;
	realtime.output_latency_ms = stats.output_latency_ms;
	realtime.algo_latency_ms = stats.algo_latency_ms;
	realtime.elapsed_seconds = stats.elapsed_seconds;

	// 可热更新参数（官方事件循环的 hot update：pitch/formant/index_rate/rms_mix/threshold/f0/降噪/模式）
	if (realtime.ready) {
		audio::RealtimeLiveParams live;
		live.pitch = cfg.rt_pitch;
		live.formant = cfg.rt_formant;
		live.index_rate = cfg.rt_index_rate;
		live.rms_mix = cfg.rt_rms_mix;
		live.threshold = cfg.rt_threshold;
		live.f0_method = cfg.rt_f0_method;
		live.input_denoise = cfg.rt_i_noise_reduce;
		live.output_denoise = cfg.rt_o_noise_reduce;
		live.mode = cfg.rt_mode;
		realtime_host.update_live(live);
	}
	if (realtime.failed && !realtime_failure_logged_) {
		realtime_failure_logged_ = true;
		append_log("RVC 实时变声失败：" + stats.error, 4);
		toast("实时变声失败：" + stats.error);
	} else if (!realtime.failed) {
		realtime_failure_logged_ = false;
	}
}

// ---------------------------------------------------------------------------
// GPU 路径：gsv_gpu.dll（CUDA 依赖在 DLL 内；主 exe 保持 CPU-only）
// ---------------------------------------------------------------------------
namespace {

void gsv_gpu_log_cb(void* user, int level, const char* message) {
	auto* app = static_cast<App*>(user);
	std::lock_guard<std::mutex> lock(app->gsv_gpu_mutex);
	LogLine line;
	line.text = message != nullptr ? message : "";
	line.level = level;
	line.at = now_since_start();
	app->gsv_gpu_logs.push_back(std::move(line));
	while (app->gsv_gpu_logs.size() > 200) app->gsv_gpu_logs.pop_front();
	if (level == 4) {
		app->gsv_gpu_error = message != nullptr ? message : "";
	}
}

void gsv_gpu_progress_cb(void* user, int stage, int percent) {
	auto* app = static_cast<App*>(user);
	app->gsv_gpu_stage.store(stage);
	app->gsv_gpu_percent.store(percent);
}

void gsv_gpu_chunk_cb(void* user, int index, int count, double) {
	auto* app = static_cast<App*>(user);
	app->gsv_gpu_chunks.store(count);
	app->gsv_gpu_chunk.store(index);
}

void gsv_gpu_pcm_cb(void* user, const std::int16_t*, std::uint64_t count, int, int) {
	if (!count) return;
	auto* app = static_cast<App*>(user);
	app->gsv_gpu_pcm_samples.fetch_add(count);
	app->gsv_gpu_pcm_blocks.fetch_add(1);
}

int gsv_gpu_cancel_cb(void* user) {
	auto* app = static_cast<App*>(user);
	return app->gsv_gpu_cancel.load() != 0 ? 1 : 0;
}

const char* gsv_gpu_stage_text(int stage) {
	switch (stage) {
	case 0: return gsv::i18n::gsv_caption("加载模型");
	case 1: return gsv::i18n::gsv_caption("编码参考音");
	case 2: return gsv::i18n::gsv_caption("合成中");
	case 3: return gsv::i18n::gsv_caption("保存结果");
	case 4: return gsv::i18n::gsv_caption("完成");
	case 5: return gsv::i18n::gsv_caption("失败");
	case 6: return gsv::i18n::gsv_caption("已取消");
	default: return gsv::i18n::gsv_caption("准备中");
	}
}

} // namespace

bool App::start_gsv_gpu() {
	if (gsv.active() || gsv_runner.busy()) return false;
	if (!gsv_models_ready() || !path_exists(cfg.gsv_ref_wav) || trim_copy(cfg.gsv_ref_text).empty() ||
		trim_copy(cfg.gsv_text).empty()) {
		toast(gsv::i18n::gsv_caption("GPT-SoVITS 参数不齐（模型/参考音/文本）"));
		return false;
	}
	gsv_weights_ = configured_gsv_weights(cfg);
	if (const auto error = gsv_weight_path_error(gsv_weights_); !error.empty()) {
		toast(error);
		return false;
	}
	ensure_directory(cfg.output_dir);

	std::string error;
	gpu::GsvGpuClient& client = gpu::gsv_gpu_client();
	const std::string hint = path_join(path_join(cfg.gsv_root, "out"), "bin");
	if (!client.load(hint, &error) || !client.available()) {
		append_log("GPT-SoVITS GPU 不可用，回退 CPU：" + (error.empty() ? std::string("DLL 不可用或无 CUDA 设备") : error), 3);
		toast(gsv::i18n::gsv_caption("GPU 不可用，已回退 CPU"));
		return start_gsv_cpu();
	}
	const bool has_weight_override = gsv_weights_ != gsv::WeightSources{};
	if (has_weight_override && !client.supports_weight_sources()) {
		append_log("当前 gsv_gpu.dll 无法读取原版权重，已用 CPU 加载所选权重", 3);
		toast(gsv::i18n::gsv_caption("当前 GPU 模块版本较旧，已回退 CPU"));
		return start_gsv_cpu();
	}
	const bool supports_advanced = client.supports_advanced_options();
	const bool semantic = cfg.gsv_semantic_streaming;
	if (semantic && !client.supports_semantic_streaming()) {
		append_log("当前 GPU 模块缺少语义流式入口，本次使用 CPU", 3);
		return start_gsv_cpu();
	}
	const bool fragment = cfg.gsv_return_fragment;
	if (!supports_advanced && (fragment || cfg.gsv_batch_size > 1 || cfg.gsv_cache_dit_mode != "off" ||
			!cfg.gsv_use_flash_attention)) {
		append_log("当前 gsv_gpu.dll 版本较旧，已用 CPU 保留分段、批处理和 DiT 缓存设置", 3);
		toast(gsv::i18n::gsv_caption("GPU 模块需要更新，当前任务使用 CPU"));
		return start_gsv_cpu();
	}
	if (gsv_gpu_handle == nullptr) {
		gsv_gpu_handle = client.create();
	}
	if (gsv_gpu_handle == nullptr) {
		append_log("GPT-SoVITS GPU 会话创建失败，回退 CPU", 3);
		toast(gsv::i18n::gsv_caption("GPU 会话创建失败，已回退 CPU"));
		return start_gsv_cpu();
	}

	gsv_req_ = make_gsv_request();
	gsv = GsvState{};
	gsv.phase = GsvState::Phase::Loading;
	gsv.phase_text = gsv::i18n::gsv_caption("加载模型");
	gsv.running = true;
	gsv.started_at = GsvState::now_seconds();
	gsv.progress = 0.02f;
	{
		std::lock_guard<std::mutex> lock(gsv_gpu_mutex);
		gsv_gpu_logs.clear();
		gsv_gpu_error.clear();
		gsv_gpu_out = gsv_req_.out_wav;
		gsv_gpu_seconds = 0.0;
	}
	gsv_gpu_mode = true;
	gsv_gpu_finished.store(false);
	gsv_gpu_result.store(0);
	gsv_gpu_stage.store(0);
	gsv_gpu_percent.store(0);
	gsv_gpu_chunk.store(0);
	gsv_gpu_chunks.store(0);
	gsv_gpu_pcm_samples.store(0);
	gsv_gpu_pcm_blocks.store(0);
	gsv_gpu_cancel.store(0);

	append_log("--- GPT-SoVITS 合成（GPU / gsv_gpu.dll）---", 1);
	append_log("模型：" + gsv_req_.models_dir, 0);
	append_log("参考音：" + gsv_req_.ref_wav, 0);
	append_log("输出：" + gsv_req_.out_wav, 0);
	if (supports_advanced) {
		append_audit(std::format("GSV CUDA ABI v4：batch={} threshold={:.2f} split_bucket={} "
			"return_fragment={} cache_dit={} flash_attention={} cuda_graph={}",
			gsv_req_.batch_size, gsv_req_.batch_threshold, gsv_req_.split_bucket, fragment,
			gsv_req_.cache_dit.mode, gsv_req_.use_flash_attention, gsv_req_.use_cuda_graph));
	} else if (gsv_req_.use_cuda_graph) {
		append_audit_once("gsv_gpu_legacy_graph", "旧版 gsv_gpu.dll 使用原有 CUDA 推理，CUDA Graph 需要 ABI v4");
	}
	if (client.supports_extended_options()) {
		append_audit_once("gsv_gpu_abi_v2", "GSV GPU 路径：已将采样参数与 fp16 设置传给 GPU 引擎");
	} else {
		const std::string ignored = gsv_gpu_ignored_params(cfg);
		if (!ignored.empty()) {
			append_log("旧版 gsv_gpu.dll 对以下设置使用默认值：" + ignored, 3);
		}
	}

	if (gsv_gpu_thread.joinable()) gsv_gpu_thread.join();
	gsv_gpu_thread = std::thread([this, has_weight_override, supports_advanced, fragment, semantic]() {
		GsvGpuRequest request{};
		request.models_dir = gsv_req_.models_dir.c_str();
		request.ref_wav = gsv_req_.ref_wav.c_str();
		request.ref_text = gsv_req_.ref_text.c_str();
		request.text = gsv_req_.text.c_str();
		request.ref_lang = gsv_req_.ref_lang.c_str();
		request.text_lang = gsv_req_.text_lang.c_str();
		request.split_method = gsv_req_.split_method.c_str();
		request.out_wav = gsv_req_.out_wav.c_str();
		request.speed = gsv_req_.speed;
		request.seed = gsv_req_.seed;
		request.top_k = gsv_req_.top_k;
		GsvGpuOptions options;
		options.top_p = gsv_req_.top_p;
		options.temperature = gsv_req_.temperature;
		options.repetition_penalty = gsv_req_.repetition_penalty;
		options.fragment_interval = gsv_req_.fragment_interval;
		options.sample_steps = gsv_req_.sample_steps;
		options.cfg_rate = gsv_req_.cfg_rate;
		if (gsv_req_.fp16 == gsv::Fp16Mode::On) options.precision = GsvGpuPrecision::On;
		if (gsv_req_.fp16 == gsv::Fp16Mode::Off) options.precision = GsvGpuPrecision::Off;
		const GsvGpuWeights weights{gsv_weights_.gpt.c_str(), gsv_weights_.sovits.c_str(),
			gsv_weights_.sovits_base.c_str()};
		GsvGpuAdvancedOptions advanced;
		advanced.batch_size = gsv_req_.batch_size;
		advanced.batch_threshold = gsv_req_.batch_threshold;
		advanced.split_bucket = gsv_req_.split_bucket;
		advanced.return_fragment = fragment;
		advanced.cache_dit_mode = gsv_req_.cache_dit.mode.c_str();
		advanced.cache_dit_front_blocks = gsv_req_.cache_dit.front_blocks.value_or(-1);
		advanced.cache_dit_threshold = gsv_req_.cache_dit.threshold;
		advanced.cache_dit_warmup = gsv_req_.cache_dit.warmup;
		advanced.cache_dit_downsample = gsv_req_.cache_dit.downsample;
		advanced.use_flash_attention = gsv_req_.use_flash_attention;
		advanced.use_cuda_graph = gsv_req_.use_cuda_graph;
		advanced.chunk = &gsv_gpu_chunk_cb;
		if (semantic) advanced.audio = &gsv_gpu_pcm_cb;
		const int result = gpu::gsv_gpu_client().run(gsv_gpu_handle, request, options,
			has_weight_override ? &weights : nullptr, supports_advanced ? &advanced : nullptr, semantic, &gsv_gpu_log_cb,
			&gsv_gpu_progress_cb, &gsv_gpu_cancel_cb, this);
		gsv_gpu_result.store(result);
		gsv_gpu_finished.store(true);
	});
	set_status(gsv::i18n::gsv_caption("GPT-SoVITS：GPU 加载模型…"));
	return true;
}

void App::poll_gsv_gpu() {
	if (!gsv_gpu_mode) return;

	{
		std::deque<LogLine> pending;
		{
			std::lock_guard<std::mutex> lock(gsv_gpu_mutex);
			pending.swap(gsv_gpu_logs);
		}
		for (const LogLine& line : pending) {
			append_log(line.text, line.level);
			LogLine copy = line;
			copy.at = now_since_start();
			gsv.lines.push_back(std::move(copy));
			while (gsv.lines.size() > 200) gsv.lines.pop_front();
		}
	}

	const int stage = gsv_gpu_stage.load();
	const int percent = gsv_gpu_percent.load();
	gsv.phase_text = gsv_gpu_stage_text(stage);
	gsv.progress = std::max(gsv.progress, static_cast<float>(percent) / 100.0f);
	gsv.chunk = gsv_gpu_chunk.load();
	gsv.chunks = gsv_gpu_chunks.load();
	if (const auto samples = gsv_gpu_pcm_samples.load()) {
        gsv.audio_seconds = samples / 48000.0;
        if (stage == 2) gsv.phase_text = gsv::i18n::gsv_format("语义流式 {:.2f} 秒", gsv.audio_seconds);
    }

	if (!gsv_gpu_finished.load()) {
		return;
	}
	if (gsv_gpu_thread.joinable()) {
		gsv_gpu_thread.join();
	}
	const int result = gsv_gpu_result.load();
	gsv.running = false;
	gsv.ended_at = GsvState::now_seconds();
	gsv_gpu_mode = false;
	if (gsv_preloading_) {
		gsv_preloading_ = false;
		if (result == 0) {
			finish_gsv_preload();
			return;
		}
	}
	if (result == 1) {
		gsv.phase = GsvState::Phase::Cancelled;
		gsv.phase_text = gsv::i18n::gsv_caption("已取消");
		append_log("GPT-SoVITS GPU 生成已取消", 3);
		set_status(gsv::i18n::gsv_caption("GPT-SoVITS：已取消"));
		return;
	}
	if (result < 0) {
		std::string error;
		{
			std::lock_guard<std::mutex> lock(gsv_gpu_mutex);
			error = gsv_gpu_error;
		}
		gsv.phase = GsvState::Phase::Failed;
		gsv.failed = true;
		gsv.error = error.empty() ? gsv::i18n::gsv_caption("GPU 推理失败（详细见日志）") : error;
		gsv.progress = 1.0f;
		append_log("GPT-SoVITS GPU 失败：" + gsv.error, 4);
		toast(gsv::i18n::gsv_caption("GPT-SoVITS GPU 生成失败"));
		set_status(gsv::i18n::gsv_caption("GPT-SoVITS：失败"));
		return;
	}
	gsv.phase = GsvState::Phase::Done;
	gsv.phase_text = gsv::i18n::gsv_caption("完成");
	gsv.done = true;
	gsv.progress = 1.0f;
	{
		std::lock_guard<std::mutex> lock(gsv_gpu_mutex);
		if (!gsv_gpu_out.empty()) gsv.out_path = gsv_gpu_out;
		if (gsv_gpu_seconds > 0.0) gsv.audio_seconds = gsv_gpu_seconds;
		if (const auto blocks = gsv_gpu_pcm_blocks.load())
			append_log(std::format("语义流式已返回 {} 个 PCM 块，{} 个采样", blocks, gsv_gpu_pcm_samples.load()), 5);
	}
	if (gsv.out_path.empty()) gsv.out_path = gsv_req_.out_wav;
	append_log("GPT-SoVITS 完成（GPU）：" + gsv.out_path, 5);
	toast(gsv::i18n::gsv_caption("GPT-SoVITS 合成完成"));
	set_status(gsv::i18n::gsv_caption("GPT-SoVITS：完成"));
	rescan_results();
	if (!gsv.out_path.empty()) select_result(gsv.out_path);
}

void App::stop_gsv_gpu() {
	if (!gsv_gpu_mode && !gsv_gpu_thread.joinable()) return;
	gsv_gpu_cancel.store(1);
	if (gsv_gpu_thread.joinable()) {
		gsv_gpu_thread.join();
	}
	gsv_gpu_mode = false;
}

bool App::gsv_models_ready() const { return gsv_model_files_ready(cfg.gsv_models); }

bool App::gsv_can_run() const {
	return gsv_models_ready() && path_exists(cfg.gsv_ref_wav) && !trim_copy(cfg.gsv_ref_text).empty() &&
		!trim_copy(cfg.gsv_text).empty();
}

gsv::Request App::make_gsv_request() const {
	gsv::Request req;
	req.models_dir = cfg.gsv_models;
	req.ref_wav = cfg.gsv_ref_wav;
	req.ref_text = cfg.gsv_ref_text;
	req.text = cfg.gsv_text;
	req.ref_lang = cfg.gsv_ref_lang.empty() ? cfg.gsv_lang : cfg.gsv_ref_lang;
	req.text_lang = cfg.gsv_lang;
	req.split_method = cfg.gsv_split;
	// 采样参数（官方 WebUI/API 同名语义）
	req.top_k = cfg.gsv_top_k;
	req.top_p = static_cast<double>(cfg.gsv_top_p);
	req.temperature = static_cast<double>(cfg.gsv_temperature);
	req.repetition_penalty = static_cast<double>(cfg.gsv_repetition_penalty);
	req.speed = static_cast<double>(cfg.gsv_speed);
	req.fragment_interval = static_cast<double>(cfg.gsv_fragment_interval);
	req.seed = cfg.gsv_seed;
	// CFM 变体：0 / NaN = 用模型 meta.json 的默认变体；其余按导出期常量选择
	req.sample_steps = cfg.gsv_sample_steps;
	req.cfg_rate = cfg.gsv_cfg_rate < 0.0f ? std::numeric_limits<double>::quiet_NaN()
	                                      : static_cast<double>(cfg.gsv_cfg_rate);
	// —— 官方 TTS.run / WebUI 高级参数（GUI 进阶区；CPU/Engine 路径生效，GPU DLL ABI 不携带）——
	req.batch_size = cfg.gsv_semantic_streaming ? 1 : cfg.gsv_batch_size;
	req.batch_threshold = static_cast<double>(cfg.gsv_batch_threshold);
	req.split_bucket = cfg.gsv_split_bucket;
	// cache-dit（DiT 推理缓存）：mode = off/auto/f4/f8/f16；fn/thr/warmup/ds 对应官方 dbcache 控件
	req.cache_dit.mode = cfg.gsv_cache_dit_mode;
	req.cache_dit.static_conditioning = false;
	req.cache_dit.front_blocks.reset();
	if (cfg.gsv_cache_dit_fn >= 0)
		req.cache_dit.front_blocks = static_cast<std::int64_t>(cfg.gsv_cache_dit_fn);
	req.cache_dit.threshold = static_cast<double>(cfg.gsv_cache_dit_threshold);
	req.cache_dit.warmup = cfg.gsv_cache_dit_warmup;
	req.cache_dit.downsample = cfg.gsv_cache_dit_downsample;
	req.use_flash_attention = cfg.gsv_use_flash_attention;
	req.use_cuda_graph = cfg.gsv_use_cuda_graph;
	req.use_cuda = cfg.gsv_device == 1;   // CUDA 需要 GPU 版 gsv_cpp 构建（GSV_LIB_DIR 指向 out/build/cuda_probe/Release）
	// fp16 三态（页面/设置持久化）；CPU 会话由引擎强制 fp32，CUDA 会话按官方 device_config 规则
	req.fp16 = gsv_fp16_mode_from_config(cfg.gsv_use_fp16);
	req.out_wav = path_join(path_join(cfg.output_dir, "gsv"), gsv_output_name());
	return req;
}

bool App::gsv_start_generate() {
	// return_fragment（官方 TTS.run(return_fragment=True)）：走 Runner::start_fragment，逐文本段回调 Audio；
	// 与 batch 同时开启时由引擎按官方语义分组（组内可批 T2S）。
	if (cfg.gsv_semantic_streaming) {
		append_audit_once("gsv_semantic", "GSV 语义流式：逐窗口返回 PCM");
		return gsv_runner.start_stream(gsv_req_, true);
	}
	gsv_fragment_ = cfg.gsv_return_fragment;
	if (gsv_fragment_) {
		append_audit_once("gsv_fragment", "GSV return_fragment=开：逐文本段返回");
		return gsv_runner.start_fragment(gsv_req_);
	}
	return gsv_runner.start(gsv_req_);
}

bool App::start_gsv() {
	if (gsv_training_active.load()) {
		toast(gsv::i18n::gsv_caption("请等待 GPT-SoVITS 微调训练结束后再合成"));
		return false;
	}
	if (gsv.active() || gsv_runner.busy()) return false;
	gsv_weight_reload_pending_ = false;
	if (cfg.gsv_device == 1) return start_gsv_gpu();
	return start_gsv_cpu();
}

bool App::start_gsv_cpu() {
	if (!gsv_models_ready()) {
		toast(gsv::i18n::gsv_caption("GPT-SoVITS 模型目录不完整：") + cfg.gsv_models);
		return false;
	}
	if (!path_exists(cfg.gsv_ref_wav)) {
		toast(gsv::i18n::gsv_caption("参考音频不存在：") + cfg.gsv_ref_wav);
		return false;
	}
	if (trim_copy(cfg.gsv_ref_text).empty() || trim_copy(cfg.gsv_text).empty()) {
		toast(gsv::i18n::gsv_caption("参考文本与待合成文本不能为空"));
		return false;
	}
	ensure_directory(path_join(cfg.output_dir, "gsv"));

	gsv_req_ = make_gsv_request();
	gsv_req_.use_cuda = false;
	gsv_weights_ = configured_gsv_weights(cfg);
	if (const auto error = gsv_weight_path_error(gsv_weights_); !error.empty()) {
		toast(error);
		return false;
	}
	gsv = GsvState{};
	const std::string ref_sig = gsv_reference_signature(gsv_req_);
	const bool model_reusable = gsv_runner.loaded() &&
		gsv_active_models_ == gsv_req_.models_dir && gsv_active_device_ == (gsv_req_.use_cuda ? 1 : 0) &&
		gsv_active_weights_ == gsv_weights_;
	const bool state_reusable = model_reusable && gsv_runner.reference_ready() && gsv_active_ref_sig_ == ref_sig;

	gsv.phase = state_reusable ? GsvState::Phase::Generating : GsvState::Phase::Loading;
	gsv.phase_text = state_reusable ? gsv::i18n::gsv_caption("合成中") : gsv::i18n::gsv_caption("加载模型");
	gsv.running = true;
	gsv.started_at = GsvState::now_seconds();
	gsv.progress = state_reusable ? 0.35f : 0.02f;
	gsv.loaded = gsv_runner.loaded();
	gsv.reference_ready = gsv_runner.reference_ready();
	gsv_stage_ = state_reusable ? 2 : model_reusable ? 1 : 0;

	append_log("--- GPT-SoVITS 合成 ---", 1);
	append_log("模型：" + gsv_req_.models_dir, 0);
	append_log("参考音：" + gsv_req_.ref_wav, 0);
	{
		const std::string cfg_text =
			gsv_req_.cfg_rate < 0.0 ? std::string("默认") : std::format("{:.2f}", gsv_req_.cfg_rate);
		char params[320];
		std::snprintf(params, sizeof(params),
			"采样 top_k=%lld top_p=%.2f temperature=%.2f repetition_penalty=%.2f speed=%.2f "
			"fragment_interval=%.2f seed=%lld steps=%lld cfg=%s 切分=%s",
			static_cast<long long>(gsv_req_.top_k), gsv_req_.top_p, gsv_req_.temperature,
			gsv_req_.repetition_penalty, gsv_req_.speed, gsv_req_.fragment_interval,
			static_cast<long long>(gsv_req_.seed), static_cast<long long>(gsv_req_.sample_steps),
			cfg_text.c_str(), gsv_req_.split_method.c_str());
		append_log(params, 1);
	}
	// 高级参数审计（官方 TTS.run / WebUI：batch、return_fragment、cache-dit、flash、CUDA Graph）
	{
		char advanced[384];
		std::snprintf(advanced, sizeof(advanced),
			"高级参数 batch=%lld threshold=%.2f split_bucket=%s return_fragment=%s cache_dit=%s(fn=%lld thr=%.3f "
			"warmup=%lld ds=%lld) use_flash_attention=%s use_cuda_graph=%s",
			static_cast<long long>(gsv_req_.batch_size), gsv_req_.batch_threshold,
			gsv_req_.split_bucket ? "开" : "关", cfg.gsv_return_fragment ? "开" : "关",
			gsv_req_.cache_dit.mode.c_str(),
			static_cast<long long>(gsv_req_.cache_dit.front_blocks.value_or(-1)), gsv_req_.cache_dit.threshold,
			static_cast<long long>(gsv_req_.cache_dit.warmup),
			static_cast<long long>(gsv_req_.cache_dit.downsample),
			gsv_req_.use_flash_attention ? "开" : "关", gsv_req_.use_cuda_graph ? "开" : "关");
		append_audit(advanced);
	}
	append_log("输出：" + gsv_req_.out_wav, 0);
	const std::string fp16_audit_key = "gsv_fp16:" + cfg.gsv_use_fp16 + ":" +
		(gsv_req_.use_cuda ? "cuda" : "cpu");
	const std::string fp16_audit_text = "GSV fp16=" + cfg.gsv_use_fp16 + "（引擎三态 " +
		std::string(cfg.gsv_use_fp16 == "auto" ? "Auto：CUDA 满足官方 device_config 才开"
			: cfg.gsv_use_fp16 == "on" ? "On：强制 CUDA half（CPU 会被引擎降级并告警）"
			: "Off：强制 fp32") +
		"；模块表见引擎 FP16 日志）";
	if (gsv_req_.use_cuda) append_audit_once(fp16_audit_key, fp16_audit_text);
	else append_audit_once(fp16_audit_key, fp16_audit_text + "；CPU 恒 fp32");
	const bool started = state_reusable ? gsv_start_generate() : model_reusable ?
		gsv_runner.prepare_reference(gsv_req_) : gsv_runner.load_with_weights(gsv_req_, gsv_weights_);
	if (!started) {
		gsv.phase = GsvState::Phase::Failed;
		gsv.failed = true;
		gsv.running = false;
		gsv.error = gsv::i18n::gsv_caption("推理线程启动失败");
		append_log(gsv::i18n::gsv_caption("GPT-SoVITS 推理线程启动失败"), 4);
		toast(gsv::i18n::gsv_caption("GPT-SoVITS 推理线程启动失败"));
		return false;
	}
	set_status(state_reusable ? gsv::i18n::gsv_caption("GPT-SoVITS：合成中…") : gsv::i18n::gsv_caption("GPT-SoVITS：加载模型…"));
	return true;
}

void App::cancel_gsv() {
	if (!gsv.active()) return;
	if (gsv_gpu_mode) {
		gsv_gpu_cancel.store(1);
		gsv.phase_text = gsv::i18n::gsv_caption("取消中…");
		append_log("已请求取消 GPT-SoVITS GPU 生成（段边界生效）", 3);
		set_status(gsv::i18n::gsv_caption("GPT-SoVITS：取消中…"));
		return;
	}
	gsv_runner.cancel();
	gsv.phase = GsvState::Phase::Cancelled;
	gsv.phase_text = gsv::i18n::gsv_caption("已取消");
	gsv.running = false;
	gsv.ended_at = GsvState::now_seconds();
	append_log("已请求取消 GPT-SoVITS 生成", 3);
	set_status(gsv::i18n::gsv_caption("GPT-SoVITS：已取消"));
}

void App::request_gsv_weight_reload() {
	gsv_weight_reload_pending_ = true;
}

void App::finish_gsv_preload() {
	gsv_preloading_ = false;
	gsv.running = false;
	gsv.loaded = true;
	gsv.reference_ready = false;
	gsv.phase = GsvState::Phase::Idle;
	gsv.phase_text = gsv::i18n::gsv_caption("权重已加载");
	gsv.progress = 1.0f;
	gsv.ended_at = GsvState::now_seconds();
	append_log("GPT-SoVITS 权重已加载：" + gsv_req_.models_dir, 5);
	set_status(gsv::i18n::gsv_caption("GPT-SoVITS：权重已加载"));
}

void App::preload_gsv_weights() {
	gsv_weight_reload_pending_ = false;
	gsv_req_ = make_gsv_request();
	gsv_weights_ = configured_gsv_weights(cfg);
	gsv = GsvState{};
	gsv.phase = GsvState::Phase::Loading;
	gsv.phase_text = gsv::i18n::gsv_caption("加载权重");
	gsv.started_at = GsvState::now_seconds();
	auto error = gsv_weight_path_error(gsv_weights_);
	if (error.empty() && !gsv_models_ready()) error = gsv::i18n::gsv_caption("模型目录不完整：") + cfg.gsv_models;
	if (error.empty() && gsv_req_.use_cuda) {
		auto& client = gpu::gsv_gpu_client();
		const auto hint = path_join(path_join(cfg.gsv_root, "out"), "bin");
		if (client.load(hint, &error) && client.available() && client.supports_preload()) {
			if (!gsv_gpu_handle) gsv_gpu_handle = client.create();
			if (!gsv_gpu_handle) error = gsv::i18n::gsv_caption("GPU 会话创建失败");
			else {
				if (gsv_gpu_thread.joinable()) gsv_gpu_thread.join();
				gsv_gpu_error.clear();
				gsv_gpu_stage.store(0);
				gsv_gpu_percent.store(0);
				gsv_gpu_chunk.store(0);
				gsv_gpu_chunks.store(0);
				gsv_gpu_pcm_samples.store(0);
				gsv_gpu_cancel.store(0);
				gsv_gpu_finished.store(false);
				gsv_gpu_mode = gsv_preloading_ = gsv.running = true;
				gsv_gpu_thread = std::thread([this] {
					const GsvGpuWeights weights{gsv_weights_.gpt.c_str(), gsv_weights_.sovits.c_str(),
						gsv_weights_.sovits_base.c_str()};
					const auto precision = gsv_req_.fp16 == gsv::Fp16Mode::On ? GsvGpuPrecision::On :
						gsv_req_.fp16 == gsv::Fp16Mode::Off ? GsvGpuPrecision::Off : GsvGpuPrecision::Auto;
					const int result = gpu::gsv_gpu_client().load_weights(gsv_gpu_handle,
						gsv_req_.models_dir.c_str(), precision, &weights, &gsv_gpu_log_cb, this);
					gsv_gpu_result.store(gsv_gpu_cancel.load() && result == 0 ? 1 : result);
					gsv_gpu_finished.store(true);
				});
				return;
			}
		} else {
			append_log("当前 GPU 模块无法预加载权重，使用 CPU", 3);
			error.clear();
			gsv_req_.use_cuda = false;
		}
	}
	if (error.empty()) {
		gsv_stage_ = 0;
		if (gsv_runner.load_with_weights(gsv_req_, gsv_weights_)) {
			gsv_preloading_ = gsv.running = true;
			return;
		}
		error = gsv::i18n::gsv_caption("权重加载线程启动失败");
	}
	gsv.phase = GsvState::Phase::Failed;
	gsv.failed = true;
	gsv.phase_text = gsv::i18n::gsv_caption("加载权重失败");
	gsv.error = error;
	append_log(error, 4);
}

void App::poll_gsv() {
	if (gsv_weight_reload_pending_ && !gsv.active() && !gsv_runner.busy() && !gsv_training_active.load())
		preload_gsv_weights();
	if (gsv_gpu_mode) {
		poll_gsv_gpu();
		return;
	}
	const auto append_page_log = [this](const std::string& text, int level) {
		LogLine line;
		line.text = text;
		line.level = level;
		line.at = now_since_start();
		gsv.lines.push_back(std::move(line));
		while (gsv.lines.size() > 200) gsv.lines.pop_front();
	};

	for (const gsv::Event& event : gsv_runner.drain()) {
		switch (event.kind) {
		case gsv::Event::Kind::Log: {
			// FP16 决策/模块表、非 WAV 解码（Media Foundation）：审计行（level 3 + [audit]）
			// 额外落盘一次；页面仍按引擎原始级别显示，避免刷屏。
			const bool fp16_line = event.text.rfind("FP16", 0) == 0;
			const bool decode_line = event.text.find("Media Foundation") != std::string::npos ||
				event.text.find("非 WAV") != std::string::npos;
			if (fp16_line || decode_line) {
				append_audit_once("gsv_engine:" + event.text, event.text);
				append_page_log(event.text, gsv_level_value(event.level));
				break;
			}
			append_log(event.text, gsv_level_value(event.level));
			append_page_log(event.text, gsv_level_value(event.level));
			break;
		}
		case gsv::Event::Kind::Stage:
			gsv.phase_text = gsv_phase_name(event.stage);
			switch (event.stage) {
			case gsv::Stage::Loading: gsv.progress = std::max(gsv.progress, 0.05f); break;
			case gsv::Stage::PreparingReference: gsv.progress = std::max(gsv.progress, 0.20f); break;
			case gsv::Stage::Synthesizing: gsv.progress = std::max(gsv.progress, 0.35f); break;
			case gsv::Stage::Saving: gsv.progress = std::max(gsv.progress, 0.92f); break;
			default: break;
			}
			break;
		case gsv::Event::Kind::Plan:
			gsv.chunks = event.chunk_count;
			gsv.progress = std::max(gsv.progress, 0.40f);
			break;
		case gsv::Event::Kind::Chunk:
			gsv.chunk = event.chunk_index;
			gsv.chunks = std::max(gsv.chunks, event.chunk_count);
			if (event.chunk_count > 0) {
				gsv.progress = std::max(gsv.progress,
					0.40f + 0.50f * static_cast<float>(event.chunk_index) /
						static_cast<float>(event.chunk_count));
			}
			break;
		case gsv::Event::Kind::Saved:
			gsv.out_path = event.text;
			gsv.audio_seconds = event.seconds;
			gsv.progress = std::max(gsv.progress, 0.98f);
			break;
		case gsv::Event::Kind::Audio:
			if (cfg.gsv_semantic_streaming && event.sample_rate > 0 && !event.samples.empty()) {
				++gsv.semantic_blocks;
				gsv.audio_seconds += static_cast<double>(event.samples.size())/event.sample_rate;
                gsv.phase_text = gsv::i18n::gsv_format("语义流式 {:.2f} 秒", gsv.audio_seconds);
            }
			break;
		case gsv::Event::Kind::Finished: {
			if (gsv_stage_ == 0) {
				if (!event.ok) {
					gsv_preloading_ = false;
					gsv.phase = GsvState::Phase::Failed;
					gsv.failed = true;
					gsv.running = false;
					gsv.ended_at = GsvState::now_seconds();
					gsv.error = event.text.empty() ? gsv::i18n::gsv_caption("加载模型失败") : event.text;
					append_log("GPT-SoVITS 加载失败：" + gsv.error, 4);
					toast(gsv::i18n::gsv_caption("GPT-SoVITS 加载失败"));
					break;
				}
				gsv.loaded = true;
				gsv_active_models_ = gsv_req_.models_dir;
				gsv_active_weights_ = gsv_weights_;
				gsv_active_device_ = gsv_req_.use_cuda ? 1 : 0;
				gsv_active_ref_sig_.clear();
				if (gsv_preloading_) {
					finish_gsv_preload();
					break;
				}
				gsv.progress = std::max(gsv.progress, 0.18f);
				gsv_stage_ = 1;
				if (!gsv_runner.prepare_reference(gsv_req_)) {
					gsv.phase = GsvState::Phase::Failed;
					gsv.failed = true;
					gsv.running = false;
					gsv.ended_at = GsvState::now_seconds();
					gsv.error = gsv::i18n::gsv_caption("参考音编码线程启动失败");
					append_log("GPT-SoVITS 参考音编码线程启动失败", 4);
				}
				break;
			}
			if (gsv_stage_ == 1) {
				if (!event.ok) {
					gsv.phase = GsvState::Phase::Failed;
					gsv.failed = true;
					gsv.running = false;
					gsv.ended_at = GsvState::now_seconds();
					gsv.error = event.text.empty() ? gsv::i18n::gsv_caption("参考音编码失败") : event.text;
					append_log("GPT-SoVITS 参考音编码失败：" + gsv.error, 4);
					toast(gsv::i18n::gsv_caption("GPT-SoVITS 参考音编码失败"));
					break;
				}
				gsv.reference_ready = true;
				gsv_active_ref_sig_ = gsv_reference_signature(gsv_req_);
				gsv.progress = std::max(gsv.progress, 0.30f);
				gsv_stage_ = 2;
				if (!gsv_start_generate()) {
					gsv.phase = GsvState::Phase::Failed;
					gsv.failed = true;
					gsv.running = false;
					gsv.ended_at = GsvState::now_seconds();
					gsv.error = gsv::i18n::gsv_caption("生成线程启动失败");
					append_log("GPT-SoVITS 生成线程启动失败", 4);
				}
				break;
			}
			// 生成结束
			const gsv::Result result = gsv_runner.result();
			gsv.running = false;
			gsv.ended_at = GsvState::now_seconds();
			if (event.cancelled) {
				gsv.phase = GsvState::Phase::Cancelled;
				gsv.phase_text = gsv::i18n::gsv_caption("已取消");
				append_log("GPT-SoVITS 生成已取消", 3);
				set_status(gsv::i18n::gsv_caption("GPT-SoVITS：已取消"));
				break;
			}
			if (!event.ok) {
				gsv.phase = GsvState::Phase::Failed;
				gsv.failed = true;
				gsv.error = event.text.empty() ? result.error : event.text;
				append_log("GPT-SoVITS 生成失败：" + gsv.error, 4);
				toast(gsv::i18n::gsv_caption("GPT-SoVITS 生成失败"));
				set_status(gsv::i18n::gsv_caption("GPT-SoVITS：失败"));
				break;
			}
			gsv.phase = GsvState::Phase::Done;
			gsv.phase_text = gsv::i18n::gsv_caption("完成");
			gsv.done = true;
			gsv.progress = 1.0f;
			if (!result.out_wav.empty()) gsv.out_path = result.out_wav;
			if (result.seconds > 0.0) gsv.audio_seconds = result.seconds;
			if (gsv.semantic_blocks) append_log(std::format("语义流式已返回 {} 个 PCM 块", gsv.semantic_blocks), 5);
			append_log("GPT-SoVITS 完成：" + gsv.out_path, 5);
			toast(gsv::i18n::gsv_caption("GPT-SoVITS 合成完成"));
			set_status(gsv::i18n::gsv_caption("GPT-SoVITS：完成"));
			rescan_results();
			if (!gsv.out_path.empty()) select_result(gsv.out_path);
			break;
		}
		default: break;
		}
	}
}

void App::poll() {
	// 进度动画：帧率无关趋近
	const float t = std::clamp(run.progress, 0.0f, 1.0f);
	run.shown += (t - run.shown) * (1.0f - std::exp(-8.0f * Mk::wg2::metrics::deltaTime()));
	{
		const float rvc_t = std::clamp(rvc.progress, 0.0f, 1.0f);
		rvc.shown += (rvc_t - rvc.shown) * (1.0f - std::exp(-8.0f * Mk::wg2::metrics::deltaTime()));
	}
	{
		const float tool_t = std::clamp(rvc_tool.progress, 0.0f, 1.0f);
		rvc_tool.shown += (tool_t - rvc_tool.shown) * (1.0f - std::exp(-8.0f * Mk::wg2::metrics::deltaTime()));
	}
	{
		const float train_t = std::clamp(rvc_train.progress, 0.0f, 1.0f);
		rvc_train.shown += (train_t - rvc_train.shown) * (1.0f - std::exp(-8.0f * Mk::wg2::metrics::deltaTime()));
	}
	{
		const float gsv_t = std::clamp(gsv.progress, 0.0f, 1.0f);
		gsv.shown += (gsv_t - gsv.shown) * (1.0f - std::exp(-8.0f * Mk::wg2::metrics::deltaTime()));
	}

	// 播放结束自动收起"停止"态（WinMM 无回调，按时长判定）
	if (clip_playing && !playback_active()) clip_playing = false;

	for (const auto& event : runner.drain()) apply_event(event);
	poll_factory();
	poll_slicing();
	poll_rvc();
	poll_rvc_model_tool();
	poll_rvc_train();
	poll_realtime();
	poll_gsv();

	// 配置变化导致模型状态失效：等后台线程真正退出后再卸载（避免在 UI 线程 join）
	if (invalidate_pending_ && !runner.busy()) flush_invalidate();
	// 冒烟钩子：模型加载完成后自动开始一次生成
	if (pending_autorun && engine.ready() && !run.active()) {
		pending_autorun = false;
		start_run();
	}
	// 冒烟钩子：RVC 参数齐备后自动转换一次
	if (pending_rvc_autorun && !rvc.running && rvc_can_run()) {
		pending_rvc_autorun = false;
		start_rvc();
	} else if (pending_rvc_autorun && !rvc.running) {
		pending_rvc_autorun = false;
		append_log("RVC 冒烟钩子：参数不齐，未启动转换", 4);
		append_log("  input=" + rvc_input + " exists=" + (path_exists(rvc_input) ? "1" : "0"), 4);
		append_log("  root=" + cfg.rvc_root + " dir=" + (is_directory(cfg.rvc_root) ? "1" : "0"), 4);
		append_log("  model=" + cfg.rvc_model + " exists=" + (path_exists(cfg.rvc_model) ? "1" : "0"), 4);
		append_log("  index=" + cfg.rvc_index + " rate=" + std::to_string(cfg.rvc_index_rate), 4);
		toast("RVC 冒烟钩子：参数不齐，未启动转换");
	}
	// 冒烟钩子：RVC 模型工具（merge / extract-small）——仅供自动化验证，正常使用不设置
	if (!pending_rvc_tool_autorun.empty() && !rvc_tool_runner.busy()) {
		const std::string tool = pending_rvc_tool_autorun;
		pending_rvc_tool_autorun.clear();
		RvcModelToolOptions options;
		options.kind = tool == "extract" ? RvcModelToolKind::ExtractSmall : RvcModelToolKind::Merge;
		if (tool == "show-info") options.kind = RvcModelToolKind::ShowInfo;
		if (tool == "change-info") options.kind = RvcModelToolKind::ChangeInfo;
		options.model_a = env_utf8("VOC_RVC_TOOL_A");
		options.model_b = env_utf8("VOC_RVC_TOOL_B");
		options.output = env_utf8("VOC_RVC_TOOL_OUT");
		options.info = env_utf8("VOC_RVC_TOOL_INFO");
		options.version = env_utf8("VOC_RVC_TOOL_VERSION");
		options.sr = env_utf8("VOC_RVC_TOOL_SR");
		if (const std::string alpha = env_utf8("VOC_RVC_TOOL_ALPHA"); !alpha.empty())
			options.alpha = std::atof(alpha.c_str());
		if (const std::string f0 = env_utf8("VOC_RVC_TOOL_F0"); !f0.empty())
			options.f0 = std::atoi(f0.c_str());
		options.force = !env_utf8("VOC_RVC_TOOL_FORCE").empty();
		append_log("RVC 模型工具冒烟钩子：kind=" + tool, 1);
		if (!start_rvc_model_tool(std::move(options))) {
			append_log("RVC 模型工具冒烟钩子：未启动（参数不齐或输出已存在）", 4);
		}
	}
	// 冒烟钩子：GPT-SoVITS 参数齐备后自动生成（可连续 N 次，验证热会话复用）
	if (pending_gsv_autorun && !gsv.active()) {
		pending_gsv_autorun = false;
		--gsv_autorun_remaining;
		if (gsv_can_run()) {
			start_gsv();
		} else {
			append_log("GPT-SoVITS 冒烟钩子：参数不齐，未启动生成", 4);
			append_log("  models=" + cfg.gsv_models + " ready=" + (gsv_models_ready() ? "1" : "0"), 4);
			append_log("  ref=" + cfg.gsv_ref_wav + " exists=" + (path_exists(cfg.gsv_ref_wav) ? "1" : "0"), 4);
			toast("GPT-SoVITS 冒烟钩子：参数不齐");
		}
	}
	// 冒烟钩子：连续生成时，上一轮结束后继续下一轮（模型/参考音应命中热会话快速路径）
	if (!pending_gsv_autorun && gsv_autorun_remaining > 0 && !gsv.active() && gsv.done) {
		--gsv_autorun_remaining;
		if (gsv_can_run()) {
			append_log("GPT-SoVITS 冒烟钩子：继续下一轮生成（热会话）", 1);
			start_gsv();
		}
	}
	// 冒烟钩子：实时变声参数齐备后自动启动（GUI 接线验证；主机线程自行加载/运行）
	if (pending_realtime_autorun && !realtime_host.busy()) {
		pending_realtime_autorun = false;
		if (realtime_can_run()) {
			start_realtime();
		} else {
			append_log("RVC 实时变声冒烟钩子：参数不齐，未启动", 4);
		}
	}
	// 冒烟钩子：RVC 训练参数齐备后自动训练一次
	if (!rvc_train_autorun_stages.empty() && !rvc_train.running) {
		const auto stage = rvc_train_autorun_stages.front();
		rvc_train_autorun_stages.pop_front();
		if (!rvc_train_can_run(stage) || !start_rvc_train(stage)) {
			rvc_train_autorun_stages.clear();
			append_log("RVC 训练冒烟钩子：参数不齐，未启动训练", 4);
			append_log("  media=" + cfg.rvc_train_media + " exists=" + (path_exists(cfg.rvc_train_media) ? "1" : "0"), 4);
			append_log("  root=" + cfg.rvc_root + " dir=" + (is_directory(cfg.rvc_root) ? "1" : "0"), 4);
			append_log("  base=" + cfg.rvc_model + " exists=" + (path_exists(cfg.rvc_model) ? "1" : "0"), 4);
			append_log("  dataset=" + cfg.rvc_train_dataset + " output=" + cfg.rvc_train_output, 4);
			toast("RVC 训练冒烟钩子：参数不齐，未启动训练");
		}
	}
}

void App::apply_event(const tvlib::Event& event) {
	switch (event.kind) {
	case tvlib::Event::Kind::Log:
		append_log(event.text, log_level(event.level));
		break;
	case tvlib::Event::Kind::Stage:
		apply_stage(event.stage);
		break;
	case tvlib::Event::Kind::Plan:
		// 分段计划：段数 + 预计音频总时长（长文本进度条从此按段/步计算）
		run.chunks = event.chunks;
		run.total_seconds = event.seconds;
		run.progress = std::max(run.progress, kProgressPlan);
		break;
	case tvlib::Event::Kind::Chunk:
		run.chunk = event.chunk;
		if (event.chunks > 0) run.chunks = event.chunks;
		run.chunk_seconds = static_cast<float>(event.seconds);
		run.step = 0;   // 段内步进归零：ETA 从「整段剩余」重新算，不沿用上一段的 31/31
		run.phase = Phase::Sampling;
		run.progress = std::max(run.progress, sampling_progress(run, 0));
		break;
	case tvlib::Event::Kind::Step:
		run.phase = Phase::Sampling;
		run.step = event.step;
		if (event.total > 0) run.steps = event.total;
		if (event.seconds > 0.0) {
			const auto sec = static_cast<float>(event.seconds);
			run.step_seconds = run.step_seconds <= 0.0f ? sec : run.step_seconds * 0.7f + sec * 0.3f;
		}
		run.progress = std::max(run.progress, sampling_progress(run, event.step));
		break;
	case tvlib::Event::Kind::Saved:
		run.out_path = event.text;
		break;
	case tvlib::Event::Kind::Finished:
		finish_run(event.ok, event.cancelled, event.text);
		break;
	case tvlib::Event::Kind::Loaded:
		apply_loaded(event.ok, event.cancelled, event.text);
		break;
	}
}

void App::apply_stage(tvlib::Stage stage) {
	// 预加载阶段：只更新 engine 的进度文案，不影响“生成”状态
	if (engine.loading()) {
		float floor = 0.0f;
		switch (stage) {
		case tvlib::Stage::Loading: engine.stage_text = "加载文本 / VAE 模型"; floor = 0.15f; break;
		case tvlib::Stage::Encoding: engine.stage_text = "编码参考音"; floor = 0.60f; break;
		case tvlib::Stage::LoadingDit: engine.stage_text = "载入 AOT DiT"; floor = 0.78f; break;
		case tvlib::Stage::Idle: engine.stage_text = "收尾"; floor = 0.95f; break;
		default: engine.stage_text = "准备加载"; break;
		}
		if (floor > 0.0f) engine.progress = std::max(engine.progress, floor);
		return;
	}

	if (run.phase == Phase::Cancelled) return;

	// 分段计划已知：进度由「段序号 + 段内步进」驱动（sampling_progress），
	// 阶段只切文案，不再用固定 floor 抢进度（否则第一段解码就把条推到 95%）。
	if (run.chunks > 0 && stage != tvlib::Stage::Saving) {
		switch (stage) {
		case tvlib::Stage::Loading: run.phase = Phase::Loading; break;
		case tvlib::Stage::Encoding: run.phase = Phase::Encoding; break;
		case tvlib::Stage::LoadingDit: run.phase = Phase::LoadingDit; break;
		case tvlib::Stage::Sampling: run.phase = Phase::Sampling; break;
		case tvlib::Stage::Decoding: run.phase = Phase::Decoding; break;
		default: break;   // Done / Failed / Cancelled 统一走 Finished 事件
		}
		return;
	}

	float floor = -1.0f;
	Phase phase = run.phase;
	switch (stage) {
	case tvlib::Stage::Loading: phase = Phase::Loading; floor = 0.05f; break;
	case tvlib::Stage::Encoding: phase = Phase::Encoding; floor = 0.10f; break;
	case tvlib::Stage::LoadingDit: phase = Phase::LoadingDit; floor = 0.18f; break;
	case tvlib::Stage::Sampling: phase = Phase::Sampling; floor = kProgressPlan; break;
	case tvlib::Stage::Decoding: phase = Phase::Decoding; floor = 0.90f; break;
	case tvlib::Stage::Saving: phase = Phase::Saving; floor = 0.98f; break;
	case tvlib::Stage::Done: case tvlib::Stage::Failed: case tvlib::Stage::Cancelled:
	case tvlib::Stage::Idle:
		return;   // 收尾统一走 Finished 事件
	}
	run.phase = phase;
	if (floor >= 0.0f) run.progress = std::max(run.progress, floor);
}

void App::finish_run(bool ok, bool cancelled, const std::string& error) {
	run.ended_at = RunState::now_seconds();

	if (cancelled || run.phase == Phase::Cancelled) {
		run.phase = Phase::Cancelled;
		toast("已取消生成");
		return;
	}
	if (ok) {
		run.phase = Phase::Done;
		run.ok = true;
		run.progress = 1.0f;
		rescan_results();
		select_result(run.out_path);
		const ResultItem* r = result();
		toast("生成完成 · " + (r ? std::to_string(static_cast<int>(r->seconds + 0.5f)) + " 秒音频" : std::string("已保存")));
		append_log("完成：" + run.out_path, 5);
		return;
	}
	run.phase = Phase::Failed;
	run.error = error.empty() ? "引擎返回错误，请查看运行日志。" : error;
	toast("生成失败：" + run.error);
	append_log("失败：" + run.error, 4);
}

} // namespace voc
