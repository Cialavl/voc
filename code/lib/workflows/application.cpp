#include "lib/workflows/application.h"
#include "lib/workflows/support.h"
#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"
#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include "lib/inference/service/gsv/detail/gsv_gpu_client.h"

namespace voc {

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
	apply_startup_test_options();
	if (cfg.gsv_ref_text.empty()) {
		const std::string ref_text_path =
			path_join(path_join(path_join(cfg.gsv_root, "input"), "ref"), "ref_text.txt");
		if (path_exists(ref_text_path)) cfg.gsv_ref_text = trim_copy(read_text_file(ref_text_path));
	}
	append_log("GPT-SoVITS：模型 " + cfg.gsv_models, 0);
	append_log("GPT-SoVITS：参考音 " + cfg.gsv_ref_wav, 0);
	append_log(std::string("GPT-SoVITS：设备 ") + (cfg.gsv_device == 1 ? "CUDA" : "CPU"), 0);

	// —— task-22：持久化开关（settings.ini）→ 后台 runner 的进程级会话镜像 ——
	// 页面切换时也会同步；这里保证 headless（AUTORUN/无页面绘制）路径也按设置生效。
	set_rvc_fp16_preference(cfg.rvc_use_fp16 == "on" && (cfg.rvc_device == 1 || cfg.rvc_device == 2));
	set_rvc_train_resume_enabled(cfg.rvc_train_resume);
	set_rvc_train_grad_clip_enabled(cfg.rvc_train_grad_clip);
	append_audit("开关回读（settings.ini）：RVC fp16=" + cfg.rvc_use_fp16 +
		" · 训练续训=" + (cfg.rvc_train_resume ? "开" : "关") +
		" · 梯度裁剪=" + (cfg.rvc_train_grad_clip ? "开" : "关") +
		" · GSV fp16=" + cfg.gsv_use_fp16);

	out_name = suggested_out_name();
	poll_models();

	set_status("正在读取工作区");
	append_log("工作区：" + cfg.root, 0);
	append_log("推理引擎：进程内 LibTorch（无需子进程）", 0);
	append_log("正在检查模型目录：" + cfg.models_dir, 0);
}

void App::shutdown() {
	stop_playback();
	save_settings();
	stop_realtime();
	runner.cancel();
	factory_runner.cancel();
	slice_runner.cancel();
	rvc_runner.cancel();
	rvc_separation.cancel();
	rvc_speakers_task_.cancel();
	rvc_train_runner.cancel();
	training_job.cancel();
	gsv_runner.cancel();
	gsv_frontend_job_.cancel();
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

void App::refresh_models() {
    scanning_models_ = true;
    model_job_.submit([config = cfg](std::stop_token) { return scan_models(config); });
}

void App::poll_models() {
    const std::string key = std::format("{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
        cfg.models_dir, cfg.encoder, cfg.gsv_models, cfg.gsv_version, cfg.gsv_frontend,
        cfg.gsv_uvr, cfg.gsv_root, cfg.rvc_root, cfg.rvc_model, cfg.whisper_model, cfg.vad_model, cfg.ctc_model);
    if (key != model_key_) {
        model_key_ = key;
        models = {};
        refresh_models();
    }
    if (auto result = model_job_.poll()) {
        scanning_models_ = false;
        next_model_scan_ = now_since_start() + 4.0;
        if (result->first) models = std::move(*result->first);
        else append_log("模型目录扫描失败", 4);
    }
    if (!scanning_models_ && (page == 0 || page == 4 || page == 8) && now_since_start() >= next_model_scan_)
        refresh_models();
}

void App::poll() {
	if (auto error = take_playback_error(); !error.empty()) toast(std::move(error));
    poll_models();
    poll_assets();

	// 播放结束自动收起"停止"态（WinMM 无回调，按时长判定）
	if (clip_playing && !playback_active()) clip_playing = false;

	for (const auto& event : runner.drain()) apply_event(event);
	poll_factory();
	poll_slicing();
	poll_rvc();
	poll_rvc_model_tool();
	poll_rvc_train();
	poll_realtime();
    for (auto& event : training_job.drain()) {
        append_log(event.text, event.level);
        if (event.notify) toast(std::move(event.text));
    }
    poll_gsv();

	// 配置变化导致模型状态失效：等后台线程真正退出后再卸载（避免在 UI 线程 join）
	if (invalidate_pending_ && !runner.busy()) flush_invalidate();
	poll_test_requests();
}

} // namespace voc
