#include <cmath>

import std;
import voc.workflows;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc {

// App 组合根：日志基类绑定进程时钟 now_since_start（保持日志时间戳既有口径），
// 控制器绑定本对象的日志/反馈端口；其余成员按声明顺序默认构造。
App::App()
	: AppLog(&now_since_start),
	  rvc_model_tool(static_cast<AppLog&>(*this), static_cast<AppFeedback&>(*this)) {}

// 显式实例化生产策略控制器，确保真实 Runner 适配路径参与编译检查（模板内核另由 CLI 假 Runner 检查覆盖）。
template class BasicRvcModelToolController<RvcModelToolRunnerAdapter>;

void App::init(const std::function<void()>& apply_startup_options) {
	// R18：AppConfig::load() 会探测默认模型/音色/ASR 目录（多次目录枚举），在慢存储/大目录上
	// 会阻塞启动。这里改为后台任务，主线程先进入「正在读取工作区」状态；配置就绪后
	// apply_config 一次性应用，再运行启动回调（GUI 的页面/主题/自检环境变量覆盖）。
	startup_options_ = apply_startup_options;
	config_loading_ = true;
	config_job_.submit([](std::stop_token) { return AppConfig::load(); });
	set_status("正在读取工作区");
}

void App::poll_config() {
	if (!config_loading_) return;
	auto update = config_job_.poll();
	if (!update) return;
	config_loading_ = false;
	if (!update->first) {
		append_log("读取工作区配置失败", 4);
		set_status("工作区配置读取失败");
	} else {
		apply_config(std::move(*update->first));
	}
	// 启动回调依赖已加载的配置（主题/页面/自检环境变量），必须在应用配置之后运行。
	if (auto apply = std::exchange(startup_options_, std::function<void()>{})) apply();
}

void App::apply_config(AppConfig loaded) {
	cfg = std::move(loaded);
	slice_input = cfg.raw_dir;
	slice_output = path_join(path_join(cfg.output_dir, "longcat"), "slices");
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
	if (cfg.gsv_ref_text.empty()) {
		const std::string ref_text_path =
			path_join(path_join(path_join(cfg.gsv_root, "input"), "ref"), "ref_text.txt");
		if (path_exists(ref_text_path)) cfg.gsv_ref_text = trim_copy(read_text_file(ref_text_path));
	}
	append_log("GPT-SoVITS：模型 " + cfg.gsv_models, 0);
	append_log("GPT-SoVITS：参考音 " + cfg.gsv_ref_wav, 0);
	append_log(std::string("GPT-SoVITS：设备 ") + (cfg.gsv_device == 1 ? "CUDA" : "CPU"), 0);

	// RVC request construction reads cfg directly. Backend services no longer
	// consume process-wide preference mirrors, so headless and page paths cannot
	// diverge through stale static flags.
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
	config_job_.cancel();
	stop_realtime();
	runner.close();
	factory_runner.cancel();
	slice_runner.cancel();
	rvc_runner.cancel();
	rvc_separation.cancel();
	rvc_speakers_task_.cancel();
	rvc_train_runner.cancel();
	training_job.cancel();
	gsv_frontend_job_.cancel();
	gsv_session_.close();
}

bool App::save_settings() {
	// R18：配置尚未读取完成时不能把默认值写回 settings.ini（会覆盖用户配置）。
	if (config_loading_) return false;
	cfg.script = script;
	cfg.selected_voice = selected_voice;
	const bool saved = cfg.save();
	dirty_settings = !saved;
	return saved;
}

void App::refresh_models() {
    scanning_models_ = true;
    model_job_.submit([config = cfg](std::stop_token) { return scan_models(config); });
}

void App::poll_models(bool refresh_model_catalog) {
    const std::string key = std::format("{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
        cfg.models_dir, cfg.encoder, cfg.gsv_models, cfg.gsv_version, cfg.gsv_frontend,
        cfg.gsv_uvr, cfg.gsv_root, cfg.rvc_root, cfg.rvc_model, cfg.whisper_model, cfg.vad_model, cfg.ctc_model,
        cfg.gsv_training_base, cfg.rvc_index, cfg.ctc_vocab);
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
    if (refresh_model_catalog && !scanning_models_ && now_since_start() >= next_model_scan_)
        refresh_models();
}

void App::poll(bool refresh_model_catalog) {
	if (auto error = take_playback_error(); !error.empty()) toast(std::move(error));
	poll_config();
	if (config_loading_) return;   // 配置未就绪：模型/资源扫描等操作推迟到 apply_config 之后
    poll_models(refresh_model_catalog);
    poll_assets();

	// 播放结束自动收起"停止"态（WinMM 无回调，按时长判定）
	if (clip_playing && !playback_active()) clip_playing = false;

	for (const auto& update : runner.drain()) apply_update(update);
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
}

} // namespace voc
