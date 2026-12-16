// RVC 实时变声页：参数/设备编辑（左卡）+ 运行状态统计（右卡）。
// 引擎与线程在 src/audio/realtime_host（voc::RealtimeConversion::start_realtime / poll_realtime 驱动）。
//
// 布局约定（与其它页一致）：控件是持久化静态树，卡片内用 ScrollArea；
// 行内控件通过 静态 ID 下标 逐层取；数值滑条绑定 AppConfig 字段或页面 shadow。
import std;
import mkui;
import voc.gui.components;
import voc.gui.pages.rvc.realtime.page_realtime;
import voc.gui.platform;
import voc.gui.theme;
import voc.audio.devices;

import voc.foundation.paths;

namespace voc::ui {

PageStatus RealtimePage::status() {
    const auto& p = pal();
    PageStatus s;
    const RealtimeState& rt = service_->realtime;
    if (rt.running) {
        s.busy = true;
        s.dot = rgba(p.accent);
        s.text = rt.loading ? "实时变声加载中" : "实时变声运行中 · " + rt.phase;
    } else if (rt.failed) {
        s.dot = rgba(p.danger);
        s.text = "实时变声失败";
        if (!rt.error.empty()) s.text += " · " + rt.error.substr(0, rt.error.find('\n'));
    } else if (rt.ready) {
        s.dot = rgba(p.success);
        s.text = "实时变声就绪";
    } else {
        s.text = "实时变声 · 选择设备后开始";
    }
    return s;
}

Monitor RealtimePage::monitor() const {
    const auto& rt = service_->realtime;
    return {"实时监听", rt.phase, {{
        {"采样率", rt.sample_rate ? std::format("{} Hz", rt.sample_rate) : "待连接"},
        {"平均推理", std::format("{:.1f} ms", rt.avg_infer_ms)},
        {"输出延迟", std::format("{:.1f} ms", rt.output_latency_ms)}
    }}, &service_->settings.log.log_lines, &rvc_tools[0]};
}

using Mk::ui::operator""_id;

using namespace Mk::wg2;

namespace {

const char* const kSrModeItems[2] = {"使用模型采样率（sr_model，官方默认）",
									 "使用设备采样率（sr_device）"};
// 官方 realtime_gui.py:302-323 的 f0 算法单选（pm / rmvpe / fcpe），默认 rmvpe。
const char* const kF0Items[3] = {"rmvpe（默认，稳定）", "pm（Praat AC）", "fcpe（torchfcpe）"};
// 官方 realtime_gui.py:391-410：输入监听 im / 输出变声 vc，默认 vc。
const char* const kModeItems[2] = {"输出变声（vc，官方默认）", "输入监听（im）"};

std::string format_rate(int rate) {
	return rate > 0 ? std::to_string(rate) + " Hz" : std::string("未知");
}

} // namespace

int RealtimePage::preferred_index(const std::vector<std::string>& items,
	const std::vector<const char*>& /*ptrs*/, const std::string& configured,
	const std::string& default_name) const {
	if (!configured.empty()) {
		for (std::size_t i = 0; i < items.size(); ++i) {
			if (items[i] == configured) return static_cast<int>(i);
		}
	}
	if (!default_name.empty()) {
		for (std::size_t i = 0; i < items.size(); ++i) {
			if (items[i] == default_name) return static_cast<int>(i);
		}
	}
	return 0;
}


void RealtimePage::load_defaults() {
	auto& a = *service_;

	// 数值 shadow（cfg 里是 double，滑条绑定 float）
	block_time_ = static_cast<float>(a.settings.cfg.rt_block_time);
	crossfade_ = static_cast<float>(a.settings.cfg.rt_crossfade);
	extra_time_ = static_cast<float>(a.settings.cfg.rt_extra_time);
	applied_exclusive_ = a.settings.cfg.rt_wasapi_exclusive;
    hostapi_items_ = {a.settings.cfg.rt_hostapi};
    hostapi_ptrs_ = {hostapi_items_.front().c_str()};
    sr_mode_index_ = a.settings.cfg.rt_sr_mode == 1 ? 1 : 0;
    applied_sr_mode_ = sr_mode_index_;
    f0_index_ = std::clamp(a.settings.cfg.rt_f0_method, 0, 2);
    applied_f0_ = f0_index_;
    mode_index_ = a.settings.cfg.rt_mode == 1 ? 1 : 0;
    applied_mode_ = mode_index_;
}

void RealtimePage::connect(WorkspaceSettings& prefs, DialogService& files) {
    service_ = std::make_unique<RealtimeConversion>(prefs);
    files_ = &files;
    ready_ = ui.events().on<WorkspaceReady>([this](const auto&) { load_defaults(); });
    auto& a = *service_;
    ui.root().marginX = 0.0f;
	ui.root().marginY = 0.0f;
	setStretch(ui["rtParamsCard"_id], 1.0f);

	// ============================ 左卡：参数 ============================
	{
		auto& card = ui["rtParamsCard"_id];
		auto& col = card["rtParamsBody"_id]["rtParamsRoot"_id]["rtParamsScroll"_id]["rtParamsCol"_id];

		auto& title = col["rtTitle"_id];
		title.title = "实时变声";
		title.subtitle = "RVC 实时变声和 TorchGate 降噪";

		auto& model_title = col["rtModelTitle"_id];
		model_title.title = "模型";
		model_title.subtitle = "留空沿用「变声」页模型；索引留空 = 按官方规则自动匹配 added";

		auto& model = col["rtModel"_id];
		model.label = "RVC 模型（.pth）";
		model.valueFn = [&a] {
			const std::string& path = a.settings.cfg.rt_model.empty() ? a.settings.cfg.rvc_model : a.settings.cfg.rt_model;
			if (path.empty()) return std::string("（未设置）");
			return a.settings.cfg.rt_model.empty() ? path + "（沿用变声页）" : path;
		};
		model.showOpen = false;
		model.onBrowse = [this, &a] {
			files_->pick_file([&a](const std::string& path) {
				if (path.empty()) return;
				if (path_extension(path) != ".pth") {
					a.settings.feedback.toast("请选择 .pth 模型");
					return;
				}
				a.settings.cfg.rt_model = path;
				a.settings.dirty_settings = true;
				a.settings.feedback.toast("实时变声模型已选择");
			}, "选择实时变声 RVC 模型", {{"RVC 模型", "*.pth"}, {"所有文件", "*.*"}});
		};

		auto& index = col["rtIndex"_id];
		index.label = "索引 .index（留空 = 自动匹配 added 索引）";
		index.valueFn = [&a] {
			return a.settings.cfg.rt_index.empty() ? std::string("（自动匹配）") : a.settings.cfg.rt_index;
		};
		index.showOpen = false;
		index.onBrowse = [this, &a] {
			files_->pick_file([&a](const std::string& path) {
				if (path.empty()) return;
				a.settings.cfg.rt_index = path;
				a.settings.dirty_settings = true;
				a.settings.feedback.toast("实时变声索引已选择");
			}, "选择实时变声 RVC 索引", {{"faiss 索引", "*.index"}, {"所有文件", "*.*"}});
		};

		auto& audio_title = col["rtAudioTitle"_id];
		audio_title.title = "音频设备";
		audio_title.subtitle = "选择音频接口、输入和输出设备";

		col["rtHostapiLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		auto& hostapi = col["rtHostapi"_id];
		hostapi.name = "";
		hostapi.current = &hostapi_index_;
		hostapi.items = hostapi_ptrs_.data();
		hostapi.count = static_cast<int>(hostapi_ptrs_.size());
		applied_hostapi_ = hostapi_index_;

		auto& exclusive = col["rtExclusive"_id];
		exclusive.name = "独占 WASAPI 设备（官方 sd.WasapiSettings(exclusive=True)）";
		exclusive.checked = &a.settings.cfg.rt_wasapi_exclusive;
		exclusive.onChange = [&a](bool) { a.settings.dirty_settings = true; };

		col["rtInputLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		auto& input = col["rtInput"_id];
		input.name = "";
		input.current = &input_index_;
		col["rtOutputLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		auto& output = col["rtOutput"_id];
		output.name = "";
		output.current = &output_index_;

		auto& device_actions = col["rtDeviceActions"_id];
		setStretch(device_actions["rtDeviceActionsGrow"_id], 1.0f);
		auto& reload = device_actions["rtReloadDevices"_id];
		reload.onClick([this] { reload_devices(true); });

		col["rtSrLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		auto& sr_mode = col["rtSrMode"_id];
		sr_mode.name = "";
		sr_mode.current = &sr_mode_index_;
		sr_mode.items = kSrModeItems;
		sr_mode.count = 2;
		col["rtSrInfo"_id].textColor = mk::ColorSlot::TextDisabled;

		auto& general_title = col["rtGeneralTitle"_id];
		general_title.title = "常规设置";
		general_title.subtitle = "运行中可热更新（对齐官方事件循环的 hot update 参数）";

		auto& threshold_head = col["rtThresholdHead"_id];
		threshold_head["rtThresholdLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		threshold_head["rtThresholdValue"_id].textColor = mk::ColorSlot::TextDisabled;
		threshold_head["rtThresholdValue"_id].textFn = [&a] {
			char buffer[16];
			std::snprintf(buffer, sizeof(buffer), "%.0f", static_cast<double>(a.settings.cfg.rt_threshold));
			return std::string(buffer);
		};
		{
			auto& slider = col["rtThreshold"_id];
			slider.name = "";
			slider.hideValue = true;
			slider.value = &a.settings.cfg.rt_threshold;
			slider.mn = -60.0f;
			slider.mx = 0.0f;
			slider.format = "%.0f";
			slider.onChange = [&a](const float&) { a.settings.dirty_settings = true; };
		}

		auto& pitch_head = col["rtPitchHead"_id];
		pitch_head["rtPitchLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		pitch_head["rtPitchValue"_id].textColor = mk::ColorSlot::TextDisabled;
		pitch_head["rtPitchValue"_id].textFn = [&a] {
			return std::string(a.settings.cfg.rt_pitch > 0 ? "+" : "") + std::to_string(a.settings.cfg.rt_pitch);
		};
		{
			auto& slider = col["rtPitch"_id];
			slider.name = "";
			slider.hideValue = true;
			slider.value = &a.settings.cfg.rt_pitch;
			slider.mn = -16;
			slider.mx = 16;
			slider.format = "%d";
			slider.onChange = [&a](const std::int32_t&) { a.settings.dirty_settings = true; };
		}

		auto& formant_head = col["rtFormantHead"_id];
		formant_head["rtFormantLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		formant_head["rtFormantValue"_id].textColor = mk::ColorSlot::TextDisabled;
		formant_head["rtFormantValue"_id].textFn = [&a] {
			char buffer[16];
			std::snprintf(buffer, sizeof(buffer), "%.2f", static_cast<double>(a.settings.cfg.rt_formant));
			return std::string(buffer);
		};
		{
			auto& slider = col["rtFormant"_id];
			slider.name = "";
			slider.hideValue = true;
			slider.value = &a.settings.cfg.rt_formant;
			slider.mn = -2.0f;
			slider.mx = 2.0f;
			slider.format = "%.2f";
			slider.onChange = [&a](const float&) { a.settings.dirty_settings = true; };
		}

		auto& index_head = col["rtIndexRateHead"_id];
		index_head["rtIndexRateLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		index_head["rtIndexRateValue"_id].textColor = mk::ColorSlot::TextDisabled;
		index_head["rtIndexRateValue"_id].textFn = [&a] {
			char buffer[16];
			std::snprintf(buffer, sizeof(buffer), "%.2f", static_cast<double>(a.settings.cfg.rt_index_rate));
			return std::string(buffer);
		};
		{
			auto& slider = col["rtIndexRate"_id];
			slider.name = "";
			slider.hideValue = true;
			slider.value = &a.settings.cfg.rt_index_rate;
			slider.mn = 0.0f;
			slider.mx = 1.0f;
			slider.format = "%.2f";
			slider.onChange = [&a](const float&) { a.settings.dirty_settings = true; };
		}

		auto& rms_head = col["rtRmsHead"_id];
		rms_head["rtRmsLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		rms_head["rtRmsValue"_id].textColor = mk::ColorSlot::TextDisabled;
		rms_head["rtRmsValue"_id].textFn = [&a] {
			char buffer[16];
			std::snprintf(buffer, sizeof(buffer), "%.2f", static_cast<double>(a.settings.cfg.rt_rms_mix));
			return std::string(buffer);
		};
		{
			auto& slider = col["rtRmsMix"_id];
			slider.name = "";
			slider.hideValue = true;
			slider.value = &a.settings.cfg.rt_rms_mix;
			slider.mn = 0.0f;
			slider.mx = 1.0f;
			slider.format = "%.2f";
			slider.onChange = [&a](const float&) { a.settings.dirty_settings = true; };
		}

		col["rtF0Label"_id].textColor = mk::ColorSlot::TextDisabled;
		auto& f0 = col["rtF0"_id];
		f0.name = "";
		f0.current = &f0_index_;
		f0.items = kF0Items;
		f0.count = 3;

		auto& perf_title = col["rtPerfTitle"_id];
		perf_title.title = "性能设置";
		perf_title.subtitle = "采样长度 / 淡入淡出 / 额外推理时长在停止后生效（官方不支持热更新）";

		auto& block_head = col["rtBlockHead"_id];
		block_head["rtBlockLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		block_head["rtBlockValue"_id].textColor = mk::ColorSlot::TextDisabled;
		block_head["rtBlockValue"_id].textFn = [this] {
			char buffer[16];
			std::snprintf(buffer, sizeof(buffer), "%.2f", static_cast<double>(block_time_));
			return std::string(buffer);
		};
		{
			auto& slider = col["rtBlock"_id];
			slider.name = "";
			slider.hideValue = true;
			slider.value = &block_time_;
			slider.mn = 0.02f;
			slider.mx = 1.5f;
			slider.format = "%.2f";
			slider.onChange = [this, &a](const float& value) {
				a.settings.cfg.rt_block_time = static_cast<double>(value);
				a.settings.dirty_settings = true;
			};
		}

		auto& crossfade_head = col["rtCrossfadeHead"_id];
		crossfade_head["rtCrossfadeLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		crossfade_head["rtCrossfadeValue"_id].textColor = mk::ColorSlot::TextDisabled;
		crossfade_head["rtCrossfadeValue"_id].textFn = [this] {
			char buffer[16];
			std::snprintf(buffer, sizeof(buffer), "%.2f", static_cast<double>(crossfade_));
			return std::string(buffer);
		};
		{
			auto& slider = col["rtCrossfade"_id];
			slider.name = "";
			slider.hideValue = true;
			slider.value = &crossfade_;
			slider.mn = 0.01f;
			slider.mx = 0.15f;
			slider.format = "%.2f";
			slider.onChange = [this, &a](const float& value) {
				a.settings.cfg.rt_crossfade = static_cast<double>(value);
				a.settings.dirty_settings = true;
			};
		}

		auto& extra_head = col["rtExtraHead"_id];
		extra_head["rtExtraLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		extra_head["rtExtraValue"_id].textColor = mk::ColorSlot::TextDisabled;
		extra_head["rtExtraValue"_id].textFn = [this] {
			char buffer[16];
			std::snprintf(buffer, sizeof(buffer), "%.2f", static_cast<double>(extra_time_));
			return std::string(buffer);
		};
		{
			auto& slider = col["rtExtra"_id];
			slider.name = "";
			slider.hideValue = true;
			slider.value = &extra_time_;
			slider.mn = 0.05f;
			slider.mx = 5.0f;
			slider.format = "%.2f";
			slider.onChange = [this, &a](const float& value) {
				a.settings.cfg.rt_extra_time = static_cast<double>(value);
				a.settings.dirty_settings = true;
			};
		}

		{
			auto& denoise_row = col["rtDenoiseRow"_id];
			setStretch(denoise_row["rtDenoiseGrow"_id], 1.0f);
			auto& i_denoise = denoise_row["rtIDenoise"_id];
			i_denoise.name = "输入降噪（TorchGate）";
			i_denoise.checked = &a.settings.cfg.rt_i_noise_reduce;
			i_denoise.onChange = [&a](bool) { a.settings.dirty_settings = true; };
			auto& o_denoise = denoise_row["rtODenoise"_id];
			o_denoise.name = "输出降噪（TorchGate）";
			o_denoise.checked = &a.settings.cfg.rt_o_noise_reduce;
			o_denoise.onChange = [&a](bool) { a.settings.dirty_settings = true; };
		}

		auto& run_title = col["rtRunTitle"_id];
		run_title.title = "运行";
		run_title.subtitle = "开始/停止会加载或释放模型与设备（首次加载约 1~3 秒）";

		col["rtModeLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		auto& mode = col["rtMode"_id];
		mode.name = "";
		mode.current = &mode_index_;
		mode.items = kModeItems;
		mode.count = 2;

		auto& actions = card["rtParamsBody"_id]["rtActions"_id];
		actions["rtStart"_id].onClick([&a] { a.start_realtime(); });
		actions["rtStop"_id].onClick([&a] { a.stop_realtime(); });

		{
			auto& hint_color = col["rtHintColor"_id];
			hint_color.color = pal().text_dim;
			auto& hint = hint_color["rtHint"_id];
			hint.text = "输入重采样到 16 kHz，输出按模型或设备采样率"
				"自动换算（RVC 实时引擎内完成）。降噪为官方 TorchGate 移植（sr=设备采样率、n_fft=4×zc、prop_decrease=0.9）。"
				"headless 自测：VOC_REALTIME_SELFTEST=1。";
		}

		setStretch(col["rtParamsFill"_id], 1.0f);
	}

}

void RealtimePage::reload_devices(bool refresh) {
	(void)refresh;
	const std::string host = hostapi_items_.empty()
		? service_->settings.cfg.rt_hostapi
		: hostapi_items_[static_cast<std::size_t>(std::clamp(hostapi_index_, 0,
			static_cast<int>(hostapi_items_.size()) - 1))];
    device_scan_pending_ = true;
    device_job_->submit([host](std::stop_token) {
        return Devices{audio::realtime_host_api_names(), audio::enumerate_realtime_devices(host)};
    });
}

void RealtimePage::poll_devices() {
    auto done = device_job_->poll();
    if (!done) return;
    device_scan_pending_ = false;
    devices_loaded_ = true;
    if (!done->first) { devices_error_ = "设备枚举失败"; return; }
    hostapi_items_ = std::move(done->first->first);
    auto saved = std::ranges::find(hostapi_items_, service_->settings.cfg.rt_hostapi);
    if (saved == hostapi_items_.end()) {
        hostapi_items_.push_back(service_->settings.cfg.rt_hostapi);
        saved = std::prev(hostapi_items_.end());
    }
    applied_hostapi_ = hostapi_index_ = static_cast<int>(saved - hostapi_items_.begin());
    hostapi_ptrs_.clear();
    for (const auto& name : hostapi_items_) hostapi_ptrs_.push_back(name.c_str());
    devices_ = std::move(done->first->second);
    devices_error_ = devices_.error;
    auto populate = [](const auto& entries, auto& labels, auto& pointers) {
        labels.clear();
        pointers.clear();
        for (const auto& entry : entries) labels.push_back(entry.name.empty() ? entry.id : entry.name);
        for (const auto& label : labels) pointers.push_back(label.c_str());
    };
    populate(devices_.inputs, input_items_, input_ptrs_);
    populate(devices_.outputs, output_items_, output_ptrs_);
	input_index_ = preferred_index(input_items_, input_ptrs_, service_->settings.cfg.rt_input_device, devices_.default_input_name);
	output_index_ = preferred_index(output_items_, output_ptrs_, service_->settings.cfg.rt_output_device, devices_.default_output_name);
	applied_input_ = -1;
	applied_output_ = -1;
}

void RealtimePage::apply_device_choices() {
	bool dirty = false;
	if (!hostapi_items_.empty()) {
		const int index = std::clamp(hostapi_index_, 0, static_cast<int>(hostapi_items_.size()) - 1);
		if (applied_hostapi_ != index) {
			service_->settings.cfg.rt_hostapi = hostapi_items_[static_cast<std::size_t>(index)];
			applied_hostapi_ = index;
            service_->settings.dirty_settings = true;
            reload_devices(true);
            return;
		}
	}
	if (!device_scan_pending_ && !devices_.inputs.empty()) {
		const int index = std::clamp(input_index_, 0, static_cast<int>(devices_.inputs.size()) - 1);
		if (applied_input_ != index) {
			service_->settings.cfg.rt_input_device = devices_.inputs[static_cast<std::size_t>(index)].name;
			applied_input_ = index;
			dirty = true;
		}
	}
	if (!device_scan_pending_ && !devices_.outputs.empty()) {
		const int index = std::clamp(output_index_, 0, static_cast<int>(devices_.outputs.size()) - 1);
		if (applied_output_ != index) {
			service_->settings.cfg.rt_output_device = devices_.outputs[static_cast<std::size_t>(index)].name;
			applied_output_ = index;
			dirty = true;
		}
	}
	if (dirty) service_->settings.dirty_settings = true;
}

void RealtimePage::refresh() {
	voc::RealtimeConversion& a = *service_;
	const float fs = metrics::fontSize();
	const Palette& p = pal();
	const bool running = a.realtime.running || a.realtime.loading;
    if (!devices_loaded_ && !device_scan_pending_) reload_devices(false);
    poll_devices();

	ui.root().spacing = fs * 0.90f;
	auto& paramsCard = ui["rtParamsCard"_id];
	style_card(paramsCard, fs);
	auto& scroll = paramsCard["rtParamsBody"_id]["rtParamsRoot"_id]["rtParamsScroll"_id];
	scroll.height = fs * 3.f;
    setStretch(ui.find("rtParamsRoot"_id), 1.f);
    setStretch(scroll, 1.f);
	scroll.border = false;
	scroll.padding = Vec2{fs * 0.45f, fs * 0.45f};
	scroll.spacing = fs * 0.30f;
	auto& col = scroll["rtParamsCol"_id];
	col.spacing = fs * 0.42f;

	// 设备列表：每帧同步下拉数据（重载按钮会清空并重新枚举）
	{
		auto& hostapi = col["rtHostapi"_id];
		hostapi.items = hostapi_ptrs_.data();
		hostapi.count = static_cast<int>(hostapi_ptrs_.size());
		hostapi.current = &hostapi_index_;
		auto& input = col["rtInput"_id];
		input.name = "";
		input.current = &input_index_;
		input.items = input_ptrs_.data();
		input.count = static_cast<int>(input_ptrs_.size());
		auto& output = col["rtOutput"_id];
		output.name = "";
		output.current = &output_index_;
		output.items = output_ptrs_.data();
		output.count = static_cast<int>(output_ptrs_.size());
		int device_rate = 0;
		if (input_index_ >= 0 && input_index_ < static_cast<int>(devices_.inputs.size()))
			device_rate = devices_.inputs[static_cast<std::size_t>(input_index_)].default_sample_rate;
		char info[160];
		std::snprintf(info, sizeof(info), "设备默认采样率 %s · 采样率类型：%s",
			format_rate(device_rate).c_str(),
			a.settings.cfg.rt_sr_mode == 1 ? "设备采样率" : "模型采样率");
		col["rtSrInfo"_id].text = device_scan_pending_ ? "正在枚举音频设备…" : devices_error_.empty() ? info : ("设备列表： " + devices_error_);
	}

	// —— 运行中锁定的性能参数（官方：其它参数不支持热更新）——
	setEnabled(col["rtBlock"_id], !running);
	setEnabled(col["rtCrossfade"_id], !running);
	setEnabled(col["rtExtra"_id], !running);
	setEnabled(col["rtMode"_id], !running);
	setEnabled(col["rtF0"_id], true);   // f0 运行中可热更新（引擎每块读取参数）
	setEnabled(col["rtThreshold"_id], true);
	setEnabled(col["rtPitch"_id], true);
	setEnabled(col["rtFormant"_id], true);
	setEnabled(col["rtIndexRate"_id], true);
	setEnabled(col["rtRmsMix"_id], true);
	{
		auto& denoise_row = col["rtDenoiseRow"_id];
		denoise_row.spacing = fs * 0.8f;
		setEnabled(denoise_row["rtIDenoise"_id], true);
		setEnabled(denoise_row["rtODenoise"_id], true);
	}

	// —— 操作按钮 ——
	{
		auto& actions = paramsCard["rtParamsBody"_id]["rtActions"_id];
		style_action_row(actions, fs);
		auto& start = actions["rtStart"_id];
		start.label = a.realtime.loading ? "启动中…" : "开始实时变声";
		setEnabled(start, !running && !device_scan_pending_ && a.available());
		apply_button_style(start, style_primary(p, fs), fs);
		auto& stop = actions["rtStop"_id];
		stop.label = "停止";
		setEnabled(stop, running);
		apply_button_style(stop, style_secondary(p, fs), fs);
	}

	// —— Combo/勾选 → cfg（Combo 无 onChange，用 shadow 比较）——
	apply_device_choices();
	if (sr_mode_index_ != applied_sr_mode_) {
		a.settings.cfg.rt_sr_mode = sr_mode_index_ == 1 ? 1 : 0;
		applied_sr_mode_ = sr_mode_index_;
		a.settings.dirty_settings = true;
	}
	if (f0_index_ != applied_f0_) {
		a.settings.cfg.rt_f0_method = std::clamp(f0_index_, 0, 2);
		applied_f0_ = f0_index_;
		a.settings.dirty_settings = true;
	}
	if (mode_index_ != applied_mode_) {
		a.settings.cfg.rt_mode = mode_index_ == 1 ? 1 : 0;
		applied_mode_ = mode_index_;
		a.settings.dirty_settings = true;
	}
	if (a.settings.cfg.rt_wasapi_exclusive != applied_exclusive_) {
		applied_exclusive_ = a.settings.cfg.rt_wasapi_exclusive;
		a.settings.dirty_settings = true;
	}

}

} // namespace voc::ui
