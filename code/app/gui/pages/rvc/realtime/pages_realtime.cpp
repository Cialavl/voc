#include <cstdio>

// RVC 实时变声页：参数/设备编辑（左卡）+ 运行状态统计（右卡）。
// 引擎与线程在 src/audio/realtime_host（DesktopApp::start_realtime / poll_realtime 驱动）。
//
// 布局约定（与其它页一致）：控件是持久化静态树，卡片内用 ScrollArea；
// 行内控件通过 HBox.at<Id>() 逐层取；数值滑条绑定 AppConfig 字段或页面 shadow。
import std;
import mkui;
import voc.gui.desktop_state;
import voc.gui.components;
import voc.gui.pages.rvc.realtime.page_realtime;
import voc.gui.platform;
import voc.gui.theme;
import voc.audio.devices;

import voc.foundation.paths;

namespace voc::ui {

using namespace Mk::wg2;

namespace {

const char* const kSrModeItems[2] = {"使用模型采样率（sr_model，官方默认）",
									 "使用设备采样率（sr_device）"};
// 官方 realtime_gui.py:302-323 的 f0 算法单选（pm / rmvpe / fcpe），默认 rmvpe。
const char* const kF0Items[3] = {"rmvpe（默认，稳定）", "pm（Praat AC）", "fcpe（torchfcpe）"};
// 官方 realtime_gui.py:391-410：输入监听 im / 输出变声 vc，默认 vc。
const char* const kModeItems[2] = {"输出变声（vc，官方默认）", "输入监听（im）"};

WidgetStyle path_button_style(float fs) {
	const Palette& p = pal();
	WidgetStyle style;
	style.rounding = fs * 0.45f;
	style.borderSize = 1.0f;
	style.padding = Vec2{fs * 1.30f, fs * 0.50f};
	style.background = p.hover;
	style.hovered = Vec4{p.hover.x, p.hover.y, p.hover.z, p.hover.w * 1.9f};
	style.active = Vec4{p.hover.x, p.hover.y, p.hover.z, p.hover.w * 2.6f};
	style.border = p.border;
	style.text = p.text_muted;
	return style;
}

std::string format_rate(int rate) {
	return rate > 0 ? std::to_string(rate) + " Hz" : std::string("未知");
}

template<class W>
void set_text_color(W& widget, const Vec4& color) {
	styleOf(widget).text = color;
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

RealtimePage::RealtimePage(DesktopApp& a) : app(&a) {
	const float fs = metrics::fontSize();

	// 数值 shadow（cfg 里是 double，滑条绑定 float）
	block_time_ = static_cast<float>(a.cfg.rt_block_time);
	crossfade_ = static_cast<float>(a.cfg.rt_crossfade);
	extra_time_ = static_cast<float>(a.cfg.rt_extra_time);
	applied_exclusive_ = a.cfg.rt_wasapi_exclusive;

	root.marginX = 0.0f;
	root.marginY = 0.0f;
	root.spacing = fs * 0.90f;
	setStretch(root.at<Id("rtParamsCard")>(), 1.0f);

	// ============================ 左卡：参数 ============================
	{
		auto& card = root.at<Id("rtParamsCard")>();
		style_card(card, fs);
		auto& col = card.child.at<Id("rtParamsRoot"), Id("rtParamsScroll"), Id("rtParamsCol")>();
		col.spacing = fs * 0.42f;

		auto& title = col.at<Id("rtTitle")>();
		title.title = "实时变声";
		title.subtitle = "RVC 实时变声和 TorchGate 降噪";

		auto& model_title = col.at<Id("rtModelTitle")>();
		model_title.title = "模型";
		model_title.subtitle = "留空沿用「变声」页模型；索引留空 = 按官方规则自动匹配 added";

		auto& model = col.at<Id("rtModel")>();
		model.label = "RVC 模型（.pth）";
		model.valueFn = [&a] {
			const std::string& path = a.cfg.rt_model.empty() ? a.cfg.rvc_model : a.cfg.rt_model;
			if (path.empty()) return std::string("（未设置）");
			return a.cfg.rt_model.empty() ? path + "（沿用变声页）" : path;
		};
		model.showOpen = false;
		model.onBrowse = [&a] {
			dialogs().pick_file([&a](const std::string& path) {
				if (path.empty()) return;
				if (path_extension(path) != ".pth") {
					a.toast("请选择 .pth 模型");
					return;
				}
				a.cfg.rt_model = path;
				a.dirty_settings = true;
				a.toast("实时变声模型已选择");
			}, "选择实时变声 RVC 模型", {{"RVC 模型", "*.pth"}, {"所有文件", "*.*"}});
		};

		auto& index = col.at<Id("rtIndex")>();
		index.label = "索引 .index（留空 = 自动匹配 added 索引）";
		index.valueFn = [&a] {
			return a.cfg.rt_index.empty() ? std::string("（自动匹配）") : a.cfg.rt_index;
		};
		index.showOpen = false;
		index.onBrowse = [&a] {
			dialogs().pick_file([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.rt_index = path;
				a.dirty_settings = true;
				a.toast("实时变声索引已选择");
			}, "选择实时变声 RVC 索引", {{"faiss 索引", "*.index"}, {"所有文件", "*.*"}});
		};

		auto& audio_title = col.at<Id("rtAudioTitle")>();
		audio_title.title = "音频设备";
		audio_title.subtitle = "选择音频接口、输入和输出设备";

		hostapi_items_ = {a.cfg.rt_hostapi};
        hostapi_ptrs_ = {hostapi_items_.front().c_str()};
		col.at<Id("rtHostapiLabel")>().text = "设备类型（hostapi）";
		col.at<Id("rtHostapiLabel")>().textColor = mk::ColorSlot::TextDisabled;
		auto& hostapi = col.at<Id("rtHostapi")>();
		hostapi.name = "";
		hostapi.current = &hostapi_index_;
		hostapi.items = hostapi_ptrs_.data();
		hostapi.count = static_cast<int>(hostapi_ptrs_.size());
		applied_hostapi_ = hostapi_index_;

		auto& exclusive = col.at<Id("rtExclusive")>();
		exclusive.name = "独占 WASAPI 设备（官方 sd.WasapiSettings(exclusive=True)）";
		exclusive.checked = &a.cfg.rt_wasapi_exclusive;
		exclusive.onChange = [&a](bool) { a.dirty_settings = true; };

		col.at<Id("rtInputLabel")>().text = "输入设备（录音）";
		col.at<Id("rtInputLabel")>().textColor = mk::ColorSlot::TextDisabled;
		auto& input = col.at<Id("rtInput")>();
		input.name = "";
		input.current = &input_index_;
		col.at<Id("rtOutputLabel")>().text = "输出设备（播放）";
		col.at<Id("rtOutputLabel")>().textColor = mk::ColorSlot::TextDisabled;
		auto& output = col.at<Id("rtOutput")>();
		output.name = "";
		output.current = &output_index_;

		auto& device_actions = col.at<Id("rtDeviceActions")>();
		device_actions.spacing = fs * 0.50f;
		setStretch(device_actions.at<Id("rtDeviceActionsGrow")>(), 1.0f);
		auto& reload = device_actions.at<Id("rtReloadDevices")>();
		reload.label = "重载设备列表";
		reload.onClick = [this] { reload_devices(true); };

		col.at<Id("rtSrLabel")>().text = "采样率类型";
		col.at<Id("rtSrLabel")>().textColor = mk::ColorSlot::TextDisabled;
		sr_mode_index_ = a.cfg.rt_sr_mode == 1 ? 1 : 0;
		applied_sr_mode_ = sr_mode_index_;
		auto& sr_mode = col.at<Id("rtSrMode")>();
		sr_mode.name = "";
		sr_mode.current = &sr_mode_index_;
		sr_mode.items = kSrModeItems;
		sr_mode.count = 2;
		col.at<Id("rtSrInfo")>().textColor = mk::ColorSlot::TextDisabled;

		auto& general_title = col.at<Id("rtGeneralTitle")>();
		general_title.title = "常规设置";
		general_title.subtitle = "运行中可热更新（对齐官方事件循环的 hot update 参数）";

		auto& threshold_head = col.at<Id("rtThresholdHead")>();
		threshold_head.at<Id("rtThresholdLabel")>().text = "响应阈值（官方 threhold）";
		threshold_head.at<Id("rtThresholdLabel")>().textColor = mk::ColorSlot::TextDisabled;
		threshold_head.at<Id("rtThresholdValue")>().textColor = mk::ColorSlot::TextDisabled;
		threshold_head.at<Id("rtThresholdValue")>().textFn = [&a] {
			char buffer[16];
			std::snprintf(buffer, sizeof(buffer), "%.0f", static_cast<double>(a.cfg.rt_threshold));
			return std::string(buffer);
		};
		{
			auto& slider = col.at<Id("rtThreshold")>();
			slider.name = "";
			slider.hideValue = true;
			slider.value = &a.cfg.rt_threshold;
			slider.mn = -60.0f;
			slider.mx = 0.0f;
			slider.format = "%.0f";
			slider.onChange = [&a](const float&) { a.dirty_settings = true; };
		}

		auto& pitch_head = col.at<Id("rtPitchHead")>();
		pitch_head.at<Id("rtPitchLabel")>().text = "音高（半音）";
		pitch_head.at<Id("rtPitchLabel")>().textColor = mk::ColorSlot::TextDisabled;
		pitch_head.at<Id("rtPitchValue")>().textColor = mk::ColorSlot::TextDisabled;
		pitch_head.at<Id("rtPitchValue")>().textFn = [&a] {
			return std::string(a.cfg.rt_pitch > 0 ? "+" : "") + std::to_string(a.cfg.rt_pitch);
		};
		{
			auto& slider = col.at<Id("rtPitch")>();
			slider.name = "";
			slider.hideValue = true;
			slider.value = &a.cfg.rt_pitch;
			slider.mn = -16;
			slider.mx = 16;
			slider.format = "%d";
			slider.onChange = [&a](const std::int32_t&) { a.dirty_settings = true; };
		}

		auto& formant_head = col.at<Id("rtFormantHead")>();
		formant_head.at<Id("rtFormantLabel")>().text = "性别因子 / 声线粗细（formant）";
		formant_head.at<Id("rtFormantLabel")>().textColor = mk::ColorSlot::TextDisabled;
		formant_head.at<Id("rtFormantValue")>().textColor = mk::ColorSlot::TextDisabled;
		formant_head.at<Id("rtFormantValue")>().textFn = [&a] {
			char buffer[16];
			std::snprintf(buffer, sizeof(buffer), "%.2f", static_cast<double>(a.cfg.rt_formant));
			return std::string(buffer);
		};
		{
			auto& slider = col.at<Id("rtFormant")>();
			slider.name = "";
			slider.hideValue = true;
			slider.value = &a.cfg.rt_formant;
			slider.mn = -2.0f;
			slider.mx = 2.0f;
			slider.format = "%.2f";
			slider.onChange = [&a](const float&) { a.dirty_settings = true; };
		}

		auto& index_head = col.at<Id("rtIndexRateHead")>();
		index_head.at<Id("rtIndexRateLabel")>().text = "Index Rate（索引混合率）";
		index_head.at<Id("rtIndexRateLabel")>().textColor = mk::ColorSlot::TextDisabled;
		index_head.at<Id("rtIndexRateValue")>().textColor = mk::ColorSlot::TextDisabled;
		index_head.at<Id("rtIndexRateValue")>().textFn = [&a] {
			char buffer[16];
			std::snprintf(buffer, sizeof(buffer), "%.2f", static_cast<double>(a.cfg.rt_index_rate));
			return std::string(buffer);
		};
		{
			auto& slider = col.at<Id("rtIndexRate")>();
			slider.name = "";
			slider.hideValue = true;
			slider.value = &a.cfg.rt_index_rate;
			slider.mn = 0.0f;
			slider.mx = 1.0f;
			slider.format = "%.2f";
			slider.onChange = [&a](const float&) { a.dirty_settings = true; };
		}

		auto& rms_head = col.at<Id("rtRmsHead")>();
		rms_head.at<Id("rtRmsLabel")>().text = "响度因子（rms_mix_rate）";
		rms_head.at<Id("rtRmsLabel")>().textColor = mk::ColorSlot::TextDisabled;
		rms_head.at<Id("rtRmsValue")>().textColor = mk::ColorSlot::TextDisabled;
		rms_head.at<Id("rtRmsValue")>().textFn = [&a] {
			char buffer[16];
			std::snprintf(buffer, sizeof(buffer), "%.2f", static_cast<double>(a.cfg.rt_rms_mix));
			return std::string(buffer);
		};
		{
			auto& slider = col.at<Id("rtRmsMix")>();
			slider.name = "";
			slider.hideValue = true;
			slider.value = &a.cfg.rt_rms_mix;
			slider.mn = 0.0f;
			slider.mx = 1.0f;
			slider.format = "%.2f";
			slider.onChange = [&a](const float&) { a.dirty_settings = true; };
		}

		col.at<Id("rtF0Label")>().text = "音高算法（f0）";
		col.at<Id("rtF0Label")>().textColor = mk::ColorSlot::TextDisabled;
		f0_index_ = std::clamp(a.cfg.rt_f0_method, 0, 2);
		applied_f0_ = f0_index_;
		auto& f0 = col.at<Id("rtF0")>();
		f0.name = "";
		f0.current = &f0_index_;
		f0.items = kF0Items;
		f0.count = 3;

		auto& perf_title = col.at<Id("rtPerfTitle")>();
		perf_title.title = "性能设置";
		perf_title.subtitle = "采样长度 / 淡入淡出 / 额外推理时长在停止后生效（官方不支持热更新）";

		auto& block_head = col.at<Id("rtBlockHead")>();
		block_head.at<Id("rtBlockLabel")>().text = "采样长度（block_time，秒）";
		block_head.at<Id("rtBlockLabel")>().textColor = mk::ColorSlot::TextDisabled;
		block_head.at<Id("rtBlockValue")>().textColor = mk::ColorSlot::TextDisabled;
		block_head.at<Id("rtBlockValue")>().textFn = [this] {
			char buffer[16];
			std::snprintf(buffer, sizeof(buffer), "%.2f", static_cast<double>(block_time_));
			return std::string(buffer);
		};
		{
			auto& slider = col.at<Id("rtBlock")>();
			slider.name = "";
			slider.hideValue = true;
			slider.value = &block_time_;
			slider.mn = 0.02f;
			slider.mx = 1.5f;
			slider.format = "%.2f";
			slider.onChange = [this, &a](const float& value) {
				a.cfg.rt_block_time = static_cast<double>(value);
				a.dirty_settings = true;
			};
		}

		auto& crossfade_head = col.at<Id("rtCrossfadeHead")>();
		crossfade_head.at<Id("rtCrossfadeLabel")>().text = "淡入淡出长度（crossfade_length，秒）";
		crossfade_head.at<Id("rtCrossfadeLabel")>().textColor = mk::ColorSlot::TextDisabled;
		crossfade_head.at<Id("rtCrossfadeValue")>().textColor = mk::ColorSlot::TextDisabled;
		crossfade_head.at<Id("rtCrossfadeValue")>().textFn = [this] {
			char buffer[16];
			std::snprintf(buffer, sizeof(buffer), "%.2f", static_cast<double>(crossfade_));
			return std::string(buffer);
		};
		{
			auto& slider = col.at<Id("rtCrossfade")>();
			slider.name = "";
			slider.hideValue = true;
			slider.value = &crossfade_;
			slider.mn = 0.01f;
			slider.mx = 0.15f;
			slider.format = "%.2f";
			slider.onChange = [this, &a](const float& value) {
				a.cfg.rt_crossfade = static_cast<double>(value);
				a.dirty_settings = true;
			};
		}

		auto& extra_head = col.at<Id("rtExtraHead")>();
		extra_head.at<Id("rtExtraLabel")>().text = "额外推理时长（extra_time，秒）";
		extra_head.at<Id("rtExtraLabel")>().textColor = mk::ColorSlot::TextDisabled;
		extra_head.at<Id("rtExtraValue")>().textColor = mk::ColorSlot::TextDisabled;
		extra_head.at<Id("rtExtraValue")>().textFn = [this] {
			char buffer[16];
			std::snprintf(buffer, sizeof(buffer), "%.2f", static_cast<double>(extra_time_));
			return std::string(buffer);
		};
		{
			auto& slider = col.at<Id("rtExtra")>();
			slider.name = "";
			slider.hideValue = true;
			slider.value = &extra_time_;
			slider.mn = 0.05f;
			slider.mx = 5.0f;
			slider.format = "%.2f";
			slider.onChange = [this, &a](const float& value) {
				a.cfg.rt_extra_time = static_cast<double>(value);
				a.dirty_settings = true;
			};
		}

		{
			auto& denoise_row = col.at<Id("rtDenoiseRow")>();
			denoise_row.spacing = fs * 0.80f;
			setStretch(denoise_row.at<Id("rtDenoiseGrow")>(), 1.0f);
			auto& i_denoise = denoise_row.at<Id("rtIDenoise")>();
			i_denoise.name = "输入降噪（TorchGate）";
			i_denoise.checked = &a.cfg.rt_i_noise_reduce;
			i_denoise.onChange = [&a](bool) { a.dirty_settings = true; };
			auto& o_denoise = denoise_row.at<Id("rtODenoise")>();
			o_denoise.name = "输出降噪（TorchGate）";
			o_denoise.checked = &a.cfg.rt_o_noise_reduce;
			o_denoise.onChange = [&a](bool) { a.dirty_settings = true; };
		}

		auto& run_title = col.at<Id("rtRunTitle")>();
		run_title.title = "运行";
		run_title.subtitle = "开始/停止会加载或释放模型与设备（首次加载约 1~3 秒）";

		col.at<Id("rtModeLabel")>().text = "功能（官方 function）";
		col.at<Id("rtModeLabel")>().textColor = mk::ColorSlot::TextDisabled;
		mode_index_ = a.cfg.rt_mode == 1 ? 1 : 0;
		applied_mode_ = mode_index_;
		auto& mode = col.at<Id("rtMode")>();
		mode.name = "";
		mode.current = &mode_index_;
		mode.items = kModeItems;
		mode.count = 2;

		auto& actions = card.child.at<Id("rtActions")>();
		actions.spacing = fs * 0.60f;
		actions.at<Id("rtStart")>().label = "开始实时变声";
		actions.at<Id("rtStart")>().onClick = [&a] { a.start_realtime(); };
		actions.at<Id("rtStop")>().label = "停止";
		actions.at<Id("rtStop")>().onClick = [&a] { a.stop_realtime(); };

		{
			auto& hint_color = col.at<Id("rtHintColor")>();
			hint_color.color = pal().text_dim;
			auto& hint = hint_color.child;
			hint.text = "输入重采样到 16 kHz，输出按模型或设备采样率"
				"自动换算（RVC 实时引擎内完成）。降噪为官方 TorchGate 移植（sr=设备采样率、n_fft=4×zc、prop_decrease=0.9）。"
				"headless 自测：VOC_REALTIME_SELFTEST=1。";
		}

		setStretch(col.at<Id("rtParamsFill")>(), 1.0f);
	}

}

void RealtimePage::reload_devices(bool refresh) {
	(void)refresh;
	if (!app) return;
	const std::string host = hostapi_items_.empty()
		? app->cfg.rt_hostapi
		: hostapi_items_[static_cast<std::size_t>(std::clamp(hostapi_index_, 0,
			static_cast<int>(hostapi_items_.size()) - 1))];
    device_scan_pending_ = true;
    device_job_.submit([host](std::stop_token) {
        return Devices{audio::realtime_host_api_names(), audio::enumerate_realtime_devices(host)};
    });
}

void RealtimePage::poll_devices() {
    auto done = device_job_.poll();
    if (!done) return;
    device_scan_pending_ = false;
    devices_loaded_ = true;
    if (!done->first) { devices_error_ = "设备枚举失败"; return; }
    hostapi_items_ = std::move(done->first->first);
    auto saved = std::ranges::find(hostapi_items_, app->cfg.rt_hostapi);
    if (saved == hostapi_items_.end()) {
        hostapi_items_.push_back(app->cfg.rt_hostapi);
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
	input_index_ = preferred_index(input_items_, input_ptrs_, app->cfg.rt_input_device, devices_.default_input_name);
	output_index_ = preferred_index(output_items_, output_ptrs_, app->cfg.rt_output_device, devices_.default_output_name);
	applied_input_ = -1;
	applied_output_ = -1;
}

void RealtimePage::apply_device_choices() {
	if (!app) return;
	bool dirty = false;
	if (!hostapi_items_.empty()) {
		const int index = std::clamp(hostapi_index_, 0, static_cast<int>(hostapi_items_.size()) - 1);
		if (applied_hostapi_ != index) {
			app->cfg.rt_hostapi = hostapi_items_[static_cast<std::size_t>(index)];
			applied_hostapi_ = index;
            app->dirty_settings = true;
            reload_devices(true);
            return;
		}
	}
	if (!device_scan_pending_ && !devices_.inputs.empty()) {
		const int index = std::clamp(input_index_, 0, static_cast<int>(devices_.inputs.size()) - 1);
		if (applied_input_ != index) {
			app->cfg.rt_input_device = devices_.inputs[static_cast<std::size_t>(index)].name;
			applied_input_ = index;
			dirty = true;
		}
	}
	if (!device_scan_pending_ && !devices_.outputs.empty()) {
		const int index = std::clamp(output_index_, 0, static_cast<int>(devices_.outputs.size()) - 1);
		if (applied_output_ != index) {
			app->cfg.rt_output_device = devices_.outputs[static_cast<std::size_t>(index)].name;
			applied_output_ = index;
			dirty = true;
		}
	}
	if (dirty) app->dirty_settings = true;
}

void RealtimePage::draw(const Rect& r) {
	if (!app) return;
	DesktopApp& a = *app;
	const float fs = metrics::fontSize();
	const Palette& p = pal();
	const bool running = a.realtime.running || a.realtime.loading;
    if (!devices_loaded_ && !device_scan_pending_) reload_devices(false);
    poll_devices();

	root.spacing = fs * 0.90f;
	auto& paramsCard = root.at<Id("rtParamsCard")>();
	style_card(paramsCard, fs);
	auto& scroll = paramsCard.child.at<Id("rtParamsRoot"), Id("rtParamsScroll")>();
	scroll.height = std::max(240.0f, r.h - fs * 6.0f);
	scroll.border = false;
	scroll.padding = Vec2{fs * 0.45f, fs * 0.45f};
	scroll.spacing = fs * 0.30f;
	auto& col = scroll.at<Id("rtParamsCol")>();
	col.spacing = fs * 0.42f;

	// 设备列表：每帧同步下拉数据（重载按钮会清空并重新枚举）
	{
		auto& hostapi = col.at<Id("rtHostapi")>();
		hostapi.items = hostapi_ptrs_.data();
		hostapi.count = static_cast<int>(hostapi_ptrs_.size());
		hostapi.current = &hostapi_index_;
		auto& input = col.at<Id("rtInput")>();
		input.name = "";
		input.current = &input_index_;
		input.items = input_ptrs_.data();
		input.count = static_cast<int>(input_ptrs_.size());
		auto& output = col.at<Id("rtOutput")>();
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
			a.cfg.rt_sr_mode == 1 ? "设备采样率" : "模型采样率");
		col.at<Id("rtSrInfo")>().text = device_scan_pending_ ? "正在枚举音频设备…" : devices_error_.empty() ? info : ("设备列表： " + devices_error_);
	}

	// —— 运行中锁定的性能参数（官方：其它参数不支持热更新）——
	setEnabled(col.at<Id("rtBlock")>(), !running);
	setEnabled(col.at<Id("rtCrossfade")>(), !running);
	setEnabled(col.at<Id("rtExtra")>(), !running);
	setEnabled(col.at<Id("rtMode")>(), !running);
	setEnabled(col.at<Id("rtF0")>(), true);   // f0 运行中可热更新（引擎每块读取参数）
	setEnabled(col.at<Id("rtThreshold")>(), true);
	setEnabled(col.at<Id("rtPitch")>(), true);
	setEnabled(col.at<Id("rtFormant")>(), true);
	setEnabled(col.at<Id("rtIndexRate")>(), true);
	setEnabled(col.at<Id("rtRmsMix")>(), true);
	{
		auto& denoise_row = col.at<Id("rtDenoiseRow")>();
		setEnabled(denoise_row.at<Id("rtIDenoise")>(), true);
		setEnabled(denoise_row.at<Id("rtODenoise")>(), true);
	}

	// —— 操作按钮 ——
	{
		auto& actions = paramsCard.child.at<Id("rtActions")>();
		auto& start = actions.at<Id("rtStart")>();
		start.label = a.realtime.loading ? "启动中…" : "开始实时变声";
		setEnabled(start, !running && !device_scan_pending_ && a.realtime_can_run());
		apply_button_style(start, style_primary(p, fs), fs);
		auto& stop = actions.at<Id("rtStop")>();
		stop.label = "停止";
		setEnabled(stop, running);
		apply_button_style(stop, style_secondary(p, fs), fs);
	}

	// —— Combo/勾选 → cfg（Combo 无 onChange，用 shadow 比较）——
	apply_device_choices();
	if (sr_mode_index_ != applied_sr_mode_) {
		a.cfg.rt_sr_mode = sr_mode_index_ == 1 ? 1 : 0;
		applied_sr_mode_ = sr_mode_index_;
		a.dirty_settings = true;
	}
	if (f0_index_ != applied_f0_) {
		a.cfg.rt_f0_method = std::clamp(f0_index_, 0, 2);
		applied_f0_ = f0_index_;
		a.dirty_settings = true;
	}
	if (mode_index_ != applied_mode_) {
		a.cfg.rt_mode = mode_index_ == 1 ? 1 : 0;
		applied_mode_ = mode_index_;
		a.dirty_settings = true;
	}
	if (a.cfg.rt_wasapi_exclusive != applied_exclusive_) {
		applied_exclusive_ = a.cfg.rt_wasapi_exclusive;
		a.dirty_settings = true;
	}

	// —— 右卡：运行状态 ——
	layout(root, r);
}

} // namespace voc::ui
