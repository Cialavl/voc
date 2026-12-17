// RVC 实时变声页：参数/设备编辑（左卡）+ 运行状态统计（右卡）。
// 引擎与线程在 src/audio/realtime_host（voc::RealtimeConversion::start_realtime / poll_realtime 驱动）。
//
// 布局约定（与其它页一致）：控件是持久化静态树，卡片内用 ScrollArea；
// 行内控件通过 静态 ID 下标 逐层取；数值滑条绑定 AppConfig 字段。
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

void RealtimePage::connect(DialogService& files) {
    service_ = std::make_unique<RealtimeConversion>(prefs);
    files_ = &files;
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
		field_ui::configure(model, "RVC 模型（.pth）");
		field_ui::value(model).valueFn = [&a] {
			const std::string& path = a.settings.cfg.rt_model.empty() ? a.settings.cfg.rvc_model : a.settings.cfg.rt_model;
			if (path.empty()) return std::string("（未设置）");
			return a.settings.cfg.rt_model.empty() ? path + "（沿用变声页）" : path;
		};
		mk::setVisible(field_ui::open(model), false);
		field_ui::browse(model).onClick = [this, &a] {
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
		field_ui::configure(index, "索引 .index（留空 = 自动匹配 added 索引）");
		field_ui::value(index).valueFn = [&a] {
			return a.settings.cfg.rt_index.empty() ? std::string("（自动匹配）") : a.settings.cfg.rt_index;
		};
		mk::setVisible(field_ui::open(index), false);
		field_ui::browse(index).onClick = [this, &a] {
			files_->pick_file([&a](const std::string& path) {
				if (path.empty()) return;
				a.settings.cfg.rt_index = path;
				a.settings.dirty_settings = true;
				a.settings.feedback.toast("实时变声索引已选择");
			}, "选择实时变声 RVC 索引", {{"faiss 索引", "*.index"}, {"所有文件", "*.*"}});
		};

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
		f0.current = &prefs.cfg.rt_f0_method;
		f0.onChange = [&a](int) { a.settings.dirty_settings = true; };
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
			std::snprintf(buffer, sizeof(buffer), "%.2f", prefs.cfg.rt_block_time);
			return std::string(buffer);
		};
		{
			auto& slider = col["rtBlock"_id];
			slider.name = "";
			slider.hideValue = true;
			slider.value = &prefs.cfg.rt_block_time;
			slider.mn = 0.02f;
			slider.mx = 1.5f;
			slider.format = "%.2f";
			slider.onChange = [&a](double) {
				a.settings.dirty_settings = true;
			};
		}

		auto& crossfade_head = col["rtCrossfadeHead"_id];
		crossfade_head["rtCrossfadeLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		crossfade_head["rtCrossfadeValue"_id].textColor = mk::ColorSlot::TextDisabled;
		crossfade_head["rtCrossfadeValue"_id].textFn = [this] {
			char buffer[16];
			std::snprintf(buffer, sizeof(buffer), "%.2f", prefs.cfg.rt_crossfade);
			return std::string(buffer);
		};
		{
			auto& slider = col["rtCrossfade"_id];
			slider.name = "";
			slider.hideValue = true;
			slider.value = &prefs.cfg.rt_crossfade;
			slider.mn = 0.01f;
			slider.mx = 0.15f;
			slider.format = "%.2f";
			slider.onChange = [&a](double) {
				a.settings.dirty_settings = true;
			};
		}

		auto& extra_head = col["rtExtraHead"_id];
		extra_head["rtExtraLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		extra_head["rtExtraValue"_id].textColor = mk::ColorSlot::TextDisabled;
		extra_head["rtExtraValue"_id].textFn = [this] {
			char buffer[16];
			std::snprintf(buffer, sizeof(buffer), "%.2f", prefs.cfg.rt_extra_time);
			return std::string(buffer);
		};
		{
			auto& slider = col["rtExtra"_id];
			slider.name = "";
			slider.hideValue = true;
			slider.value = &prefs.cfg.rt_extra_time;
			slider.mn = 0.05f;
			slider.mx = 5.0f;
			slider.format = "%.2f";
			slider.onChange = [&a](double) {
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
		mode.current = &prefs.cfg.rt_mode;
		mode.onChange = [&a](int) { a.settings.dirty_settings = true; };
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

namespace realtime_ui {
void DeviceSelector::connect(WorkspaceSettings& prefs) {
    auto& title = ui["rtAudioTitle"_id];
    title.title = "音频设备";
    title.subtitle = "选择音频接口、输入和输出设备";
    auto& backend = ui["rtHostapi"_id];
    auto& mic = ui["rtInput"_id];
    auto& speakers = ui["rtOutput"_id];
    backend.name = "##host";
    mic.name = "##mic";
    speakers.name = "##speakers";
    backend.selected = &host;
    mic.selected = &input;
    speakers.selected = &output;
    backend.onChange = [this, &prefs, &backend](int i) {
        const auto& api = backend.items.get().at(i);
        if (prefs.cfg.rt_hostapi == api) return;
        prefs.cfg.rt_hostapi = api;
        prefs.cfg.rt_input_device.clear();
        prefs.cfg.rt_output_device.clear();
        prefs.dirty_settings = true;
        reload(prefs.cfg);
    };
    auto bind = [&prefs](auto& choice, auto& entries, auto& configured) {
        choice.onChange = [&prefs, &choice, &entries, &configured](int i) {
            if (i < 0 || i > std::ssize(entries)) return;
            choice.placeholder = "搜索设备…";
            configured = i == 0 ? std::string{} : audio::device_key(prefs.cfg.rt_hostapi, entries[i - 1]);
            prefs.dirty_settings = true;
        };
    };
    bind(mic, devices.inputs, prefs.cfg.rt_input_device);
    bind(speakers, devices.outputs, prefs.cfg.rt_output_device);
    auto& exclusive = ui["rtExclusive"_id];
    exclusive.name = "独占 WASAPI 设备（官方 sd.WasapiSettings(exclusive=True)）";
    exclusive.checked = &prefs.cfg.rt_wasapi_exclusive;
    exclusive.onChange = [&prefs](bool) { prefs.dirty_settings = true; };
    auto& actions = ui["rtDeviceActions"_id];
    setStretch(actions["rtDeviceActionsGrow"_id], 1.f);
    actions["rtReloadDevices"_id].onClick([this, &prefs] { reload(prefs.cfg); });
    auto& mode = ui["rtSrMode"_id];
    mode.current = &prefs.cfg.rt_sr_mode;
    mode.items = kSrModeItems;
    mode.count = 2;
    mode.onChange = [&prefs](int) { prefs.dirty_settings = true; };
    ui["rtHostapiLabel"_id].textColor = ui["rtInputLabel"_id].textColor = mk::ColorSlot::TextDisabled;
    ui["rtOutputLabel"_id].textColor = ui["rtSrLabel"_id].textColor = mk::ColorSlot::TextDisabled;
    ui["rtSrInfo"_id].textColor = mk::ColorSlot::TextDisabled;
}

void DeviceSelector::reload(const AppConfig& cfg) {
    pending = true;
    scan->submit([api = cfg.rt_hostapi](std::stop_token) {
        return Devices{audio::realtime_host_api_names(), audio::enumerate_realtime_devices(api)};
    });
}

void DeviceSelector::refresh(WorkspaceSettings& prefs, bool running) {
    const auto& cfg = prefs.cfg;
    if (!loaded && !pending) reload(cfg);
    if (auto done = scan->poll()) {
        pending = false;
        loaded = true;
        devices = {};
        std::vector<std::string> apis;
        if (done->first) {
            apis = std::move(done->first->first);
            devices = std::move(done->first->second);
        } else devices.error = "设备枚举失败";
        host = static_cast<int>(std::ranges::find(apis, cfg.rt_hostapi) - apis.begin());
        if (host == std::ssize(apis)) apis.push_back(cfg.rt_hostapi);
        ui["rtHostapi"_id].items = std::move(apis);
        auto populate = [&cfg](auto& choice, int& current, const auto& entries, const auto& saved) {
            std::vector<std::string> names{"跟随系统默认设备"};
            const auto* selected = audio::resolve_device(entries, cfg.rt_hostapi, saved);
            std::unordered_map<std::string, int> counts;
            for (const auto& entry : entries) ++counts[entry.name];
            current = 0;
            for (const auto& entry : entries) {
                if (!saved.empty() && &entry == selected) current = static_cast<int>(names.size());
                auto label = entry.name.empty() ? entry.id : entry.name;
                if (counts[entry.name] > 1) label += " · " + std::to_string(names.size());
                names.push_back(std::move(label));
            }
            if (!saved.empty() && !selected) current = -1;
            choice.placeholder = current < 0 ? "设备未连接或重名，请重新选择" : "搜索设备…";
            choice.items = std::move(names);
        };
        populate(ui["rtInput"_id], input, devices.inputs, cfg.rt_input_device);
        populate(ui["rtOutput"_id], output, devices.outputs, cfg.rt_output_device);
    }
    setEnabled(ui["rtHostapi"_id], !running && !pending);
    setEnabled(ui["rtInput"_id], !running && !pending);
    setEnabled(ui["rtOutput"_id], !running && !pending);
    setEnabled(ui["rtExclusive"_id], !running);
    setEnabled(ui["rtSrMode"_id], !running);
    setEnabled(ui["rtDeviceActions"_id], !running && !pending);
    const auto* device = input == 0 ? audio::resolve_device(devices.inputs, cfg.rt_hostapi, {})
        : input > 0 && input <= std::ssize(devices.inputs) ? &devices.inputs[input - 1] : nullptr;
    const auto rate = device ? device->default_sample_rate : 0;
    ui["rtSrInfo"_id].text = pending ? "正在枚举音频设备…" : !devices.error.empty() ?
        "设备列表：" + devices.error : "设备默认采样率 " + format_rate(rate) +
        (cfg.rt_sr_mode == 1 ? " · 设备采样率" : " · 模型采样率");
}
} // namespace realtime_ui

void RealtimePage::refresh() {
	voc::RealtimeConversion& a = *service_;
	const float fs = metrics::fontSize();
	const Palette& p = pal();
	const bool running = a.realtime.running || a.realtime.loading;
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

    auto& devices = col["devices"_id];
    devices.refresh(prefs, running);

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
		setEnabled(start, !running && devices.ready() && a.available());
		mk::setStyle(start, style_primary(p, fs));
		auto& stop = actions["rtStop"_id];
		stop.label = "停止";
		setEnabled(stop, running);
		mk::setStyle(stop, style_secondary(p, fs));
	}

}

} // namespace voc::ui
