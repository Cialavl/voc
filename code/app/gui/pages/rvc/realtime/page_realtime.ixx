export module voc.gui.pages.rvc.realtime.page_realtime;
import std;
export import voc.workflows.conversion;
import mkui;
export import voc.gui.components;
export import voc.inference.service.rvc;

export extern "C++" {

// RVC「实时变声」页（mkui/wg2 控件树）
//
// 实时变声页面提供设备、模型和推理参数。
//   · 「音频设备」：hostapi 下拉（WASAPI）、WASAPI 独占勾选、输入/输出设备下拉、
//     重载设备列表、采样率类型（模型 / 设备）+ 采样率显示；
//   · 「常规设置」：响应阈值 / 音高 / 性别因子（formant）/ Index Rate / 响度因子 / f0 算法；
//   · 「性能设置」：采样长度（block_time）/ 淡入淡出（crossfade）/ 额外推理时长 /
//     输入降噪 / 输出降噪（TorchGate）；
//   · 「运行」：输出变声 / 输入监听、开始/停止、算法延迟与推理时间（右卡实时统计）。
// 引擎是 backend/models/torch/rvc/common 的 RealtimeEngine（进程内 worker 线程），设备链路走 src/audio/wasapi_audio，
// 主机在 src/audio/realtime_host；本页只做参数编辑、设备选择与状态展示。

namespace voc::ui {

namespace realtime_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;

inline auto thresholdHeadUI() {
    return row("rtThresholdHead"_id).children(
        label("rtThresholdLabel"_id, "响应阈值（官方 threhold）"),
        spacer("rtThresholdGrow"_id),
        label("rtThresholdValue"_id, ""));
}

inline auto pitchHeadUI() {
    return row("rtPitchHead"_id).children(
        label("rtPitchLabel"_id, "音高（半音）"),
        spacer("rtPitchGrow"_id),
        label("rtPitchValue"_id, ""));
}

inline auto formantHeadUI() {
    return row("rtFormantHead"_id).children(
        label("rtFormantLabel"_id, "性别因子 / 声线粗细（formant）"),
        spacer("rtFormantGrow"_id),
        label("rtFormantValue"_id, ""));
}

inline auto indexRateHeadUI() {
    return row("rtIndexRateHead"_id).children(
        label("rtIndexRateLabel"_id, "Index Rate（索引混合率）"),
        spacer("rtIndexRateGrow"_id),
        label("rtIndexRateValue"_id, ""));
}

inline auto rmsHeadUI() {
    return row("rtRmsHead"_id).children(
        label("rtRmsLabel"_id, "响度因子（rms_mix_rate）"),
        spacer("rtRmsGrow"_id),
        label("rtRmsValue"_id, ""));
}

inline auto blockHeadUI() {
    return row("rtBlockHead"_id).children(
        label("rtBlockLabel"_id, "采样长度（block_time，秒）"),
        spacer("rtBlockGrow"_id),
        label("rtBlockValue"_id, ""));
}

inline auto crossfadeHeadUI() {
    return row("rtCrossfadeHead"_id).children(
        label("rtCrossfadeLabel"_id, "淡入淡出长度（crossfade_length，秒）"),
        spacer("rtCrossfadeGrow"_id),
        label("rtCrossfadeValue"_id, ""));
}

inline auto extraHeadUI() {
    return row("rtExtraHead"_id).children(
        label("rtExtraLabel"_id, "额外推理时长（extra_time，秒）"),
        spacer("rtExtraGrow"_id),
        label("rtExtraValue"_id, ""));
}

inline auto actionsUI() {
    return row("rtActions"_id).children(button("rtStart"_id, "开始实时变声"), button("rtStop"_id, "停止"));
}

inline auto paramsColUI() {
    return column("rtParamsCol"_id).children(
        customWidget("rtTitle"_id, [] { return SectionTitle{}; }),
        customWidget("rtModelTitle"_id, [] { return SectionTitle{}; }),
        customWidget("rtModel"_id, [] { return PathRow{}; }),
        customWidget("rtIndex"_id, [] { return PathRow{}; }),
        customWidget("rtAudioTitle"_id, [] { return SectionTitle{}; }),
        label("rtHostapiLabel"_id, "设备类型（hostapi）"),
        combo("rtHostapi"_id),
        checkBox("rtExclusive"_id),
        label("rtInputLabel"_id, "输入设备（录音）"),
        combo("rtInput"_id),
        label("rtOutputLabel"_id, "输出设备（播放）"),
        combo("rtOutput"_id),
        row("rtDeviceActions"_id).children(
            button("rtReloadDevices"_id, "重载设备列表"),
            spacer("rtDeviceActionsGrow"_id)),
        label("rtSrLabel"_id, "采样率类型"),
        combo("rtSrMode"_id),
        label("rtSrInfo"_id, ""),
        customWidget("rtGeneralTitle"_id, [] { return SectionTitle{}; }),
        thresholdHeadUI(),
        sliderF("rtThreshold"_id),
        pitchHeadUI(),
        sliderInt("rtPitch"_id),
        formantHeadUI(),
        sliderF("rtFormant"_id),
        indexRateHeadUI(),
        sliderF("rtIndexRate"_id),
        rmsHeadUI(),
        sliderF("rtRmsMix"_id),
        label("rtF0Label"_id, "音高算法（f0）"),
        combo("rtF0"_id),
        customWidget("rtPerfTitle"_id, [] { return SectionTitle{}; }),
        blockHeadUI(),
        sliderF("rtBlock"_id),
        crossfadeHeadUI(),
        sliderF("rtCrossfade"_id),
        extraHeadUI(),
        sliderF("rtExtra"_id),
        row("rtDenoiseRow"_id).children(
            checkBox("rtIDenoise"_id),
            checkBox("rtODenoise"_id),
            spacer("rtDenoiseGrow"_id)),
        customWidget("rtRunTitle"_id, [] { return SectionTitle{}; }),
        label("rtModeLabel"_id, "功能（官方 function）"),
        combo("rtMode"_id),
        colored("rtHintColor"_id, textWrapped("rtHint"_id)),
        spacer("rtParamsFill"_id));
}

inline auto paramsRootUI() {
    return column("rtParamsRoot"_id).children(scroll("rtParamsScroll"_id, paramsColUI()));
}

inline auto paramsBodyUI() {
    return column("rtParamsBody"_id).children(paramsRootUI(), actionsUI());
}

inline auto layout() {
    return row("rtRoot"_id).children(card("rtParamsCard"_id).child(paramsBodyUI()));
}

} // namespace realtime_ui

struct RealtimePage {
    static constexpr int destination = screen::Realtime;
    PageStatus status();
    Monitor monitor() const;

    using Devices = std::pair<std::vector<std::string>, audio::RealtimeDeviceList>;
    using DeviceScan = tasks::Latest<Devices>;

	// —— 设备列表缓存（重载按钮/启动时刷新；下拉显示友好名）——
	audio::RealtimeDeviceList devices_;
	std::string devices_error_;
	bool devices_loaded_ = false;

    bool device_scan_pending_ = false;
    void poll_devices();
	std::vector<std::string> hostapi_items_;
	std::vector<const char*> hostapi_ptrs_;
	std::vector<std::string> input_items_;
	std::vector<const char*> input_ptrs_;
	std::vector<std::string> output_items_;
	std::vector<const char*> output_ptrs_;
	int hostapi_index_ = 0;
	int applied_hostapi_ = -1;
	int input_index_ = 0;
	int applied_input_ = -1;
	int output_index_ = 0;
	int applied_output_ = -1;
	int sr_mode_index_ = 0;
	int applied_sr_mode_ = -1;
	int f0_index_ = 0;
	int applied_f0_ = -1;
	int mode_index_ = 0;
	int applied_mode_ = -1;
	// 双精度参数 → float 滑条 shadow（mkui 滑条绑定 float*）
	float block_time_ = 0.25f;
	float crossfade_ = 0.05f;
	float extra_time_ = 2.5f;
	bool applied_exclusive_ = false;

    Mk::View<RealtimePage> ui;
    auto layout() { return realtime_ui::layout(); }
    void connect(WorkspaceSettings& prefs, DialogService& files);
    void refresh();
    void notify(const auto& signal) { service_->notify(signal); }
    void poll(bool completed) {
        if (completed || service_->realtime.running || service_->realtime_transitioning() || service_->realtime_host.busy())
            service_->poll_realtime();
    }
    RealtimeConversion& service() { return *service_; }

private:
    std::unique_ptr<RealtimeConversion> service_;

    DialogService* files_{};
    Mk::EventSubscription ready_;
    std::unique_ptr<DeviceScan> device_job_ = std::make_unique<DeviceScan>();
    void load_defaults();

	void reload_devices(bool refresh = false);
	void apply_device_choices();
	int preferred_index(const std::vector<std::string>& items,
		const std::vector<const char*>& ptrs, const std::string& configured,
		const std::string& default_name) const;
};

} // namespace voc::ui

}
