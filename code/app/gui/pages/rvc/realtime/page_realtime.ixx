export module voc.gui.pages.rvc.realtime.page_realtime;
import std;
import mkui;
import voc.gui.desktop_state;
export import voc.gui.components;
export import voc.inference.service.rvc;

export extern "C++" {

// RVC「实时变声」页（mkui/wg2 控件树）
//
// 顶栏/侧栏注册在 pages_all.h + shell.cpp；本页对齐官方 realtime_gui.py：
//   · 「音频设备」：hostapi 下拉（WASAPI）、WASAPI 独占勾选、输入/输出设备下拉、
//     重载设备列表、采样率类型（模型 / 设备）+ 采样率显示；
//   · 「常规设置」：响应阈值 / 音高 / 性别因子（formant）/ Index Rate / 响度因子 / f0 算法；
//   · 「性能设置」：采样长度（block_time）/ 淡入淡出（crossfade）/ 额外推理时长 /
//     输入降噪 / 输出降噪（TorchGate）；
//   · 「运行」：输出变声 / 输入监听、开始/停止、算法延迟与推理时间（右卡实时统计）。
// 引擎是 backend/inference/models/rvc/common 的 RealtimeEngine（进程内 worker 线程），设备链路走 src/audio/wasapi_audio，
// 主机在 src/audio/realtime_host；本页只做参数编辑、设备选择与状态展示。

namespace voc::ui {

struct RealtimePage {
	static constexpr auto id = mk::Id("realtimePage");

	DesktopApp* app = nullptr;

	// —— 设备列表缓存（重载按钮/启动时刷新；下拉显示友好名）——
	audio::RealtimeDeviceList devices_;
	std::string devices_error_;
	bool devices_loaded_ = false;
    using Devices = std::pair<std::vector<std::string>, audio::RealtimeDeviceList>;
    tasks::Latest<Devices> device_job_;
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

	// ============================ 参数卡 ============================
	using ThresholdHead = mk::HBox<mk::Id("rtThresholdHead"),
		mk::Label<mk::Id("rtThresholdLabel")>,
		mk::Spacer<mk::Id("rtThresholdGrow")>,
		mk::Label<mk::Id("rtThresholdValue")>>;
	using PitchHead = mk::HBox<mk::Id("rtPitchHead"),
		mk::Label<mk::Id("rtPitchLabel")>,
		mk::Spacer<mk::Id("rtPitchGrow")>,
		mk::Label<mk::Id("rtPitchValue")>>;
	using FormantHead = mk::HBox<mk::Id("rtFormantHead"),
		mk::Label<mk::Id("rtFormantLabel")>,
		mk::Spacer<mk::Id("rtFormantGrow")>,
		mk::Label<mk::Id("rtFormantValue")>>;
	using IndexRateHead = mk::HBox<mk::Id("rtIndexRateHead"),
		mk::Label<mk::Id("rtIndexRateLabel")>,
		mk::Spacer<mk::Id("rtIndexRateGrow")>,
		mk::Label<mk::Id("rtIndexRateValue")>>;
	using RmsHead = mk::HBox<mk::Id("rtRmsHead"),
		mk::Label<mk::Id("rtRmsLabel")>,
		mk::Spacer<mk::Id("rtRmsGrow")>,
		mk::Label<mk::Id("rtRmsValue")>>;
	using BlockHead = mk::HBox<mk::Id("rtBlockHead"),
		mk::Label<mk::Id("rtBlockLabel")>,
		mk::Spacer<mk::Id("rtBlockGrow")>,
		mk::Label<mk::Id("rtBlockValue")>>;
	using CrossfadeHead = mk::HBox<mk::Id("rtCrossfadeHead"),
		mk::Label<mk::Id("rtCrossfadeLabel")>,
		mk::Spacer<mk::Id("rtCrossfadeGrow")>,
		mk::Label<mk::Id("rtCrossfadeValue")>>;
	using ExtraHead = mk::HBox<mk::Id("rtExtraHead"),
		mk::Label<mk::Id("rtExtraLabel")>,
		mk::Spacer<mk::Id("rtExtraGrow")>,
		mk::Label<mk::Id("rtExtraValue")>>;
	using Actions = mk::HBox<mk::Id("rtActions"),
		mk::Button<mk::Id("rtStart")>,
		mk::Button<mk::Id("rtStop")>>;

	using ParamsCol = mk::VBox<mk::Id("rtParamsCol"),
		SectionTitle<mk::Id("rtTitle")>,
		SectionTitle<mk::Id("rtModelTitle")>,
		PathRow<mk::Id("rtModel")>,
		PathRow<mk::Id("rtIndex")>,
		SectionTitle<mk::Id("rtAudioTitle")>,
		mk::Label<mk::Id("rtHostapiLabel")>,
		mk::Combo<mk::Id("rtHostapi")>,
		mk::CheckBox<mk::Id("rtExclusive")>,
		mk::Label<mk::Id("rtInputLabel")>,
		mk::Combo<mk::Id("rtInput")>,
		mk::Label<mk::Id("rtOutputLabel")>,
		mk::Combo<mk::Id("rtOutput")>,
		mk::HBox<mk::Id("rtDeviceActions"),
			mk::Button<mk::Id("rtReloadDevices")>,
			mk::Spacer<mk::Id("rtDeviceActionsGrow")>>,
		mk::Label<mk::Id("rtSrLabel")>,
		mk::Combo<mk::Id("rtSrMode")>,
		mk::Label<mk::Id("rtSrInfo")>,
		SectionTitle<mk::Id("rtGeneralTitle")>,
		ThresholdHead,
		mk::SliderF<mk::Id("rtThreshold")>,
		PitchHead,
		mk::SliderInt<mk::Id("rtPitch")>,
		FormantHead,
		mk::SliderF<mk::Id("rtFormant")>,
		IndexRateHead,
		mk::SliderF<mk::Id("rtIndexRate")>,
		RmsHead,
		mk::SliderF<mk::Id("rtRmsMix")>,
		mk::Label<mk::Id("rtF0Label")>,
		mk::Combo<mk::Id("rtF0")>,
		SectionTitle<mk::Id("rtPerfTitle")>,
		BlockHead,
		mk::SliderF<mk::Id("rtBlock")>,
		CrossfadeHead,
		mk::SliderF<mk::Id("rtCrossfade")>,
		ExtraHead,
		mk::SliderF<mk::Id("rtExtra")>,
		mk::HBox<mk::Id("rtDenoiseRow"),
			mk::CheckBox<mk::Id("rtIDenoise")>,
			mk::CheckBox<mk::Id("rtODenoise")>,
			mk::Spacer<mk::Id("rtDenoiseGrow")>>,
		SectionTitle<mk::Id("rtRunTitle")>,
		mk::Label<mk::Id("rtModeLabel")>,
		mk::Combo<mk::Id("rtMode")>,
		mk::Colored<mk::Id("rtHintColor"), mk::TextWrapped<mk::Id("rtHint")>>,
		mk::Spacer<mk::Id("rtParamsFill")>>;

	using ParamsRoot = mk::VBox<mk::Id("rtParamsRoot"),
		mk::ScrollArea<mk::Id("rtParamsScroll"), ParamsCol>>;
	using ParamsBody = mk::VBox<mk::Id("rtParamsBody"), ParamsRoot, Actions>;

	using Root = mk::HBox<mk::Id("rtRoot"),
		mk::Card<mk::Id("rtParamsCard"), ParamsBody>>;

	Root root;
	Mk::wg2::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	explicit RealtimePage(DesktopApp& a);
	void draw(const Rect& r);

private:
	void reload_devices(bool refresh = false);
	void apply_device_choices();
	int preferred_index(const std::vector<std::string>& items,
		const std::vector<const char*>& ptrs, const std::string& configured,
		const std::string& default_name) const;
};

} // namespace voc::ui

}
