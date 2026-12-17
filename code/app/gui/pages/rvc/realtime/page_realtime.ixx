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

struct DeviceSelector {
    Mk::View<DeviceSelector> ui;
    auto layout() {
        return column("deviceFields"_id).margin(0).children(
            customWidget("rtAudioTitle"_id, [] { return SectionTitle{}; }),
            label("rtHostapiLabel"_id, "设备类型（hostapi）"),
            widget<mk::SearchCombo<"rtHostapi">>(),
            checkBox("rtExclusive"_id),
            label("rtInputLabel"_id, "输入设备（录音）"),
            widget<mk::SearchCombo<"rtInput">>(),
            label("rtOutputLabel"_id, "输出设备（播放）"),
            widget<mk::SearchCombo<"rtOutput">>(),
            row("rtDeviceActions"_id).children(
                button("rtReloadDevices"_id, "重载设备列表"),
                spacer("rtDeviceActionsGrow"_id)),
            label("rtSrLabel"_id, "采样率类型"),
            widget<Choice<"rtSrMode">>(),
            label("rtSrInfo"_id, ""));
    }
    void connect(WorkspaceSettings& prefs);
    void refresh(WorkspaceSettings& prefs, bool running);
    void notify(const auto& signal) { scan->set_completion_signal(signal); }
    bool ready() const {
        return loaded && !pending && input >= 0 && output >= 0 &&
            input <= std::ssize(devices.inputs) && output <= std::ssize(devices.outputs)
            && !devices.inputs.empty() && !devices.outputs.empty();
    }

private:
    using Devices = std::pair<std::vector<std::string>, audio::RealtimeDeviceList>;
    std::unique_ptr<tasks::Latest<Devices>> scan = std::make_unique<tasks::Latest<Devices>>();
    audio::RealtimeDeviceList devices;
    int host = 0, input = 0, output = 0;
    bool loaded = false, pending = false;
    void reload(const AppConfig& cfg);
};

inline auto paramsColUI(WorkspaceSettings& prefs) {
    return column("rtParamsCol"_id).children(
        customWidget("rtTitle"_id, [] { return SectionTitle{}; }),
        customWidget("rtModelTitle"_id, [] { return SectionTitle{}; }),
        field_ui::pathUI("rtModel"_id),
        field_ui::pathUI("rtIndex"_id),
        component("devices"_id, DeviceSelector{}).connect(prefs),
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
        widget<Choice<"rtF0">>(),
        customWidget("rtPerfTitle"_id, [] { return SectionTitle{}; }),
        blockHeadUI(),
        widget<mk::SliderScalar<"rtBlock", double>>(),
        crossfadeHeadUI(),
        widget<mk::SliderScalar<"rtCrossfade", double>>(),
        extraHeadUI(),
        widget<mk::SliderScalar<"rtExtra", double>>(),
        row("rtDenoiseRow"_id).children(
            checkBox("rtIDenoise"_id),
            checkBox("rtODenoise"_id),
            spacer("rtDenoiseGrow"_id)),
        customWidget("rtRunTitle"_id, [] { return SectionTitle{}; }),
        label("rtModeLabel"_id, "功能（官方 function）"),
        widget<Choice<"rtMode">>(),
        colored("rtHintColor"_id, textWrapped("rtHint"_id)),
        spacer("rtParamsFill"_id));
}

inline auto paramsRootUI(WorkspaceSettings& prefs) {
    return column("rtParamsRoot"_id).children(scroll("rtParamsScroll"_id, paramsColUI(prefs)));
}

inline auto paramsBodyUI(WorkspaceSettings& prefs) {
    return column("rtParamsBody"_id).children(paramsRootUI(prefs), actionsUI());
}

inline auto layout(WorkspaceSettings& prefs) {
    return row("rtRoot"_id).children(card("rtParamsCard"_id).child(paramsBodyUI(prefs)));
}

} // namespace realtime_ui

struct RealtimePage {
    static constexpr int destination = screen::Realtime;
    PageStatus status();
    Monitor monitor() const;

    explicit RealtimePage(WorkspaceSettings& settings) : prefs(settings) {}
    WorkspaceSettings& prefs;
    Mk::View<RealtimePage> ui;
    auto layout() { return realtime_ui::layout(prefs); }
    void connect(DialogService& files);
    void refresh();
    void notify(const auto& signal);
    void poll(bool completed) {
        if (completed || service_->realtime.running || service_->realtime_transitioning() || service_->realtime_host.busy())
            service_->poll_realtime();
    }
    RealtimeConversion& service() { return *service_; }

private:
    std::unique_ptr<RealtimeConversion> service_;

    DialogService* files_{};
};

inline void RealtimePage::notify(const auto& signal) {
    service_->notify(signal);
    ui.find("devices"_id).notify(signal);
}

} // namespace voc::ui

}
