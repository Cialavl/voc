export module voc.gui.pages.system.settings.page;
import std;
export import voc.workflows.longcat;
export import voc.workflows.gsv;
import mkui;
export import voc.gui.components;

export extern "C++" {

namespace voc::ui {

namespace settings_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;

enum Business { Clone, Synthesis, Conversion, Recognition, Enhancement, BusinessCount };

struct ModelDetails : mk::Button<"details"> {
    std::array<bool, BusinessCount> expanded{}, had_issues{};

    void update(int group, bool missing) {
        if (missing && !had_issues[group]) expanded[group] = true;
        had_issues[group] = missing;
    }
};

inline auto pathsColUI() {
    return column("pathsCol"_id).children(
        customWidget("pathsHead"_id, [] { return SectionTitle{}; }),
        customWidget("rowRoot"_id, [] { return PathRow{}; }),
        customWidget("rowVoices"_id, [] { return PathRow{}; }),
        customWidget("rowOut"_id, [] { return PathRow{}; }),
        customWidget("rowCfg"_id, [] { return PathRow{}; }),
        row("pathsActions"_id).children(
            button("rescan"_id, "刷新音色库与生成记录"),
            spacer("actionsGrow"_id)),
        label("pathsTip"_id, "模型路径和运行设备可在「模型与设备」中按业务设置。"),
        spacer("pathsFill"_id));
}

inline auto generalColUI() {
    return column("tabGeneralCol"_id).children(
        card("pathsCard"_id).child(pathsColUI()),
        spacer("generalFill"_id));
}

inline auto businessNavUI() {
    return column("businessNav"_id).children(
        button("clone"_id, ""),
        button("synthesis"_id, ""),
        button("conversion"_id, ""),
        button("recognition"_id, ""),
        button("enhancement"_id, ""),
        spacer("navFill"_id));
}

inline auto modelFilesUI() {
    return column("files"_id).children(
        customWidget("file0"_id, [] { return ModelFileRow{}; }),
        customWidget("file1"_id, [] { return ModelFileRow{}; }),
        customWidget("file2"_id, [] { return ModelFileRow{}; }),
        customWidget("file3"_id, [] { return ModelFileRow{}; }),
        customWidget("file4"_id, [] { return ModelFileRow{}; }),
        customWidget("file5"_id, [] { return ModelFileRow{}; }),
        customWidget("file6"_id, [] { return ModelFileRow{}; }),
        customWidget("file7"_id, [] { return ModelFileRow{}; }));
}

inline auto modelLoadColUI() {
    return column("modelLoadCol"_id).children(
        row("modelTitle"_id).children(
            customWidget("heading"_id, [] { return SectionTitle{}; }),
            spacer("titleGrow"_id),
            button("restore"_id, "恢复自动")),
        customWidget("mlRowLongcat"_id, [] { return PathRow{}; }),
        customWidget("mlRowGsvModels"_id, [] { return PathRow{}; }),
        customWidget("mlRowGsvFrontend"_id, [] { return PathRow{}; }),
        customWidget("mlRowRvcRoot"_id, [] { return PathRow{}; }),
        customWidget("mlRowRvcModel"_id, [] { return PathRow{}; }),
        customWidget("mlRowRvcIndex"_id, [] { return PathRow{}; }),
        customWidget("sliceWhisper"_id, [] { return PathRow{}; }),
        customWidget("mlRowGsvUvr"_id, [] { return PathRow{}; }),
        customWidget("fixedDevice"_id, [] { return InfoRow{}; }),
        row("deviceMain"_id).children(
            label("deviceLabel"_id, ""),
            spacer("deviceFill"_id),
            widget<Choice<"deviceChoice">>()),
        customWidget("sliceVad"_id, [] { return PathRow{}; }),
        customWidget("sliceCtc"_id, [] { return PathRow{}; }),
        customWidget("denoise"_id, [] { return PathRow{}; }),
        row("deviceExtra"_id).children(
            label("deviceLabel"_id, ""),
            spacer("deviceFill"_id),
            widget<Choice<"deviceChoice">>()),
        customWidget("mlRowGsvTrainingBase"_id, [] { return PathRow{}; }),
        row("summary"_id).children(
            label("status"_id, ""),
            spacer("statusGrow"_id),
            widget<ModelDetails>()),
        modelFilesUI(),
        label("hint"_id, ""),
        progressBar("modelsBar"_id),
        row("modelsActions"_id).children(
            button("modelRescan"_id, "重新扫描模型"),
            spacer("actionGrow"_id),
            button("modelLoad"_id, ""),
            button("modelUnload"_id, "卸载模型")));
}

inline auto modelLoadTabColUI() {
    return column("tabModelCol"_id).children(
        card("modelLoadCard"_id).child(modelLoadColUI()),
        spacer("modelPageFill"_id));
}

inline auto modelLoadTabUI() {
    return column("tabModelWrap"_id).children(
        combo("businessPicker"_id),
        row("modelBody"_id).children(
            businessNavUI(),
            scroll("modelScroll"_id, modelLoadTabColUI())));
}

inline auto sliceAdvancedUI() {
    return column("sliceAdvancedCol"_id).children(
        row("vadPresetRow"_id).children(
            label("vadPresetLabel"_id, "语音段预设"),
            spacer("vadPresetGrow"_id),
            button("vadPresetLoose"_id, "松散"),
            button("vadPresetStd"_id, "标准"),
            button("vadPresetStrict"_id, "严格")),
        label("vadPresetHint"_id, ""),
        label("vadLabel"_id, "语音段参数（秒）"),
        row("vadRow"_id).children(
            widget<mk::DragScalar<"vadPad", double>>(),
            widget<mk::DragScalar<"vadGap", double>>(),
            widget<mk::DragScalar<"vadMin", double>>()),
        label("vadHint"_id, ""),
        spacer("sliceAdvGap"_id),
        label("engineLabel"_id, "切片引擎"),
        row("engineRow"_id).children(
            button("engineStd"_id, "标准（推荐）"),
            button("engineCompat"_id, "兼容旧版"),
            spacer("engineGrow"_id)),
        label("engineHint"_id, "标准引擎切得更准；兼容旧版仅在排查问题时使用。"));
}

inline auto sliceColUI() {
    return column("sliceCol"_id).children(
        customWidget("sliceHead"_id, [] { return SectionTitle{}; }),
        label("sliceIntro"_id, ""),
        row("slicePresetRow"_id).children(
            label("slicePresetLabel"_id, "切片预设"),
            spacer("slicePresetGrow"_id),
            button("sliceQuick"_id, "快速"),
            button("sliceStd"_id, "标准"),
            button("sliceHigh"_id, "高质量")),
        label("slicePresetHint"_id, ""),
        spacer("sliceGap1"_id),
        button("sliceModels"_id, "管理识别与切片模型"),
        spacer("sliceGap2"_id),
        row("confHead"_id).children(
            label("confLabel"_id, "切片可信度门槛"),
            spacer("confGrow"_id),
            label("confValue"_id, "")),
        widget<mk::SliderScalar<"sliceConf", double>>(),
        label("confHint"_id, ""),
        spacer("sliceGap3"_id),
        row("sliceToggles"_id).children(
            checkBox("segAsr"_id),
            checkBox("recover"_id),
            spacer("sliceToggleGrow"_id),
            checkBox("strict"_id)),
        label("toggleHint"_id, ""),
        spacer("sliceGap4"_id),
        collapsing("sliceAdvanced"_id, sliceAdvancedUI()),
        spacer("sliceFill"_id));
}

inline auto sliceTabColUI() {
    return column("tabSliceCol"_id).children(
        card("sliceCard"_id).child(sliceColUI()),
        spacer("slicePageFill"_id));
}

inline auto lookColUI() {
    return column("lookCol"_id).children(
        customWidget("lookHead"_id, [] { return SectionTitle{}; }),
        label("themeLabel"_id, "界面主题"),
        row("themeRow"_id).children(
            button("themeDark"_id, "暗夜 深色"),
            button("themeLight"_id, "晨光 浅色"),
            spacer("themeGrow"_id)),
        spacer("lookGap"_id),
        customWidget("scaleInfo"_id, [] { return InfoRow{}; }),
        sliderF("scale"_id),
        label("scaleHint"_id, "调整后立即生效，所有界面一起放大/缩小。"),
        spacer("lookFill"_id));
}

inline auto lookTabColUI() {
    return column("tabLookCol"_id).children(
        card("lookCard"_id).child(lookColUI()),
        spacer("lookPageFill"_id));
}

inline auto aboutColUI() {
    return column("aboutCol"_id).children(
        customWidget("aboutHead"_id, [] { return SectionTitle{}; }),
        customWidget("abVer"_id, [] { return InfoRow{}; }),
        customWidget("abUi"_id, [] { return InfoRow{}; }),
        customWidget("abEngine"_id, [] { return InfoRow{}; }),
        customWidget("abModel"_id, [] { return InfoRow{}; }),
        customWidget("abSpec"_id, [] { return InfoRow{}; }),
        spacer("aboutGap"_id),
        customWidget("abCfg"_id, [] { return PathRow{}; }),
        spacer("aboutFill"_id),
        row("aboutBtns1"_id).children(
            button("docs"_id, "打开文档"),
            button("rootDir"_id, "工作区目录"),
            spacer("aboutGrow1"_id)),
        row("aboutBtns2"_id).children(
            button("reset"_id, "恢复默认设置"),
            button("quit"_id, "退出应用"),
            spacer("aboutGrow2"_id)));
}

inline auto aboutTabColUI() {
    return column("tabAboutCol"_id).children(
        card("aboutCard"_id).child(aboutColUI()),
        spacer("aboutPageFill"_id));
}

inline auto generalTabUI() {
    return column("tabGeneralWrap"_id).children(scroll("generalScroll"_id, generalColUI()));
}

inline auto sliceTabUI() {
    return column("tabSliceWrap"_id).children(scroll("sliceScroll"_id, sliceTabColUI()));
}

inline auto lookTabUI() {
    return column("tabLookWrap"_id).children(scroll("lookScroll"_id, lookTabColUI()));
}

inline auto aboutTabUI() {
    return column("tabAboutWrap"_id).children(scroll("aboutScroll"_id, aboutTabColUI()));
}

inline auto tabsUI() {
    return tabBar("setTabs"_id,
        tab("tabGeneral"_id, generalTabUI()),
        tab("tabModel"_id, modelLoadTabUI()),
        tab("tabSlice"_id, sliceTabUI()),
        tab("tabLook"_id, lookTabUI()),
        tab("tabAbout"_id, aboutTabUI()),
        tabItemButton("save"_id));
}

inline auto layout() {
    return column("settingsRoot"_id).children(tabsUI());
}

} // namespace settings_ui

struct SettingsPage {
    static constexpr int destination = screen::Settings;
    PageStatus status();
    Monitor monitor() const;

    WorkspaceSettings& prefs;
    VoiceCatalog& voices;
    OutputHistory& history;
    DialogService& dialogs;

    SettingsPage(WorkspaceSettings& prefs, VoiceCatalog& voices, OutputHistory& history, DialogService& files)
        : prefs(prefs), voices(voices), history(history), dialogs(files) {}
    decltype(auto) operator[](auto key) & { return root[key]; }

    std::function<void()> onQuit;


	// 设置只维护一组路径和设备控件。业务切换仅改变可见性，扫描结果由工作流提供。
    using Business = settings_ui::Business;
    using enum settings_ui::Business;
    int business = Clone;

	decltype(Mk::ui::part(settings_ui::layout())) root{settings_ui::layout()};
	mk::ChromeSlot chromeSlot{};

    void connect(LongCat& studio, const GsvState& gsv);
    void draw(const Rect& r);

private:
    LongCat* studio_ = nullptr;
    const GsvState* gsv_ = nullptr;
};

} // namespace voc::ui

}
