export module voc.gui.pages.longcat.clone.page_studio;
import std;
import mkui;
export import voc.gui.components;

export extern "C++" {

namespace voc::ui {
using Mk::ui::operator""_id;

// 台词为空且未聚焦时，在编辑区内绘制占位提示。
namespace script_editor_ui {
using namespace Mk::ui;

inline auto layout() {
    return column("scriptEditorRoot"_id).children(
        widget<mk::InputTextMultiline<"scriptEditInput", 16384>>());
}

} // namespace script_editor_ui

struct ScriptEditor {
	decltype(Mk::ui::part(script_editor_ui::layout())) root{script_editor_ui::layout()};
	Mk::wg2::ChromeSlot chromeSlot{};
	// 文本变化回调：页面绑定时连接到 voc::App.script，用户输入时触发（程序改动由 setText 同步）
	std::function<void(const std::string&)> onChange;

	ScriptEditor();

	std::string_view text() { return root["scriptEditInput"_id].c_str(); }
	void setText(const std::string& value) { root["scriptEditInput"_id].setText(value); }

	mk::Size hint(const mk::Size& avail) const { return mk::hintOf(root, avail); }
	mk::Policy policy() const { return mk::policyOf(root); }

	void draw(const Rect& r);
};

namespace studio_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;

inline auto scriptHeadUI() {
    return row("scriptHead"_id).children(
        customWidget("scriptTitle"_id, [] { return SectionTitle{}; }),
        spacer("scriptHeadGrow"_id),
        button("openTxt"_id, "打开 .txt"),
        button("sampleText"_id, "示例"));
}

inline auto scriptFootUI() {
    return row("scriptFoot"_id).children(
        label("scriptMeta"_id, ""),
        spacer("scriptFootGrow"_id),
        button("clearText"_id, "清空"),
        button("pasteText"_id, "粘贴"));
}

inline auto scriptColUI() {
    return column("scriptCol"_id).children(scriptHeadUI(), customWidget("scriptEdit"_id, [] { return ScriptEditor{}; }), scriptFootUI());
}

inline auto voiceHeadUI() {
    return row("voiceHead"_id).children(
        label("voiceHeadLabel"_id, "当前音色"),
        widget<mk::SearchCombo<"voicePicker">>(),
        button("refreshVoices"_id, "刷新"),
        button("previewVoice"_id, "试听"),
        button("gotoLibrary"_id, "音色库"));
}

inline auto voiceColUI() {
    return column("voiceCol"_id).children(voiceHeadUI(), childRegion("voiceBody"_id));
}

inline auto recentHeadUI() {
    return row("recentHead"_id).children(
        customWidget("recentTitle"_id, [] { return SectionTitle{}; }),
        spacer("recentHeadGrow"_id),
        widget<mk::TextLink<"allResults">>());
}

inline auto recentColUI() {
    return column("recentCol"_id).children(
        recentHeadUI(),
        childRegion("recentBody"_id),
        label("recentEmpty"_id, "还没有生成记录，写下台词后点击「开始生成」。"));
}

inline auto stepsHeadUI() {
    return row("stepsHead"_id).children(
        label("stepsLabel"_id, "采样步数"),
        spacer("stepsGrow"_id),
        label("stepsValue"_id, ""));
}

inline auto guideHeadUI() {
    return row("guideHead"_id).children(
        label("guideLabel"_id, "引导强度"),
        spacer("guideGrow"_id),
        label("guideValue"_id, ""));
}

inline auto methodHeadUI() {
    return row("methodHead"_id).children(
        label("methodLabel"_id, "引导方式"),
        spacer("methodGrow"_id),
        label("methodValue"_id, ""));
}

inline auto encoderHeadUI() {
    return row("encoderHead"_id).children(
        label("encoderLabel"_id, "VAE 编码器"),
        spacer("encoderGrow"_id),
        label("encoderValue"_id, ""));
}

inline auto paramsColUI() {
    return column("paramsCol"_id).children(
        customWidget("paramsTitle"_id, [] { return SectionTitle{}; }),
        stepsHeadUI(),
        sliderInt("steps"_id),
        spacer("paramsGapA"_id),
        guideHeadUI(),
        sliderF("guidance"_id),
        spacer("paramsGapB"_id),
        methodHeadUI(),
        row("methodRow"_id).children(button("methodApg"_id, "APG 推荐"), button("methodCfg"_id, "CFG 经典")),
        spacer("paramsGapC"_id),
        encoderHeadUI(),
        combo("encoder"_id),
        spacer("paramsFill"_id));
}

inline auto outputColUI() {
    return column("outputCol"_id).children(
        customWidget("outputTitle"_id, [] { return SectionTitle{}; }),
        inputTextString("outName"_id),
        ellipsisLabel("outPath"_id),
        spacer("outputFill"_id));
}

inline auto runHeadUI() {
    return row("runHead"_id).children(
        customWidget("runTitle"_id, [] { return SectionTitle{}; }),
        spacer("runHeadGrow"_id),
        childRegion("runStateChip"_id));
}

inline auto modelRowUI() {
    return row("modelRow"_id).children(
        childRegion("modelInfo"_id),
        button("modelLoad"_id, "加载模型"),
        button("modelUnload"_id, "卸载"));
}

inline auto loadRowUI() {
    return row("loadRow"_id).children(
        label("loadStage"_id, ""),
        spacer("loadGrow"_id),
        label("loadPct"_id, ""));
}

inline auto runActionRowUI() {
    return row("runActionRow"_id).children(button("startRun"_id, "开始生成"), button("cancelRun"_id, "取消生成"));
}

inline auto doneRowUI() {
    return row("doneRow"_id).children(button("playLast"_id, "播放"), button("openFolder"_id, "打开目录"));
}

inline auto runPhaseRowUI() {
    return row("runPhaseRow"_id).children(
        label("runPhase"_id, ""),
        spacer("phaseGrow"_id),
        label("runPct"_id, ""));
}

inline auto runColUI() {
    return column("runCol"_id).children(
        runHeadUI(),
        modelRowUI(),
        loadRowUI(),
        progressBar("loadBar"_id),
        label("modelSub"_id, "首次加载约 20 秒；之后生成直接复用"),
        textWrapped("modelIssue"_id),
        textWrapped("modelError"_id),
        runActionRowUI(),
        doneRowUI(),
        runPhaseRowUI(),
        progressBar("runBar"_id),
        label("runInfo"_id, ""),
        label("doneLine"_id, ""),
        label("failTitle"_id, "生成失败"),
        textWrapped("failMsg"_id),
        label("hintA"_id, ""),
        label("hintB"_id, ""),
        childRegion("stageBody"_id));
}

inline auto leftColUI() {
    return column("studioLeft"_id).children(
        card("voiceCard"_id).child(voiceColUI()),
        card("scriptCard"_id).child(scriptColUI()),
        card("recentCard"_id).child(recentColUI()));
}

inline auto controlsUI() {
    return tabBar("studioControls"_id,
        tab("synthesisTab"_id,
            scroll("parameterScroll"_id, card("paramsCard"_id).child(paramsColUI()))),
        tab("outputTab"_id, scroll("outputScroll"_id, card("outputCard"_id).child(outputColUI()))));
}

inline auto rightColUI() {
    return column("studioRight"_id).children(card("runCard"_id).child(runColUI()), controlsUI());
}

inline auto layout(const voc::App& app, const float& progress) {
    return row("studioRoot"_id).children(leftColUI(), rightColUI())
        .bind("loadBar"_id, app.engine.progress)
        .bind("runBar"_id, progress);
}

} // namespace studio_ui

struct StudioPage {
    static constexpr int destination = screen::Studio;

    voc::App& workflows;
    DialogService& dialogs;

    const float& progress;
    StudioPage(voc::App& app, DialogService& files, const float& shown)
        : workflows(app), dialogs(files), progress(shown) {}
    decltype(auto) operator[](auto key) & { return root[key]; }

	std::function<void()> onLibrary, onResults;
	// Combo 的绑定值（shadow）：只有用户在下拉里真正改动才回写 app.cfg.encoder 并 invalidate_engine，
	// 避免 app 内部回退编码器（如 mean 文件缺失时）被误判成用户修改。
	int encoder_index = 0;
	int voice_index = -1;
	std::size_t voice_revision = 0;
	std::string last_voice;
	std::vector<std::string> recent_voices, voice_dirs;

    std::function<void()> onModelSettings;
    int compact_view = 0;

	decltype(Mk::ui::part(studio_ui::layout(workflows, progress))) root{studio_ui::layout(workflows, progress)};
	Mk::wg2::ChromeSlot chromeSlot{};

    void configure();
    void invalidate_progress(float previous_load, float previous_run) {
        auto& run = root["studioRight"_id]["runCard"_id]["runCol"_id];
        if (workflows.engine.progress != previous_load) run["loadBar"_id].invalidate();
        if (progress != previous_run) run["runBar"_id].invalidate();
    }
    void draw(const Rect& r);

};

} // namespace voc::ui

}
