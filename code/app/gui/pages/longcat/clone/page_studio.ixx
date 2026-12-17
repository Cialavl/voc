export module voc.gui.pages.longcat.clone.page_studio;
import std;
export import voc.workflows.longcat;
import mkui;
import voc.tasks.tasks;
export import voc.gui.components;

export extern "C++" {

namespace voc::ui {
using Mk::ui::operator""_id;

namespace studio_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;

inline constexpr std::size_t script_capacity = 16384;

struct ScriptEditor : mk::InputTextMultiline<"scriptEditInput", script_capacity> {
    struct Import { std::string filename, original, text; };
    tasks::Latest<Import> reader;
    void open(const std::string& path, const std::string& original);
    void receive(WorkspaceSettings& settings);

    std::string summary;
    int model_length = -1;
};

struct OutputName : mk::InputTextString<"outName"> {
    std::optional<std::string> voice;
    void sync(const LongCat& app) {
        if (voice == app.settings.cfg.selected_voice) return;
        voice = app.settings.cfg.selected_voice;
        setText(app.suggested_out_name());
    }
};

struct VoicePicker : mk::SearchCombo<"voicePicker"> {
    int index = -1;
    std::optional<std::size_t> revision;
    std::string last_voice;
    std::vector<std::string> recent, paths;
    void refresh(const LongCat& app);
};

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
        button("copyScript"_id, "复制全文"),
        button("clearText"_id, "清空"),
        button("pasteText"_id, "粘贴"));
}

inline auto scriptColUI() {
    return column("scriptCol"_id).children(
        scriptHeadUI(),
        widget<ScriptEditor>(),
        scroll("fullScript"_id, textWrapped("scriptContent"_id)),
        scriptFootUI());
}

inline auto voiceHeadUI() {
    return row("voiceHead"_id).children(
        label("voiceHeadLabel"_id, "当前音色"),
        widget<VoicePicker>(),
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
        widget<Choice<"encoder">>(),
        spacer("paramsFill"_id));
}

inline auto outputColUI() {
    return column("outputCol"_id).children(
        widget<OutputName>(),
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

inline auto switches() {
    return row("studioViews"_id).margin(0).children(
        Mk::ui::button("editor"_id, "音色与台词"), Mk::ui::button("run"_id, "运行与参数"));
}

inline auto layout(const voc::LongCat& app, const float& progress) {
    return row("studioRoot"_id).children(leftColUI(), rightColUI())
        .bind("loadBar"_id, app.engine.progress)
        .bind("runBar"_id, progress);
}

} // namespace studio_ui

struct StudioPage {
    static constexpr int destination = screen::Studio;
    PageStatus status();

    voc::LongCat synthesis;
    DialogService& dialogs;

    mk::Motion progress;
    StudioPage(WorkspaceSettings& prefs, VoiceCatalog& voices, OutputHistory& history, DialogService& files)
        : synthesis(prefs, voices, history), dialogs(files) {}

    studio_ui::ScriptEditor& script() {
        return root["studioLeft"_id]["scriptCard"_id]["scriptCol"_id]["scriptEditInput"_id];
    }
    void open_script(const std::string& path) { script().open(path, synthesis.settings.cfg.script); }
    void notify(const auto& signal) {
        synthesis.notify(signal);
        script().reader.set_completion_signal(signal);
    }
    void poll(bool completed) {
        if (!completed && !synthesis.engine.loading() && !synthesis.run.active() && !synthesis.runner.busy()) return;
        if (completed) script().receive(synthesis.settings);
        const float load = synthesis.engine.progress;
        synthesis.poll();
        invalidate_progress(load, progress.value);
    }
    bool generate() {
        auto& name = root["studioRight"_id]["studioControls"_id]["outputTab"_id]["outputScroll"_id]
                         ["outputCard"_id]["outputCol"_id]["outName"_id];
        name.sync(synthesis);
        return synthesis.start_run(name.text.get());
    }
    decltype(auto) operator[](auto key) & { return root[key]; }

	std::function<void()> onLibrary, onResults;
    std::function<void()> onModelSettings;
    int compact_view = 0;
    decltype(Mk::ui::part(studio_ui::switches())) views{studio_ui::switches()};
    void visitChildren(auto visit) { visit(views); visit(root); }

	decltype(Mk::ui::part(studio_ui::layout(synthesis, progress.value))) root{studio_ui::layout(synthesis, progress.value)};
	Mk::wg2::ChromeSlot chromeSlot{};

    void init();
    void invalidate_progress(float previous_load, float previous_run) {
        auto& run = root["studioRight"_id]["runCard"_id]["runCol"_id];
        if (synthesis.engine.progress != previous_load) run["loadBar"_id].invalidate();
        if (progress.value != previous_run) run["runBar"_id].invalidate();
    }
    void draw(const Rect& r);

};

} // namespace voc::ui

}
