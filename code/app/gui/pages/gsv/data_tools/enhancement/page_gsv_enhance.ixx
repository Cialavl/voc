export module voc.gui.pages.gsv.data_tools.enhancement.page_gsv_enhance;
import std;
export import voc.workflows.workspace;
import mkui;
import voc.gui.pages.gsv.gsv_i18n;
import voc.tasks.tasks;
export import gsv;
export import voc.gui.components;
export import voc.workflows.workshop.data_job;

export extern "C++" {

namespace voc::ui {

struct EnhancementInput {
    Mk::View<EnhancementInput> ui;
    auto layout() { using namespace Mk::ui; return field_ui::pathUI("path"_id, button("folder"_id, "选目录"), button("browse"_id, "浏览")); }
    void init() { field_ui::configure(ui.root(), {}); }

    std::vector<std::string> separation, denoise;
    auto& paths(bool uvr) { return uvr ? separation : denoise; }
};

struct EnhancementPresets : mk::SearchCombo<"preset"> {
    using Scan = tasks::Latest<std::vector<gsv::train::UvrPreset>>;
    std::unique_ptr<Scan> scan = std::make_unique<Scan>();
    std::optional<std::string> submitted, scanned;
    bool rescan = false;
    std::vector<gsv::train::UvrPreset> presets;
    std::string error;

    void refresh(const std::string& directory, bool manual);
    void cancel();
    const gsv::train::UvrPreset* current() const;
};

namespace gsv_enhance_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;

inline auto modelsUI() {
    return row("enhanceModels"_id).children(
        label("presetLabel"_id, gsv_caption("模型预设")),
        widget<EnhancementPresets>(),
        button("refresh"_id, gsv_caption("刷新", "刷新模型路径")));
}

inline auto parametersUI() {
    return row("enhanceParameters"_id).children(
        label("deviceLabel"_id, gsv_caption("设备")),
        combo("device"_id),
        label("formatLabel"_id, gsv_caption("输出格式", "导出文件格式")),
        combo("format"_id));
}

inline auto qualityUI() {
    return row("enhanceQuality"_id).children(
        label("aggressionLabel"_id, gsv_caption("分离强度")),
        sliderInt("aggression"_id),
        label("bitrateLabel"_id, gsv_caption("输出码率")),
        sliderInt("bitrate"_id));
}

inline auto stemsUI() {
    return row("enhanceStems"_id).children(
        checkBox("vocal"_id),
        checkBox("instrument"_id));
}

inline auto actionsUI() {
    return row("enhanceActions"_id).children(button("run"_id, ""), button("cancel"_id, gsv_caption("取消")));
}

inline auto formUI() {
    return column("enhanceForm"_id).children(
        customWidget("title"_id, [] { return SectionTitle{}; }),
        component("input"_id, EnhancementInput{}),
        component("modelsDirectory"_id, LocalPath<>{}),
        modelsUI(),
        component("uvrWeight"_id, LocalPath<>{}),
        component("roformerConfig"_id, LocalPath<>{}),
        component("denoiseWeight"_id, LocalPath<>{}),
        stemsUI(),
        component("vocalOutput"_id, LocalPath<true>{}),
        component("instrumentOutput"_id, LocalPath<true>{}),
        component("denoiseOutput"_id, LocalPath<true>{}),
        parametersUI(),
        qualityUI(),
        actionsUI(),
        progressBar("progress"_id),
        textWrapped("status"_id));
}

inline auto layout() {
    return card("enhanceCard"_id).child(scroll("enhanceScroll"_id, formUI()));
}

} // namespace gsv_enhance_ui

struct GsvEnhancePanel {
    explicit GsvEnhancePanel(voc::WorkspaceSettings& app) : prefs_(app) {}
    Mk::View<GsvEnhancePanel> ui;
    auto layout() { return gsv_enhance_ui::layout(); }
    void connect(DialogService& dialogs);
    void notify(const auto& signal);
	void refresh(const Rect& rect, bool uvr);
	void leave_presets();

private:
	voc::WorkspaceSettings& prefs_;
	bool uvr_ = true;
	int uvr_device_ = 0, denoise_device_ = 0, format_ = 0, aggression_ = 10, bitrate_ = 192;
	bool write_vocal_ = true, write_instrument_ = true;

	std::unique_ptr<DataJob> job_ = std::make_unique<DataJob>();
	void start();
	void cancel();
};

inline void GsvEnhancePanel::notify(const auto& signal) {
    job_->notify(signal);
    ui["enhanceScroll"_id]["enhanceForm"_id]["enhanceModels"_id]["preset"_id].scan->set_completion_signal(signal);
}

} // namespace voc::ui

}
