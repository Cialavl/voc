export module voc.gui.pages.gsv.data_tools.enhancement.page_gsv_enhance;
import std;
import mkui;
import voc.gui.pages.gsv.gsv_i18n;
import voc.tasks.tasks;
export import gsv;
export import voc.gui.components;
export import voc.gui.shared_page_layout_templates.form_with_results;
export import voc.workflows.workshop.data_job;

export extern "C++" {

namespace voc::ui {

namespace gsv_enhance_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;
using forms::formCard;

inline auto modelsUI() {
    return row("enhanceModels"_id).children(
        label("presetLabel"_id, gsv_caption("模型预设")),
        combo("preset"_id),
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
        customWidget("input"_id, [] { return PathRow{}; }),
        customWidget("modelsDirectory"_id, [] { return PathRow{}; }),
        modelsUI(),
        customWidget("uvrWeight"_id, [] { return PathRow{}; }),
        customWidget("roformerConfig"_id, [] { return PathRow{}; }),
        customWidget("denoiseWeight"_id, [] { return PathRow{}; }),
        stemsUI(),
        customWidget("vocalOutput"_id, [] { return PathRow{}; }),
        customWidget("instrumentOutput"_id, [] { return PathRow{}; }),
        customWidget("denoiseOutput"_id, [] { return PathRow{}; }),
        parametersUI(),
        qualityUI(),
        actionsUI(),
        progressBar("progress"_id),
        textWrapped("status"_id));
}

inline auto layout() {
    return formCard("enhanceCard"_id, "enhanceScroll"_id, formUI());
}

} // namespace gsv_enhance_ui

struct GsvEnhancePanel {
	using PresetScan = tasks::Latest<std::vector<gsv::train::UvrPreset>>;
    explicit GsvEnhancePanel(voc::App& app) : app_(app) {}
    Mk::View<GsvEnhancePanel> ui;
    auto layout() { return gsv_enhance_ui::layout(); }
    void connect(DialogService& dialogs) {
        ready_ = ui.events().on<WorkspaceReady>([this, &dialogs](const auto&) { configure(dialogs); });
    }
	void draw(const Rect& rect, bool uvr);
	void leave_presets();

private:
	void configure(DialogService& dialogs);
    Mk::EventSubscription ready_;
	voc::App& app_;
	bool uvr_ = true;
	std::vector<std::string> uvr_inputs_, denoise_inputs_;
	std::string models_dir_, project_root_, project_uvr_, uvr_weight_, config_, denoise_weight_;
	std::optional<std::string> submitted_dir_, scanned_dir_;
	std::string vocal_dir_, instrument_dir_, denoise_dir_;
	std::vector<gsv::train::UvrPreset> presets_;
	std::vector<std::string> preset_labels_;
	std::vector<const char*> preset_names_;
	std::string preset_error_;
	int preset_ = 0, uvr_device_ = 0, denoise_device_ = 0, format_ = 0, aggression_ = 10, bitrate_ = 192;
	bool scan_pending_ = true;
	bool write_vocal_ = true, write_instrument_ = true;

	std::unique_ptr<DataJob> job_ = std::make_unique<DataJob>();
	std::unique_ptr<PresetScan> preset_scan_ = std::make_unique<PresetScan>();

	void refresh_presets();
	void poll_presets();
	const gsv::train::UvrPreset* selected_preset() const;
	void start();
	void cancel();
};

} // namespace voc::ui

}
