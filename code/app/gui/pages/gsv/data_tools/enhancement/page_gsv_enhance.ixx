export module voc.gui.pages.gsv.data_tools.enhancement.page_gsv_enhance;
import std;
import mkui;
import voc.gui.desktop_state;
import voc.tasks.tasks;
export import gsv;
export import voc.gui.components;
export import voc.gui.shared_page_layout_templates.form_with_results;
export import voc.workflows.workshop.data_job;

export extern "C++" {

namespace voc::ui {

struct GsvEnhancePanel {
	explicit GsvEnhancePanel(DesktopApp& app);
	void draw(const Rect& rect, bool uvr);
	void leave_presets();

private:
	using Models = mk::HBox<mk::Id("enhanceModels"),
		mk::Label<mk::Id("presetLabel")>, mk::Combo<mk::Id("preset")>, mk::Button<mk::Id("refresh")>>;
	using Parameters = mk::HBox<mk::Id("enhanceParameters"),
		mk::Label<mk::Id("deviceLabel")>, mk::Combo<mk::Id("device")>,
		mk::Label<mk::Id("formatLabel")>, mk::Combo<mk::Id("format")>>;
	using Quality = mk::HBox<mk::Id("enhanceQuality"),
		mk::Label<mk::Id("aggressionLabel")>, mk::SliderInt<mk::Id("aggression")>,
		mk::Label<mk::Id("bitrateLabel")>, mk::SliderInt<mk::Id("bitrate")>>;
	using Stems = mk::HBox<mk::Id("enhanceStems"),
		mk::CheckBox<mk::Id("vocal")>, mk::CheckBox<mk::Id("instrument")>>;
	using Actions = mk::HBox<mk::Id("enhanceActions"),
		mk::Button<mk::Id("run")>, mk::Button<mk::Id("cancel")>>;
	using Form = mk::VBox<mk::Id("enhanceForm"),
		SectionTitle<mk::Id("title")>, PathRow<mk::Id("input")>,
		PathRow<mk::Id("modelsDirectory")>, Models, PathRow<mk::Id("uvrWeight")>,
		PathRow<mk::Id("roformerConfig")>, PathRow<mk::Id("denoiseWeight")>, Stems,
		PathRow<mk::Id("vocalOutput")>, PathRow<mk::Id("instrumentOutput")>, PathRow<mk::Id("denoiseOutput")>,
		Parameters, Quality, Actions, mk::ProgressBar<mk::Id("progress")>, mk::TextWrapped<mk::Id("status")>>;
	ScrollableFormCard<mk::Id("enhanceCard"), mk::Id("enhanceScroll"), Form> panel_;
	DesktopApp& app_;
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

	DataJob job_;
	tasks::Latest<std::vector<gsv::train::UvrPreset>> preset_scan_;

	void refresh_presets();
	void poll_presets();
	const gsv::train::UvrPreset* selected_preset() const;
	void start();
	void cancel();
};

} // namespace voc::ui

}
