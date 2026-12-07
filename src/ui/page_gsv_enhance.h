#pragma once

#include "ui/pages.h"

#include <gsv/data_tools.h>

#include <mutex>
#include <thread>

namespace voc::ui {

class GsvEnhancePanel {
public:
	explicit GsvEnhancePanel(App& app);
	void draw(const Rect& rect, bool uvr);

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
	using Scroll = mk::ScrollArea<mk::Id("enhanceScroll"), Form>;
	mk::Card<mk::Id("enhanceCard"), Scroll> panel_;
	App& app_;
	bool uvr_ = true;
	std::vector<std::string> uvr_inputs_, denoise_inputs_;
	std::string models_dir_, scanned_dir_, uvr_weight_, config_, denoise_weight_;
	std::string vocal_dir_, instrument_dir_, denoise_dir_;
	std::vector<gsv::train::UvrPreset> presets_;
	std::vector<std::string> preset_labels_;
	std::vector<const char*> preset_names_;
	std::string preset_error_;
	int preset_ = 0, uvr_device_ = 0, denoise_device_ = 0, format_ = 0, aggression_ = 10, bitrate_ = 192;
	bool scan_pending_ = true;
	bool write_vocal_ = true, write_instrument_ = true;

	struct Status {
		bool running = false;
		bool cancelling = false;
		bool uvr = true;
		std::size_t finished = 0, total = 0;
		std::string message;
		std::string last_error;
	};
	std::mutex mutex_;
	Status status_;
	std::jthread worker_;

	void refresh_presets();
	const std::filesystem::path* preset_path() const;
	void start();
	void cancel();
};

} // namespace voc::ui
