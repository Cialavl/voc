#pragma once

#include "ui/pages.h"

#include <gsv/data_tools.h>

#include <mutex>
#include <string>
#include <thread>

namespace voc::ui {

class GsvSlicePanel {
public:
	explicit GsvSlicePanel(App& app);
	void draw(const Rect& rect);

private:
	template<mk::FixedString Id, typename Slider>
	using ParameterRow = mk::HBox<Id, mk::Label<mk::Id("label")>, Slider>;
	template<mk::FixedString Id>
	using IntRow = ParameterRow<Id, mk::InputInt<mk::Id("value")>>;
	template<mk::FixedString Id>
	using FloatRow = ParameterRow<Id, mk::SliderF<mk::Id("value")>>;
	using WorkersRow = ParameterRow<mk::Id("workers"), mk::SliderInt<mk::Id("value")>>;
	using Actions = mk::HBox<mk::Id("sliceActions"),
		mk::Button<mk::Id("sliceRun")>, mk::Button<mk::Id("sliceCancel")>>;
	using Form = mk::VBox<mk::Id("sliceForm"),
		SectionTitle<mk::Id("sliceTitle")>,
		PathRow<mk::Id("sliceInput")>, PathRow<mk::Id("sliceOutput")>,
		IntRow<mk::Id("threshold")>, IntRow<mk::Id("minLength")>, IntRow<mk::Id("minInterval")>,
		IntRow<mk::Id("hop")>, IntRow<mk::Id("maxSilence")>, FloatRow<mk::Id("peak")>,
		FloatRow<mk::Id("alpha")>, WorkersRow, Actions,
		mk::ProgressBar<mk::Id("sliceProgress")>, mk::TextWrapped<mk::Id("sliceStatus")>>;
	using Scroll = mk::ScrollArea<mk::Id("sliceScroll"), Form>;
	mk::Card<mk::Id("sliceCard"), Scroll> panel_;
	App& app_;
	std::string input_;
	std::string output_;
	gsv::train::SliceOptions options_;
	float peak_ = 0.9f;
	float alpha_ = 0.25f;

	struct Status {
		bool running = false;
		bool cancelling = false;
		std::size_t finished = 0;
		std::size_t total = 0;
		std::string message;
		std::string last_error;
	};
	std::mutex mutex_;
	Status status_;
	std::jthread worker_;

	void start();
	void cancel();
};

} // namespace voc::ui
