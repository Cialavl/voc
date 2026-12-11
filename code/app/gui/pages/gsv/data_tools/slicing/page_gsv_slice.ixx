export module voc.gui.pages.gsv.data_tools.slicing.page_gsv_slice;
import std;
import mkui;
import voc.gui.desktop_state;
export import gsv;
export import voc.gui.components;
export import voc.gui.shared_page_layout_templates.form_with_results;
export import voc.workflows.workshop.data_job;

export extern "C++" {

namespace voc::ui {

struct GsvSlicePanel {
	explicit GsvSlicePanel(DesktopApp& app);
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
	ScrollableFormCard<mk::Id("sliceCard"), mk::Id("sliceScroll"), Form> panel_;
	DesktopApp& app_;
	std::string input_;
	std::string output_;
	gsv::train::SliceOptions options_;
	float peak_ = 0.9f;
	float alpha_ = 0.25f;

	DataJob job_;

	void start();
	void cancel();
};

} // namespace voc::ui

}
