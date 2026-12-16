export module voc.gui.pages.gsv.data_tools.slicing.page_gsv_slice;
import std;
import mkui;
import voc.gui.pages.gsv.gsv_i18n;
export import gsv;
export import voc.gui.components;
export import voc.gui.shared_page_layout_templates.form_with_results;
export import voc.workflows.workshop.data_job;

export extern "C++" {

namespace voc::ui {

namespace gsv_slice_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;
using forms::formCard;

inline auto workersRowUI() {
    return row("workers"_id).children(label("label"_id, ""), sliderInt("value"_id));
}

inline auto actionsUI() {
    return row("sliceActions"_id).children(button("sliceRun"_id, gsv_caption("开始切片", "语音切分")), button("sliceCancel"_id, gsv_caption("取消")));
}

inline auto formUI() {
    return column("sliceForm"_id).children(
        customWidget("sliceTitle"_id, [] { return SectionTitle{}; }),
        customWidget("sliceInput"_id, [] { return PathRow{}; }),
        customWidget("sliceOutput"_id, [] { return PathRow{}; }),
        row("threshold"_id).children(label("label"_id, ""), inputInt("value"_id)),
        row("minLength"_id).children(label("label"_id, ""), inputInt("value"_id)),
        row("minInterval"_id).children(label("label"_id, ""), inputInt("value"_id)),
        row("hop"_id).children(label("label"_id, ""), inputInt("value"_id)),
        row("maxSilence"_id).children(label("label"_id, ""), inputInt("value"_id)),
        row("peak"_id).children(label("label"_id, ""), sliderF("value"_id)),
        row("alpha"_id).children(label("label"_id, ""), sliderF("value"_id)),
        workersRowUI(),
        actionsUI(),
        progressBar("sliceProgress"_id),
        textWrapped("sliceStatus"_id));
}

inline auto layout() {
    return formCard("sliceCard"_id, "sliceScroll"_id, formUI());
}

} // namespace gsv_slice_ui

struct GsvSlicePanel {
	explicit GsvSlicePanel(voc::App& app) : app_(app) {}
    Mk::View<GsvSlicePanel> ui;
    auto layout() { return gsv_slice_ui::layout(); }
    void connect(DialogService& dialogs) {
        ready_ = ui.events().on<WorkspaceReady>([this, &dialogs](const auto&) { configure(dialogs); });
    }
	void draw(const Rect& rect);

private:
	void configure(DialogService& dialogs);
    Mk::EventSubscription ready_;
	voc::App& app_;
	std::string input_;
	std::string output_;
	gsv::train::SliceOptions options_;
	float peak_ = 0.9f;
	float alpha_ = 0.25f;

	std::unique_ptr<DataJob> job_ = std::make_unique<DataJob>();

	void start();
	void cancel();
};

} // namespace voc::ui

}
