export module voc.gui.pages.gsv.data_tools.dataset.page_gsv_prepare;
import std;
import mkui;
import voc.gui.desktop_state;
export import voc.gui.components;
export import voc.gui.shared_page_layout_templates.form_with_results;
export import voc.workflows.workshop.data_job;

export extern "C++" {

namespace voc::ui {

struct GsvPreparePanel {
    explicit GsvPreparePanel(DesktopApp& app);
    void draw(const Rect& rect, const std::string& suggested_manifest);
    std::string latest_dataset();

private:
    using Parameters = mk::HBox<mk::Id("prepareParameters"),
        mk::Label<mk::Id("deviceLabel")>, mk::Combo<mk::Id("device")>,
        mk::Label<mk::Id("workersLabel")>, mk::SliderInt<mk::Id("workers")>>;
    using Experiment = mk::HBox<mk::Id("experiment"), mk::Label<mk::Id("label")>, mk::InputTextString<mk::Id("name")>>;
    using Actions = mk::HBox<mk::Id("prepareActions"), mk::Button<mk::Id("run")>, mk::Button<mk::Id("cancel")>>;
    using Form = mk::VBox<mk::Id("prepareForm"),
        SectionTitle<mk::Id("title")>, PathRow<mk::Id("input")>, PathRow<mk::Id("audioRoot")>,
        PathRow<mk::Id("output")>, Experiment, PathRow<mk::Id("models")>, PathRow<mk::Id("frontend")>,
        Parameters, mk::InputTextString<mk::Id("shards")>, Actions, mk::ProgressBar<mk::Id("progress")>, mk::TextWrapped<mk::Id("status")>,
        PathRow<mk::Id("dataset")>>;
    ScrollableFormCard<mk::Id("prepareCard"), mk::Id("prepareScroll"), Form> panel_;
    DesktopApp& app_;
    std::string input_, audio_root_, output_, models_, frontend_;
    bool manual_input_ = false;
    int device_ = 0, workers_ = 2;

    DataJob job_;

    void start();
    void cancel();
};

} // namespace voc::ui

}
