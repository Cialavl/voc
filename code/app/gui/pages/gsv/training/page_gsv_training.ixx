export module voc.gui.pages.gsv.training.page_gsv_training;
import std;
import mkui;
import voc.gui.desktop_state;
export import gsv;
export import voc.gui.components;
export import voc.gui.shared_page_layout_templates.form_with_results;

export extern "C++" {

namespace voc::ui {

struct GsvTrainingPanel {
    explicit GsvTrainingPanel(DesktopApp& app);
    void draw(const Rect& rect, const std::string& suggested_dataset);

private:
    using Mode = mk::HBox<mk::Id("trainMode"),
        mk::Label<mk::Id("kindLabel")>, mk::Combo<mk::Id("kind")>,
        mk::Label<mk::Id("versionLabel")>, mk::Combo<mk::Id("version")>,
        mk::Label<mk::Id("rankLabel")>, mk::Combo<mk::Id("rank")>>;
    using Device = mk::HBox<mk::Id("trainDevice"),
        mk::Label<mk::Id("deviceLabel")>, mk::Combo<mk::Id("device")>,
        mk::Label<mk::Id("ampLabel")>, mk::Combo<mk::Id("amp")>,
        mk::CheckBox<mk::Id("grad")>, mk::CheckBox<mk::Id("dpo")>>;
    using Schedule = mk::HBox<mk::Id("trainSchedule"),
        mk::Label<mk::Id("epochsLabel")>, mk::SliderInt<mk::Id("epochs")>,
        mk::Label<mk::Id("batchLabel")>, mk::SliderInt<mk::Id("batch")>,
        mk::Label<mk::Id("saveLabel")>, mk::SliderInt<mk::Id("save")>>;
    using Save = mk::HBox<mk::Id("trainSave"),
        mk::CheckBox<mk::Id("resume")>, mk::CheckBox<mk::Id("latest")>, mk::CheckBox<mk::Id("weights")>>;
    using Extra = mk::VBox<mk::Id("trainExtra"),
        PathRow<mk::Id("graphs")>, PathRow<mk::Id("frontend")>, PathRow<mk::Id("resumeFrom")>,
        mk::HBox<mk::Id("limitRow"), mk::Label<mk::Id("limitLabel")>, mk::SliderInt<mk::Id("limit")>>>;
    using Actions = mk::HBox<mk::Id("trainActions"),
        mk::Button<mk::Id("run")>, mk::Button<mk::Id("cancel")>, mk::Button<mk::Id("report")>>;
    using Form = mk::VBox<mk::Id("trainingForm"),
        Mode, PathRow<mk::Id("dataset")>, PathRow<mk::Id("base")>, PathRow<mk::Id("output")>,
        Schedule, Device, Save, Actions, mk::ProgressBar<mk::Id("progress")>, mk::TextWrapped<mk::Id("status")>,
        PathRow<mk::Id("checkpoint")>, PathRow<mk::Id("weights")>,
        mk::Collapsing<mk::Id("trainAdvanced"), Extra>>;
    ScrollableFormCard<mk::Id("trainingCard"), mk::Id("trainingScroll"), Form> panel_;
    DesktopApp& app_;

    struct Parameters {
        int epochs, batch, save_every;
        int max_steps = 0;
        bool resume = true, keep_latest = true, save_weights = true;
        std::string resume_from;
    };
    std::array<Parameters, 3> params_{{{15, 2, 5}, {2, 1, 1}, {2, 1, 1}}};
    std::string dataset_, graphs_, frontend_, output_;
    std::array<std::string, 2> bases_;
    bool manual_dataset_ = false, grad_checkpointing_ = false;
    bool dpo_ = false;
    bool gpu_train_available_ = false;
    int kind_ = 0, version_ = 0, rank_ = 1, device_ = 0, amp_ = 0;

    void start();
    void cancel();
};

} // namespace voc::ui

}
