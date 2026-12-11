export module voc.gui.pages.gsv.data_tools.transcription.page_gsv_asr;
import std;
import mkui;
import voc.gui.desktop_state;
export import voc.gui.components;
export import voc.gui.shared_page_layout_templates.form_with_results;
export import voc.workflows.workshop.data_job;

export extern "C++" {

namespace voc::ui {

struct GsvAsrPanel {
    explicit GsvAsrPanel(DesktopApp& app);
    void draw(const Rect& rect);
    std::string last_manifest() const;

private:
    using BackendOptions = mk::HBox<mk::Id("asrBackends"), mk::Label<mk::Id("backendLabel")>,
        mk::Combo<mk::Id("backend")>, mk::Label<mk::Id("sizeLabel")>, mk::Combo<mk::Id("size")>,
        mk::Label<mk::Id("precisionLabel")>, mk::Combo<mk::Id("precision")>>;
    using Parameters = mk::HBox<mk::Id("asrParameters"),
        mk::Label<mk::Id("languageLabel")>, mk::Combo<mk::Id("language")>,
        mk::Label<mk::Id("deviceLabel")>, mk::Combo<mk::Id("device")>,
        mk::CheckBox<mk::Id("vadEnabled")>>;
    using Actions = mk::HBox<mk::Id("asrActions"), mk::Button<mk::Id("run")>, mk::Button<mk::Id("cancel")>>;
    using Form = mk::VBox<mk::Id("asrForm"), SectionTitle<mk::Id("title")>,
        PathRow<mk::Id("input")>, BackendOptions, PathRow<mk::Id("model")>, PathRow<mk::Id("ct2Model")>,
        PathRow<mk::Id("funasrModel")>, PathRow<mk::Id("output")>,
        Parameters, PathRow<mk::Id("vad")>, Actions, mk::ProgressBar<mk::Id("progress")>,
        mk::TextWrapped<mk::Id("status")>, PathRow<mk::Id("manifest")>>;
    ScrollableFormCard<mk::Id("asrCard"), mk::Id("asrScroll"), Form> panel_;
    DesktopApp& app_;
    std::string input_, model_, ct2_model_, funasr_models_, output_, vad_;
    std::vector<std::string> languages_;
    std::vector<const char*> language_labels_;
    std::vector<const char*> nano_language_labels_;
    int language_ = 0, device_ = 0;
    int nano_language_ = 0;
    int backend_ = 0, size_ = 5, precision_ = 0;
    bool use_vad_ = true;

    DataJob job_;

    void start();
    void cancel();
    std::string ct2_path() const;
};

} // namespace voc::ui

}
