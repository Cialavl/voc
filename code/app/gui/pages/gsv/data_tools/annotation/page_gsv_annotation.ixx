export module voc.gui.pages.gsv.data_tools.annotation.page_gsv_annotation;
import std;
import mkui;
import voc.gui.desktop_state;
import voc.tasks.tasks;
export import voc.gui.components;
export import voc.gui.shared_page_layout_templates.form_with_results;

export extern "C++" {

namespace voc::ui {

class GsvAnnotationPanel {
public:
    explicit GsvAnnotationPanel(DesktopApp& app);
    void open_review(const std::string& manifest);
    void poll(const std::string& asr_manifest);
    void draw(const Rect& rect, const std::string& asr_manifest);
    const std::string& saved_manifest() const { return saved_; }
    const std::string& input_manifest() const { return input_; }

private:
    using Form = mk::VBox<mk::Id("annotationForm"), SectionTitle<mk::Id("title")>,
        PathRow<mk::Id("input")>, PathRow<mk::Id("output")>,
        mk::Button<mk::Id("edit")>, mk::Button<mk::Id("writeBack")>,
        mk::TextWrapped<mk::Id("status")>, PathRow<mk::Id("saved")>>;
    ScrollableFormCard<mk::Id("annotationCard"), mk::Id("annotationScroll"), Form> panel_;
    DesktopApp& app_;
    std::string input_, output_, saved_, status_;
    bool manual_input_ = false, editing_ = false;
    std::string editor_project_, editor_input_, editor_output_;
    tasks::Latest<std::string> editor_;

    void open_editor(bool in_place);
};

} // namespace voc::ui

}
