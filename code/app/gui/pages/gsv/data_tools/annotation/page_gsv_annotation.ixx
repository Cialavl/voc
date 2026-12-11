export module voc.gui.pages.gsv.data_tools.annotation.page_gsv_annotation;
import std;
import mkui;
import voc.gui.desktop_state;
export import voc.gui.components;
export import voc.gui.shared_page_layout_templates.form_with_results;

export extern "C++" {

namespace voc::ui {

class GsvAnnotationPanel {
public:
    explicit GsvAnnotationPanel(DesktopApp& app);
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
    bool manual_input_ = false;

    void open_editor(bool in_place);
};

} // namespace voc::ui

}
