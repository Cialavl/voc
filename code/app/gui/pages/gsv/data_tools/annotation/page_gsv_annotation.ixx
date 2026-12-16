export module voc.gui.pages.gsv.data_tools.annotation.page_gsv_annotation;
import std;
import mkui;
import voc.gui.pages.gsv.gsv_i18n;
export import voc.gui.annotation_window;
export import voc.gui.components;
export import voc.gui.shared_page_layout_templates.form_with_results;

export extern "C++" {

namespace voc::ui {

namespace gsv_annotation_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;
using forms::formCard;

inline auto formUI() {
    return column("annotationForm"_id).children(
        customWidget("title"_id, [] { return SectionTitle{}; }),
        customWidget("input"_id, [] { return PathRow{}; }),
        customWidget("output"_id, [] { return PathRow{}; }),
        button("edit"_id, gsv_caption("打开校对窗口")),
        button("writeBack"_id, gsv_caption("打开校对窗口并写回原件")),
        textWrapped("status"_id),
        customWidget("saved"_id, [] { return PathRow{}; }));
}

inline auto layout() {
    return formCard("annotationCard"_id, "annotationScroll"_id, formUI());
}

} // namespace gsv_annotation_ui

class GsvAnnotationPanel {
public:
    GsvAnnotationPanel(voc::App& app, AnnotationEditor& editor, AnnotationDialog& prompt) : app_(app), editor_(editor), write_back_(prompt) {}
    Mk::View<GsvAnnotationPanel> ui;
    auto layout() { return gsv_annotation_ui::layout(); }
    void connect(DialogService& dialogs) {
        ready_ = ui.events().on<WorkspaceReady>([this, &dialogs](const auto&) { configure(dialogs); });
    }
    void open_review(const std::string& manifest);
    void poll(const std::string& asr_manifest);
    void poll_editor();
    AnnotationEditor& editor() { return editor_; }
    void draw(const Rect& rect, const std::string& asr_manifest);
    const std::string& saved_manifest() const { return saved_; }
    const std::string& input_manifest() const { return input_; }

private:
    void configure(DialogService& dialogs);
    Mk::EventSubscription ready_;
    voc::App& app_;
    std::string input_, output_, saved_, status_;
    bool manual_input_ = false;
    std::string editor_project_, editor_input_, editor_output_;
    AnnotationEditor& editor_;
    AnnotationDialog& write_back_;

    void open_editor(bool in_place);
};

} // namespace voc::ui

}
