export module voc.gui.annotation_window;
import std;
import mkui;
import voc.gui.annotation_session;
export import voc.gui.annotation_layout;

export namespace voc::ui {

struct CloseMainWindow {};
struct AnnotationWindow;
extern "C++" class MainWindow;

class AnnotationEditor {
public:
    AnnotationEditor();
    ~AnnotationEditor();
    AnnotationEditor(const AnnotationEditor&) = delete;
    AnnotationEditor& operator=(const AnnotationEditor&) = delete;
    void bind_main(Mk::Window<MainWindow>* parent) { parent_ = parent; }
    void open(std::string input, std::string output, bool in_place);
    bool busy() const { return static_cast<bool>(session_); }
    std::optional<std::string> poll();
    bool request_exit();
    void sync_scale();

    // 部署自检只操作本实例的窗口和隔离清单。
    std::uintptr_t preview_handle() const;
    float preview_font_size() const;
    bool exercise();
    void save_for_check();

private:
    AnnotationWindow* live() const;
    std::shared_ptr<annotation::Session> session_;
    Mk::Window<MainWindow>* parent_{};
    std::unique_ptr<Mk::Window<AnnotationWindow>> window_;
};

} // namespace voc::ui
