export module voc.gui.main_window;
import std;
import mkui;
import voc.gui.desktop_state;
import voc.gui.annotation_window;
export import voc.gui.main_layout;

export extern "C++" {
namespace voc::ui {

struct RvcTrainingFinished {};

class MainWindow {
public:
    static constexpr auto title = "声匠 · 音频工作台";
    // 框架在装配根布局后向该成员注入视图，必须对 Mk::Window<MainWindow> 可访问。
    Mk::View<MainWindow> window;

    MainWindow(DesktopApp& app, AnnotationEditor& annotation);
    auto layout() { return main_ui::layout(); }
    void init();
    void onMessage(RvcTrainingFinished);
    void onMessage(CloseMainWindow) { window.close(); }
    bool ready() const { return pages_.has_value(); }
    Pages& pages() { return pages_.value(); }

private:
    DesktopApp* app_{};
    AnnotationEditor* annotation_{};
    std::optional<Pages> pages_;
    std::array<int, screen::Count> indices_{};
    std::string layout_path_;
    int routed_ = -1;
    std::string title_;
    float layout_font_size_ = 0.f;
    float font_scale_ = 0.f;
    std::optional<bool> menu_choice_;
    bool menu_open_ = true;
    std::array<const char*, 7> tool_labels_{};
    int tool_index_ = -1;
    int synced_tool_ = -1;
    const std::deque<LogLine>* events_ = nullptr;
    std::string last_event_;
    bool bind_failed_ = false;
    std::string startup_error_;
    bool closing_ = false;

    void refresh();
    void bind_pages_once(DesktopApp& app);
    void bind_navigation(DesktopApp& app);
    void sync_navigation(DesktopApp& app, float width, float height);
    void sync_status(DesktopApp& app, float width);
    void bind_actions(DesktopApp& app);
};

} // namespace voc::ui
}
