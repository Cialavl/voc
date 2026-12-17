export module voc.gui.main_window;
import std;
import mkui;
import voc.gui.startup_hooks;
import voc.gui.annotation_window;
export import voc.gui.main_layout;

export extern "C++" {
namespace voc::ui {

// 只传页号，跨线程消息不借用控件或业务对象。
struct TaskCompleted {
    int page = screen::Count; // 共用服务的完成消息
};

class Workbench {
public:
    static constexpr auto title = "声匠 · 音频工作台";
    // 框架在装配根布局后向该成员注入视图，必须对 Mk::Window<Workbench> 可访问。
    Mk::View<Workbench> window;

    // MKUI 在最终地址构造主窗。所有连接都借用本实例中先于布局创建的成员。
    WorkspaceSettings prefs;
    PreviewPlayer player{prefs};
    VoiceCatalog voices{prefs, player};
    OutputHistory history{prefs, player};
    DialogService files;
    WindowAppearance appearance;
    AnnotationEditor annotation;
    StartupHooks startup;
    ~Workbench();
    bool catalog_ready() const {
        return prefs.ready() && !voices.initial_voices_loading() && !history.initial_results_loading()
            && !prefs.model_catalog_scanning();
    }
    auto layout() { return main_ui::layout(*this); }
    void init();
    void attach(Mk::Window<Workbench>& owner);
    void onMessage(TaskCompleted);
    void onMessage(CloseMainWindow) { window.close(); }
    bool ready() const { return ready_; }
    template<class T> T& panel() {
        return catalog_ui::get<T>(window.find("book"_id));
    }
    ResultsPage& module_output();
    int sidebar_page() const;
    int current_page() const;
    void select_page(int page);
    void open(const Destination& destination);
    bool selected(const Destination& destination);
    void show_help();

private:
    int output_origin_ = -1;
    bool ready_ = false;
    std::array<int, screen::Count> order_{};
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
    const Destination* related_ = nullptr;
    const std::deque<LogLine>* events_ = nullptr;
    std::string last_event_;
    bool configure_failed_ = false;
    std::string startup_error_;
    bool closing_ = false;

    void refresh();
    void workspace_ready();
    void bind_navigation();
    void sync_navigation(float width, float height);
    void sync_status(float width, PageStatus state);
    void bind_actions();
};

} // namespace voc::ui
}
