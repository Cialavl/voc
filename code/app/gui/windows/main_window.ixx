export module voc.gui.main_window;
import std;
import mkui;
import voc.gui.startup_hooks;
import voc.gui.page_models;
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

    // MKUI 在最终地址构造主窗。所有连接都借用本实例中先于布局创建的成员。
    voc::App workflows;
    DialogService files;
    AnnotationEditor annotation;
    StudioModel studio{workflows, files};
    LibraryModel library{workflows};
    SliceModel slices{workflows, files};
    FactoryModel factory{workflows, files};
    SynthesisModel synthesis{workflows, files};
    GsvTrainingModel gsv_training{workflows, files};
    ConversionModel conversion{workflows, files};
    RealtimeModel realtime{workflows, files};
    TrainingModel training{workflows, files};
    ResultsModel results{workflows};
    SettingsModel settings{workflows, files};

    MainWindow();
    ~MainWindow();
    AppLog& log() { return workflows; }
    AppFeedback& feedback() { return workflows; }
    auto layout() { return main_ui::layout(*this); }
    void init();
    void attach(Mk::Window<MainWindow>& owner);
    void onMessage(RvcTrainingFinished);
    void onMessage(CloseMainWindow) { window.close(); }
    bool ready() const { return pages_.has_value(); }
    Pages& pages() { return pages_.value(); }
    ResultsPage& module_output();
    int sidebar_page() const;
    int current_page() const;
    void select_page(int page);
    void open(const Destination& destination);
    bool selected(const Destination& destination);
    void show_help();

private:
    StartupHooks hooks_;
    int output_origin_ = -1;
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
    bool configure_failed_ = false;
    std::string startup_error_;
    bool closing_ = false;

    void refresh();
    void configure_pages();
    void bind_navigation();
    void sync_navigation(float width, float height);
    void sync_status(float width);
    void bind_actions();
};

} // namespace voc::ui
}
