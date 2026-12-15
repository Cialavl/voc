export module voc.gui.application;
import std;
import mkui;
import voc.gui.platform;
import voc.gui.desktop_state;
import voc.gui.main_window;
import voc.gui.annotation_window;

export namespace voc::ui {

class App {
public:
    int run();

private:
    DialogService files_;
    DesktopApp state_{files_};
    AnnotationEditor annotation_;
    std::optional<Mk::Window<MainWindow>> main_;

    void open_main_window();
    void apply_startup_options();
};

} // namespace voc::ui
