export module voc.gui.testing;
import std;
import mkui;
import voc.gui.desktop_state;
import voc.gui.main_window;

export namespace voc::ui {
bool run_gui_checks(Mk::WindowRef<MainWindow> main, DesktopApp& app, const std::string& directory);
}
