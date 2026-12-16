export module voc.gui.testing;
import std;
import mkui;
import voc.workflows;
import voc.gui.main_window;

export namespace voc::ui {
bool run_gui_checks(Mk::WindowRef<Workbench> main, voc::App& app, const std::string& directory);
}
