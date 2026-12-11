module voc.gui.application;
import std;
import mkui;
import voc.gui.components;

extern "C++" {
namespace voc::ui {
namespace {

AppHooks g_hooks;

} // namespace

AppHooks& hooks() { return g_hooks; }

} // namespace voc::ui
} // extern "C++"
