#include "ui/pages.h"

#include "ui/widgets.h"

namespace voc::ui {
namespace {

AppHooks g_hooks;

} // namespace

AppHooks& hooks() { return g_hooks; }

} // namespace voc::ui
