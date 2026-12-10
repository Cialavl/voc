#include "app/gui/components/pages.h"

#include "app/gui/components/widgets.h"

namespace voc::ui {
namespace {

AppHooks g_hooks;

} // namespace

AppHooks& hooks() { return g_hooks; }

} // namespace voc::ui
