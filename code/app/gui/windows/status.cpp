import std;
import mkui;
import voc.gui.components;
import voc.gui.platform;
import voc.gui.main_window;
import voc.gui.theme;
import voc.gui.destinations;
import voc.foundation.paths;
import voc.foundation.text;

namespace voc::ui {
using Mk::ui::operator""_id;

void Workbench::sync_status(float width) {
    PageStatus state;
    const int current_id = current_page();
    if (current_id == screen::ModuleResults) state = module_output().status();
    else catalog_ui::visit(window.find("book"_id), current_id, [&](auto& page) { state = page.status(); });
    if (state.text.empty()) state.text = prefs.feedback.status;
    if (state.busy) state.dot = rgba(pal().accent);
    auto& status = window["status"_id];
    status.spacing = mk::metrics::fontSize() * .82f;
    auto& task = status["task"_id];
    task.text = state.text;
    set_text_color(task, mk::toVec4(state.dot));
    auto& progress = status["progress"_id];
    mk::setVisible(progress, state.progress >= 0.f || state.busy);
    progress.value = std::max(0.f, state.progress);
    progress.overlay = state.progress < 0.f ? "处理中" : "";
    if (state.busy) window.requestFrame();
    const auto* voice = voices.voice();
    auto& current = status["voice"_id];
    mk::setVisible(current, voice && width > 61.f && workspace_for(sidebar_page()) == Workspace::LongCat);
    current.text = voice ? voice->name : "";
    mk::setSizeOverrides(current, {.fixedWEm = 10.f});
    auto& counts = status["totals"_id];
    counts.text = std::format("音色 {}   /   输出 {}", voices.library.voices.size(), state.outputs.value_or(history.results.size()));
    mk::setVisible(counts, width > 45.f);
    counts.textColor = mk::ColorSlot::TextDisabled;
}

} // namespace voc::ui
