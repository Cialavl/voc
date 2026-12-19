module voc.gui.platform;
import std;
import mkui;

extern "C++" {
namespace voc::ui {
void DialogService::watch(Mk::WindowCore& window, std::function<void(std::string)> failed) {
    window.watchFileDialog(dialog_, [this, failed = std::move(failed)](Dialog::Result result) {
        auto selected = std::exchange(selected_, {});
        if (result.status == Dialog::Status::Failed) failed(std::move(result.error));
        else if (result.status == Dialog::Status::Selected && selected) selected(std::move(result));
    });
}
} // namespace voc::ui

} // extern "C++"