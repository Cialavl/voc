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
void Workbench::bind_actions() {
    auto& host = window.host();
    auto& studio = panel<StudioPage>().synthesis;
    // 全局快捷键：Ctrl+L 加载 / Ctrl+Enter 生成 / Ctrl+O 打开台词 / Ctrl+R 重扫
    //              Ctrl+1…4 切页 / F1 帮助 / Esc 取消
    host.addShortcut(mk::Key::L, [this, &studio] {
        if (current_page() != screen::Studio) return;
        if (studio.engine.loading()) studio.cancel_run();
        else if (studio.engine.ready()) studio.reload_engine();
        else studio.load_engine();
    }, true);
    host.addShortcut(mk::Key::Enter, [this, &studio] {
        if (current_page() != screen::Studio) return;
        if (!studio.run.active() && !studio.engine.loading()) panel<StudioPage>().generate();
    }, true);
    host.addShortcut(mk::Key::O, [this] {
        if (current_page() != screen::Studio) return;
        files.pick_text_file([this](const std::string& path) { panel<StudioPage>().open_script(path); });
    }, true);
    host.addShortcut(mk::Key::R, [this] {
        voices.rescan_library();
        history.rescan_results();
        prefs.feedback.toast("音色库与生成记录正在重新扫描");
    }, true);
    host.addShortcut(mk::Key::Digit1, [this] { open(longcat_tools[0]); }, true);
    host.addShortcut(mk::Key::Digit2, [this] { open(gsv_tools[0]); }, true);
    host.addShortcut(mk::Key::Digit3, [this] { open(rvc_tools[0]); }, true);
    host.addShortcut(mk::Key::Digit4, [this] { open(system_tools[1]); }, true);
    host.addShortcut(mk::Key::F1, [this] { show_help(); });
    host.addShortcut(mk::Key::Escape, [this, &studio] { if (current_page() == screen::Studio) studio.cancel_run(); });

    files.watch(host, [this](std::string error) {
        prefs.feedback.toast("文件对话框打开失败：" + error);
    });

    // 系统文件拖入：.txt 直接载入台词
    host.onFilesDropped([this](std::vector<std::string> files) {
        for (const auto& file : files) {
            if (voc::path_extension(file) == ".txt") {
                panel<StudioPage>().open_script(file);
                break;
            }
        }
    });
}

} // namespace voc::ui
