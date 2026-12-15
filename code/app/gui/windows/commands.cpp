import std;
import mkui;
import voc.gui.desktop_state;
import voc.gui.components;
import voc.gui.platform;
import voc.gui.main_window;
import voc.gui.theme;
import voc.gui.destinations;
import voc.foundation.paths;
import voc.foundation.text;

namespace voc::ui {
void MainWindow::bind_actions(DesktopApp& owner) {
    auto& host = window.host();
    auto* app = &owner;
    // 全局快捷键：Ctrl+L 加载 / Ctrl+Enter 生成 / Ctrl+O 打开台词 / Ctrl+R 重扫
    //              Ctrl+1…4 切页 / F1 帮助 / Esc 取消
    host.addShortcut(mk::Key::L, [app] {
        if (app->page != screen::Studio) return;
        if (app->engine.loading()) app->cancel_run();
        else if (app->engine.ready()) app->reload_engine();
        else app->load_engine();
    }, true);
    host.addShortcut(mk::Key::Enter, [app] {
        if (app->page != screen::Studio) return;
        if (!app->run.active() && !app->engine.loading()) app->start_run();
    }, true);
    host.addShortcut(mk::Key::O, [app] {
        if (app->page != screen::Studio) return;
        app->files.pick_text_file([app](const std::string& path) { app->import_script(path); });
    }, true);
    host.addShortcut(mk::Key::R, [app] {
        app->rescan_library();
        app->rescan_results();
        app->toast("音色库与生成记录正在重新扫描");
    }, true);
    host.addShortcut(mk::Key::Digit1, [app] { longcat_tools[0].open(*app); }, true);
    host.addShortcut(mk::Key::Digit2, [app] { gsv_tools[0].open(*app); }, true);
    host.addShortcut(mk::Key::Digit3, [app] { rvc_tools[0].open(*app); }, true);
    host.addShortcut(mk::Key::Digit4, [app] { system_tools[1].open(*app); }, true);
    host.addShortcut(mk::Key::F1, [app] { app->show_help = true; });
    host.addShortcut(mk::Key::Escape, [app] { if (app->page == screen::Studio) app->cancel_run(); });

    owner.files.watch(host, [app](std::string error) {
        app->toast("文件对话框打开失败：" + error);
    });

    // 系统文件拖入：.txt 直接载入台词
    host.onFilesDropped([app](std::vector<std::string> files) {
        for (const auto& file : files) {
            if (voc::path_extension(file) == ".txt") {
                app->import_script(file);
                break;
            }
        }
    });
}

} // namespace voc::ui
