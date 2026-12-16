module;
#include <windows.h>

module voc.gui.testing;
import std;
import mkui;
import voc.gui.desktop_state;
import voc.gui.main_window;
import voc.gui.destinations;
import voc.gui.annotation_window;
import voc.gui.theme;
import voc.gui.window_capture;
import voc.foundation.paths;

namespace voc::ui {
using Mk::ui::operator""_id;
namespace {

// 一帧推进一个步骤。让 MKUI 主循环处理 SDL 事件、后台投递和 Vulkan 交换链。
class GuiChecks {
    using Clock = std::chrono::steady_clock;
    using Step = std::move_only_function<bool()>;
    std::deque<Step> steps_;
    Mk::WindowRef<MainWindow> main_;
    const std::string& directory_;
    WindowCapture capture_;
    bool finished_ = false;

public:
    GuiChecks(Mk::WindowRef<MainWindow> main, const std::string& directory)
        : main_(main), directory_(directory) {}

    void action(std::move_only_function<void()> fn) {
        steps_.emplace_back([fn = std::move(fn)]() mutable {
            fn();
            return true;
        });
    }

    void until(const char* name, int seconds, Step ready) {
        steps_.emplace_back([this, name, seconds, ready = std::move(ready), deadline = Clock::time_point{}]() mutable {
            if (deadline == Clock::time_point{}) deadline = Clock::now() + std::chrono::seconds(seconds);
            if (ready()) return true;
            if (Clock::now() >= deadline) {
                std::cerr << "[voc] GUI check timed out: " << name << '\n';
                main_.close();
            }
            return false;
        });
    }

    void shot(const std::string& name, std::function<std::uintptr_t()> target = {}) {
        // 等待切页、换肤和异步呈现，避免在设置界面的同一帧截取上一页。
        steps_.emplace_back([this, target = std::move(target), path = voc::path_join(directory_, name + ".bmp"), frames = 0]() mutable {
            if (++frames < 6) return false;
            const auto status = capture_.save(target ? target() : main_.getWindow()->nativeWindowHandle(), voc::to_path(path));
            if (status == CaptureStatus::saved) return true;
            if (status == CaptureStatus::failed || frames >= 90) {
                std::cerr << "[voc] GUI screenshot failed: " << path << '\n';
                main_.close();
            }
            return false;
        });
    }

    bool run() {
        auto* w = main_.getWindow();
        if (!w) return false;
        w->setContinuousRendering(true);
        w->setFrameLimit(30.0f);
        w->onFrame([this] {
            if (!main_) return;
            if (steps_.empty()) {
                finished_ = true;
                main_.close();
            } else if (steps_.front()()) {
                steps_.pop_front();
            }
        });
        main_.show();
        Mk::engine().run();
        return finished_;
    }
};

} // namespace

bool run_gui_checks(Mk::WindowRef<MainWindow> main, DesktopApp& app, const std::string& directory) {
    if (directory.empty() || !voc::ensure_directory(directory)) {
        std::cerr << "[voc] cannot create GUI screenshot directory\n";
        main.close();
        Mk::engine().run();
        return false;
    }

    GuiChecks checks(main, directory);
    bool passed = true;
    checks.until("catalog", 20, [&] {
        auto* window = main.get();
        return app.catalog_ready() && window && window->ready();
    });
    const float original_scale = app.cfg.font_scale;
    const float base_font = kDesignFontSize * original_scale * Mk::wg2::dpiScale();
    const float probe_scale = original_scale <= 1.2f ? original_scale * 1.25f : original_scale * 0.8f;
    checks.action([&, base_font] {
        // 窗口夹具覆盖 1240×850、1760×1040 和 800×720；尺寸只影响可用排版空间，
        // 字号必须保持为“设计字号 × 设置页界面缩放 × 当前 DPI”，不能随窗口宽高变化。
        const float actual = main.getWindow()->fontSize();
        if (std::abs(actual - base_font) > 0.05f) {
            std::cerr << "[voc] UI scale follows window size: expected font " << base_font << " px, got " << actual << " px\n";
            passed = false;
        }
    });
    // 关闭窗口尺寸自适应后，设置页的“界面缩放”仍须显式触发整体缩放并在重置后恢复。
    checks.action([&] { app.cfg.font_scale = probe_scale; });
    checks.until("manual UI scale", 5, [&, probe_font = base_font * probe_scale / original_scale] {
        const float actual = main.getWindow()->fontSize();
        if (std::abs(actual - probe_font) <= 0.05f) return true;
        return false;
    });
    checks.action([&] { app.cfg.font_scale = original_scale; });
    checks.until("manual UI scale reset", 5, [&, base_font] {
        return std::abs(main.getWindow()->fontSize() - base_font) <= 0.05f;
    });
    if (const char* manifest = std::getenv("VOC_GUI_ANNOTATION_LIST")) {
        checks.action([&, list = std::string(manifest)] {
            main.get()->pages().gsv.annotation_panel.open_review(list);
            app.page = 8;
        });
        checks.action([&] { app.page = 0; });
        auto target = [&] { return main.get()->pages().gsv.annotation_panel.editor().preview_handle(); };
        checks.until("annotation preview", 15, [target] { return target() != 0; });
        checks.shot("annotation", target);
        if (std::getenv("VOC_GUI_ANNOTATION_EDITS")) {
            checks.until("annotation edits and close guard", 30, [&] {
                return main.get()->pages().gsv.annotation_panel.editor().exercise();
            });
            checks.shot("annotation-confirm", target);
        }
        checks.action([&] { main.get()->pages().gsv.annotation_panel.editor().save_for_check(); });
        checks.until("annotation save", 10, [&] {
            auto* screen = main.get();
            if (!screen || !main.getWindow()) return false;
            auto& panel = screen->pages().gsv.annotation_panel;
            panel.poll({});
            return voc::path_exists(panel.saved_manifest()) && !panel.editor().busy();
        });
    }
    if (std::getenv("VOC_GSV_AUTORUN")) {
        checks.until("GSV", 150, [&] { return app.gsv.done || app.gsv.failed; });
        checks.action([&] { passed = passed && app.gsv.done; });
    }
    if (std::getenv("VOC_RVC_AUTORUN")) {
        checks.until("RVC", 120, [&] { return app.rvc.done || app.rvc.failed; });
        checks.action([&] { passed = passed && app.rvc.done; });
    }
    if (std::getenv("VOC_REALTIME_AUTORUN")) {
        checks.until("realtime", 60, [&] { return app.realtime.ready || app.realtime.failed; });
        checks.action([&] { passed = passed && app.realtime.ready; });
    }
    const auto open_editor = [&] { app.page = 10; };
    if (std::getenv("VOC_SLICE_WORKBENCH_CHECK")) {
        checks.action(open_editor);
        const bool analyze = std::getenv("VOC_SLICE_WORKBENCH_AUTORUN") != nullptr;
        const auto ready = [&, analyze] {
            const auto& editor = main.get()->pages().editor;
            return editor.can_edit && editor.project.valid() && !editor.project.cuts.empty() &&
                (!analyze || (editor.autorun_started && !editor.was_analyzing));
        };
        checks.until("slice editor", analyze ? 600 : 30, [&, analyze, ready] {
            const auto& editor = main.get()->pages().editor;
            return ready() || !editor.last_error.empty() ||
                (analyze && editor.autorun_started && editor.can_edit && !editor.was_analyzing &&
                 !editor.audio_loading && !editor.preprocess_running && !editor.asr_running);
        });
        checks.action([&, ready] {
            auto& editor = main.get()->pages().editor;
            if (!ready() || !editor.check_timeline(directory)) {
                std::cerr << "[voc] slice timeline checks failed: " << editor.last_error << '\n';
                main.close();
                return;
            }
            editor["swSheet"_id]["swControls"_id]["swReview"_id]["adjust"_id].onClick();
        });
        checks.shot("slice-adjust");
        checks.action([&] { main.get()->pages().editor["swSheet"_id]["swControls"_id]["swEdit"_id]["discard"_id].onClick(); });
    }
    if (std::getenv("VOC_SLICE_WORKBENCH_EXPORT_DIR")) {
        checks.action(open_editor);
        checks.until("slice export", 20, [&] { return main.get()->pages().editor.export_test_done; });
    }
    int workspace_output = -1;
    const auto content = [&]() -> auto& { return main.get()->window["body"_id]["content"_id]; };
    for (int page = 0; page < screen::Count; ++page) {
        checks.action([&, page] { app.page = page; });
        if (page == 2 && std::getenv("VOC_GUI_SELECT_RESULT")) {
            checks.until("output preview", 10, [&] {
                return app.result() && app.clip_path == app.selected_result && app.clip.valid();
            });
        }
        checks.shot("page" + std::to_string(page));
        if (page == screen::Results)
            checks.action([&] { workspace_output = content()["book"_id].current.get(); });
    }
    checks.action([&] { output_tools[2].open(app); });
    checks.shot("output-gsv");
    checks.action([&] {
        if (!output_tools[2].selected(app)) passed = false;
        output_tools[0].open(app);
    });
    for (int tab = 1; tab <= 4; ++tab) {
        checks.action([&, tab] {
            system_tools[1].open(app);
            main.get()->pages().settings["setTabs"_id].select(tab);
        });
        checks.shot("settings-" + std::to_string(tab));
    }
    checks.action([&] { main.get()->pages().settings["setTabs"_id].select(0); });
    // 使用工作台的真实导航目标，覆盖共享同一个页面编号的工具。
    for (int index : {2, 3, 5}) {
        checks.action([&, index] { rvc_tools[index].open(app); });
        checks.shot("rvc-" + std::to_string(rvc_tools[index].view));
    }
    // 使用真实 Combo 的绑定值，检查跨页面导航以及筛选条件。
    checks.action([&] {
        auto& tools = main.get()->window["toolbar"_id]["tools"_id];
        if (tools.count.get() != std::ssize(rvc_tools) || !tools.current.get() ||
            *tools.current.get() != 5) {
            std::cerr << "[voc] unexpected RVC toolbar selection\n";
            passed = false;
            return;
        }
        *tools.current.get() = 6;
    });
    // 模块输出不占用目录项。分别从下拉框、页面链接和顶部按钮进入。
    const auto check_output = [&](Destination route, int source, std::string_view leaf, int tool, int count) {
        checks.action([&, route, source, leaf, tool, count] {
            auto& book = content()["book"_id];
            auto& output = content()["moduleOutput"_id];
            auto& tools = main.get()->window["toolbar"_id]["tools"_id];
            const auto& title = output.root["resListCard"_id]["resListCol"_id]["resListHead"_id]["resListTitle"_id];
            const bool bad_route = !route.selected(app) || app.sidebar_page() != source ||
                book.pageCount() != screen::Count || book.currentTitle() != leaf ||
                book.nav().selected.get() != book.current.get() || !tools.current.get() || *tools.current.get() != tool ||
                tools.count.get() != tool + 1 || !output.current;
            const bool bad_list = std::getenv("VOC_GUI_OUTPUT_FIXTURE") &&
                (!app.result() || app.result()->module != route.filter ||
                 !title.subtitle.starts_with(std::to_string(count) + " 个文件") ||
                 !main.get()->window["status"_id]["totals"_id].text.get().ends_with("输出 " + std::to_string(count)));
            if (bad_route || bad_list) {
                std::cerr << "[voc] module output failed: " << route.filter << " / " << book.currentTitle()
                          << " / " << title.subtitle << '\n';
                passed = false;
            }
        });
    };
    checks.shot("module-rvc");
    check_output(rvc_output, screen::Conversion, "变声工具", 6, 1);
    checks.action([&] { rvc_tools[1].open(app); });
    checks.action([&] { main.get()->window["toolbar"_id]["seventh"_id].onClick(); });
    checks.until("RVC realtime output", 5, [&] {
        return rvc_output.selected(app) && app.sidebar_page() == screen::Realtime &&
               std::string_view(content()["book"_id].currentTitle()) == "实时变声";
    });
    checks.action([&] { longcat_tools[0].open(app); });
    checks.action([&] {
        main.get()->pages().studio["studioLeft"_id]["recentCard"_id]["recentCol"_id]
            ["recentHead"_id]["allResults"_id].onClick();
    });
    checks.shot("module-longcat");
    check_output(longcat_output, screen::Studio, "声音克隆", 4, 21);
    std::string remembered;
    if (std::getenv("VOC_GUI_OUTPUT_FIXTURE")) {
        checks.action([&] {
            auto& output = content()["moduleOutput"_id];
            const auto clip = std::ranges::find(app.results, "clip-7.wav", &ResultItem::name);
            if (!output.current || clip == app.results.end()) {
                passed = false;
                return;
            }
            remembered = clip->path;
            app.select_result(remembered);
            output.current->list.scroll = 64.f;
        });
    }
    checks.action([&] { gsv_tools[0].open(app); });
    checks.action([&] { main.get()->window["toolbar"_id]["fourth"_id].onClick(); });
    checks.shot("module-gsv");
    check_output(gsv_output, screen::Gsv, "语音工作台", 3, 1);
    checks.action([&] { longcat_tools[1].open(app); });
    checks.action([&] { main.get()->window["toolbar"_id]["fifth"_id].onClick(); });
    checks.until("LongCat output restoration", 5, [&] {
        auto* state = content()["moduleOutput"_id].current;
        return longcat_output.selected(app) && app.sidebar_page() == screen::Library &&
               (remembered.empty() || (state && state->list.scroll == 64.f && app.selected_result == remembered));
    });
    checks.action([&] { content()["book"_id].select(workspace_output); });
    checks.until("workspace output from sidebar", 5, [&] {
        return output_tools[0].selected(app) && content()["book"_id].current.get() == workspace_output;
    });
    for (int tool = 0; tool <= static_cast<int>(GsvPage::DataTool::Prepare); ++tool) {
        checks.action([&, tool] {
            gsv_tools[1].open(app);
            main.get()->pages().gsv.data_tool = static_cast<GsvPage::DataTool>(tool);
        });
        checks.shot("gsv-data-" + std::to_string(tool));
    }
    checks.action([&] { gsv_tools[2].open(app); });
    checks.shot("gsv-training");
    checks.action([&] { app.page = 0; main.get()->pages().studio.compact_view = 1; });
    checks.shot("page0-controls");
    // 部署样例故意只建空的龙猫模型目录。缺文件时应能直接进入对应的设置页。
    if (std::getenv("VOC_GUI_SELECT_RESULT")) {
        checks.action([&] {
            auto& studio = main.get()->pages().studio;
            auto& load = studio["studioRight"_id]["runCard"_id]["runCol"_id]["modelRow"_id]["modelLoad"_id];
            if (load.label.get() != "模型设置") {
                std::cerr << "[voc] missing model action unavailable\n";
                passed = false;
                return;
            }
            load.onClick();
        });
        checks.action([&] {
            auto& tabs = main.get()->pages().settings["setTabs"_id];
            if (app.page != screen::Settings || tabs.active.get() != 1) {
                std::cerr << "[voc] model settings route failed\n";
                passed = false;
            }
            tabs.select(0);
            longcat_tools[0].open(app);
        });
    }
    checks.action([&] {
        main.get()->pages().studio["studioRight"_id]["studioControls"_id].select(1);
    });
    checks.shot("studio-output");
    checks.action([&] {
        main.get()->pages().studio["studioRight"_id]["studioControls"_id].select(0);
        main.get()->pages().studio.compact_view = 0;
        app.cfg.light_theme = true;
    });
    checks.shot("page0-light");
    checks.action([&] { app.page = 4; });
    checks.shot("page4-light");
    checks.action([&] {
        app.cfg.light_theme = false;
        app.page = 0;
        app.show_help = true;
    });
    checks.shot("help");
    return checks.run() && passed;
}

} // namespace voc::ui
