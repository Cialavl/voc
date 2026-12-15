export module voc.gui.main_layout;
import std;
import mkui;
export import voc.gui.page_catalog;

export extern "C++" {
namespace voc::ui {
using Mk::ui::operator""_id;
class MainWindow;

namespace main_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;

inline auto toolbarUI() {
    return row("toolbar"_id).margin(0).spacing(6).children(
        button("menu"_id, "目录"), combo("tools"_id),
        button("first"_id, ""), button("second"_id, ""), button("third"_id, ""),
        button("fourth"_id, ""), button("fifth"_id, ""), button("sixth"_id, ""), button("seventh"_id, ""),
        spacer("fill"_id), button("theme"_id, "浅色"), button("help"_id, "快捷键"));
}

inline auto monitorUI() {
    return column("monitor"_id).margin(0).children(
        card("summary"_id).child(column("facts"_id).margin(0).children(
            label("heading"_id, ""), ellipsisLabel("state"_id),
            customWidget("one"_id, [] { return InfoRow{}; }), customWidget("two"_id, [] { return InfoRow{}; }), customWidget("three"_id, [] { return InfoRow{}; }),
            button("related"_id, ""))),
        card("recent"_id).child(column("events"_id).margin(0).children(
            row("head"_id).margin(0).children(label("heading"_id, "任务日志"),
                spacer("grow"_id), button("log"_id, "主日志")),
            virtualList("lines"_id))));
}

inline auto statusUI() {
    return row("status"_id).margin(0).children(
        ellipsisLabel("task"_id), progressBar("progress"_id),
        ellipsisLabel("voice"_id), label("totals"_id, ""));
}

inline auto shortcutsUI() {
    return column("helpBody"_id).margin(0).children(
        label("heading"_id, "工作台快捷键"),
        label("pages"_id, "Ctrl + 1 / 2 / 3 / 4     龙猫、GSV、RVC、设置"),
        label("load"_id, "Ctrl + L       加载或重载模型"),
        label("open"_id, "Ctrl + O       打开台词文件"),
        label("start"_id, "Ctrl + Enter   开始生成"),
        label("stop"_id, "Esc              取消生成或模型加载"),
        label("refresh"_id, "Ctrl + R       刷新音色库和输出"),
        label("help"_id, "F1                查看快捷键"),
        button("close"_id, "关闭"));
}

struct ShortcutSheet {
    mk::ChromeSlot chromeSlot{};
    decltype(Mk::ui::part(shortcutsUI())) root{shortcutsUI()};

    mk::Size hint(const mk::Size& space) const { return space; }
    mk::Policy policy() const { return {}; }
    decltype(auto) operator[](auto key) & { return root[key]; }
    void draw(const Rect&);
};

inline auto helpUI() {
    return popupModal("help"_id, customWidget("shortcuts"_id, [] { return ShortcutSheet{}; }));
}

struct Notices {
    mk::ChromeSlot chromeSlot{};
    decltype(part(helpUI())) help{helpUI()};
    mk::ToastHost toasts;
    void visitChildren(auto visit) { visit(help); visit(toasts); }
    DesktopApp* app{};
    mk::Size hint(const mk::Size&) const { return {}; }
    mk::Policy policy() const { return {}; }
    void draw(const Rect& r);
};

inline auto layout() {
    return column("root"_id).margin(0).children(
        toolbarUI(),
        overlay("body"_id).margin(0).children(
            row("content"_id).margin(0).children(catalog_ui::layout(),
                customWidget("moduleOutput"_id, catalog_ui::makePanel<ResultsPage>), monitorUI()),
            customWidget("notices"_id, [] { return Notices{}; })),
        statusUI());
}
using View = Mk::View<MainWindow>;

Pages bind(View& window, DesktopApp& app, AnnotationEditor& annotation,
           std::array<int, screen::Count>& indices);

} // namespace main_ui
} // namespace voc::ui
}
