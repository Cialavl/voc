export module voc.gui.pages.system.logs.page;
import std;
import mkui;
import voc.workflows.app_log;
import voc.workflows.app_feedback;
import voc.gui.destinations;
export import voc.gui.components;

export extern "C++" {

namespace voc::ui {

namespace log_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;

inline auto headUI() {
    return row("logHead"_id).children(
        customWidget("logTitle"_id, [] { return SectionTitle{}; }),
        spacer("logGrow"_id),
        button("logAll"_id, "全部"),
        button("logWarn"_id, "警告+"),
        button("logError"_id, "错误"),
        button("logCopy"_id, "复制全部"),
        button("logClear"_id, "清空"),
        button("logAuto"_id, "自动滚动"));
}

struct LogViewer : mk::ChildRegion<"logBody"> {
    struct Viewport { std::size_t count{}; double last_time{}; bool following{}; } viewport;
    std::vector<std::size_t> rows;
    int level = -1, shown_level = -1, warnings = 0, errors = 0;
    bool follow = true;
    std::optional<std::uint64_t> revision;
    void sync(const AppLog& log);
};

inline auto layout() {
    return card("logCard"_id).child(column("logCol"_id).children(headUI(), widget<LogViewer>()));
}

} // namespace log_ui

struct LogPage {
    static constexpr int destination = screen::Log;
    PageStatus status();

    Mk::View<LogPage> ui;
    auto layout() { return log_ui::layout(); }
    void connect(AppLog& log, AppFeedback& feedback);
    void refresh();

private:
    AppLog* log_{};
};

} // namespace voc::ui
}
