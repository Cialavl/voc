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

inline auto layout() {
    return card("logCard"_id).child(column("logCol"_id).children(headUI(), childRegion("logBody"_id)));
}

} // namespace log_ui

struct LogPage {
    Mk::EventSubscription active_;
    static constexpr int destination = screen::Log;

    Mk::View<LogPage> ui;
    auto layout() { return log_ui::layout(); }
    void connect(AppLog& log, AppFeedback& feedback);
    void refresh();

private:
    AppLog* log_{};
    int level_ = -1;
    bool follow_ = true;
};

} // namespace voc::ui
}
