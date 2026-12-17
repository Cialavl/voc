export module voc.gui.pages.gsv.data_tools.dataset.page_gsv_prepare;
import std;
export import voc.workflows.workspace;
import mkui;
import voc.gui.pages.gsv.gsv_i18n;
export import voc.gui.components;
export import voc.workflows.workshop.data_job;

export extern "C++" {

namespace voc::ui {

namespace gsv_prepare_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;

inline auto parametersUI() {
    return row("prepareParameters"_id).children(
        label("deviceLabel"_id, gsv_caption("设备")),
        combo("device"_id),
        label("workersLabel"_id, gsv_caption("并行线程")),
        sliderInt("workers"_id));
}

inline auto experimentUI() {
    return row("experiment"_id).children(label("label"_id, gsv_caption("实验名称", "*实验/模型名")), inputTextString("name"_id));
}

inline auto actionsUI() {
    return row("prepareActions"_id).children(button("run"_id, gsv_caption("开始准备")), button("cancel"_id, gsv_caption("取消")));
}

inline auto formUI() {
    return column("prepareForm"_id).children(
        customWidget("title"_id, [] { return SectionTitle{}; }),
        customWidget("input"_id, [] { return LocalPath{}; }),
        customWidget("audioRoot"_id, [] { return LocalPath{}; }),
        customWidget("output"_id, [] { return LocalPath{}; }),
        experimentUI(),
        customWidget("models"_id, [] { return LocalPath{}; }),
        customWidget("frontend"_id, [] { return LocalPath{}; }),
        parametersUI(),
        inputTextString("shards"_id),
        actionsUI(),
        progressBar("progress"_id),
        textWrapped("status"_id),
        field_ui::pathUI("dataset"_id));
}

inline auto layout() {
    return card("prepareCard"_id).child(scroll("prepareScroll"_id, formUI()));
}

} // namespace gsv_prepare_ui

struct GsvPreparePanel {
    explicit GsvPreparePanel(voc::WorkspaceSettings& app) : prefs_(app) {}
    Mk::View<GsvPreparePanel> ui;
    auto layout() { return gsv_prepare_ui::layout(); }
    void connect(DialogService& dialogs);
    void refresh(const Rect& rect);
    const std::string& latest_dataset() const;
    void notify(const auto& signal) { job_->notify(signal); }
    void collect();

private:
    voc::WorkspaceSettings& prefs_;
    int device_ = 0, workers_ = 2;

    std::unique_ptr<DataJob> job_ = std::make_unique<DataJob>();

    void start();
    void cancel();
};

} // namespace voc::ui

}
