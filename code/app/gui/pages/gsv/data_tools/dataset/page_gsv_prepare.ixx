export module voc.gui.pages.gsv.data_tools.dataset.page_gsv_prepare;
import std;
import mkui;
import voc.gui.pages.gsv.gsv_i18n;
export import voc.gui.components;
export import voc.gui.shared_page_layout_templates.form_with_results;
export import voc.workflows.workshop.data_job;

export extern "C++" {

namespace voc::ui {

namespace gsv_prepare_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;
using forms::formCard;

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
        customWidget("input"_id, [] { return PathRow{}; }),
        customWidget("audioRoot"_id, [] { return PathRow{}; }),
        customWidget("output"_id, [] { return PathRow{}; }),
        experimentUI(),
        customWidget("models"_id, [] { return PathRow{}; }),
        customWidget("frontend"_id, [] { return PathRow{}; }),
        parametersUI(),
        inputTextString("shards"_id),
        actionsUI(),
        progressBar("progress"_id),
        textWrapped("status"_id),
        customWidget("dataset"_id, [] { return PathRow{}; }));
}

inline auto layout() {
    return formCard("prepareCard"_id, "prepareScroll"_id, formUI());
}

} // namespace gsv_prepare_ui

struct GsvPreparePanel {
    explicit GsvPreparePanel(voc::App& app) : app_(app) {}
    Mk::View<GsvPreparePanel> ui;
    auto layout() { return gsv_prepare_ui::layout(); }
    void connect(DialogService& dialogs) {
        ready_ = ui.events().on<WorkspaceReady>([this, &dialogs](const auto&) { configure(dialogs); });
    }
    void draw(const Rect& rect, const std::string& suggested_manifest);
    std::string latest_dataset();

private:
    void configure(DialogService& dialogs);
    Mk::EventSubscription ready_;
    voc::App& app_;
    std::string input_, audio_root_, output_, models_, frontend_;
    bool manual_input_ = false;
    int device_ = 0, workers_ = 2;

    std::unique_ptr<DataJob> job_ = std::make_unique<DataJob>();

    void start();
    void cancel();
};

} // namespace voc::ui

}
