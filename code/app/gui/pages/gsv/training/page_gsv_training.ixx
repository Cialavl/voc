export module voc.gui.pages.gsv.training.page_gsv_training;
import std;
import mkui;
import voc.gui.pages.gsv.gsv_i18n;
export import gsv;
export import voc.gui.components;
export import voc.gui.shared_page_layout_templates.form_with_results;

export extern "C++" {

namespace voc::ui {

namespace gsv_training_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;
using forms::formCard;

inline auto modeUI() {
    return row("trainMode"_id).children(
        label("kindLabel"_id, gsv_caption("阶段")),
        combo("kind"_id),
        label("versionLabel"_id, gsv_caption("模型版本", "训练模型的版本")),
        combo("version"_id),
        label("rankLabel"_id, gsv_caption("LoRA 秩", "LoRA秩")),
        combo("rank"_id));
}

inline auto deviceUI() {
    return row("trainDevice"_id).children(
        label("deviceLabel"_id, gsv_caption("设备")),
        combo("device"_id),
        label("ampLabel"_id, gsv_caption("精度", "数据类型精度")),
        combo("amp"_id),
        checkBox("grad"_id),
        checkBox("dpo"_id));
}

inline auto scheduleUI() {
    return row("trainSchedule"_id).children(
        label("epochsLabel"_id, gsv_caption("总轮次", "总训练轮数total_epoch")),
        sliderInt("epochs"_id),
        label("batchLabel"_id, gsv_caption("批量", "batch_size")),
        sliderInt("batch"_id),
        label("saveLabel"_id, gsv_caption("保存间隔", "保存频率save_every_epoch")),
        sliderInt("save"_id));
}

inline auto saveUI() {
    return row("trainSave"_id).children(
        checkBox("resume"_id),
        checkBox("latest"_id),
        checkBox("weights"_id));
}

inline auto extraUI() {
    return column("trainExtra"_id).children(
        customWidget("graphs"_id, [] { return PathRow{}; }),
        customWidget("frontend"_id, [] { return PathRow{}; }),
        customWidget("resumeFrom"_id, [] { return PathRow{}; }),
        row("limitRow"_id).children(label("limitLabel"_id, gsv_caption("累计批次上限（0 为不限）")), sliderInt("limit"_id)));
}

inline auto actionsUI() {
    return row("trainActions"_id).children(
        button("run"_id, gsv_caption("开始训练")),
        button("cancel"_id, gsv_caption("取消")),
        button("report"_id, gsv_caption("定位训练报告")));
}

inline auto formUI() {
    return column("trainingForm"_id).children(
        modeUI(),
        customWidget("dataset"_id, [] { return PathRow{}; }),
        customWidget("base"_id, [] { return PathRow{}; }),
        customWidget("output"_id, [] { return PathRow{}; }),
        scheduleUI(),
        deviceUI(),
        saveUI(),
        actionsUI(),
        progressBar("progress"_id),
        textWrapped("status"_id),
        customWidget("checkpoint"_id, [] { return PathRow{}; }),
        customWidget("weights"_id, [] { return PathRow{}; }),
        collapsing("trainAdvanced"_id, extraUI()));
}

inline auto layout() {
    return formCard("trainingCard"_id, "trainingScroll"_id, formUI());
}

} // namespace gsv_training_ui

struct GsvTrainingPanel {
    GsvTrainingPanel(voc::App& app) : app_(app) {}
    Mk::View<GsvTrainingPanel> ui;
    auto layout() { return gsv_training_ui::layout(); }
    void connect(DialogService& dialogs) {
        ready_ = ui.events().on<WorkspaceReady>([this, &dialogs](const auto&) { configure(dialogs); });
    }
    void draw(const Rect& rect, const std::string& suggested_dataset);

private:
    void configure(DialogService& dialogs);
    Mk::EventSubscription ready_;
    voc::App& app_;
    std::string checkpoint_name_, weights_name_;

    struct Parameters {
        int epochs, batch, save_every;
        int max_steps = 0;
        bool resume = true, keep_latest = true, save_weights = true;
        std::string resume_from;
    };
    std::array<Parameters, 3> params_{{{15, 2, 5}, {2, 1, 1}, {2, 1, 1}}};
    std::string dataset_, graphs_, frontend_, output_;
    std::array<std::string, 2> bases_;
    bool manual_dataset_ = false, grad_checkpointing_ = false;
    bool dpo_ = false;
    bool gpu_train_available_ = false;
    int kind_ = 0, version_ = 0, rank_ = 1, device_ = 0, amp_ = 0;

    void start();
    void cancel();
};

} // namespace voc::ui

}
