export module voc.gui.pages.gsv.training.page_gsv_training;
import std;
export import voc.workflows.gsv;
import mkui;
import voc.gui.pages.gsv.gsv_i18n;
export import gsv;
export import voc.gui.components;

export extern "C++" {

namespace voc::ui {

namespace gsv_training_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;

struct BaseWeight {
    Mk::View<BaseWeight> ui;
    auto layout() { using namespace Mk::ui; return field_ui::pathUI("path"_id, button("reset"_id, "默认"), button("browse"_id, "浏览")); }
    void init() { field_ui::configure(ui.root(), {}); }

    std::string path(const WorkspaceSettings& settings, int version) const;
    std::array<std::string, 2> overrides;
};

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
        component("graphs"_id, LocalPath<>{}),
        component("frontend"_id, LocalPath<>{}),
        field_ui::pathUI("resumeFrom"_id, button("reset"_id, "清空"), button("browse"_id, "浏览")),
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
        component("dataset"_id, LocalPath<>{}),
        component("base"_id, BaseWeight{}),
        component("output"_id, LocalPath<true>{}),
        scheduleUI(),
        deviceUI(),
        saveUI(),
        actionsUI(),
        progressBar("progress"_id),
        textWrapped("status"_id),
        field_ui::resultUI("checkpoint"_id),
        field_ui::resultUI("weights"_id),
        collapsing("trainAdvanced"_id, extraUI()));
}

inline auto layout() {
    return card("trainingCard"_id).child(scroll("trainingScroll"_id, formUI()));
}

} // namespace gsv_training_ui

struct GsvTrainingPanel {
    GsvTrainingPanel(voc::GsvSynthesis& app) : synthesis_(app) {}
    Mk::View<GsvTrainingPanel> ui;
    auto layout() { return gsv_training_ui::layout(); }
    void connect(DialogService& dialogs);
    void default_dataset(std::function<std::string()> source);
    void refresh(const Rect& rect);

private:
    voc::GsvSynthesis& synthesis_;

    struct Parameters {
        int epochs, batch, save_every;
        int max_steps = 0;
        bool resume = true, keep_latest = true, save_weights = true;
        std::string resume_from;
    };
    std::array<Parameters, 3> params_{{{15, 2, 5}, {2, 1, 1}, {2, 1, 1}}};
    bool grad_checkpointing_ = false;
    bool dpo_ = false;
    bool gpu_train_available_ = false;
    bool manual_version_ = false;
    int kind_ = 0;

    void start();
    void cancel();
};

} // namespace voc::ui

}
