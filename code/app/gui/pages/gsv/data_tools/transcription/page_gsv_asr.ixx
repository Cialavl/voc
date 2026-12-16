export module voc.gui.pages.gsv.data_tools.transcription.page_gsv_asr;
import std;
import mkui;
import voc.gui.pages.gsv.gsv_i18n;
export import voc.gui.components;
export import voc.gui.shared_page_layout_templates.form_with_results;
export import voc.workflows.workshop.data_job;

export extern "C++" {

namespace voc::ui {

namespace gsv_asr_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;
using forms::formCard;

inline auto backendOptionsUI() {
    return row("asrBackends"_id).children(
        label("backendLabel"_id, gsv_caption("引擎", "ASR 模型")),
        combo("backend"_id),
        label("sizeLabel"_id, gsv_caption("模型", "ASR 模型尺寸")),
        combo("size"_id),
        label("precisionLabel"_id, gsv_caption("精度", "数据类型精度")),
        combo("precision"_id));
}

inline auto parametersUI() {
    return row("asrParameters"_id).children(
        label("languageLabel"_id, gsv_caption("语言", "ASR 语言设置")),
        combo("language"_id),
        label("deviceLabel"_id, gsv_caption("设备")),
        combo("device"_id),
        checkBox("vadEnabled"_id));
}

inline auto actionsUI() {
    return row("asrActions"_id).children(button("run"_id, gsv_caption("开始识别", "语音识别")), button("cancel"_id, gsv_caption("取消")));
}

inline auto formUI() {
    return column("asrForm"_id).children(
        customWidget("title"_id, [] { return SectionTitle{}; }),
        customWidget("input"_id, [] { return PathRow{}; }),
        backendOptionsUI(),
        customWidget("model"_id, [] { return PathRow{}; }),
        customWidget("ct2Model"_id, [] { return PathRow{}; }),
        customWidget("funasrModel"_id, [] { return PathRow{}; }),
        customWidget("output"_id, [] { return PathRow{}; }),
        parametersUI(),
        customWidget("vad"_id, [] { return PathRow{}; }),
        actionsUI(),
        progressBar("progress"_id),
        textWrapped("status"_id),
        customWidget("manifest"_id, [] { return PathRow{}; }));
}

inline auto layout() {
    return formCard("asrCard"_id, "asrScroll"_id, formUI());
}

} // namespace gsv_asr_ui

struct GsvAsrPanel {
    explicit GsvAsrPanel(voc::App& app) : app_(app) {}
    Mk::View<GsvAsrPanel> ui;
    auto layout() { return gsv_asr_ui::layout(); }
    void connect(DialogService& dialogs) {
        ready_ = ui.events().on<WorkspaceReady>([this, &dialogs](const auto&) { configure(dialogs); });
    }
    void draw(const Rect& rect);
    std::string last_manifest() const;

private:
    void configure(DialogService& dialogs);
    Mk::EventSubscription ready_;
    voc::App& app_;
    std::string input_, model_, ct2_model_, funasr_models_, output_, vad_;
    std::vector<std::string> languages_;
    std::vector<const char*> language_labels_;
    std::vector<const char*> nano_language_labels_;
    int language_ = 0, device_ = 0;
    int nano_language_ = 0;
    int backend_ = 0, size_ = 5, precision_ = 0;
    bool use_vad_ = true;

    std::unique_ptr<DataJob> job_ = std::make_unique<DataJob>();

    void start();
    void cancel();
    std::string ct2_path() const;
};

} // namespace voc::ui

}
