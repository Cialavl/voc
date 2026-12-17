export module voc.gui.pages.gsv.data_tools.transcription.page_gsv_asr;
import std;
export import voc.workflows.workspace;
import mkui;
import voc.tasks.tasks;
import voc.gui.pages.gsv.gsv_i18n;
export import voc.gui.components;
export import voc.workflows.workshop.data_job;

export extern "C++" {

namespace voc::ui {

namespace gsv_asr_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;

inline auto backendOptionsUI() {
    return row("asrBackends"_id).children(
        label("backendLabel"_id, gsv_caption("引擎", "ASR 模型")),
        combo("backend"_id),
        label("sizeLabel"_id, gsv_caption("模型", "ASR 模型尺寸")),
        widget<Choice<"size">>(),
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
        customWidget("input"_id, [] { return LocalPath{}; }),
        backendOptionsUI(),
        customWidget("model"_id, [] { return LocalPath{}; }),
        customWidget("ct2Model"_id, [] { return LocalPath{}; }),
        customWidget("funasrModel"_id, [] { return LocalPath{}; }),
        customWidget("output"_id, [] { return LocalPath{}; }),
        parametersUI(),
        customWidget("vad"_id, [] { return LocalPath{}; }),
        actionsUI(),
        progressBar("progress"_id),
        textWrapped("status"_id),
        field_ui::pathUI("manifest"_id));
}

inline auto layout() {
    return card("asrCard"_id).child(scroll("asrScroll"_id, formUI()));
}

} // namespace gsv_asr_ui

struct GsvAsrPanel {
    explicit GsvAsrPanel(voc::WorkspaceSettings& app) : prefs_(app) {}
    Mk::View<GsvAsrPanel> ui;
    auto layout() { return gsv_asr_ui::layout(); }
    void connect(DialogService& dialogs);
    void refresh(const Rect& rect);
    const std::string& last_manifest() const;
    void notify(const auto& signal) {
        job_->notify(signal);
        lookup_->set_completion_signal(signal);
    }
    void collect();

private:
    voc::WorkspaceSettings& prefs_;
    Mk::EventSubscription ready_;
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
    std::unique_ptr<tasks::Latest<std::string>> lookup_ = std::make_unique<tasks::Latest<std::string>>();
    std::string preset_path_;
    void resolve_preset();
    std::string ct2_path() const;
};

} // namespace voc::ui

}
