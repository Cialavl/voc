export module voc.gui.pages.longcat.workshop.voice_batch.page_factory;
import std;
export import voc.workflows.workshop;
import mkui;
export import voc.gui.components;

export extern "C++" {

namespace voc::ui {
using Mk::ui::operator""_id;

namespace factory_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;

inline auto paramsColUI() {
    return column("factoryParams"_id).children(
        customWidget("factoryHead"_id, [] { return SectionTitle{}; }),
        customWidget("factoryRaw"_id, [] { return PathRow{}; }),
        customWidget("factoryVoices"_id, [] { return PathRow{}; }),
        row("factoryPresetRow"_id).children(
            label("factoryPresetLabel"_id, "切片预设"),
            spacer("factoryPresetGrow"_id),
            button("factorySliceQuick"_id, "快速"),
            button("factorySliceStd"_id, "标准"),
            button("factorySliceHigh"_id, "高质量")),
        label("factoryPresetHint"_id, ""),
        label("factoryParamsLink"_id, "识别模型、置信度门槛、VAD 等参数在「设置 → 声音切片」里调整。"),
        spacer("factoryFill"_id),
        row("factoryActions"_id).children(
            button("factoryRun"_id, "开始生成"),
            button("factoryCancel"_id, "取消"),
            button("factoryOpen"_id, "打开音色库")));
}

inline auto layout() {
    return row("factoryRoot"_id).margin(0).children(card("factoryParamsCard"_id).child(paramsColUI()));
}

} // namespace factory_ui

struct FactoryPage {
    static constexpr int destination = screen::Factory;
    PageStatus status();
    Monitor monitor() const;

    Mk::View<FactoryPage> ui;
    auto layout() { return factory_ui::layout(); }
    void connect(WorkspaceSettings& prefs, VoiceCatalog& voices, DialogService& dialogs);
    void notify(const auto& signal) { batch_->notify(signal); }
    void poll(bool) { if (batch_->factory.running) batch_->poll_factory(); }
    void refresh();

private:
    std::unique_ptr<VoiceBatch> batch_;
};

} // namespace voc::ui

}
