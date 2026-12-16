export module voc.gui.ui_dispatcher;
import std;
import voc.workflows;

export namespace voc::ui {

// 真实进度只由任务修改。显示值属于本窗口，任务重新开始时立即回到起点。
struct ProgressAnimation {
    float synthesis{}, conversion{}, tools{}, training{}, gsv{};

    void update(const voc::App& app, float seconds) {
        const float gain = 1.f - std::exp(-8.f * seconds);
        const auto advance = [gain](float& shown, float progress) {
            const float target = std::clamp(progress, 0.f, 1.f);
            shown = target < shown ? target : std::lerp(shown, target, gain);
        };
        advance(synthesis, app.run.progress);
        advance(conversion, app.rvc.progress);
        advance(tools, app.rvc_tool.progress);
        advance(training, app.rvc_train.progress);
        advance(gsv, app.gsv.progress);
    }
};

}
