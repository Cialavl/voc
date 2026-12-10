export module voc.gui.ui_dispatcher;
import std;

export namespace voc::ui {

template<class Application>
void dispatch_task_updates(Application& app, float seconds) {
    app.poll();
    const float gain = 1.0f - std::exp(-8.0f * seconds);
    const auto advance = [gain](auto& task) {
        const float target = std::clamp(task.progress, 0.0f, 1.0f);
        task.shown += (target - task.shown) * gain;
    };
    advance(app.run);
    advance(app.rvc);
    advance(app.rvc_tool);
    advance(app.rvc_train);
    advance(app.gsv);
}

}
