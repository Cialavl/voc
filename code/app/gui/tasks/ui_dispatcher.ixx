export module voc.gui.ui_dispatcher;
import std;
import voc.workflows;
import voc.gui.destinations;

export namespace voc::ui {

inline void dispatch_task_updates(voc::App& app, int page, float seconds) {
    app.poll(page == screen::Studio || page == screen::Settings || page == screen::Gsv);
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
