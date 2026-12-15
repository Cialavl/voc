export module voc.gui.ui_dispatcher;
import std;
import voc.gui.desktop_state;

export namespace voc::ui {

template<class Application>
void dispatch_task_updates(Application& app, float seconds) {
    app.poll(app.page == screen::Studio || app.page == screen::Settings || app.page == screen::Gsv);
    // 配置尚未加载或失败时不执行自动化钩子，避免用默认/空路径启动任务。
    if (!app.config_loading() && !app.cfg.root.empty()) app.poll_test_requests();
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
