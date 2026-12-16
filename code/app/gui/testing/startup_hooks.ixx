export module voc.gui.startup_hooks;
import std;
import voc.workflows;

export namespace voc::ui {

int run_realtime_check();

// 仅在启动选项中安排自动操作。无窗口自检也能复用这些参数。
class StartupHooks {
public:
    void apply(voc::App& app);
    void poll(voc::App& app, std::string_view results_filter);

private:
    bool pending_gsv_autorun = false;   // 冒烟钩子：VOC_GSV_AUTORUN=N 自动连续生成 N 次
    int gsv_autorun_remaining = 0;
    bool pending_autorun = false;    // 冒烟钩子：模型加载完成后自动生成一次
    bool pending_rvc_autorun = false;   // 冒烟钩子：VOC_RVC_AUTORUN=1 时自动跑一次 RVC 转换
    std::string pending_rvc_tool_autorun;   // 冒烟钩子：VOC_RVC_TOOL_AUTORUN=merge|extract（空 = 不跑）
    std::deque<RvcTrainStage> rvc_train_autorun_stages;  // VOC_TRAIN_AUTORUN 冒烟队列
    bool pending_realtime_autorun = false;     // 冒烟钩子：VOC_REALTIME_AUTORUN=1 时自动启动实时变声（GUI 接线验证）
    bool run_initial_result_checks_ = true;
};

} // namespace voc::ui
