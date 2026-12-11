export module voc.gui.desktop_state;
import std;
export import voc.workflows;

export extern "C++" {

namespace voc {
struct DesktopApp : App {
    int craft_tab_request = -1;   // 音色工坊页签请求：0 语音切片 / 1 音色工厂
    int craft_tab_index = 0;      // 当前音色工坊页签
    std::string slice_workbench_status;   // 页面 10 工作台自己的状态出口（底部状态栏读取）
    bool slice_workbench_busy = false;
    float slice_workbench_progress = -1.0f;
    int slice_workbench_level = 0;        // 0 普通 / 1 成功 / 2 警告 / 3 错误
    bool pending_gsv_autorun = false;   // 冒烟钩子：VOC_GSV_AUTORUN=N 自动连续生成 N 次
    int gsv_autorun_remaining = 0;
    bool pending_autorun = false;    // 冒烟钩子：模型加载完成后自动生成一次
    bool pending_rvc_autorun = false;   // 冒烟钩子：VOC_RVC_AUTORUN=1 时自动跑一次 RVC 转换
    std::string pending_rvc_tool_autorun;   // 冒烟钩子：VOC_RVC_TOOL_AUTORUN=merge|extract（空 = 不跑）
    std::deque<RvcTrainStage> rvc_train_autorun_stages;  // VOC_TRAIN_AUTORUN 冒烟队列
    bool pending_realtime_autorun = false;     // 冒烟钩子：VOC_REALTIME_AUTORUN=1 时自动启动实时变声（GUI 接线验证）
    int log_level_filter = -1;   // -1=全部 / 3=警告及以上 / 4=仅错误（运行日志页筛选）
    char search_buf[128] = {};
    int char_filter = -1;
    float voice_scroll = 0.0f;    // 音色列表滚动位置
    float result_scroll = 0.0f;   // 结果列表滚动位置
    int page = 0;
    int gsv_view_request = -1;   // 0=语音合成 1=数据工具 2=微调训练
    int gsv_view_index = 0;
    int rvc_tab_request = -1;    // 0=转换 1=模型工具 2=音源分离 3=常见问题
    int rvc_tab_index = 0;
    std::string results_filter;  // 输出页过滤：""=全部 / longcat / gsv / rvc
    bool auto_scroll_log = true;
    bool show_help = false;
    void apply_startup_test_options();
    void poll_test_requests();

private:
    bool run_initial_result_checks_ = true;
};
}

}
