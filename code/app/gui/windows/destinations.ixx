export module voc.gui.destinations;
import std;

export namespace voc {
// 持久页号按原有顺序定义，目录可以独立分组和排序。
namespace screen {
enum PageId : int {
    Studio, Library, Results, Log, Settings, Factory, Conversion, Training, Gsv, Realtime, Slices, Count,
    ModuleResults  // 模块内视图，不占用 PageBook 目录项或持久页号
};
}
}

export namespace voc::ui {

// 异步配置已写入工作流。组件在自己的窗口内接收一次通知。
struct WorkspaceReady {};
struct ActivePage { int destination; };

enum class Workspace { LongCat, Gsv, Rvc, Outputs, System };

struct Destination {
    const char* label;
    int page;
    int view = -1;
    const char* filter = "";
};

inline constexpr Destination longcat_output{"输出", screen::ModuleResults, -1, "longcat"};
inline constexpr Destination gsv_output{"输出", screen::ModuleResults, -1, "gsv"};
inline constexpr Destination rvc_output{"输出", screen::ModuleResults, -1, "rvc"};
inline constexpr Destination longcat_tools[]{
    {"声音克隆", screen::Studio}, {"音色库", screen::Library}, {"切片编辑", screen::Slices}, {"批量音色包", screen::Factory}, longcat_output
};
inline constexpr Destination gsv_tools[]{
    {"语音合成", screen::Gsv, 0}, {"数据工具", screen::Gsv, 1}, {"微调训练", screen::Gsv, 2}, gsv_output
};
inline constexpr Destination rvc_tools[]{
    {"文件变声", screen::Conversion, 0}, {"实时变声", screen::Realtime}, {"音源分离", screen::Conversion, 2}, {"模型工具", screen::Conversion, 1},
    {"训练", screen::Training}, {"常见问题", screen::Conversion, 3}, rvc_output
};
inline constexpr Destination output_tools[]{
    {"全部", screen::Results}, {"龙猫", screen::Results, -1, "longcat"}, {"GSV", screen::Results, -1, "gsv"}, {"RVC", screen::Results, -1, "rvc"}
};
inline constexpr Destination system_tools[]{{"运行日志", screen::Log}, {"设置", screen::Settings}};

inline Workspace workspace_for(int page) {
    switch (page) {
    case screen::Results: return Workspace::Outputs;
    case screen::Log: case screen::Settings: return Workspace::System;
    case screen::Conversion: case screen::Training: case screen::Realtime: return Workspace::Rvc;
    case screen::Gsv: return Workspace::Gsv;
    default: return Workspace::LongCat;
    }
}

struct Navigation {
    const char* title;
    std::span<const Destination> tools;
};

inline Navigation navigation_for(int page) {
    switch (workspace_for(page)) {
    case Workspace::LongCat: return {"龙猫", longcat_tools};
    case Workspace::Gsv: return {"GSV", gsv_tools};
    case Workspace::Rvc: return {"RVC", rvc_tools};
    case Workspace::Outputs: return {"输出", output_tools};
    case Workspace::System: return {"系统", system_tools};
    }
    std::unreachable();
}

} // namespace voc::ui
