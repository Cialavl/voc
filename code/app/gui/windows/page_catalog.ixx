export module voc.gui.page_catalog;
import std;
import mkui;
export import voc.gui.components;
export import voc.gui.pages.gsv.synthesis;
export import voc.gui.pages.longcat.clone.page_studio;
export import voc.gui.pages.longcat.voice_library.page_library;
export import voc.gui.pages.longcat.workshop.slice_editor.page_slice_workbench;
export import voc.gui.pages.longcat.workshop.voice_batch.page_factory;
export import voc.gui.pages.outputs.page_results;
export import voc.gui.pages.rvc.page_rvc;
export import voc.gui.pages.rvc.realtime.page_realtime;
export import voc.gui.pages.rvc.training.page_train;
export import voc.gui.pages.system.logs.page;
export import voc.gui.pages.system.settings.page;
export import voc.workflows;

export extern "C++" {
namespace voc::ui {

inline constexpr float kDesignFontSize = 16.f;

// 目录、快捷键和状态栏借用页簿中的实例，不复制页面数据。
struct Pages {
    StudioPage& studio;
    LibraryPage& library;
    SliceWorkbenchPage& editor;
    GsvPage& gsv;
    RvcPage& conversion;
    TrainPage& training;
    RealtimePage& realtime;
    FactoryPage& factory;
    ResultsPage& results;
    LogPage& log;
    SettingsPage& settings;
};

namespace catalog_ui {
using namespace Mk::ui;

// 动态分栏、时间轴和弹窗按分配到的实际矩形排版，工厂只在装配时调用一次。
inline auto outputUI(voc::App& app) {
    return customWidget("moduleOutput"_id, [&app] { return ResultsPage{app}; });
}

inline auto layout(auto& owner) {
    auto& app = owner.workflows;
    auto& files = owner.files;
    return pageBook("book"_id).pages(
        pageGroup("longcat"_id, "龙猫").pages(
            page("studio"_id, "声音克隆", customWidget("editor"_id, [&] { return StudioPage{app, files, owner.progress.synthesis}; })),
            page("library"_id, "音色库", customWidget("voices"_id, [&] { return LibraryPage{app}; })),
            page("editor"_id, "切片编辑", customWidget("timeline"_id, [&] { return SliceWorkbenchPage{app, files, owner.appearance}; })),
            page("factory"_id, "批量音色包", component("batch"_id, FactoryPage{}).connect(app, files))),
        pageGroup("gsv"_id, "GSV").pages(
            page("synthesis"_id, "语音工作台", customWidget("studio"_id,
                [&] { return GsvPage{app, files, owner.annotation}; }))),
        pageGroup("rvc"_id, "RVC").pages(
            page("conversion"_id, "变声工具", component("convert"_id, RvcPage{app, files})),
            page("realtime"_id, "实时变声", component("live"_id, RealtimePage{app, files})),
            page("training"_id, "训练", component("train"_id, TrainPage{app, files}))),
        pageGroup("workspace"_id, "工作区").pages(
            page("results"_id, "输出", customWidget("history"_id, [&] { return ResultsPage{app}; })),
            page("log"_id, "运行日志", component("logs"_id, LogPage{}).connect(owner.log(), owner.feedback())),
            page("settings"_id, "设置", customWidget("preferences"_id, [&] { return SettingsPage{app, files}; }))));
}

// 页簿编号由声明顺序决定。读取每个组件的目标编号，避免维护第二份目录。
inline Pages configure(auto& book, std::array<int, screen::Count>& indices) {
    auto unpack = [](auto& entry) -> auto& {
        if constexpr (requires { entry.root.panelObject(); }) return entry.root.panelObject();
        else return *entry.root.value;
    };
    auto panels = std::apply([&](auto&... groups) {
        auto members = [&](auto&... entries) { return std::tie(unpack(entries)...); };
        return std::tuple_cat(std::apply(members, groups.children)...);
    }, book.pages);
    static_assert(std::tuple_size_v<decltype(panels)> == screen::Count);
    int index = 0;
    auto prepare = [&](auto& panel) {
        indices[panel.destination] = index++;
        if constexpr (requires { panel.configure(); }) panel.configure();
    };
    std::apply([&](auto&... panel) { (prepare(panel), ...); }, panels);
    return {std::get<StudioPage&>(panels), std::get<LibraryPage&>(panels), std::get<SliceWorkbenchPage&>(panels),
            std::get<GsvPage&>(panels), std::get<RvcPage&>(panels), std::get<TrainPage&>(panels),
            std::get<RealtimePage&>(panels), std::get<FactoryPage&>(panels),
            std::get<ResultsPage&>(panels), std::get<LogPage&>(panels), std::get<SettingsPage&>(panels)};
}
} // namespace catalog_ui
} // namespace voc::ui
}
