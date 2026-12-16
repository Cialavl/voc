export module voc.gui.page_catalog;
import std;
import mkui;
export import voc.gui.desktop_state;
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

// 仅借用需要跨页操作的面板；所有页面均由 PageBook 所在的窗口拥有。
struct Pages {
    StudioPage& studio;
    LibraryPage& library;
    SliceWorkbenchPage& editor;
    GsvPage& gsv;
    ResultsPage& results;
    SettingsPage& settings;
};

namespace catalog_ui {
using namespace Mk::ui;

// 页簿的导出视图包含页面描述类型，工厂需要具备外部链接。
template<class Panel>
Panel makePanel() { return Panel{}; }

template<class Panel, mk::FixedString Key>
auto workPage(mk::IdTag<Key> key, std::string title) {
    return page(key, std::move(title), overlay("surface"_id).margin(0).children(
        customWidget("panel"_id, makePanel<Panel>)));
}

inline auto layout() {
    return pageBook("book"_id).pages(
        pageGroup("longcat"_id, "龙猫").pages(
            workPage<StudioPage>("studio"_id, "声音克隆"),
            workPage<LibraryPage>("library"_id, "音色库"),
            workPage<SliceWorkbenchPage>("editor"_id, "切片编辑"),
            workPage<FactoryPage>("factory"_id, "批量音色包")),
        pageGroup("gsv"_id, "GSV").pages(
            workPage<GsvPage>("synthesis"_id, "语音工作台")),
        pageGroup("rvc"_id, "RVC").pages(
            workPage<RvcPage>("conversion"_id, "变声工具"),
            workPage<RealtimePage>("realtime"_id, "实时变声"),
            workPage<TrainPage>("training"_id, "训练")),
        pageGroup("workspace"_id, "工作区").pages(
            workPage<ResultsPage>("results"_id, "输出"),
            workPage<LogPage>("log"_id, "运行日志"),
            workPage<SettingsPage>("settings"_id, "设置")));
}

// PageBook 按分组的叶子顺序编号，工作台保留自己的持久页号。
inline Pages bind(auto& book, DesktopApp& app, AnnotationEditor& annotation,
                  std::array<int, screen::Count>& indices) {
    auto panels = std::apply([](auto&... groups) {
        auto members = [](auto&... entries) { return std::tie(entries.root["panel"_id]...); };
        return std::tuple_cat(std::apply(members, groups.children)...);
    }, book.pages);
    int index = 0;
    auto bindPage = [&](auto& panel) {
        indices[panel.destination] = index++;
        if constexpr (std::same_as<std::remove_cvref_t<decltype(panel)>, GsvPage>)
            panel.bind(app, annotation);
        else
            panel.bind(app);
    };
    std::apply([&](auto&... panel) { (bindPage(panel), ...); }, panels);
    return {std::get<StudioPage&>(panels), std::get<LibraryPage&>(panels), std::get<SliceWorkbenchPage&>(panels),
            std::get<GsvPage&>(panels), std::get<ResultsPage&>(panels), std::get<SettingsPage&>(panels)};
}
} // namespace catalog_ui
} // namespace voc::ui
}
