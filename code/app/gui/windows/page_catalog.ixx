export module voc.gui.page_catalog;
import std;
import mkui;
export import voc.gui.page_models;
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
    RvcPage& conversion;
    TrainPage& training;
    ResultsPage& results;
    LogPage& log;
    SettingsPage& settings;
};

namespace catalog_ui {
using namespace Mk::ui;

// 带自绘和动态布局的页面在控件树中原位构造，线程、回调及控件地址保持稳定。
// MKUI 挂载时连接业务对象。异步配置返回后才读取路径、选择预设和启动扫描。
template<class Surface>
struct WorkPage {
    Mk::View<WorkPage> ui;
    static Surface make_surface() { return Surface{}; }
    auto layout() { return customWidget("surface"_id, make_surface); }

    void connect(typename Surface::Model& model) requires (!std::same_as<Surface, GsvPage>) {
        ui.root().model_ = &model;
    }

    void connect(SynthesisModel& synthesis, GsvTrainingModel& training, AnnotationEditor& editor)
        requires std::same_as<Surface, GsvPage> {
        auto& page = ui.root();
        page.model_ = &synthesis;
        page.training = &training;
        page.annotation = &editor;
    }
};

template<class Panel, mk::FixedString Key, class... Services>
auto workPage(mk::IdTag<Key> key, std::string title, Services&... services) {
    return page(key, std::move(title), overlay("area"_id).margin(0).children(
        component("panel"_id, WorkPage<Panel>{}).connect(services...)));
}

inline auto outputUI(ResultsModel& results) {
    return overlay("moduleOutput"_id).margin(0).children(
        component("panel"_id, WorkPage<ResultsPage>{}).connect(results));
}

inline auto layout(auto& owner) {
    return pageBook("book"_id).pages(
        pageGroup("longcat"_id, "龙猫").pages(
            workPage<StudioPage>("studio"_id, "声音克隆", owner.studio),
            workPage<LibraryPage>("library"_id, "音色库", owner.library),
            workPage<SliceWorkbenchPage>("editor"_id, "切片编辑", owner.slices),
            workPage<FactoryPage>("factory"_id, "批量音色包", owner.factory)),
        pageGroup("gsv"_id, "GSV").pages(
            workPage<GsvPage>("synthesis"_id, "语音工作台", owner.synthesis, owner.gsv_training, owner.annotation)),
        pageGroup("rvc"_id, "RVC").pages(
            workPage<RvcPage>("conversion"_id, "变声工具", owner.conversion),
            workPage<RealtimePage>("realtime"_id, "实时变声", owner.realtime),
            workPage<TrainPage>("training"_id, "训练", owner.training)),
        pageGroup("workspace"_id, "工作区").pages(
            workPage<ResultsPage>("results"_id, "输出", owner.results),
            page("log"_id, "运行日志", overlay("area"_id).margin(0).children(
                component("panel"_id, LogPage{}).connect(owner.log(), owner.feedback()))),
            workPage<SettingsPage>("settings"_id, "设置", owner.settings)));
}

// 页簿编号由声明顺序决定。读取每个组件的目标编号，避免维护第二份目录。
inline Pages configure(auto& book, std::array<int, screen::Count>& indices) {
    auto unpack = []<class Panel>(Panel& panel) -> auto& {
        if constexpr (std::same_as<Panel, LogPage>) return panel;
        else return panel.ui.root();
    };
    auto panels = std::apply([&](auto&... groups) {
        auto members = [&](auto&... entries) { return std::tie(unpack(entries.root["panel"_id])...); };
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
            std::get<ResultsPage&>(panels), std::get<LogPage&>(panels), std::get<SettingsPage&>(panels)};
}
} // namespace catalog_ui
} // namespace voc::ui
}
