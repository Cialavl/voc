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
export import voc.workflows.longcat;
export import voc.workflows.gsv;
export import voc.workflows.conversion;

export extern "C++" {
namespace voc::ui {

inline constexpr float kDesignFontSize = 16.f;

namespace catalog_ui {
using namespace Mk::ui;

// 动态分栏、时间轴和弹窗按分配到的实际矩形排版，工厂只在装配时调用一次。
inline auto outputUI(OutputHistory& history) {
    return customWidget("moduleOutput"_id, [&history] { return ResultsPage{history}; });
}

inline auto layout(auto& owner) {
    auto& files = owner.files;
    return pageBook("book"_id).pages(
        pageGroup("longcat"_id, "龙猫").pages(
            page("studio"_id, "声音克隆", customWidget("editor"_id, [&] { return StudioPage{owner.prefs, owner.voices, owner.history, files}; })),
            page("library"_id, "音色库", customWidget("voices"_id, [&] { return LibraryPage{owner.voices}; })),
            page("editor"_id, "切片编辑", customWidget("timeline"_id, [&] { return SliceWorkbenchPage{owner.prefs, owner.voices, files, owner.appearance}; })),
            page("factory"_id, "批量音色包", component("batch"_id, FactoryPage{}).connect(owner.prefs, owner.voices, files))),
        pageGroup("gsv"_id, "GSV").pages(
            page("synthesis"_id, "语音工作台", customWidget("studio"_id,
                [&] { return GsvPage{owner.prefs, owner.history, files, owner.annotation}; }))),
        pageGroup("rvc"_id, "RVC").pages(
            page("conversion"_id, "变声工具", component("convert"_id, RvcPage{}).connect(owner.prefs, owner.history, files)),
            page("realtime"_id, "实时变声", component("live"_id, RealtimePage{}).connect(owner.prefs, files)),
            page("training"_id, "训练", component("train"_id, TrainPage{}).connect(owner.prefs, files))),
        pageGroup("workspace"_id, "工作区").pages(
            page("results"_id, "输出", customWidget("history"_id, [&] { return ResultsPage{owner.history}; })),
            page("log"_id, "运行日志", component("logs"_id, LogPage{}).connect(owner.prefs.log, owner.prefs.feedback)),
            page("settings"_id, "设置", customWidget("preferences"_id, [&] { return SettingsPage{owner.prefs, owner.voices, owner.history, files}; }))));
}

// PageBook 只公开叶序号。把目录项的存储差异限制在这里，按需借用，不另存页面指针。
template<class Entry>
decltype(auto) content(Entry& entry) {
    if constexpr (requires { entry.root.panelObject(); }) return entry.root.panelObject();
    else return *entry.root.value;
}

template<class T, std::size_t Group = 0, std::size_t Leaf = 0>
T& get(auto& book) {
    auto& entries = std::get<Group>(book.pages).children;
    if constexpr (Leaf == std::tuple_size_v<std::remove_reference_t<decltype(entries)>>)
        return get<T, Group + 1>(book);
    else {
        auto& object = content(std::get<Leaf>(entries));
        if constexpr (std::same_as<decltype(object), T&>) return object;
        else return get<T, Group, Leaf + 1>(book);
    }
}

// 静态目录在窗口装配后保持稳定。页内功能通过页面自身的方法声明。
inline void each(auto& book, auto visit) {
    auto group = [&](auto&... entries) { (visit(content(entries)), ...); };
    std::apply([&](auto&... groups) { (std::apply(group, groups.children), ...); }, book.pages);
}

inline void visit(auto& book, int destination, auto apply) {
    each(book, [&](auto& page) {
        if (page.destination == destination) apply(page);
    });
}
} // namespace catalog_ui
} // namespace voc::ui
}
