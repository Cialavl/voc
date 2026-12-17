export module voc.gui.pages.outputs.page_results;
import std;
export import voc.workflows.catalog;
import mkui;
export import voc.gui.components;

export extern "C++" {

namespace voc::ui {

namespace results_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;

inline auto listHeadUI() {
    return row("resListHead"_id).children(
        customWidget("resListTitle"_id, [] { return SectionTitle{}; }),
        spacer("resListGrow"_id),
        button("resOpenDir"_id, "打开输出目录"),
        button("resRefresh"_id, "刷新列表"));
}

struct OutputList : mk::ChildRegion<"resListBody"> {
    struct ListState {
        float scroll = 0.f;
        bool restore_scroll = true;
        std::string selection;
    };
    // 仅保存界面状态。音频、波形和扫描结果仍由应用统一管理。
    std::map<std::string, ListState> lists;
    std::vector<std::size_t> visible;
    std::optional<std::size_t> revision;
    std::string listed_filter, subtitle;

};

inline auto listColUI() {
    return column("resListCol"_id).children(listHeadUI(), widget<OutputList>());
}

inline auto previewActionsUI() {
    return row("resActions"_id).children(
        button("resPlay"_id, "播放"),
        button("resOpenFolder"_id, "所在目录"),
        button("resDelete"_id, "删除"));
}

inline auto previewPlayerUI() {
    return row("resPlayer"_id).children(
        label("resPlayed"_id, ""),
        progressBar("resProgress"_id),
        label("resTotal"_id, ""),
        label("resTime"_id, ""));
}

inline auto previewBodyUI() {
    return column("resPreviewBody"_id).children(
        childRegion("resName"_id),
        childRegion("resMeta"_id),
        childRegion("resWave"_id),
        previewPlayerUI(),
        previewActionsUI(),
        customWidget("resEngine"_id, [] { return InfoRow{}; }),
        customWidget("resRate"_id, [] { return InfoRow{}; }),
        customWidget("resWhere"_id, [] { return InfoRow{}; }),
        spacer("resFill"_id),
        label("resPath"_id, ""));
}

inline auto previewColUI() {
    return column("resPreviewCol"_id).children(
        childRegion("resPreviewEmpty"_id),
        previewBodyUI());
}

inline auto layout() {
    return row("resRoot"_id).children(
        card("resListCard"_id).child(listColUI()),
        card("resPreviewCard"_id).child(previewColUI()));
}

} // namespace results_ui

struct ResultsPage {
    static constexpr int destination = screen::Results;
    PageStatus status();

    voc::OutputHistory& history;

    explicit ResultsPage(voc::OutputHistory& app) : history(app) {}

    std::string filter;
    bool shows(const ResultItem& item) const { return filter.empty() || filter == item.module; }

	decltype(Mk::ui::part(results_ui::layout())) root{results_ui::layout()};
	Mk::wg2::ChromeSlot chromeSlot{};

	// 删除确认框：mkui 标准对话框；常驻页面成员，open/回调只设置一次
    struct DeleteDialog : mk::ConfirmDialog { std::string path; } confirm;
    void visitChildren(auto visit) { visit(root); visit(confirm); }
    auto& list() { return root["resListCard"_id]["resListCol"_id]["resListBody"_id]; }
    auto* current() {
        auto& states = list().lists;
        auto found = states.find(filter);
        return found == states.end() ? nullptr : &found->second;
    }
    const ResultItem* selected() {
        const auto* active = current();
        return active ? history.find(active->selection) : nullptr;
    }
    void select(const std::string& path);
    void sync_list(bool entering);
	void init();
	void draw(const Rect& r);
};

} // namespace voc::ui

}
