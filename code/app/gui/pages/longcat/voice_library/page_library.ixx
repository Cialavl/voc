export module voc.gui.pages.longcat.voice_library.page_library;
import std;
export import voc.workflows.catalog;
import mkui;
export import voc.gui.components;

export extern "C++" {

namespace voc::ui {
using Mk::ui::operator""_id;

namespace library_ui {
using namespace Mk::ui;
using Mk::ui::button;
using Mk::ui::card;

inline auto listHeadUI() {
    return row("libHead"_id).children(
        customWidget("libTitle"_id, [] { return SectionTitle{}; }),
        spacer("libHeadGrow"_id),
        button("libRescan"_id, "重新扫描"));
}

inline auto listSearchRowUI() {
    return row("libSearchRow"_id).children(inputTextString("libSearch"_id));
}

struct VoiceList : mk::ChildRegion<"libList"> {
    std::optional<std::size_t> revision;
    std::vector<int> indices;
    std::string subtitle;
    bool changed = true;
};
struct RoleFilter : mk::ChildRegion<"libChips"> {
    std::string selected;
    std::vector<std::string> roles;
};

inline auto listColUI() {
    return column("libCol"_id).children(
        listHeadUI(),
        listSearchRowUI(),
        widget<RoleFilter>(),
        widget<VoiceList>());
}

inline auto detailActionsUI() {
    return row("libActions"_id).children(
        button("libPlay"_id, "试听参考"),
        button("libUse"_id, "设为当前音色"),
        spacer("libActionsGrow"_id),
        button("libOpenDir"_id, "打开所在目录"));
}

inline auto detailPlayerUI() {
    return row("libPlayer"_id).children(
        label("libPlayed"_id, ""),
        progressBar("libProgress"_id),
        label("libTotal"_id, ""),
        label("libAudioInfo"_id, ""));
}

inline auto detailBottomUI() {
    return row("libBottom"_id).children(
        tooltip("libDirTip"_id, ellipsisLabel("libDir"_id)),
        spacer("libBottomGrow"_id));
}

inline auto detailColUI() {
    return column("libDetailCol"_id).children(
        childRegion("libEmpty"_id),
        childRegion("libHeadInfo"_id),
        childRegion("libWave"_id),
        detailPlayerUI(),
        detailActionsUI(),
        childRegion("libText"_id),
        detailBottomUI());
}

inline auto layout() {
    return row("libRoot"_id).children(
        card("libListCard"_id).child(listColUI()),
        card("libDetailCard"_id).child(detailColUI()));
}

} // namespace library_ui

struct LibraryPage {
    static constexpr int destination = screen::Library;
    PageStatus status();

    voc::VoiceCatalog& catalog;

    explicit LibraryPage(voc::VoiceCatalog& app) : catalog(app) {}

    std::function<void()> onStudio;

	decltype(Mk::ui::part(library_ui::layout())) root{library_ui::layout()};
	Mk::wg2::ChromeSlot chromeSlot{};

	void init();
	void draw(const Rect& r);
};

} // namespace voc::ui

}
