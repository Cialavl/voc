export module voc.ui.page_registry;
import std;

export namespace voc::ui {
template<auto... Members>
struct PageLayout {
    template<class Pages, class Rect>
    static void draw(Pages& pages, int index, const Rect& bounds) {
        using Draw = void (*)(Pages&, const Rect&);
        static constexpr std::array<Draw, sizeof...(Members)> entries{
            +[](Pages& p, const Rect& r) { (p.*Members).draw(r); }...
        };
        if (index >= 0 && static_cast<std::size_t>(index) < entries.size())
            entries[index](pages, bounds);
    }
};
}
