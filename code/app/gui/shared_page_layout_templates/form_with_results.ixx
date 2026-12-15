export module voc.gui.shared_page_layout_templates.form_with_results;
import std;
import mkui;

export namespace voc::ui::forms {
using namespace Mk::ui;

template<Mk::wg2::FixedString Card, Mk::wg2::FixedString Scroll, Spec Form>
auto formCard(IdTag<Card> outer, IdTag<Scroll> viewport, Form content) {
    return card(outer).child(scroll(viewport, std::move(content)));
}

template<Mk::wg2::FixedString Body, Mk::wg2::FixedString Scroll, Spec Form, Spec... Actions>
auto formWithResults(IdTag<Body> body, IdTag<Scroll> viewport, Form content, Actions... footer) {
    return column(body).children(scroll(viewport, std::move(content)), std::move(footer)...);
}

} // namespace voc::ui::forms
