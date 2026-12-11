export module voc.gui.shared_page_layout_templates.form_with_results;
import std;
import mkui;

export extern "C++" {

namespace voc::ui {

template<Mk::wg2::FixedString CardId, Mk::wg2::FixedString ScrollId, class Form>
using ScrollableFormCard = Mk::wg2::Card<CardId, Mk::wg2::ScrollArea<ScrollId, Form>>;

template<Mk::wg2::FixedString BodyId, Mk::wg2::FixedString ScrollId,
         class Form, class... Footer>
using FormWithResults = Mk::wg2::VBox<BodyId, Mk::wg2::ScrollArea<ScrollId, Form>, Footer...>;

}

}
