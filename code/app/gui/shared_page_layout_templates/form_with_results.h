#pragma once

#include <imgui_mk/ui/wg2/wg2.h>

namespace voc::ui {

template<Mk::wg2::FixedString CardId, Mk::wg2::FixedString ScrollId, class Form>
using ScrollableFormCard = Mk::wg2::Card<CardId, Mk::wg2::ScrollArea<ScrollId, Form>>;

template<Mk::wg2::FixedString BodyId, Mk::wg2::FixedString ScrollId,
         class Form, class... Footer>
using FormWithResults = Mk::wg2::VBox<BodyId, Mk::wg2::ScrollArea<ScrollId, Form>, Footer...>;

}
