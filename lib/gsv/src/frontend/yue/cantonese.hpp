#pragma once

#include "frontend/frontend_types.hpp"

namespace gsv::frontend {

std::optional<Error> cantonese_g2p(std::string_view normalized, ZhCleanResult* result);

}
