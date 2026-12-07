#pragma once

#include "frontend/frontend_types.hpp"

namespace gsv::frontend {

std::optional<Error> korean_g2p(std::string_view text, const std::filesystem::path& frontend_dir,
                               EnCleanResult* result);

}
