export module gsv.frontend.ja.japanese;
import std;
export import gsv.frontend.frontend_types;

export extern "C++" {

namespace gsv::frontend {

std::optional<Error> japanese_g2p(std::string_view text, const std::filesystem::path& frontend_dir,
                                 EnCleanResult* result);

}

}
