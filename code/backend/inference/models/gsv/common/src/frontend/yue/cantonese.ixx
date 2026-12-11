export module gsv.frontend.yue.cantonese;
import std;
export import gsv.frontend.frontend_types;

export extern "C++" {

namespace gsv::frontend {

std::optional<Error> cantonese_g2p(std::string_view normalized, ZhCleanResult* result);

}

}
