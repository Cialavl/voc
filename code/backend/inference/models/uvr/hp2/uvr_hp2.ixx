export module voc.models.uvr.hp2.uvr_hp2;
import std;

export extern "C++" {

namespace gsv::train {

void print_uvr_usage();
int run_uvr_cli(std::span<char*> args);

}  // namespace gsv::train

}
