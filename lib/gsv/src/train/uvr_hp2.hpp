#pragma once

#include <span>

namespace gsv::train {

void print_uvr_usage();
int run_uvr_cli(std::span<char*> args);

}  // namespace gsv::train
