#pragma once

#include <span>

namespace gsv::train {

void print_denoise_usage();
int run_denoise_cli(std::span<char*> args);

}  // namespace gsv::train
