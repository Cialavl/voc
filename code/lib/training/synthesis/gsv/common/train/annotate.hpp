#pragma once

#include <span>

namespace gsv::train {

void print_annotate_usage();
int run_annotate_cli(std::span<char*> args);

}  // namespace gsv::train
