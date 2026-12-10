#pragma once

#include <span>

namespace gsv::train {

void print_prepare_dataset_usage();
int run_prepare_dataset_cli(std::span<char*> args);

}  // namespace gsv::train
