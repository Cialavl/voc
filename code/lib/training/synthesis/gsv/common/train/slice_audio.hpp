#pragma once

#include <span>

namespace gsv::train {

void print_slice_audio_usage();
int run_slice_audio_cli(std::span<char*> args);

}  // namespace gsv::train
