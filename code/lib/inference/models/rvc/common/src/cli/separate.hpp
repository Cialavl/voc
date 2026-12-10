#pragma once

#include <span>
#include <string>

int run_separate_cli(std::span<const std::string> arguments, bool pymss_config = false);
