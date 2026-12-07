#pragma once

#include <span>
#include <string>

int run_pymss_cli(std::span<const std::string> arguments);
int run_pymss_ensemble_cli(std::span<const std::string> arguments);
