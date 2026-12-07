#pragma once

#include "cli/pymss_download.hpp"
#include <span>

struct PymssModelFiles {
    std::filesystem::path weights, config;
    std::string architecture;
    bool cached = false;
};

PymssModelFiles resolve_workflow_model(const std::string& name, const std::filesystem::path& catalog,
    const std::filesystem::path& model_dir, const PymssDownloadOptions* download);
int run_pymss_workflow(std::span<const std::string> args);
