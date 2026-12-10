#pragma once

#include <boost/json.hpp>
#include <filesystem>
#include <string>

struct PymssDownloadOptions {
    std::string source = "modelscope";
    std::string endpoint;
    std::filesystem::path index;
    bool force = false;
    bool supported_only = false;
};
struct PymssDownloadResult {
    boost::json::array downloaded, skipped;
};

int download_pymss_models(const boost::json::array& models, const std::filesystem::path& directory,
                          const PymssDownloadOptions& options, PymssDownloadResult* result = nullptr);
std::string pymss_remote_url(const std::string& path, const PymssDownloadOptions& options);
