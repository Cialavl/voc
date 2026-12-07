#pragma once

#include "cli/pymss_workflow.hpp"

struct PymssCatalog {
    boost::json::array rows;
    std::filesystem::path directory;
    const boost::json::object& find(const std::string& name) const;
    PymssModelFiles files(const boost::json::object& row) const;
    std::filesystem::path asset(const std::string& path) const;
};

PymssCatalog open_pymss_catalog(const std::filesystem::path& path, const std::filesystem::path& directory);
int run_pymss_server(std::span<const std::string> args);
