#pragma once

#include <filesystem>

namespace rvc::core {

// Use case-insensitive names on Windows when reserving outputs in a batch.
struct OutputPathLess {
    bool operator()(const std::filesystem::path& left, const std::filesystem::path& right) const;
};

} // namespace rvc::core
