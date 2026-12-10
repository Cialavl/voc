#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <stop_token>
#include <string_view>

namespace voc::vocsp {

struct AsrAsset {
    const wchar_t* filename;
    const wchar_t* url;
    std::uint64_t bytes;
    std::string_view sha256;
};

bool ensure_asr_asset(const std::filesystem::path& directory, const AsrAsset& asset, std::stop_token stop,
                      bool verify_cached = false);

// Returns true if the file was transferred, false on a valid cache hit.
bool download_model_file(const std::filesystem::path& target, const std::wstring& url,
                         std::optional<std::uint64_t> size, std::string_view sha256, bool force);

} // namespace voc::vocsp
