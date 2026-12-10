#pragma once
#include <filesystem>
#include <string>
#include <torch/types.h>

namespace rvc::io {
struct M4aOptions {
    std::string codec = "aac";
    int aac_at_quality = 2;
};
// False allows existing installations without the optional AAC encoder to use Media Foundation.
bool write_pymss_m4a(const std::filesystem::path& path, const torch::Tensor& interleaved,
                     int sample_rate, int kbps, const M4aOptions& options = {});
}
