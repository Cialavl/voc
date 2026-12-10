#pragma once

#include <cstdint>
#include <filesystem>

namespace gsv::pipeline {

int run_resample_dump(const std::filesystem::path& in_wav, std::int64_t target_sr,
                      const std::filesystem::path& out_wav);

}  // namespace gsv::pipeline
