#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <torch/types.h>
#include "rvc/io/pymss_m4a.hpp"

int pymss_aac_at_quality(std::string_view value);

void write_pymss_audio(const std::filesystem::path& output, const torch::Tensor& channels_first,
                       int sample_rate, std::string format, int wav_bits, int flac_bits,
                       int mp3_rate, int m4a_rate, const rvc::io::M4aOptions& m4a = {});
