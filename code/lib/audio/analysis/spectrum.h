#pragma once
#include <vector>
#include <stop_token>

namespace voc::audio {
void build_spectrum(const std::vector<float>& samples, int sample_rate, std::vector<float>& bands_out,
    int& columns, int bands, std::stop_token stop);
}
