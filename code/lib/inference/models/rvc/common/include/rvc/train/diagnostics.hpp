#pragma once

#include <cstdint>
#include <vector>

namespace rvc::train {

struct TrainMelSpectrum {
    int bins = 0;
    int frames = 0;
    std::vector<float> values;  // [mel bin, time frame], row major
};

struct TrainMelPreview {
    int64_t step = 0;
    TrainMelSpectrum reference;
    TrainMelSpectrum generated;
    TrainMelSpectrum full_reference;
};

} // namespace rvc::train
