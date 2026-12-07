#pragma once

#include "rvc/train/diagnostics.hpp"

#include <filesystem>
#include <fstream>
#include <span>
#include <string>

namespace rvc::train {

struct TrainingScalar {
    std::string tag;
    double value;
};

class TensorBoardEvents {
public:
    explicit TensorBoardEvents(const std::filesystem::path& directory);
    void write(std::int64_t step, std::span<const TrainingScalar> scalars, const TrainMelPreview& images = {});

private:
    void record(const std::string& event);
    std::ofstream stream_;
};

} // namespace rvc::train
