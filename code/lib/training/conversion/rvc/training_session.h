#pragma once

#include "lib/training/conversion/rvc/training_types.h"

#include <functional>
#include <stop_token>

namespace voc {

struct RvcTrainingEvents {
    std::function<void(const std::string&, int)> log;
    std::function<void(const RvcTrainProgress&)> progress;
    std::function<void(const RvcTrainLossPoint&, std::shared_ptr<const rvc::train::TrainMelPreview>)> diagnostic;
};

RvcTrainOutcome run_rvc_training(const RvcTrainOptions& options, std::stop_token stop, const RvcTrainingEvents& events);

} // namespace voc
