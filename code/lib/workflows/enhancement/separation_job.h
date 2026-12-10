#pragma once

#include "lib/inference/service/rvc/separation_types.h"
#include "lib/tasks/tasks.h"

#include <span>

namespace voc {

struct SeparationStatus {
    bool running = false;
    float progress = 0.0f;
    std::string message, error;
};

struct SeparationJob {
    static std::span<const SeparationPreset> presets();
    void start(SeparationRequest request);
    void cancel();
    SeparationStatus snapshot() const;

private:
    mutable std::mutex mutex_;
    SeparationStatus status_;
    tasks::Lane lane_;
};

} // namespace voc
