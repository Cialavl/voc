#pragma once
#include "lib/tasks/tasks.h"
#include <gsv/training.h>
#include <deque>
#include <string>

namespace voc {
struct TrainingStatus {
    bool running = false, cancelling = false, completed = false;
    std::string job, message, output, checkpoint, weights;
    float fraction = 0;
};

struct TrainingJob {
    struct Event {
        std::string text;
        int level;
        bool notify = false;
    };
    TrainingStatus snapshot() const;
    bool busy() const;
    std::deque<Event> drain();
    void start(gsv::train::TrainingJobOptions options, std::string label, bool use_gpu);
    void cancel();

  private:
    mutable std::mutex mutex_;
    TrainingStatus status_;
    std::deque<Event> events_;
    tasks::Lane lane_;
};
} // namespace voc
