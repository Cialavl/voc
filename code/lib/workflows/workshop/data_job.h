#pragma once
#include "lib/tasks/tasks.h"
#include "lib/workflows/transcription/gsv_asr.h"
#include <gsv/data_tools.h>

namespace voc {
struct DataProgress {
    bool running = false, cancelling = false, uvr = false;
    std::size_t finished = 0, total = 0;
    std::string message, last_error, backend, manifest, dataset;
};

// Each data tool owns one job. The window reads snapshots and never joins a worker.
struct DataJob {
    DataProgress snapshot() const;
    void cancel();
    void fail(std::string message);
    void start(gsv::train::SliceOptions request);
    void start(vocsp::GsvAsrOptions request);
    void start(gsv::train::PrepareDatasetOptions request);
    void start(bool uvr, gsv::train::UvrOptions uvr_request, gsv::train::DenoiseOptions denoise_request);

  private:
    void launch(std::function<void(std::stop_token)> work, bool uvr = false);
    mutable std::mutex mutex_;
    DataProgress status_;
    tasks::Lane lane_;
};
} // namespace voc
