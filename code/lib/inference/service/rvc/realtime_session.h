#pragma once

#include "lib/inference/service/rvc/realtime_host.h"

namespace voc::audio {

struct RealtimeSession {
    RealtimeSession();
    ~RealtimeSession();

    bool start(const RealtimeHostConfig& config);
    void stop();
    bool busy() const;
    void update_live(const RealtimeLiveParams& params);
    RealtimeHostStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace voc::audio
