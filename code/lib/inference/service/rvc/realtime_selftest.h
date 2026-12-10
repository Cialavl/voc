#pragma once

#include "lib/inference/service/rvc/realtime_host.h"

namespace voc::audio {

int run_realtime_selftest(const RealtimeHostConfig& config, const std::string& workspace);

} // namespace voc::audio
