#pragma once

#include "lib/inference/service/rvc/conversion_types.h"

#include <functional>
#include <memory>

namespace voc {

struct RvcConversionEvents {
    std::function<void(const std::string&, int)> log;
    std::function<void(float, const std::string&)> progress;
    std::function<bool()> cancelled;
};

struct RvcConversionSession {
    RvcConversionSession();
    ~RvcConversionSession();
    RvcOutcome run(RvcOptions options, const RvcConversionEvents& events);
    void clear();

private:
    struct Cache;
    std::unique_ptr<Cache> cache_;
};

} // namespace voc
