#pragma once
#include <ggml-backend.h>
#include <memory>

namespace voc::ggml {
struct Device {
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> handle{nullptr, ggml_backend_free};
};
}
