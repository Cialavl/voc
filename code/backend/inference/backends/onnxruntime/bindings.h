#pragma once
#include <onnxruntime_c_api.h>
#include <cpu_provider_factory.h>

namespace voc::onnxruntime::native {
struct Bindings {
    decltype(&OrtGetApiBase) base{};
    decltype(&OrtSessionOptionsAppendExecutionProvider_CPU) cpu{};
    OrtStatus* (ORT_API_CALL* dml)(OrtSessionOptions*, int){};
};
}
