#pragma once
#include <onnxruntime_c_api.h>
#include <cpu_provider_factory.h>

#if defined(VOC_ORT_HAS_DML)
// Exported by onnxruntime-directml.lib. Declared here (instead of including
// dml_provider_factory.h) to keep DirectML/D3D12 SDK headers out of the engine.
extern "C" OrtStatus* ORT_API_CALL OrtSessionOptionsAppendExecutionProvider_DML(OrtSessionOptions*, int);
#endif

namespace voc::onnxruntime::native {
struct Bindings {
    decltype(&OrtGetApiBase) base{};
    decltype(&OrtSessionOptionsAppendExecutionProvider_CPU) cpu{};
    OrtStatus* (ORT_API_CALL* dml)(OrtSessionOptions*, int){};
};
}
