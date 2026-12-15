#pragma once
#include "../../service/runtime/gpu_abi/onnxruntime.h"

// The host uses the same service contract for statically linked CPU execution.
const VocOrtService& voc_ort_cpu_service() noexcept;
void* voc_ort_external_runtime(const char* log_id, const wchar_t* path);
