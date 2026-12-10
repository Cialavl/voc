#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum VocInferenceBackend {
    VOC_INFERENCE_WHISPER = 1,
    VOC_INFERENCE_GSV = 2,
    VOC_INFERENCE_RVC = 3,
    VOC_INFERENCE_RVC_REALTIME = 4,
    VOC_INFERENCE_CT2 = 5,
    VOC_INFERENCE_RVC_TRAINING = 6,
    VOC_INFERENCE_ONNXRUNTIME = 7
};

#define VOC_INFERENCE_GPU_ABI 1u

/* Returns a native module reference. The caller releases it with FreeLibrary. */
typedef void* (*VocInferenceGpuOpen)(uint32_t abi_version, uint32_t backend);

#ifdef __cplusplus
}
#endif
