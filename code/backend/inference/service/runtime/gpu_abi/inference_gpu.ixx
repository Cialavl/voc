export module voc.inference.service.runtime.gpu_abi;
import std;

export extern "C++" {

extern "C" {

enum VocInferenceBackend {
    VOC_INFERENCE_WHISPER = 1,
    VOC_INFERENCE_GSV = 2,
    VOC_INFERENCE_RVC = 3,
    VOC_INFERENCE_RVC_REALTIME = 4,
    VOC_INFERENCE_CT2 = 5,
    VOC_INFERENCE_RVC_TRAINING = 6,
    VOC_INFERENCE_ONNXRUNTIME = 7,
    VOC_INFERENCE_FUNASR = 8,
    VOC_INFERENCE_TORCH_ASR = 9
};

inline constexpr auto VOC_INFERENCE_GPU_ABI = 1u;

/* Returns a native module reference. The caller releases it with FreeLibrary. */
typedef void* (*VocInferenceGpuOpen)(std::uint32_t abi_version, std::uint32_t backend);

}

}
