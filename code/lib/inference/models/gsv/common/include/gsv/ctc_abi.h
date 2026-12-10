// gsv/ctc_abi.h —— gsv_gpu.dll 的 wav2vec2 CTC GPU 前向 ABI
#pragma once

#include <cstdint>

#if defined(_WIN32) && defined(gsv_gpu_EXPORTS)
#define GSV_CTC_EXPORT extern "C" __declspec(dllexport)
#else
#define GSV_CTC_EXPORT extern "C"
#endif

GSV_CTC_EXPORT int gsv_ctc_api_version();
GSV_CTC_EXPORT int gsv_ctc_available();
GSV_CTC_EXPORT void* gsv_ctc_create(const char* model_path, char* error, int error_size);
GSV_CTC_EXPORT void gsv_ctc_destroy(void* handle);
// 输入固定 10s 单声道 16k float；输出 [1,T,V] logits。
// 返回写入的 float 数；out_capacity 不足返回 -3；失败返回负数。
GSV_CTC_EXPORT int gsv_ctc_forward(void* handle, const float* samples, int count,
                                   float* out, int out_capacity,
                                   int* frames, int* vocab,
                                   char* error, int error_size);
