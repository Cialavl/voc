#pragma once

#include <onnxruntime_c_api.h>
#include <cstdint>

inline constexpr std::uint32_t voc_ort_dml_abi = 1;

struct VocOrtDmlProvider {
    int (*supports)(void* ort_module);
    OrtStatus* (*append)(const OrtApi* api, void* ort_module, OrtSessionOptions* options, int adapter);
};

using VocOrtDmlProviderQuery = int (*)(std::uint32_t version, VocOrtDmlProvider* functions);
