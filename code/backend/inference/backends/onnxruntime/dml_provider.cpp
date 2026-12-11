module;
#include <onnxruntime_c_api.h>
#include <cpu_provider_factory.h>

#include <windows.h>

module voc.inference.backends.onnxruntime;
import std;

extern "C++" {
namespace {

using AppendDml = OrtStatus*(ORT_API_CALL*)(OrtSessionOptions*, int);
using AppendCpu = decltype(&OrtSessionOptionsAppendExecutionProvider_CPU);

int supports(void* module) {
    return module && GetProcAddress(static_cast<HMODULE>(module), "OrtSessionOptionsAppendExecutionProvider_DML");
}

OrtStatus* append(const OrtApi* api, void* handle, OrtSessionOptions* options, int adapter) {
    const auto module = static_cast<HMODULE>(handle);
    const auto dml = reinterpret_cast<AppendDml>(GetProcAddress(module, "OrtSessionOptionsAppendExecutionProvider_DML"));
    const auto cpu = reinterpret_cast<AppendCpu>(GetProcAddress(module, "OrtSessionOptionsAppendExecutionProvider_CPU"));
    if (!dml || !cpu) return api->CreateStatus(ORT_NOT_IMPLEMENTED, "缺少 DirectML 或 CPU 执行提供程序");
    if (auto* status = api->DisableMemPattern(options)) return status;
    if (auto* status = api->SetSessionExecutionMode(options, ORT_SEQUENTIAL)) return status;
    if (auto* status = dml(options, adapter)) return status;
    return cpu(options, 1);
}

} // namespace

extern "C" __declspec(dllexport)
int voc_ort_dml_provider(std::uint32_t version, VocOrtDmlProvider* functions) {
    if (version != voc_ort_dml_abi || !functions) return 0;
    *functions = {supports, append};
    return 1;
}
} // extern "C++"
