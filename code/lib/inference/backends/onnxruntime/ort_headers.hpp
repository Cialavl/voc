#pragma once
// ONNX Runtime 1.20.x 头文件的唯一包含点。
//
// 头文件来自 C:\Cpp_Libs\mt\lib\Release\onnxruntime\include（1.20.x / ORT_API_VERSION=20），
// 由 code/lib/rvc/CMakeLists.txt 加进 rvc 目标的 include 目录（不再随仓库 vendored）。
//
// ORT_API_MANUAL_INIT：不链 onnxruntime.lib，运行期 LoadLibraryW 加载 DLL 后调用
// Ort::InitApi(OrtGetApiBase()->GetApi(ORT_API_VERSION))，主 exe 无新增启动依赖。
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
