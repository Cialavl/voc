#pragma once
// ONNX Runtime 1.20.x 头文件的唯一包含点。
//
// 工程约束：code/lib/rvc/CMakeLists.txt 由其它任务维护，不能为本模块加 include 目录，
// 因此这里用相对路径直接 include 仓库内 vendored 的头文件
// （code/lib/rvc/third_party/onnxruntime/include，来源/版本/许可见该目录 README.md）。
//
// ORT_API_MANUAL_INIT：不链 onnxruntime.lib，运行期 LoadLibraryW 加载 DLL 后调用
// Ort::InitApi(OrtGetApiBase()->GetApi(ORT_API_VERSION))，主 exe 无新增启动依赖。
#define ORT_API_MANUAL_INIT
#include "../../../third_party/onnxruntime/include/onnxruntime_cxx_api.h"
