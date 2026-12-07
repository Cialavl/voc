# ONNX Runtime 1.20.x 头文件（vendored，仅头文件）

本目录是 **ONNX Runtime C/C++ API 头文件**的项目内副本，供 `code/lib/rvc/src/models/dml/**`
（DirectML 第三后端）在编译期使用。**不随包分发任何 ORT 二进制/静态库**：运行期
`onnxruntime.dll` 由 `rvc::models::dml::OrtRuntime` 用 `LoadLibraryW` 动态加载并做
`OrtGetApiBase()->GetApi(ORT_API_VERSION)` 版本校验，未通过时不启用 DML，主程序不新增启动依赖。

## 来源与版本

| 项 | 值 |
|---|---|
| 上游 | https://github.com/microsoft/onnxruntime （Microsoft ONNX Runtime） |
| 版本 | **1.20.1**（native 包 `Microsoft.ML.OnnxRuntime.DirectML` 1.20.1，DLL FileVersion 1.20.20241119.10.5c1b7cc） |
| 头文件 API 版本 | `ORT_API_VERSION == 20`（1.20.x 系列） |
| 来源目录 | 与本工作区 `gsv_cpp/third_party/onnxruntime/include` 同一份 1.20.1 头文件（用途：G2PW ONNX 前端） |
| 运行库匹配位置（开发期） | `out/tmp/gsv_foxjoy/runtime/dml/runtimes/win-x64/native/onnxruntime.dll`（14,682,160 B，SHA256 `903C92C5…BEB6`） |
| 头文件 SHA256 | c_api `573A117A…`；cxx_api `1F5B8BCD…`；cxx_inline `45CB911A…`；float16 `6C4DB3D1…`；session_options_config_keys `A8FB19E4…` |

文件清单（5 个，全部来自上游 MIT 代码）：

- `onnxruntime_c_api.h` —— C API（动态加载后通过函数表调用）
- `onnxruntime_cxx_api.h` / `onnxruntime_cxx_inline.h` —— C++ 头文件封装（`Ort::Env/Session/Value/...`）
- `onnxruntime_float16.h` —— float16 辅助类型
- `onnxruntime_session_options_config_keys.h` —— session option 键名

## 许可

MIT License，见同目录 `LICENSE`（Microsoft Corporation）与 `ThirdPartyNotices.txt`
（NuGet 原生包附带；覆盖 ORT 内嵌的第三方组件）。将 ORT DLL 随安装包分发时需同时
分发这两个文件（DML 集成本身只要求把 `onnxruntime.dll` 放到 exe 同目录，见
`docs/audit/wave2_dml-integration.md`）。

## 为什么复制而不是链接

- voc 主 exe 的硬约束是**不新增启动期 DLL 依赖**（CUDA 模块同理）；静态链 ORT 会同时引入
  `onnxruntime.lib` 与启动导入表，且与 LibTorch 自带的 `onnx.lib`（ONNX protobuf）符号面有冲突风险。
- 头文件只依赖标准库，按 `ORT_API_MANUAL_INIT` 模式使用（先动态加载 DLL、再传入 `OrtApi*`），
  因此只需要这些头文件，不需要 import lib。
- 工程现有 CMake 不包含本目录的 `include` 路径；`src/models/dml/ort_headers.hpp` 用**相对路径**
  include 这里的一套头文件，避免改 `code/lib/rvc/CMakeLists.txt`（该文件由其它任务维护）。
