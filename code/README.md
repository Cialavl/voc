# 声匠工作台开发与测试指南

以下命令均在项目根目录 `mkvoc/` 执行。`code/` 是 CMake 源目录。构建后无参数启动 `voc.exe` 进入 GUI，有参数时由同一程序执行命令。

## 构建 Release

使用 Visual Studio 2026 的 x64 开发者 PowerShell、MSVC、CMake 4.5 或更高版本和 Ninja。项目使用 C++23 模块、`import std;` 和 `/MT` 静态运行库。先确认本地 SDK 已安装。

[CMake 预设](CMakePresets.json)提供 `x64-release` 和 `x64-debug`。Release 的构建目录为 `out/build/voc-ninja/`，程序在 `out/bin/`。Debug 的构建目录为 `out/build/voc-debug/`，程序在 `out/Debug/bin/`。切换构建类型时使用各自的预设。

~~~powershell
Push-Location code
cmake --preset x64-release
cmake --build --preset x64-release --parallel 8
ctest --preset x64-release
Pop-Location
.\out\bin\voc.exe --help
.\out\bin\voc.exe models
~~~

`voc_bundle` 先生成主程序和 CPU 运行依赖。检测到兼容的 CUDA 13.x 工具链及开发库时，在 `out/build/voc-ninja/gpu/` 单独配置 GPU 构建，生成四个服务 DLL 并从 `out/gpu/bin/` 部署到 `out/bin/`。未检测到兼容工具链时会跳过这一步，包括自动打包的 DirectML 服务。参见[构建入口](CMakeLists.txt)和[组合构建规则](app/bundle.cmake)。

单独构建主程序可在项目根目录运行 `cmake --build out/build/voc-ninja --target voc`。仅 CPU 的配置可使用 `-DVOC_BUNDLE_GPU=OFF`。如需在已有 GPU 发布目录验证最小 CPU 部署，使用下面的隔离测试。切换构建选项不会自动清除其他目标已写入的 DLL。

### 本地依赖

通过 `-D变量名=路径` 覆盖相应配置。CPU 版与 GPU 版引擎使用各自的 SDK。MKUI 由 CMake 导入 `Mk::mkui` 的模块接口和配套静态库。

| CMake 变量 | 路径或用途 |
| --- | --- |
| `CPP_LIBS_ROOT` | `C:/Cpp_Libs/mt/lib/Release` |
| `VOC_CT2_CPU_ROOT` | `<CPP_LIBS_ROOT>/ctranslate2-4.9.1-cpu-static-openblas`，主程序使用的 CPU SDK |
| `VOC_CT2_STATIC_ROOT` | `<CPP_LIBS_ROOT>/ctranslate2-4.9.1-static-openblas`，GPU DLL 使用的 CUDA SDK |
| `RVC_FFMPEG_ROOT` | `<CPP_LIBS_ROOT>/ffmpeg-8.1-lgpl-static`，Release /MT 静态 FFmpeg |
| `GSV_SNDFILE_ROOT` | `<CPP_LIBS_ROOT>/libsndfile-1.2.2-static`，Release /MT 静态 libsndfile 及 Ogg、Vorbis、FLAC、Opus |
| `LIBTORCH_ROOT` | `<CPP_LIBS_ROOT>/libtorch` |
| `MKUI_ROOT` | `<CPP_LIBS_ROOT>/mkui`，提供 C++23 模块 `mkui`、目标 `Mk::mkui` 和 `setFontFallbacks` 的本地安装包 |
| `Assimp_DIR` | 从 `<CPP_LIBS_ROOT>/assimp` 自动查找包配置。安装位置不同时可指定配置目录 |
| `GLFW_SOURCE` | `C:/Cpp_Libs/src/glfw-3.5.1` |
| `CUDAToolkit_ROOT` | CMake 自动查找 CUDA 13.x（最低 13.3），也可指定安装根目录 |
| `ONEMPI_LIB_DIR` | `C:/Program Files (x86)/Intel/oneAPI/compiler/latest/lib` |
| `TVLIB_WITH_CUDA` | `OFF`（CPU 推理不链接 libtorch 的 CUDA 部分） |

ONNX Runtime 1.20.1 的 `onnxruntime.lib` 和 `onnxruntime-directml.lib` 位于 `<CPP_LIBS_ROOT>/onnxruntime/lib/`。前者供 CPU 使用，后者并入 GPU 服务。Sherpa-ONNX 1.12.20 的标点组件静态链接。GGML 版 Whisper、FunASR 和 llama.cpp 共用同版本 GGML。详细版本和设备覆盖见[模型推理与训练设备架构](../docs/模型推理与训练设备架构.md)。

## 运行和权重

~~~powershell
.\out\bin\voc.exe
.\out\bin\voc.exe selftest
.\out\bin\voc.exe gsv-asr --input .\code\tests\fixtures --out .\output\asr --device auto --language en --no-vad --ct2-model .\models\asr\whisper\ct2\medium.en --precision float32
~~~

上面的转写示例使用 CT2 英语模型。`models` 显示路径和区块状态。`gsv-models --group asr` 用于获取识别资源，可能联网并写入模型目录。各子命令的实际分发见 [CLI 入口](app/cli/entry.cpp)。

| 任务 | 入口与数据 |
| --- | --- |
| 识别与标注 | `transcribe`、`gsv-asr` 使用 `models/asr/` 下的 Whisper、FunASR 等权重 |
| 切片、音色包与评估 | `slice`、`vocsp`、`clip`、`ctc`、`ctc-refine`、`eval`、`gold`、`review`、`score` |
| 声音克隆 | `synth` 使用 `models/longcat/longcat_3.5b/` 和带 `profile.pt`、`source.txt` 的音色包 |
| GSV | 工作台的合成、数据工具与训练页使用 `models/gsv/` 中对应的模型、前端和训练底模 |
| RVC 和分离 | 工作台的变声、训练和模型工具页使用 `models/rvc/`。命令行 `separate` 接收音频、权重或模型组及输出目录 |
| 专项检查 | `selftest --gsv-train`、`selftest --rvc-train` 等入口的必需参数见 `--help`。使用单独的测试输出目录 |

[路径设置](backend/workflows/settings/config.cpp)优先使用有效的手选路径。默认使用 `input/`、`voices/`、`output/`、`training/` 与 `config/`。缺少当前配置时可读取 `out/gui/` 中的设置和布局。已有 `out/output_audio/` 可能保存用户音频和训练数据，清理时应单独识别生成目录。

## 按原文切片

角色目录内放媒体和对应的 UTF-8 TXT，段落之间用空行分隔。命令行会处理素材根目录下的角色，建议为验证指定独立输出目录。以下命令启用分段复核，并把可再生成的转写缓存和诊断表与输出素材分开存放。

~~~powershell
New-Item -ItemType Directory -Path out/slice-check -Force | Out-Null
.\out\bin\voc.exe slice --raw .\input\audio --out .\out\slice-check\slices --preset high --asr-cache .\out\slice-check\cache --diagnostics .\out\slice-check\alignment.tsv
~~~

`slice` 默认使用 `standard`，可选 `quick`、`standard`、`high`。复测时固定模型版本、设备、预设及语音检测参数。每段输出 `source.wav`、`source.txt` 和 `from.txt`。无原稿素材可在[工作台](../docs/工作台设计与验证.md#音色工坊的切片编辑)走独立识别。

## 回归测试

~~~powershell
ctest --test-dir out/build/voc-ninja --output-on-failure
~~~

运行时与部署测试可用 `-E '^abi\.'` 单独运行。GPU 接口测试可用 `-R '^abi\.'` 筛选，需要已构建对应插件和可用的运行环境。[测试定义](tests/CMakeLists.txt)和[隔离部署脚本](tests/integration/deployment.cmake)说明了场景与跳过条件。

| 配置变量 | 默认输入 |
| --- | --- |
| `VOC_TEST_AUDIO` | [code/tests/fixtures/sample.wav](tests/fixtures/sample.wav)，16 kHz、单声道、16 位 PCM |
| `VOC_TEST_CT2` | `models/asr/whisper/ct2/medium.en/` |
| `VOC_TEST_GGML` | `models/asr/whisper/ggml-large-v3.bin` |
| `VOC_TEST_FUNASR` | `models/asr/funasr/` 下的编码器、Qwen 和 FSMN VAD 权重 |
| `VOC_TEST_GUI` | 默认 `OFF`。桌面测试见[工作台设计与验证](../docs/工作台设计与验证.md) |

缺少样本或模型时，相关测试会显示跳过。核对通过项、跳过项和失败项。要替换样本，可在配置命令中指定 `-DVOC_TEST_AUDIO=D:/samples/test.wav`。

[CT2 翻译调用示例](tests/ct2_translation/main.cpp)是独立的 GPU 接口消费者。可单独构建 `cmake -S code/tests/ct2_translation -B out/build/ct2-check -G Ninja`，再执行 `cmake --build out/build/ct2-check`。运行它需要 DLL、翻译模型目录和输入词元。它与主工程的 ABI 检查各有用途。

## 打包

~~~powershell
cmake --build out/build/voc-ninja --target voc_package --parallel 16
~~~

[发行规则](app/package.cmake)将程序、`libiomp5md.dll`、启用的服务插件、媒体组件、许可和[用户说明](app/README.txt)安装到 `dist/voc/`。模型、训练和用户素材单独管理。CPU 主程序可在无 CUDA 环境下启动。CUDA 服务需要相应驱动和运行库，DirectML 服务使用 Windows 系统组件。

## 可再生成的文件

停止相关构建和测试后，可清理 `out/build/` 下的构建树、`out/gpu/` 中的插件暂存副本及 `out/lib/` 中的中间库。保留实际运行的 `out/bin/` 和需要分发的 `dist/voc/`。重新构建时从配置预设开始。部署检查在独立目录运行，失败时先查看保留的日志和测试输入。

工作台转写缓存位于所选切片输出目录的 `.asr-cache/`。清空后下次分析会重新转写。工程 JSON、切片、训练数据和音色库需要单独保留，尤其是旧版 `out/gui/` 配置与 `out/output_audio/` 下的音频。

## 源码导航

- [架构与验收要求](../docs/mkvoc%20项目目录与架构需求.md)说明 GUI、业务、任务、音频、模型和服务的职责。
- [推理与训练服务](backend/inference/service/)提供 CPU 入口、GPU DLL 加载与能力查询。[模型实现](backend/models/)和[训练实现](backend/training/)都按后端组织。
- [RVC](backend/models/torch/rvc/common/README.md)与 [LongCat](backend/models/torch/longcat/longcat_3.5b/README.md)提供各自的模型与工具说明。
- [文档索引](../docs/README.md)收录现行文档与历史报告。
