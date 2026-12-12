# 声匠工作台开发与测试指南

以下命令均在项目根目录 `mkvoc/` 执行。`code/` 是 CMake 源目录。构建后无参数启动 `voc.exe` 进入 GUI，有参数时由同一程序执行命令。

## 构建 Release

使用 Visual Studio 2026 的 x64 开发者 PowerShell、MSVC、CMake 4.5 或更高版本和 Ninja。项目使用 C++23 模块、`import std;` 和 `/MT` 静态运行库。先确认本地 SDK 已安装。

以下示例使用独立的 `build/voc-ninja` 构建树，产物写入同一目录下的 `artifacts`。后续命令在同一个 PowerShell 会话中执行。使用 Visual Studio 时可直接打开 `code/`，复用它自己的构建树。未指定 `VOC_OUTPUT_ROOT` 的 Release 程序默认在 `out/bin/`。

~~~powershell
$build = Join-Path $PWD 'build/voc-ninja'
$artifacts = Join-Path $build 'artifacts'
$voc = Join-Path $artifacts 'bin/voc.exe'
cmake -S code -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DVOC_OUTPUT_ROOT:PATH=$artifacts" -DBUILD_TESTING=ON
cmake --build $build --target voc_bundle --parallel 8
~~~

[CUDA 检测](backend/inference/backends/gpu.cmake)使用 `find_package(CUDAToolkit 13.3 QUIET)`。[默认组合目标](app/bundle.cmake)始终构建 CPU 主程序。检测成功时，GGML、CT2、Torch、ONNX Runtime 四个 DLL 与主程序在同一张构建图中生成，输出到同一个 `bin/`。检测失败时跳过整组插件，包括 DirectML。构建时无需指定 GPU 开关。只需主程序时使用 `--target voc`。

配置、安装和 ABI 用例共用 `voc_gpu_targets` 清单。重新配置会保留目录里已有的 DLL，部署时按安装清单确定文件范围。设备能力、库的归属和验证范围见[模型推理与训练设备架构](../docs/模型推理与训练设备架构.md)。

### 本地依赖

通过 `-D变量名=路径` 覆盖相应配置。CTranslate2 直接链接本地预编译的 CPU 和 CUDA 静态 SDK。缺少所需的 SDK 时，请在配置前准备对应的库和头文件。MKUI 由 CMake 导入 `Mk::mkui` 的模块接口和配套静态库。

| CMake 变量 | 路径或用途 |
| --- | --- |
| `CPP_LIBS_ROOT` | `C:/Cpp_Libs/mt/lib/Release` |
| `VOC_CT2_CPU_ROOT` | `<CPP_LIBS_ROOT>/ctranslate2-4.9.1-cpu-static-openblas`，主程序使用的 CPU SDK |
| `VOC_CT2_STATIC_ROOT` | `<CPP_LIBS_ROOT>/ctranslate2-4.9.1-static-openblas`，GPU DLL 使用的 CUDA SDK |
| `RVC_FFMPEG_ROOT` | `<CPP_LIBS_ROOT>/ffmpeg-8.1-lgpl-static`，主程序必需的 Release /MT 静态 FFmpeg SDK 和 `LICENSE.txt` |
| `LIBTORCH_ROOT` | `<CPP_LIBS_ROOT>/libtorch` |
| `MKUI_ROOT` | `<CPP_LIBS_ROOT>/mkui`，提供 C++23 模块 `mkui`、目标 `Mk::mkui` 和 `setFontFallbacks` 的本地安装包 |
| `Assimp_DIR` | 从 `<CPP_LIBS_ROOT>/assimp` 自动查找包配置。安装位置不同时可指定配置目录 |
| `GLFW_SOURCE` | `C:/Cpp_Libs/src/glfw-3.5.1` |
| `CUDAToolkit_ROOT` | CMake 自动查找 CUDA Toolkit 13.3 或更高版本，也可指定安装根目录 |
| `ONEMPI_LIB_DIR` | `C:/Program Files (x86)/Intel/oneAPI/compiler/latest/lib` |

ONNX Runtime 1.20.1 的 `onnxruntime.lib` 和 `onnxruntime-directml.lib` 位于 `<CPP_LIBS_ROOT>/onnxruntime/lib/`。前者供 CPU 使用，后者并入 GPU 服务。Sherpa-ONNX 1.12.20 的标点组件静态链接。GGML 版 Whisper、FunASR 和 llama.cpp 共用同版本 GGML。详细版本和设备覆盖见[模型推理与训练设备架构](../docs/模型推理与训练设备架构.md)。

### 媒体编解码

工作台、GSV 和 RVC 使用各自的 WAV 读取入口，其余输入由[内置 FFmpeg](backend/audio/codec/ffmpeg_decode.cpp)按文件内容识别容器。工作台输出目标采样率的单声道音频，模型和数据工具可按需保留源采样率、声道和布局。解码失败直接报告源路径和原因，不调用系统解码器重试。

FFmpeg 静态链接到 `voc.exe`。GPU 服务通过[宿主接口](backend/audio/codec/ffmpeg_api.h)调用同一份实现。更新时一起替换主程序和 GPU 服务。PyMSS 的 [M4A 导出](backend/audio/codec/ffmpeg_m4a.cpp)失败时直接报错。常规变声的压缩格式导出仍使用 Windows 编码器。

## 运行和权重

~~~powershell
& $voc --help
& $voc models
& $voc
& $voc gsv-asr --input .\code\tests\fixtures --out .\output\asr --device auto --language en --no-vad --ct2-model .\models\asr\whisper\ct2\medium.en --precision float32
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
New-Item -ItemType Directory -Path build/slice-check -Force | Out-Null
& $voc slice --raw .\input\audio --out .\build\slice-check\slices --preset high --asr-cache .\build\slice-check\cache --diagnostics .\build\slice-check\alignment.tsv
~~~

`slice` 默认使用 `standard`，可选 `quick`、`standard`、`high`。复测时固定模型版本、设备、预设及语音检测参数。每段输出 `source.wav`、`source.txt` 和 `from.txt`。无原稿素材可在[工作台](../docs/工作台设计与验证.md#音色工坊的切片编辑)走独立识别。

## 回归测试

`BUILD_TESTING=ON` 注册用例。按需构建相应的检查程序，运行指定的用例。部署场景依赖 `voc.exe`，GPU 接口场景还需要对应的 DLL。

~~~powershell
cmake --build $build --target voc_training_policy_checks
ctest --test-dir $build -R '^training[.]policy$' --output-on-failure

cmake --build $build --target voc_bundle voc_runtime_checks
ctest --test-dir $build -R '^runtime$' --output-on-failure
ctest --test-dir $build -R '^deployment[.]minimal$' --output-on-failure
ctest --test-dir $build -R '^abi[.]voc_.*_gpu$' --output-on-failure
~~~

[训练策略](tests/training/policy.cpp)覆盖批次、采样、取消、学习率、AMP 选择与断点规则。[GPU 接口](tests/integration/runtime_checks.cpp)检查加载、导出和能力匹配。只有启用 GPU 目标时才会注册四项 ABI 用例。训练数值、模型精度和性能需要另行对照。

[部署场景](tests/integration/deployment.cmake)还包括 `workspace`、`ct2`、`ggml`、`funasr` 和可选的 `gui`。将示例中的 `minimal` 换为目标场景名即可单独执行。[测试配置](tests/CMakeLists.txt)定义以下输入。

| 配置变量 | 默认输入 |
| --- | --- |
| `VOC_TEST_AUDIO` | [code/tests/fixtures/sample.wav](tests/fixtures/sample.wav)，16 kHz、单声道、16 位 PCM |
| `VOC_TEST_CT2` | `models/asr/whisper/ct2/medium.en/` |
| `VOC_TEST_GGML` | `models/asr/whisper/ggml-large-v3.bin` |
| `VOC_TEST_FUNASR` | `models/asr/funasr/` 下的编码器、Qwen 和 FSMN VAD 权重 |
| `VOC_TEST_GUI` | 默认 `OFF`。桌面测试见[工作台设计与验证](../docs/工作台设计与验证.md) |

缺少样本或模型时，相关测试会显示跳过。核对通过项、跳过项和失败项。要替换样本，可在配置命令中指定 `-DVOC_TEST_AUDIO=D:/samples/test.wav`。

[CT2 翻译调用示例](tests/ct2_translation/main.cpp)是独立的 GPU 接口消费者。可单独构建 `cmake -S code/tests/ct2_translation -B build/ct2-check -G Ninja`，再执行 `cmake --build build/ct2-check`。运行它需要 DLL、翻译模型目录和输入词元。它与主工程的 ABI 检查各有用途。

## 打包

~~~powershell
cmake --build $build --target voc_package --parallel 16
~~~

[发行规则](app/package.cmake)将程序、`libiomp5md.dll`、启用的服务插件、第三方许可和[用户说明](app/README.txt)安装到 `dist/voc/`。`LICENSE.FFmpeg.txt` 与主程序同级，无需单独的媒体 DLL。模型、训练和用户素材单独管理。CPU 主程序可在无 CUDA 环境下启动。CUDA 服务需要相应驱动和运行库，DirectML 服务使用 Windows 系统组件。

## 增量构建与发布清单

复用同一工具链和构建目录，保留 Ninja 的模块依赖和对象文件。若 MSVC 大量输出“注意: 包含文件”，应先核对 `CMakeFiles/rules.ninja` 中的 `msvc_deps_prefix` 与编译器输出的编码，再用 `ninja -C <构建目录> -t deps <对象路径>` 查看已包含项目头的对象。若记录为空，修改头文件后可能漏编。打包目标仅安装本次配置启用的插件，`dist/.voc-files` 记录安装文件。输出目录及发布目录可能含历史文件，分发前需按清单确认范围。部署检查在独立目录运行，失败时先查看保留的日志和测试输入。
