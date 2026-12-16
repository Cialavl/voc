# 声匠工作台开发与测试指南

预设命令在 `code/` 下执行。其他示例默认从仓库根目录 `mkvoc/` 开始。`code/` 是 CMake 源目录。构建后无参数启动 `voc.exe` 进入 GUI，有参数时由同一程序执行命令。

从 [App](app/gui/application.cpp) 开始阅读桌面端代码，接着看[主窗口](app/gui/windows/main_window.cpp)和 [Builder 控件声明](app/gui/windows/main_layout.ixx)。页面目录、标注窗口和桌面用例见[工作台设计与验证](../docs/工作台设计与验证.md)。

## 构建 Release

使用 Visual Studio 2026 的 x64 开发者 PowerShell、MSVC、CMake 4.5 或更高版本和 Ninja。项目使用 C++23 模块、`import std;` 和 `/MT` 静态运行库。先确认本地 SDK 已安装。

### 使用 CMake 预设

[预设文件](CMakePresets.json)保留两套 Ninja Release 构建树。`default` 用于应用和桌面验证，`backend` 用于独立后端开发，不加载 MKUI。构建和测试默认最多并行执行四项任务，手动构建时可用 `--parallel 2` 降低内存占用。

在 VS Code 的 CMake Tools 中先选 Configure，再选 Build 第一行的预设。第二行选 **[Targets In Preset]**。这里若保留手动指定的 `install` 或其他目标，会覆盖第一行的选择。内部库、GPU 插件、SDK 和测试程序仍可在相应分组中单独选择。

| Configure | Build | 目标 | 用途 |
| --- | --- | --- | --- |
| 应用程序 `default` | 构建应用 `default` | `all` | 编译主程序和启用的 GPU 插件 |
| 应用程序 | 构建测试 `checks` | `voc_checks` | 编译检查程序和测试夹具 |
| 应用程序 | 安装应用 `install` | `install` | 构建后安装应用 |
| 后端开发 `backend` | 构建后端 `backend` | `all` | 构建后端库和启用的插件 |
| 后端开发 | 构建测试 `backend-checks` | `voc_checks` | 编译后端检查程序 |
| 后端开发 | 安装 SDK `sdk` | `tvlib_install` | 安装 tvlib 开发文件 |

在 `code/` 目录执行以下命令。测试预设只负责运行，首次运行前需构建应用及测试程序。

~~~powershell
cmake --preset default
cmake --build --preset default
cmake --build --preset checks
ctest --preset default
~~~

`ctest --preset default` 排除需要桌面会话的 `deployment.gui`。`ctest --preset full` 运行全部已注册用例，含窗口捕获。二者共享 `code/out/build/default` 和 `code/out/artifacts/default`。应用预设已开启 `VOC_TEST_GUI`，直接对该构建树运行未筛选的 CTest 也会启动桌面应用。`deployment.gui` 除三种启动尺寸的页面截图外，还会在独立进程中逐帧实时缩放主窗口（`VOC_GUI_RESIZE_CHECK=1`），覆盖中间尺寸、紧凑断点、字号稳定、最小窗口约束和恢复尺寸。

验证或发布时可以在 `code/` 运行以下任一工作流，也可以在 CMake Tools 的 Workflow 中选择同名入口。

~~~powershell
cmake --workflow --preset verify    # 完整验证，依次配置、构建应用、构建测试、运行完整测试
cmake --workflow --preset release   # 发布应用，完整验证通过后继续安装
~~~

工作流遇到失败会停止。缺测试素材时，相关部署用例可能报告 `Skipped`，发布前还需核对跳过列表。只想更新本地应用时，在已配置的应用构建树中执行 `cmake --build --preset install`，该命令不会运行测试。

独立后端开发使用 `code/out/build/backend` 和 `code/out/artifacts/backend`。在 `code/` 下执行以下命令。

~~~powershell
cmake --preset backend
cmake --build --preset backend
cmake --build --preset backend-checks
ctest --preset backend
~~~

`voc_checks` 由 [tests/CMakeLists.txt](tests/CMakeLists.txt) 统一维护。新增检查程序时用 `voc_add_check(目标名 源文件)` 创建目标，声明链接库，再用 `add_test` 登记自动用例。手动检查程序也可加入聚合构建目标。

### 使用独立构建目录

以下示例回到仓库根目录执行，复用 `build/voc-ninja` 和其中的 `artifacts`。直接调用 CMake 且未指定 `VOC_OUTPUT_ROOT` 时，Release 默认输出到 `out/bin/`。

~~~powershell
$build = Join-Path $PWD 'build/voc-ninja'
$artifacts = Join-Path $build 'artifacts'
$voc = Join-Path $artifacts 'bin/voc.exe'
cmake -S code -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DVOC_OUTPUT_ROOT:PATH=$artifacts" -DBUILD_TESTING=ON
cmake --build $build --target voc_bundle --parallel 4
~~~

[CUDA 检测](CMakeLists.txt)在顶层使用 `find_package(CUDAToolkit 13.3 QUIET)`（`CUDA::*` 导入目标对全部子目录可见）；[GPU 插件组装](backend/inference/backends/CMakeLists.txt)定义 `voc_gpu_targets` 与 `voc_add_gpu_engine`。[默认组合目标](app/CMakeLists.txt)的 `voc_bundle` 始终构建 CPU 主程序。检测成功时，GGML、CT2、Torch、ONNX Runtime 四个 DLL 与主程序在同一张构建图中生成，输出到同一个 `bin/`。检测失败时跳过整组插件，包括 DirectML。构建时无需指定 GPU 开关。只需主程序时使用 `--target voc`。

同一构建目录内，[顶层 CMake](CMakeLists.txt) 通过 `CXX_LINKER_LAUNCHER` 让 `voc_torch_gpu.dll` 与 `voc.exe`、GGML、CT2 和 ONNX Runtime 三个插件错开链接。主程序和这三个插件仍可互相并行。源码编译、静态库归档和测试程序的调度保持不变。单独构建某个目标不会因此带出其他插件。锁和启动脚本保存在构建目录的 `CMakeFiles/` 下，链接进程结束后自动释放锁。

静态 LibTorch 通过静态初始化注册算子。[Torch 链接配置](backend/inference/backends/torch/CMakeLists.txt) 保留了 `/WHOLEARCHIVE`。当前 SDK 的 `share/cmake/Torch/TorchConfig.cmake` 在静态 CUDA 分支对 `torch`、`torch_cpu`、`torch_cuda` 和 `c10_cuda` 使用全量链接，项目还对 `c10` 使用了该选项。调整这些选项时需要检查实际推理和训练所需的算子是否可用。

配置、安装和 ABI 用例共用 `voc_gpu_targets` 清单。重新配置会保留目录里已有的 DLL，部署时按安装清单确定文件范围。设备能力、库的归属和验证范围见[模型推理与训练设备架构](../docs/模型推理与训练设备架构.md)。

源码树只保留各模块 `CMakeLists.txt` 与 `CMakePresets.json`：原先独立的 `.cmake` 片段（`msvc.cmake`、各目录的 `gpu.cmake`/`cpu.cmake`/`dependencies.cmake`/`interfaces.cmake`/`components.cmake`/`script.cmake` 等）已合并回所属目录的 `CMakeLists.txt`，部署与安装脚本在配置期生成到构建目录。

只验证后端库和控制台测试时，可在独立构建目录配置 `-DVOC_BUILD_APP=OFF`。该模式不加载 `Mk::mkui`、不生成 `voc.exe`，也不注册依赖主程序的部署场景；默认值为 `ON`，不影响完整桌面构建。

~~~powershell
$backendBuild = Join-Path $PWD 'build/voc-backend-cli-msvc'
cmake -S code -B $backendBuild -G Ninja -DCMAKE_BUILD_TYPE=Release `
  "-DVOC_OUTPUT_ROOT:PATH=$backendBuild/artifacts" -DBUILD_TESTING=ON -DVOC_BUILD_APP=OFF
cmake --build $backendBuild --parallel 4
~~~

### 本地依赖

通过 `-D变量名=路径` 覆盖相应配置。CTranslate2 直接链接本地预编译的 CPU 和 CUDA 静态 SDK。缺少所需的 SDK 时，请在配置前准备对应的库和头文件。工作台直接链接 SDK 导出目标 `Mk::mkui`，由 CMake 处理公开模块与传递依赖；构建配置、工具链和 CRT 须与 SDK 匹配。当前 MKUI 使用 SDL3 创建窗口，由 Vulkan 渲染。运行图形界面需要支持 `VK_EXT_swapchain_maintenance1` 呈现栅栏的 Vulkan 显卡驱动，与推理是否使用 CUDA 无关。主程序延迟加载 `vulkan-1.dll`，命令行和无窗口任务无需初始化图形环境。

| CMake 变量 | 路径或用途 |
| --- | --- |
| `CPP_LIBS_ROOT` | `C:/Cpp_Libs/mt/lib/Release` |
| `VOC_CT2_CPU_ROOT` | `<CPP_LIBS_ROOT>/ctranslate2-4.9.1-cpu-static-openblas`，主程序使用的 CPU SDK |
| `VOC_CT2_STATIC_ROOT` | `<CPP_LIBS_ROOT>/ctranslate2-4.9.1-static-openblas`，GPU DLL 使用的 CUDA SDK |
| `RVC_FFMPEG_ROOT` | `<CPP_LIBS_ROOT>/ffmpeg-8.1-lgpl-static`，主程序必需的 Release /MT 静态 FFmpeg SDK 和 `LICENSE.txt` |
| `LIBTORCH_ROOT` | `<CPP_LIBS_ROOT>/libtorch` |
| `MKUI_ROOT` | `<CPP_LIBS_ROOT>/mkui`，使用 `SDL3_VULKAN` 后端的 C++23 模块安装包 |
| `SDL3_DIR` | `<CPP_LIBS_ROOT>/SDL3/cmake`，提供 SDL3 3.4.22 的 `SDL3::SDL3-static` 目标 |
| `Vulkan_ROOT` | `C:/VulkanSDK/1.4.363.1`，包含 Vulkan 头文件和 `vulkan-1.lib` 的 SDK 根目录 |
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

后端检查均为控制台程序，可单独构建后在 `VOC_BUILD_APP=OFF` 构建树中运行完整套件：

~~~powershell
cmake --build $backendBuild --target voc_checks --parallel 4
ctest --test-dir $backendBuild --output-on-failure
python -B code/tools/check_architecture.py
~~~

| CTest 用例 | 检查范围 |
| --- | --- |
| `backend.architecture` | [架构静态门禁](tools/check_architecture.py)：十一类规则——跨层 import/链接、公共模块第三方类型、training 层 Boost 头（`ARCH-TRAIN-BOOST`）、`compute/gsv/contracts` 的 `@layer` 分层（`ARCH-GSV-LAYER`）；已登记债务见脚本 baseline，新增越界退出非零 |
| `backend.build_registration` | 部署用例登记契约（R09）：顶层 `code/CMakeLists.txt` 在 `add_subdirectory(app)` 之后、`if (BUILD_TESTING AND TARGET voc)` 内登记场景，场景清单为 0/5/6（`VOC_BUILD_APP`/`VOC_TEST_GUI`），`tests/CMakeLists.txt` 不再自行登记 `deployment.*`；同时核对配置期生成到 `<构建目录>/tests/deployment.cmake` 的脚本仍含三种结果标记。纯 `cmake -P` 文本核对，不配置不构建 |
| `backend.torch_parallel` | 不依赖模型的 CPU 双副本测试，覆盖设备列表、参数广播、平均梯度、缺失梯度与同步失败传播 |
| `backend.audio` | WAV 降采样抗混叠、通带保留、非法目标采样率与 WAV 路由 |
| `backend.audio_batch` | 音频批次纯规则：目录发现排序去重、非法输入/取消、输出重名后缀、输入复用/同目录拒绝、成功/失败/取消/空批 |
| `backend.refactor` | 通用 `tasks::Job`、ASR 缓存 v5（目录指纹、损坏/篡改、真实模型元数据）、加载器基础诊断 |
| `backend.loader` | 加载失败注入：禁用、未知后端、非法候选、缺 DLL/握手/导出、ABI 拒绝、成功清诊断、缓存与线程隔离 |
| `backend.host_checks` | Whisper token 容量扩容规则、辅助 ASR 显式 CUDA 取消重建状态机 |
| `backend.training` | RVC 检查点目录纯规则、临时目录/中文路径、AMP GradScaler 校验与状态转移、保存/恢复一致性 |
| `backend.rvc_device` | RVC 实时设备策略、执行设备 token、成功/失败/批量设备回报和插件 ABI 结果转换 |
| `backend.rvc_service` | RVC 纯规则：说话人校验/越界、批处理扩展名、覆盖/冲突、采样率、融合 alpha（含 NaN）、f0 |
| `backend.workflow_ownership` | AppLog/AppFeedback 所有权与 RvcModelToolController 假 Runner 状态机（校验、日志/审计、取消、进度、成功/失败/取消终态） |
| `backend.workflows` | 工作流纯规则：LongCat 进度/ETA/分段、RVC 单批量计划与设备映射、实时配置映射、GSV 请求与权重校验、结果目录扫描 |
| `backend.gsv_training` | GSV 训练切片 C 业务门面/端口合同：假后端分派、stop/progress/结果/异常透传、业务 PublicationHooks 发布与清理、日志目录 |
| `backend.rvc_training` | RVC 训练切片 C 业务门面/端口合同：假后端分派、事件透传、缺失后端诊断与异常映射、注册表、纯路径规则 |
| `backend.job_runners` | TrainingJob、FactoryRunner、DataJob、SeparationJob、GSV Runner 迁入 `tasks::Job` 后的失败/重启/取消/析构与事件语义 |
| `backend.gsv_contract` | R19(2)：模块 `gsv` 兼容门面仍重导出 `gsv.contracts`/`gsv.service`；纯值类型默认值、服务请求/事件、插件 ABI 结构类型可见（不链接模型运行时、不加载模型） |
| `backend.longcat_service` | LongCat 强类型服务会话：加载/合成事件、模型复用、取消后再用、卸载、析构汇合（假后端，不依赖权重） |
| `training.policy` | GSV/RVC 训练规则、续训、AMP 选择、S1/S2 发布与清理纯策略计划 |
| `runtime` | 既有运行库/音频/模型/推理接口与独立页面检查 |

ASR 缓存 v5 的键包含 CT2 目录相对路径、文件身份、字节数、mtime 与内容采样摘要，小文件全量纳入摘要；目录遍历失败、权限错误或符号链接子树会禁用缓存而不是给出部分 key。旧缓存文件不删除，但不会被新版本命中。架构门禁当前 baseline 为 157 条/836 次（`ARCH-WF-SRC`、`ARCH-SVC-*`、`ARCH-TRAIN-LINK`、`ARCH-MODEL-IMPORT`、`ARCH-MODEL-LINK` 已清零；剩余 WF-LINK 14 条与公共第三方类型 143 条/822 次见报告），只是已登记的现存债务清单，不是完成度或合规率证明。

### 架构门禁的统计口径与例外

`python -B code/tools/check_architecture.py` 是只读静态扫描（不编译、不导入被扫代码），`backend.architecture` 直接运行它。统计含义：

| 统计项 | 数量 | 口径 |
| --- | --- | --- |
| `ARCH-WF-LINK` 条数 | 14 | workflows 的 `CMakeLists.txt` 中一条“workflows target → 实现层 target”的直接链接边；同一 target 的两条边分别计数 |
| `ARCH-PUB-TYPE` 条数 / 次数 | 143 / 822 | 按（公共模块接口单元, 第三方类型族, 符号令牌）分组；次数是该令牌在代码区的出现次数（含 `::` 限定符与接口单元内的辅助声明），同一文件同一令牌新增一次使用就会超过登记值 |

`ARCH-WF-SRC`、`ARCH-SVC-INCLUDE`、`ARCH-SVC-TYPE`、`ARCH-TRAIN-LINK`、`ARCH-MODEL-IMPORT`、`ARCH-MODEL-LINK` 当前为 0。本次审计新增的 `ARCH-TRAIN-BOOST`（training 层不得直接 include Boost）与 `ARCH-GSV-LAYER`（`compute/gsv/contracts` 下每个模块单元必须声明 `@layer`）同样从 0 开始，不是靠放宽 baseline 过关。

新增 `ARCH-TORCH-GENERIC` 检查 [通用 Torch 后端](backend/inference/backends/torch/) 的文件路径、源码、导入、头文件和 CMake 依赖。模型族名称来自 [models/torch](backend/models/torch/)。新模型的推理与训练实现放在对应模型目录，服务层组装插件，通用后端只提供可复用能力。

允许链接的**契约 target** 写在脚本顶部的显式允许表里（`WORKFLOW_ALLOWED_CONTRACT_TARGETS`、`TRAIN_ALLOWED_MODEL_CONTRACTS`，例如 `voc_rvc_paths`、`voc_rvc_index_contracts`、`voc_gsv_frontend_types`）；实现 target 只允许由组合根（`voc`、`voc_training_gpu_adapters`、`voc_rvc_training_backend` 等）链接。迁移中的例外逐条登记在 baseline（例如 `models/torch/rvc/common/CMakeLists.txt` 的 RVC 开发者测试目标链接 `voc_gpu_runtime`，默认 `RVC_BUILD_DEV_TESTS=OFF`）。

`ARCH-MODEL-LINK` 只检查 CMake 解析出的**直接依赖边**，不做传递闭包：例如 `voc_audio_models` 直接链接 `voc_onnxruntime_cpu`，后者再 `PRIVATE` 链接 `voc_gpu_runtime`，这条间接路径不会单独报错；允许的适配器边界按直接边登记。脚本也不覆盖页面/CLI 调用路径、任务时序、ABI 参数布局和输出正确性，这些需要各自的运行证据。

### 证据状态（构建、部署与历史资料）

- **应用模块已适配新版 MKUI 并通过桌面复验（2026-12-15 后续更新）**：后端审计当时，本机 MKUI SDK 更新后的 `Mk::window`/`Mk::ui::component` 旧用法曾使 `app` 目标在 [platform_api.ixx](app/gui/platform/platform_api.ixx) 处编译失败。随后应用模块完成 `Mk::Window<T>` / `Mk::View<T>` / `Mk::ui::customWidget` 与异步配置后的延迟页面绑定迁移，`cmake --build code/out/build/default --target voc --parallel 4` 构建通过；以 `-DVOC_TEST_GUI=ON` 重新配置后 `deployment.*` 登记 6 项，最终二进制连续两次通过 `deployment.gui`（24.89 秒、24.66 秒；两轮 34/32 张截图、exit 0、`PASS: deployment.gui`）。普通事件驱动启动冒烟也达到绑定后的导航标题并正常关闭。实现与证据见[应用模块 MkUI 适配验证报告](../docs/应用MKUI适配验证报告-2026-12-15.md)；本轮未重建全部 GPU 插件或运行打包/真实推理/训练，后端审计报告中的历史失败状态保留不改。
- **文档索引中的三份 2026-12-15 历史审计资料在本地缺失**：`docs/backend-refactor-audit-closure-report.md`、`docs/backend-refactor-final-report.md`、`docs/backend-refactor-iteration-1.md` 不在当前工作区。[docs/README.md](../docs/README.md) 已改指现存快照（[后端设计与需求一致性审查报告](../docs/后端设计与需求一致性审查报告-2026-12-15.md)）并标注历史快照缺失。该报告记录的是源码级审查，不含构建、CTest、推理或训练执行证据。

部署场景脚本与登记自检脚本的正文维护在 [tests/CMakeLists.txt](tests/CMakeLists.txt)，配置期写入 `<构建目录>/tests/deployment.cmake` 与 `check_build_registration.cmake`（源码树不再保留独立 `*.cmake` 脚本）。部署用例在顶层 [code/CMakeLists.txt](CMakeLists.txt) 的 `add_subdirectory(app)` **之后**、`if (BUILD_TESTING AND TARGET voc)` 内登记，此时 `voc` 目标已存在（旧位置在 `tests/CMakeLists.txt` 内、目标创建前求值，桌面配置下 0 个 `deployment.*` 用例被登记）。预期数量：`VOC_BUILD_APP=OFF` → 0；`ON` 且 `VOC_TEST_GUI=OFF` → 5（`workspace minimal ct2 ggml funasr`）；`ON` 且 `VOC_TEST_GUI=ON` → 6（另加 `gui`）。`backend.build_registration` 静态核对登记位置、清单与生成的场景脚本标记。将示例中的 `minimal` 换为目标场景名即可单独执行。测试输入仍在 [tests/CMakeLists.txt](tests/CMakeLists.txt) 定义：

| 配置变量 | 默认输入 |
| --- | --- |
| `VOC_TEST_AUDIO` | [code/tests/fixtures/sample.wav](tests/fixtures/sample.wav)，16 kHz、单声道、16 位 PCM |
| `VOC_TEST_CT2` | `models/asr/whisper/ct2/medium.en/` |
| `VOC_TEST_GGML` | `models/asr/whisper/ggml-large-v3.bin` |
| `VOC_TEST_FUNASR` | `models/asr/funasr/` 下的编码器、Qwen 和 FSMN VAD 权重 |
| `VOC_TEST_GUI` | 默认 `OFF`。桌面测试见[工作台设计与验证](../docs/工作台设计与验证.md) |

缺少样本或模型时，相关测试会显示跳过。核对通过项、跳过项和失败项。场景脚本用三种标记区分结果：`SKIP: missing ...`（缺素材，CTest 记为 skipped）、`ZERO-HIT: ...`（命令正常退出但没有命中、日志为空，按失败处理）、`PASS: deployment.<场景>`（全部断言通过后的终态标记）；其余断言失败直接退出非零。按名称筛选用例时若一个都没选中（例如把 `deployment` 写成 `deploy`），CTest 会报告没有找到测试，不要把它当成通过——先用 `ctest -N -R "^deployment[.]"` 核对登记数。要替换样本，可在配置命令中指定 `-DVOC_TEST_AUDIO=D:/samples/test.wav`。

[CT2 翻译调用示例](tests/ct2_translation/main.cpp)是独立的 GPU 接口消费者。可单独构建 `cmake -S code/tests/ct2_translation -B build/ct2-check -G Ninja`，再执行 `cmake --build build/ct2-check`。运行它需要 DLL、翻译模型目录和输入词元。它与主工程的 ABI 检查各有用途。

## 分层收敛（R19）

本轮只做可静态核对的层次调整，不改数值内核、不改公共调用方式：

- **RVC 数据集清单编解码器**：从 `backend/training/torch/rvc/common/training_manifest.cpp` 移到 [backend/models/torch/rvc/common/src/io/training_manifest.cpp](backend/models/torch/rvc/common/src/io/training_manifest.cpp)。它只做 JSON 编解码（Boost.JSON 只出现在该文件与 `voc_json`），由独立目标 **`voc_rvc_manifest`** 编译，链接方（`rvc_train`、`voc_training_policy_checks`）与模块名 **`voc.data.rvc_manifest`** 不变，接口单元仍在 [compute/rvc/manifest.ixx](backend/compute/rvc/manifest.ixx)。`training/` 目录因此不再直接 include Boost，`ARCH-TRAIN-BOOST` 规则守住该约束。
- **GSV 契约模块**：`compute/gsv/contracts/gsv_api.ixx` 拆成三层，全部仍由目标 `voc_gsv_contracts` 导出：
  - [gsv_contracts.ixx](backend/compute/gsv/contracts/gsv_contracts.ixx) → 模块 **`gsv.contracts`**，`@layer pure-contract`：`CacheDitOptions`、`SemanticStreamingOptions`、`Stage`/`Level`/`Fp16Mode`；
  - [gsv_service_api.ixx](backend/compute/gsv/contracts/gsv_service_api.ixx) → 模块 **`gsv.service`**，`@layer service-api`（`Request`/`Events`/`Result`/`Status`/`Engine`/`Runner`/`i18n`）加 `@layer adapter-abi`（`gsv_ctc_*`、`gsv_gpu_*`、`GsvGpu*`）；
  - [gsv_api.ixx](backend/compute/gsv/contracts/gsv_api.ixx) 变成兼容门面：仍是模块 **`gsv`**，`export import gsv.contracts;` / `export import gsv.service;`，保留 `gsv::model::identify_v5_checkpoint` 声明。既有 `import gsv;` 与 `export import gsv;` 调用方源码不变。
  - [cache.ixx](backend/compute/gsv/contracts/cache.ixx) 与 [core/core_api.ixx](backend/compute/gsv/contracts/core/core_api.ixx) 分别标注 `@layer service-api`（缓存键查询文件身份，属于服务适配）与 `@layer model-runtime`（模型运行时音频/日志/WAV 辅助）。`ARCH-GSV-LAYER` 规则要求该目录下每个模块单元声明 `@layer` 且与声明内容一致。

## 安装应用与 SDK

在 `code/` 中选择对应命令。应用和 SDK 使用不同的安装组件与目录。

| 命令 | 安装组件 | 默认路径 |
| --- | --- | --- |
| `cmake --build --preset install` | `VocRuntime` | 仓库的 `dist/voc/` |
| `cmake --build --preset sdk` | `TvlibSDK` | `C:/Cpp_Libs/mt/lib/Release/tvlib/` |

应用安装前先配置 `default`，SDK 安装前先配置 `backend`。主工程的普通 `install` 排除 SDK，后端配置没有应用可安装。`tvlib_install` 会构建所需静态库，再安装库、C++ 模块和 `find_package(tvlib)` 使用的 CMake 文件。独立构建 [tvlib](backend/models/torch/longcat/longcat_3.5b/README.md) 时仍可直接使用其 `install`。

可分别在配置时指定 `-DCMAKE_INSTALL_PREFIX=...` 和 `-DTVLIB_INSTALL_PREFIX=...`。对已构建的产物临时试装时，可从仓库根目录使用以下命令。`cmake --install` 不会先编译。

~~~powershell
cmake --install $build --prefix "$build/stage/app"
cmake --install $backendBuild --component TvlibSDK --prefix "$backendBuild/stage/sdk"
~~~

**旧配置迁移**。`package` 构建预设及 `voc_package` 目标已并入 `install`。旧 `desktop-tests` 配置改用 `default` 配置加 `full` 测试。重新配置时，主工程会将旧默认前缀 `<CPP_LIBS_ROOT>/tvlib` 或 `C:/Program Files (x86)/voc` 迁移到 `dist/voc`，保留其他自定义安装路径。旧目录不会被自动清空。

[发行规则](app/CMakeLists.txt)（原 `package.cmake` 已合并到此）将程序、`libiomp5md.dll`、启用的服务插件、第三方许可和[用户说明](app/README.txt)安装到 `dist/voc/`。`LICENSE.FFmpeg.txt` 与主程序同级，无需单独的媒体 DLL。模型、训练和用户素材单独管理。CPU 主程序可在无 CUDA 环境下启动。CUDA 服务需要相应驱动和运行库，DirectML 服务使用 Windows 系统组件。
### 版本声明、构建输入、随包文件与运行前提

这四类信息经常被混用，核对发行包时请分开记录：

| 类别 | 当前事实 | 不能据此推断什么 |
| --- | --- | --- |
| 版本声明 | 工程版本为 `project(voc VERSION 1.1.0)`；GGML / llama.cpp 的 SDK 目录默认名 `llamacpp-funasr-cpu-803b7fca`，配套库名为 `llama-1.1.1-dev-87fc32a5.lib`；二者都是 SDK 打包命名 | 目录名与库名含的提交号可能来自不同构建批次，不能据此断言实际二进制对应哪个 GGML 提交 |
| 构建输入 | CUDA 检测为 `find_package(CUDAToolkit 13.3 QUIET)`，命中才启用四个 GPU 插件；`CPP_LIBS_ROOT`、`LIBTORCH_ROOT`、`VOC_CT2_*_ROOT`、`RVC_FFMPEG_ROOT`、`MKUI_ROOT` 等决定实际链接的 SDK | 头文件一致性检查只覆盖 `models/ggml/whisper/CMakeLists.txt` 比对五份 GGML 头文件 SHA-256 并链接通用库名；不校验磁盘二进制是否同一提交，也不覆盖 CUDA 架构数量 |
| 随包文件 | [发行规则](app/CMakeLists.txt)安装主程序、`libiomp5md.dll`、本次配置启用的插件、第三方许可与[用户说明](app/README.txt)；部分 CUDA 运行库（`cublas64_13`、`cublasLt64_13`、`cudart64_13`、`nvrtc*`）为 `OPTIONAL` 安装；`dist/.voc-files` 只记录本次安装清单并保留历史文件 | 安装脚本使用 `OPTIONAL` 不代表发行包一定缺件；旧目录残留或开发机已有运行库也会让本地验证看起来完整 |
| 运行前提 | [插件能力检查](backend/inference/service/runtime/gpu_abi/exports.cpp)按能力探测：CT2 视为可用；ORT 需要 `DirectML.dll`；其余需要 `nvcuda.dll` 与 `cublas64_13.dll`，FunASR 还需 `cublasLt64_13.dll`，Torch 还需 cuBLAS-Lt / cuDNN 9 / cuFFT / cuSPARSE / cuSOLVER / NVRTC；缺件时禁用对应插件并给出诊断，而不是崩溃 | 缺少插件时 CPU 主程序仍可启动；不要把“插件不可用”当作“程序损坏”。DirectML 由 Windows 系统组件提供，不在随包清单内 |

## 增量构建与发布清单

复用同一工具链和构建目录，保留 Ninja 的模块依赖和对象文件。若 MSVC 大量输出“注意: 包含文件”，应先核对 `CMakeFiles/rules.ninja` 中的 `msvc_deps_prefix` 与编译器输出的编码，再用 `ninja -C <构建目录> -t deps <对象路径>` 查看已包含项目头的对象。若记录为空，修改头文件后可能漏编。应用安装仅包含本次配置启用的插件，默认发行目录的 `dist/.voc-files` 记录安装文件。输出目录及发布目录可能含历史文件，分发前需按清单确认范围。部署检查在独立目录运行，失败时先查看保留的日志和测试输入。

## 附：本次后端审计修复的契约变更（Lead 汇总）

> 本节汇总本轮（2026-12-15）针对[后端设计与需求一致性审查报告](../docs/后端设计与需求一致性审查报告-2026-12-15.md) R01–R22 / D01–D04 的契约变化；构建、CTest、ABI 加载与配置证据见[后端审计修复验证报告](../docs/后端审计修复验证报告-2026-12-15.md)。

| 范围 | 变化（已核实部分） | 兼容性 |
| --- | --- | --- |
| R09 构建注册 | 部署用例登记移到顶层 [code/CMakeLists.txt](CMakeLists.txt) 中 `add_subdirectory(app)` 之后的 `if (BUILD_TESTING AND TARGET voc)` 块；场景/自检脚本由 `tests/CMakeLists.txt` 在配置期生成到构建目录；新增 CTest `backend.build_registration` 静态核对 0/5/6 与生成脚本标记 | 无公共 API 变化；`VOC_BUILD_APP=OFF` 仍为 0 个 `deployment.*` |
| R19 清单编解码器 | 源码移至 `backend/models/torch/rvc/common/src/io/training_manifest.cpp`；目标 `voc_rvc_manifest`、模块 `voc.data.rvc_manifest` 名称不变 | 链接方与 `import` 语句不变 |
| R19 GSV 契约 | 新增模块 `gsv.contracts`（纯值类型）与 `gsv.service`（推理服务接口 + 插件 C ABI）；模块 `gsv` 保留为兼容门面并 `export import` 两者 | 既有 `import gsv;`/`export import gsv;` 源码不变；`gsv_api.ixx` 仍属 `voc_gsv_contracts` |
| R19 校验规则 | `check_architecture.py` 新增 `ARCH-TRAIN-BOOST`、`ARCH-GSV-LAYER`（当前均 0 违规，baseline 仍为 157 条/836 次） | 无代码契约变化 |
| R08 切片/工程导出原子性（WS4 提供，本节未逐行复核实现） | `SliceProject` 新增结构化结果 `SliceExportReport{total,staged,failed,committed,manifest_written,failures[path,reason]}` 与 `StagedOutput`（同目录临时文件 → 全部成功 → 备份+整批替换；失败回滚清理）；既有 `bool export_longcat/export_gsv/export_voice_pack` 保留为兼容包装并新增带 report 的重载；`save_json` 改临时文件+替换；清单文本/说话人/语种含换行或竖线时拒绝并给段号；音色包 `profile.pt` 与全部文本都成功才提交 | 旧 bool 接口保留（语义变为“整批成功才真”）；需要成功/失败计数的调用方改用 report 重载 |
| R12 音色包可用条件（WS4 提供） | 纯规则移到 audio 契约模块 `voc.longcat.profile`（[audio/longcat/profile.ixx](backend/audio/longcat/profile.ixx)：`VoiceAssetFacts`/`VoiceAssetAssessment`/`assess_voice_assets`）；`can_synthesize` = `profile.pt` 可读 + 非空 `source.txt`，`can_preview` = 存在 `source.wav`；`VoiceProfile::usable()` 改为 = `can_synthesize()`，新增 `can_preview()`/`synthesize_hint()`/`preview_hint()`；LongCat 服务加载前用同一规则预检并返回“音色包不可用：<原因>” | `usable()` 语义收窄（旧实现错误要求 `source.wav`）；`voc_assets` 与 `voc_longcat_service_core` 改链 audio 层 `voc_longcat_profile_api`（ARCH-WF-LINK 白名单），不再链服务实现 |
| R15 LongCat 资产身份（WS4 提供） | `SessionSnapshot` 增 `assets_changed`；模型资产（模型目录相关文件、全部 `dit_lt*_pkg`，大小+修改时间+内容摘要）与参考资产（仅 `profile.pt`+`source.txt` 全量摘要，`source.wav` 不参与）保存身份；同路径内容变化时 `synthesize` 返回 `ModelMismatch` 并提示重新加载，随后 `load` 强制卸载重载；仅换试听 wav 不重载；新模块 `voc.inference.longcat.assets`（`longcat_assets.ixx/.cpp`）承载身份计算 | 新增失败态 `ModelMismatch`；`longcat_service_checks`/`workshop_checks` 的假后端与断言同步更新 |
| R01 RVC 插件版本化 ABI | `gpu_abi_api.ixx` 增 `VOC_RVC_GPU_API_VERSION = 2u` 与 `voc_rvc_gpu_api_version(host_version)`；版本化结构前两字段固定 `struct_size`/`api_version`；离线转换入口改为 `voc_rvc_gpu_convert_v2`（新请求 `VocRvcGpuOptionsV2` + `VocRvcGpuItemFn` 逐项回调 + `VocRvcGpuBatchSummary`），实时启动改为 `voc_rvc_realtime_start_v2(handle, config, config_size, error, error_size)`（`VocRvcRealtimeConfigC` 头部加两字段）；**删除旧导出** `voc_rvc_gpu_convert` / `voc_rvc_realtime_start`。宿主 `rvc_runner.cpp`/`realtime_host.cpp` 先版本协商再绑定 `_v2`；缺版本/版本不等/缺 `_v2` 在调用前报“接口不兼容，必须与主程序同版本重建”；显式 CUDA 报错，Auto 记录原因后回退内置 CPU。分离接口 `voc_rvc_gpu_separate` 布局未变未改名 | 主程序与 `voc_torch_gpu.dll` 必须同版本重建；旧宿主绑定新 DLL 在 `MissingExport` 失败，新宿主加载旧 DLL 在版本/导出检查处失败；同版本请求校验 `api_version` 相等且 `struct_size >= 插件本端 sizeof`（允许同版本尾部追加字段） |
| R04 RVC 批量/复现参数跨 ABI | `VocRvcGpuOptionsV2` 在原单文件字段后补齐 `use_fp16/x_pad/x_query/x_center/x_max/seed/batch/recursive/overwrite/output_dir/input_files/input_file_count`，完整映射 `voc::RvcOptions`；插件用同一 `RvcConversionSession::run` 执行并把逐项结果（`status` 0 成功/1 跳过/2 失败）经 `VocRvcGpuItemFn` 回放、汇总经 `VocRvcGpuBatchSummary{batch,total,ok,skipped,failed,cancelled}` 回传；宿主把完整 options 传入，单文件也走 `_v2`；批量部分/全部失败不再被当作“插件不可用”回退 CPU 重跑，只有绑定失败或预检失败（未实际批量执行）时 Auto 才回退内置会话 | 公开 `RvcOutcome`/`RvcConversionEvents` 布局未变；失败/部分失败/取消时 `device` 为空串，成功时回传实际设备 |
| R02 离线缓存按请求重建管线 | `offline_backend.cpp::load` 只建模型/索引/设备/精度并记录设备档默认 `x_*`；`convert` 每次用本次 `request` 重建 `rvc::pipeline::OfflineOptions` 并新建 `OfflinePipeline`（RMVPE/FCPE 惰性加载按本次有效 f0）；输出采样率取实际重采样结果；纯规则 `rvc_effective_pipeline_options`/`rvc_effective_output_sample_rate` 在 `rvc_offline_rules.h`，`conversion_session.cpp` 审计日志按本次请求输出 | 同一 `RvcConversionSession` 连续 A→B→A 请求互不沿用上次的 pitch/index_rate/protect/rms_mix/resample_sr/sid/f0/x_* |
| R03 批量输出整批预检 | `service_rules.ixx` 新增 `RvcBatchSource/RvcBatchItem/RvcBatchPlan`、`rvc_path_identity_key`、`rvc_file_identity_key`、`plan_rvc_batch_outputs`：任何输出命中任一输入（规范化路径或 volume:id 等价身份，含大小写/硬链接别名，与 overwrite 无关）在推理前整批报错；批内重名按出现序追加 `_2/_3…` 并在日志 `[warn] 批内输出重名` 记录；`overwrite=false` 且最终输出已存在标 `skip_existing`；无冲突不重命名 | 单文件路径不变；批量成功计数与唯一产物一致，失败时整批不写任何文件 |
| R21 RVC 资源清单与加载同源 | `rvc_offline_rules.h` 固定路径与 `rvc_required_assets(RvcAssetSelection{model_has_f0,f0_method,directml})`：HuBERT 必含 `pytorch_model.bin` + `config.json`；`rmvpe` 仅认 `assets/rmvpe/rmvpe.pt`；`fcpe` 必含 `assets/fcpe/fcpe.pt`，仅 DirectML 时另列可选 `assets/fcpe/fcpe.onnx`；`pm` 不需音高模型；`offline_backend.cpp` 加载/转换前检查与 `model_catalog.cpp` 展示共用该列表与缺失文案。`model_catalog` RVC 行展示名相应改为带相对路径 | `model_catalog` 按“带 f0 模型 + 当前算法”列音高资源（不解包权重无法得知 `if_f0`）；资源缺失提示文本统一为“缺少 <标签>：<完整路径><提示>” |
| R05 GSV 训练 ABI 路径编码 | 约定插件训练请求六个路径字段（dataset/frontend/train_models/sovits_base/output/resume_from）为 UTF-8；`job.ixx` 新增 `TrainingAbiPaths`、`training_path_from_utf8`（`std::filesystem::path(std::u8string)` 显式 UTF-8 解码）、`training_path_to_utf8`、`assign_training_abi_paths`；`gpu_abi/training.cpp` 统一经其映射与回写（进度/发布路径） | 旧行为按 ANSI 代码页解释窄路径的问题修正；纯 ASCII 与旧调用方语义不变 |
| R13 训练设备分层与发布路径 | GSV：`job.ixx` 新增 `TrainingGpuDeviceState{Available,PluginMissing,ApiMismatch,MissingExports,NoCudaDevice}` 分类与 `training_device_label`；插件 ABI v2 `GSV_TRAIN_API_VERSION=2`、`gsv_train_run_v2`、`GsvTrainProgressV2`、`GsvTrainRunOutcome`（含 `published` 与实际 `device_index/device`），v1 `gsv_train_run` 保留；宿主 `gsv_gpu_client.*`/`training_job.cpp` 结构化为 `GsvTrainingDeviceStatus/GsvTrainingProgress/GsvTrainingOutcome`，`TrainingDevices` 追加 `plugin_present/api_version_ok/exports_ok/gpu_available/device/detail`（旧字段保留），v2 直接取插件回传发布路径，仅 v1 才走 `train_report.txt` 兜底。RVC：`rvc_train_gpu_api.ixx` 新增 `VOC_RVC_TRAIN_GPU_API_VERSION=2`、`voc_rvc_train_gpu_api_version`/`_devices`/`_run_v2`（保留旧 `voc_rvc_train_gpu_run` 兼容旧宿主），`rvc_train_runner.cpp` 的 `rvc_train_devices()` 返回 `RvcTrainDevices{state,cuda_available,cuda_device_count,reason}`，实际设备/回退原因来自结构化结果，删除日志前缀匹配 | 旧 v1 训练插件对 GSV 仍可用（发布路径走命名兜底）；RVC 旧训练插件缺版本/`_v2` 导出时明确报不兼容；插件 `gpu.cmake` 增加 `/EXPORT:gsv_train_run_v2` |
| R14 GSV 合成设备策略 | `Request` 的 `device_index`/`automatic_device` 原样传插件：新增导出 `gsv_gpu_set_device_policy`/`gsv_gpu_actual_device`（`gsv.def`、`synthesis.cpp`，`gsv_gpu_api_version` 保持 6、`VOC_INFERENCE_GPU_ABI` 不变）；预加载与实际合成共用同一策略解析结果，插件不再强制 `automatic_device=true`；`Result` 追加 `device_index/device`（-1/`cpu`/`cuda:N`）；`device_policy.h` 纯规则：`automatic_device=true` 由插件选最优卡，`false` 严格用 `device_index`（0..31，越界为参数错误），旧插件无策略入口时自动请求沿用旧行为、显式请求返回明确错误并回退 CPU。桌面 `gsv_plan.cpp::make_request` 保持“CUDA=偏好”：`req.automatic_device = req.use_cuda`，即桌面 CUDA 仍由插件自动选卡；需要指定卡号的服务 API 调用方传 `automatic_device=false + device_index` | 旧插件对桌面 CUDA 开关无回归；新增两个可选导出，缺失时显式设备请求给出原因 |
| R22 训练取消独立监视 | GSV：`job.ixx` 新增 `TrainingRunTerminal`/`classify_training_run_terminal` 与 `TrainingCancelWatcher`（独立 jthread 默认 25ms 轮询宿主取消回调→请求内部停止源；`stop_now`/析构幂等 join）；`TrainingRunOutcome` 回传 `cancel_requested/stopped/completed/published`，宿主按终态区分“已请求取消后完成提交 / 已停止但已发布断点保留”。RVC：`backend.ixx` 新增 `RvcTrainCancelWatcher`（含同步 `poll_now`），`gpu_abi/training.cpp` 训练前创建、返回前 `stop_now()` 汇合；`RvcTrainOutcome` 追加 `terminal/cancel_requested` 等字段 | 取消不再依赖进度/日志回调频率；仍为协作式取消，已发布断点/权重保留并在终态可观察 |
| R06 RVC GAN 检查点成对恢复 | `checkpoint_plan.ixx/.cpp` 新增 `save_id/gan_enabled` 记录、`train_pairs.txt` 成对索引（`save_id/kind/global_step/iteration/gan_enabled/filename/size/FNV-1a64`）与 `select_train_checkpoint_pair(dir, gan_requested)`→`MatchedPair/FallbackPrevious/LegacyNonGan/MissingDiscriminator/NoIndex`；`train_checkpoint.cpp` 写入 `cpp_meta.save_id/gan_enabled` 并改为同目录临时文件 + `MoveFileExW(REPLACE_EXISTING|WRITE_THROUGH)` 原子替换；`trainer.cpp` 只用成对选择结果决定 G/D：不完整/损坏/步数不一致回退上一组完整对，GAN 启用却缺 D 明确报错，历史非 GAN 转 GAN 仅恢复 G 并记录随机/底模 D | 旧检查点（无 `train_pairs.txt`/无新字段）仍可读，走 `judge_checkpoint_pair` 元数据校验；新保存检查点有摘要级成对校验；不再独立找“最新 D” |
| R07 零有效更新不交付 | GSV S1：`gpt.ixx`/`gpt/schedule.cpp` 新增 `plan_s1_updates`/`account_s1_update_skips`/`summarize_s1_updates`/`s1_deliverable_weights_allowed` 与 `kTrainingNoEffectiveUpdate=4`；`TrainingProgress`/`TrainingJobResult` 追加 `effective_updates/skipped_updates/pending_gradients/deliverable/training_effective`，S1 首个 epoch 预检、进度填充计数、零更新时不发布推理权重/共享权重/最终 `s1_finetuned.pt`（仅保留标注 `diagnostic_only=1` 的断点）并以非零码返回，`train_report.txt` 写计数与 `result=no_effective_update`。RVC AMP：`trainer.cpp` 用本次 `generator_steps_applied>0` 门控推理权重/最终模型，零更新时清空 `out_path`、只留诊断断点；`training_session.cpp` 映射 `ok=false, no_effective_update=true, deliverable=false, model_path 空`；`RvcTrainOutcome`/`RvcTrainState` 追加终态/计数/交付性字段；工作流 `rvc_training.cpp` 显示“无有效更新（未发布模型）”并清空模型路径 | 既有累积节奏（首更在索引 4）不变；新增字段只增不删；GSV 外层 GUI 文案仍由通用失败分支显示（计数/状态在进度事件、日志与报告文件可见） |
| R11 训练回传清单身份 | `backend.ixx` 新增 `RvcManifestIdentity` 与 `rvc_capture_manifest_identity`/`rvc_manifest_identity_matches`（清单路径 + 真实 `last_write_time`）；`rvc_train_runner.cpp` 在 GPU 插件成功提交后由宿主重读清单 mtime 写入 `outcome.dataset_modified`（CPU 内建路径同样复核，不伪造时间）；`rvc_training.cpp` 建索引阶段仅当清单路径与真实 mtime 均相符才保留上次模型/诊断，否则记录“清单已变化或被替换，拒绝复用过期关联” | `RvcTrainOutcome` 仅追加字段；行为覆盖 CPU 与 GPU 训练后单独建索引两条路径 |
| R08 切片/工程导出原子性（WS4） | `SliceProject` 新增结构化结果 `SliceExportReport{total,staged,failed,committed,manifest_written,failures[path,reason]}` 与 `StagedOutput`（同目录临时文件 → 全部成功 → 备份+整批替换；失败回滚清理）；既有 `bool export_longcat/export_gsv/export_voice_pack` 保留为兼容包装并新增带 report 的重载；`save_json` 改临时文件+替换；清单文本/说话人/语种含换行或竖线时拒绝并给段号；音色包 `profile.pt` 与全部文本都成功才提交 | 旧 bool 接口保留（语义变为“整批成功才真”）；需要成功/失败计数的调用方改用 report 重载；GUI 暂仍用 bool+error 文案 |
| R12 音色包可用条件（WS4） | 纯规则移到 audio 契约模块 `voc.longcat.profile`（[audio/longcat/profile.ixx](backend/audio/longcat/profile.ixx)：`VoiceAssetFacts`/`VoiceAssetAssessment`/`assess_voice_assets`）；`can_synthesize` = `profile.pt` 可读 + 非空 `source.txt`，`can_preview` = 存在 `source.wav`；`VoiceProfile::usable()` 改为 = `can_synthesize()`，新增 `can_preview()`/`synthesize_hint()`/`preview_hint()`；LongCat 服务加载前用同一规则预检并返回“音色包不可用：<原因>” | `usable()` 语义收窄（旧实现错误要求 `source.wav`）；`voc_assets` 与 `voc_longcat_service_core` 改链 audio 层 `voc_longcat_profile_api`（ARCH-WF-LINK 白名单），不再链服务实现 |
| R15 LongCat 资产身份（WS4） | `SessionSnapshot` 增 `assets_changed`；模型资产（模型目录相关文件、全部 `dit_lt*_pkg`，大小+修改时间+内容摘要）与参考资产（仅 `profile.pt`+`source.txt` 全量摘要，`source.wav` 不参与）保存身份；同路径内容变化时 `synthesize` 返回 `ModelMismatch` 并提示重新加载，随后 `load` 强制卸载重载；仅换试听 wav 不重载；新模块 `voc.inference.longcat.assets`（`longcat_assets.ixx/.cpp`）承载身份计算 | 新增失败态 `ModelMismatch`；`longcat_service_checks`/`workshop_checks` 的假后端与断言同步更新 |
| R10 切片增强设备映射（WS5） | `enhancement/denoise.ixx` 新增纯策略 `EnhancementModelFamily`/`plan_enhancement_devices`/`EnhancementExecution`/`run_enhancement_with_devices`：`auto` 按模型族展开候选（VR/Roformer/FRCRN={cuda,cpu}，FoxJoy={dml,cpu}），仅自动模式在运行时失败/无产出时换设备，`invalid_argument` 不重试、部分成功不重跑；服务在调用模型前解析，模型只收 `cpu/cuda/dml`（`uvr_hp2.cpp`、`frcrn/denoise.cpp` 拒绝 `auto`）；`slice_analysis.cpp` 删除 catch-all `auto→cpu` 与笼统“GPU 不可用”归因，区分参数/设备/运行错误并回报实际设备与回退原因 | `denoise()/separate()` 新增可选 `execution` 出参（默认 nullptr，源兼容）；`UvrOptions/DenoiseOptions.device` 仍允许 `auto`（由服务解析） |
| R16 分离任务身份（WS5） | `SeparationTaskIdentity{generation,input_key,model_key,source}`；`SeparationStatus` 追加 `generation/input_set/model_identity/source/outputs`；`separation_task_identity`/`separation_status_matches`（代次+输入集合+模型全等）；每次 `start()` 递增代次，输入集合规范化排序去重；`navigation.cpp`/`status.cpp` 按身份展示本任务来源/输出数，空闲时标注“上次任务 · 来源（第 N 次）” | 仅追加字段与纯规则；既有 `SeparationJob` 测试扩展未放宽 |
| R17 结果登记与重扫合并（WS5） | `result_catalog.ixx/.cpp` 新增 `ResultItem::origin`、`result_identity`（绝对化+weakly_canonical+小写折叠）、`merge_result_items`（target 优先去重 + write_time 降序稳定排序）、`contains_result_path`；`App` 增 `registered_results`/`register_results`/`merge_registered_results`；`assets.cpp` 重扫=目录扫描∪登记表并按身份保留仍有效的选中项；`rvc_conversion.cpp::poll_rvc` 登记 `out_paths/out_path`（含自定义输出目录/递归子目录） | 重启后登记表为空：输出页只显示默认目录扫描结果，自定义/外部目录产物需重新登记（文档口径，已写入本节与验证报告） |
| R18 主线程 I/O 与实时回调（WS5） | `App::init` 把 `AppConfig::load()`（含默认模型目录探测）移到 `tasks::Latest` 后台，`poll_config/apply_config` 就绪后应用并执行启动回调（`config_loading()`；未就绪时 `save_settings` 不写盘、`catalog_ready=false`）；`slice_editor` 把分析前角色/媒体扫描、原稿读取、精修快照移到后台 `AnalysisPrep`，按 `analysis_generation`（`slicing_api.ixx::accept_analysis_generation`）丢弃过期结果；`wasapi_audio.cpp` 输入/输出改为有界 SPSC 无锁环形缓冲（预分配槽位、回调内无分配/无锁/无按值拷贝，满丢新块计 `dropped`、空补静音计 `underrun`，内部原子记录回调 last/max 耗时）；`realtime_session.cpp` 注明预分配缓冲约定；`settings/config.cpp` 注释 `load()` 的 I/O 约定 | `AppConfig::load()` 语义与 CLI 同步调用不变；`DuplexStreamStats` 未加字段（回调耗时统计仅内部可见）；`devices.ixx` 注释仍为旧“丢弃最旧块”文案（实现丢新块） |
| R20 CLI `--cpu` 全流程（WS5） | `voice_export_api.ixx` 新增 `Options::cpu_only` 与 `StageDevices`/`stage_devices` 单一真源；`pipeline.cpp` 的能量分析/Whisper/Silero VAD/CTC 全部由 `stage_devices` 门控（`--cpu` 时 VAD 显式 `cpu`、`CtcAlignOptions.allow_gpu=false`）；`funasr/auxiliary.ixx/.cpp` 的 `speech_probabilities` 增 `device` 参数（默认 `auto`，源兼容）；`slice --cpu`/`vocsp --cpu` 设 `cpu_only` 并关闭 `asr_gpu`；`entry.cpp` 帮助写明“--cpu 全流程”；`voc ctc` 在 `transcription.cpp` 明确为诊断例外（直接加载模型、绕过服务层）并加 `--help` 说明 | `--cpu` 语义从“部分引擎开关”收紧为“全流程约束”；`voc ctc` 是明确记录的命令行诊断例外，不外推为 CLI 都绕开服务 |
