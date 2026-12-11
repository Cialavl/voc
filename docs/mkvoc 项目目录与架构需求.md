# mkvoc 项目目录与架构需求

本文件定义声匠工作台的目标目录、依赖边界、界面组织、构建和部署要求。部署位置为 `.`。目录树描述目标布局，具体文件按已经支持的功能和复用需求落地。

## 0. 项目背景与原始需求

现有程序经过多轮 AI 增量编写，功能逐步叠加，目录和代码的职责变得难以定位，部分实现存在重复。界面的控件表现和交互细节也缺少统一规则，影响操作体验。本次重构要让代码按职责分层、同类逻辑可以复用、维护者能顺着目录找到实现，同时改善 UI 布局和细节，保障现有功能可用。

### 分层与库边界

- UI 与业务分离。`main.cpp` 在主线程启动界面，页面调用业务库提供的操作。GUI 和 CLI 共用合成、变声、转写、训练编排等业务能力。
- 推理服务为业务层提供类型化 API。先按模型族检查 CPU 与 GPU 可以共用的模型加载、前后处理和会话逻辑，再按后端拆分设备和运行时适配。服务静态链接相应引擎的 CPU 库，按需装载该引擎的 GPU DLL。
- 音频处理独立封装，覆盖解码、重采样、分析、采集和播放。训练能力独立于业务编排，按业务、模型族及版本组织。
- 通用任务库创建和管理工作线程，耗时任务异步执行。UI 主线程保持可响应，加载和运行期间只限制当前页面内与该任务冲突的操作。进度、错误、取消、关页和旧任务结果均有明确的处理方式。

### C++23 与代码可读性

项目中的所有 C++ 代码均使用 C++23 命名模块和标准库模块 `import std;`。这项要求覆盖公开接口、内部接口、实现代码、测试和工具。主程序和独立 GPU 构建分别生成并共享本构建目录的标准库模块。

用 `struct` 表达状态和可组合部件，用组合组织职责，用模板分发实现可在编译期确定的多态。模板管理通用资源句柄，`static` 用于适合共享的注册表与线程安全初始化，智能指针和 RAII 负责资源生命周期。文件和命名应体现业务、模型族和职责，方便人直接阅读和定位。

### UI 设计与验收

根据现有的龙猫、GSV、RVC 和系统功能提供界面设计。先用模板描述整窗和页面结构，再通过具名区域分发填充。设计覆盖导航、参数、操作、进度、结果和错误状态，统一颜色、字号、间距、按钮与输入控件，并核对窄窗、滚动、焦点、禁用和深浅主题等细节。用户应能在长任务运行时切换页面、查看进度或取消任务。

构建工作台时使用本机 `C:\Cpp_Libs\mt\lib\Release\mkui` 安装包，并由 CMake 查找本地 Assimp。运行工作台，验证模板控件树、滚动容器、音频波形、自绘区域、主题和 DPI、原生窗口以及主线程事件回传。将已经验证的能力和待解决的问题写入验证记录。[工作台设计与验证](工作台设计与验证.md)

### 交付位置

部署到 `.`。交付包括可构建源码、界面设计与验证记录、可运行主程序、各引擎的 GPU 模块和必要运行资源。沿用现有模型目录、用户音色、输出、训练产物和配置布局。下面各节约定这些需求对应的目标目录。



## 1. 项目总目录

~~~text
mkvoc/
├── code/
│   ├── CMakeLists.txt                     # 构建入口
│   ├── README.md
│   ├── app/
│   │   ├── CMakeLists.txt                  # GUI、CLI 与主程序
│   │   ├── bundle.cmake                    # 两阶段构建与部署
│   │   ├── main.cpp                       # GUI 主线程入口与 CLI 子命令分发
│   │   ├── gui/                            # 见第 2 节
│   │   └── cli/
│   │       ├── entry.cpp                   # 命令解析、终端输出和退出码
│   │       └── commands/                   # 按业务拆分可复用的命令入口
│   ├── backend/
│   │   ├── CMakeLists.txt                  # 加载各后端模块的构建入口
│   │   ├── foundation/                    # 基础能力
│   │   ├── tasks/                         # 通用后台任务
│   │   ├── audio/                         # 音频静态库
│   │   ├── inference/                     # 推理服务、后端与模型
│   │   ├── training/                      # 独立训练能力
│   │   └── workflows/                     # GUI 与 CLI 共用的业务库
│   ├── resources/                         # 应用资源
│   ├── tests/
│   │   ├── unit/
│   │   ├── integration/
│   │   └── smoke/
│   └── tools/                             # 模型转换、构建、打包与验证
│
├── out/bin/                               # 发布可执行文件和推理引擎
│   ├── voc.exe                            # CPU 推理、GUI 与 CLI
│   ├── voc_ggml_gpu.dll                   # GGML CUDA
│   ├── voc_ct2_gpu.dll                    # CTranslate2 CUDA
│   ├── voc_torch_gpu.dll                  # LibTorch CUDA
│   ├── voc_onnxruntime_gpu.dll             # ONNX Runtime DirectML
│   ├── onnxruntime-cpu/                   # ONNX Runtime CPU 原生运行库
│   └── onnxruntime-directml/              # ONNX Runtime 和 DirectML 原生运行库
├── models/                                # 运行时模型权重
├── voices/                                # 音色包和参考音
├── input/                                 # 输入素材
├── output/                                # 合成、转写、切片、降噪和分离结果
├── training/                              # 用户训练工程、检查点和导出权重
├── config/                                # 配置资源
├── out/                                   # 构建产物、GUI 设置、验证日志及回退备份
├── media/                                 # 应用媒体和仍需部署的第三方运行库
├── docs/                                  # 需求、设计和验证记录
└── README.txt
~~~

## 2. 前端 UI

~~~text
code/app/gui/
├── application.ixx                        # GUI 应用入口
├── application.cpp                        # 窗口生命周期、事件循环和主线程绘制
├── shell/
│   ├── window_layout.ixx                  # 侧栏、页头与页面内容区
│   ├── page_registry.ixx                  # 稳定页面 ID、导航分组和模板分发
│   ├── navigation.ixx                     # 切页、子页定位和旧编号兼容
│   ├── sidebar.ixx
│   └── page_header.ixx
├── shared_page_layout_templates/          # 多个页面共用的布局模板
│   ├── form_with_results.ixx               # 表单、操作、进度和结果
│   ├── audio_editor.ixx                    # 素材列表、波形编辑和属性
│   └── list_with_details.ixx               # 筛选、列表和详情
├── components/
│   ├── form_fields.ixx
│   ├── file_picker.ixx
│   ├── device_picker.ixx
│   ├── model_picker.ixx
│   ├── waveform.ixx
│   ├── audio_player.ixx
│   └── task_status.ixx
├── theme/
│   ├── colors.ixx
│   ├── typography.ixx
│   ├── metrics.ixx
│   └── icons.ixx
├── platform/
│   ├── window.cpp                         # imgui_mk 与原生窗口接入
│   └── dialogs.cpp                        # 系统文件和目录选择
├── tasks/
│   ├── ui_dispatcher.ixx                  # 后台结果交回 UI 线程
│   └── page_task.ixx                      # 页面实例、请求 ID 和取消句柄
└── pages/
    ├── longcat/
    │   ├── clone/                          # 声音克隆
    │   ├── workshop/
    │   │   ├── slice_editor/              # 切片编辑
    │   │   └── voice_batch/               # 批量音色包
    │   └── voice_library/
    ├── gsv/
    │   ├── synthesis/
    │   │   ├── page.ixx
    │   │   ├── page_layout.ixx            # 整页模板及具名控件区
    │   │   ├── state.ixx
    │   │   ├── view.cpp                   # 填充模板、显示状态、绑定控件事件
    │   │   └── actions.cpp                # 提交业务请求、取消和接收结果
    │   ├── data_tools/
    │   │   ├── slicing/
    │   │   ├── transcription/
    │   │   ├── annotation/
    │   │   ├── denoise/
    │   │   ├── separation/
    │   │   └── dataset/
    │   └── training/
    ├── rvc/
    │   ├── file_conversion/
    │   ├── realtime/
    │   ├── separation/
    │   ├── model_tools/
    │   ├── training/
    │   └── faq/
    ├── outputs/                            # 龙猫、GSV 和 RVC 共用，按来源筛选
    └── system/
        ├── logs/
        └── settings/
~~~

窗口模板先描述导航和内容区域。页面模板再声明参数、操作、进度和结果的布置，视图层按具名区域填充。页面用结构体组合状态、布局与控件，模板分发根据稳定页面 ID 选择实现。静态页面按实际复杂度组织文件。

颜色、字号、间距、控件尺寸、DPI 和状态样式由主题及公共控件统一。工作台覆盖宽窄窗口和深浅主题。项目使用 `..\imgui_mk` 的控件树和绘制接口，桌面接入集中在 `platform/`。

推理、训练、目录扫描、解码与波形计算由后台任务执行。UI 线程负责提交、绘制和应用结果。耗时操作只让所属页面中与任务冲突的控件进入忙碌状态，取消和导航保持可用。结果通过页面实例及请求 ID 匹配，关页、切换工程及旧请求返回时丢弃过期结果。实时音频回调收发缓冲，推理在实时会话的工作线程中运行。

## 3. 基础能力、后台任务与音频

~~~text
code/backend/
├── foundation/                            # voc_foundation.lib
│   ├── paths/
│   ├── files/
│   ├── text/
│   └── diagnostics/
├── tasks/                                 # voc_tasks.lib
│   ├── executor.ixx                       # 工作线程及执行队列
│   ├── task_handle.ixx                    # 任务生命周期、ID 和取消
│   └── events.ixx                         # 进度、完成、失败和取消
└── audio/                                 # voc_audio.lib
    ├── audio.ixx
    ├── buffer/                            # 采样率、声道、帧与缓冲
    ├── codec/                             # 解码与 WAV 读写
    ├── resample/
    │   ├── soxr_resampler.ixx
    │   └── soxr_resampler.cpp             # CPU 降混和重采样
    ├── analysis/                          # 波形、频谱和响度
    ├── devices/                           # WASAPI、PortAudio 和设备枚举
    ├── capture/
    └── playback/
~~~

GSV 训练数据准备复用音频库，对解码输入降混并重采样至 32 kHz，再生成 HuBERT 所需的 16 kHz 输入。保持 float32 余量和现有训练产物格式。libsoxr 静态链接，构建缺少该 SDK 时沿用内部重采样路径。CPU 主程序和需要音频的 GPU DLL 分别静态链接所需的音频实现，发布文件清单移除旧版 `gsv_hubert_audio.dll`。

## 4. 模型推理

### 4.1 目标目录与职责

推理层统一业务入口、会话管理和设备选择。共享运行时按引擎组织，模型按族和版本组织。CPU 与 GPU 可以复用的模型代码只保留一份，由两个目标分别按设备和 SDK 配置编译。Whisper 的 GGML 和 CTranslate2 各有自己的推理实现，适用的权重格式和能力由服务区分。

~~~text
code/backend/inference/
├── service/                               # 按模型族组织，提供业务可调用的模型能力
│   ├── whisper/
│   │   ├── whisper.ixx                    # Whisper 的统一 C++23 API
│   │   ├── whisper.cpp                    # 会话、引擎及设备选择、错误与取消
│   │   ├── asr_cache.cpp                  # 转写结果缓存
│   │   ├── detail/
│   │   │   ├── whisper_gpu_client.cpp     # 宿主侧 GGML ABI 绑定
│   │   │   └── ct2_gpu_client.cpp         # 宿主侧 CT2 ABI 绑定
│   │   └── gpu_abi/
│   │       ├── ggml.cpp                   # DLL 侧 GGML ABI 适配
│   │       ├── ctranslate2.cpp             # DLL 侧 CT2 ABI 适配
│   │       ├── gpu_abi_api.ixx
│   │       └── gpu_abi_api.ixx
│   ├── longcat/
│   │   └── longcat.ixx                    # LongCat 合成 API
│   ├── gsv/
│   │   ├── detail/                       # 宿主侧 GSV 会话与 ABI 绑定
│   │   └── gpu_abi/                       # GSV 合成 ABI 适配
│   ├── rvc/
│   │   ├── rvc_runner.cpp                 # 宿主的离线转换调度和结果回传
│   │   ├── conversion_session.cpp         # CPU 与 GPU 共用的离线执行和模型缓存
│   │   ├── realtime_host.cpp              # 宿主的实时会话选择、转发和设备列表
│   │   ├── realtime_session.cpp           # CPU 与 GPU 共用的实时流和模型执行
│   │   ├── separation.ixx                 # 音源分离服务 API
│   │   └── gpu_abi/                       # RVC 离线、实时能力的 ABI 适配
│   ├── funasr/                            # Nano、Paraformer、UniASR 转写
│   ├── silero_vad/                        # 语音活动检测
│   ├── fasttext/                          # 语种检测
│   ├── wav2vec2/                          # 中文 CTC 对齐及 GPU ABI 适配
│   ├── ct_transformer/                    # 标点恢复
│   ├── frcrn/                             # 降噪
│   ├── roformer/                          # BS-RoFormer、Mel-Band RoFormer 分离
│   ├── demucs/                            # Demucs 各变体分离
│   ├── conv_tasnet/                       # Conv-TasNet 分离
│   ├── bandit/                            # BandIt 各版本分离
│   ├── scnet/                             # SCNet 分离
│   ├── apollo/                            # Apollo 分离
│   ├── vr_separator/                     # VR 分离
│   └── detail/
│       ├── runtime_library.cpp            # 加载 DLL、校验 ABI、持有模块
│       └── gpu_abi/
│           ├── inference_gpu.ixx            # 各引擎 DLL 共用的能力与版本约定
│           └── exports.cpp                # 各引擎 DLL 的能力查询入口
├── backends/                             # 按实际推理引擎组织
│   ├── ggml/                             # voc_ggml_cpu.lib / voc_ggml_gpu.dll
│   │   ├── cpu.cmake
│   │   ├── gpu.cmake
│   │   ├── cpu_graph.ixx                 # GGUF 权重、张量和 CPU 图执行
│   │   ├── whisper_session.cpp           # whisper.cpp 会话和执行参数
│   │   ├── whisper_cuda_stub.cpp         # CPU SDK 条件兼容
│   │   └── cuda_device.cpp               # GGML CUDA 设备枚举
│   ├── ctranslate2/                      # voc_ct2_cpu.lib / voc_ct2_gpu.dll
│   │   ├── cpu.cmake
│   │   ├── gpu.cmake
│   │   └── model.ixx                     # CTranslate2 通用权重加载与设备、精度选择
│   ├── torch/                            # voc_torch_cpu.lib / voc_torch_gpu.dll
│   │   ├── cpu.cmake
│   │   ├── gpu.cmake
│   │   └── script.ixx                    # TorchScript 加载与方法执行
│   ├── onnxruntime/                      # voc_onnxruntime_cpu.lib / voc_onnxruntime_gpu.dll
│   │   ├── cpu.cmake
│   │   ├── gpu.cmake
│   │   ├── ort_runtime.cpp               # 加载运行库、创建会话和按名称执行
│   │   ├── onnxruntime_api.ixx
│   │   └── dml_provider.cpp              # DirectML EP 注册和执行选项
│   ├── llama_cpp/
│   │   ├── cpu.cmake                     # voc_llama_cpu 静态库
│   │   └── session.ixx                   # 分词、上下文、嵌入解码与生成
│   └── sherpa_onnx/
│       ├── cpu.cmake                     # voc_sherpa_onnx_cpu.lib
│       └── runtime.ixx                  # 动态库生命周期和 C API 绑定
└── models/
    ├── longcat/
    │   └── longcat_3.5b/
    │       ├── text_encoder/              # UMT5
    │       ├── dit/                       # LongCat 专用 AOT 产物及接口
    │       └── vae/
    ├── gsv/
    │   ├── common/
    │   │   ├── text_features/             # 中文 RoBERTa 文本特征
    │   │   ├── reference_audio/           # 中文 HuBERT、VQ 与参考音状态
    │   │   ├── t2s/
    │   │   ├── acoustic/                  # EncP、CFM、模型专用 CUDA 路径
    │   │   └── vocoder/
    │   ├── v5dev/
    │   └── v5turbo/
    ├── rvc/
    │   ├── common/                        # 共用变声流程、权重和张量适配
    │   ├── v1/                            # 256 维特征
    │   └── v2/                            # 768 维特征
    ├── whisper/
    │   ├── common/
    │   │   └── types.ixx                    # 两种引擎共用的选项与转写结果
    │   └── ctranslate2/
    │       ├── native.cpp                 # Whisper CT2 词表与解码策略
    │       ├── whisper_model.cpp          # 音频分窗、Mel 特征及结果拼接
    │       └── ctranslate2_api.ixx        # 提示词、词表解码与执行器契约
    ├── funasr/
    │   ├── common/                        # 共用特征与 GGUF 文件约定
    │   ├── fun_asr_nano/
    │   ├── paraformer/
    │   └── uniasr_yue/
    ├── hubert/
    │   ├── hubert_base/
    │   └── chinese_hubert_base/
    ├── rmvpe/
    ├── fcpe/
    ├── silero_vad/
    ├── fsmn_vad/
    ├── wav2vec2/zh_ctc/
    ├── ct_transformer/punctuation/
    ├── fasttext/lid_176/
    ├── g2pw/
    ├── neural_g2p/english/
    ├── frcrn/
    ├── roformer/
    │   ├── common/
    │   ├── bs_roformer/
    │   └── mel_band_roformer/
    ├── demucs/
    │   ├── wave_demucs/
    │   ├── demucs_v3/
    │   └── htdemucs/
    ├── conv_tasnet/
    ├── bandit/
    │   ├── v1/
    │   └── v2/
    ├── scnet/
    ├── apollo/
    └── vr_separator/
~~~

- `models/` 保存模型专属的权重约定、图结构、前后处理和多阶段推理。版本之间可复用的部分放进同族 `common/`。只更换权重的规格共享实现，例如同一引擎下的 Whisper 权重尺寸和同架构的 RVC 音色。同一模型在不同设备采用专用图或算子时，专用实现仍归该模型。
- `backends/` 的一级目录是推理引擎。设备探测、SDK 兼容、资源管理和执行参数随实际使用这些能力的引擎维护。
- 支持 CPU 和 GPU 的引擎分别构建 CPU 静态库和 GPU DLL，共用会话源码与模型能力接口。FunASR GGUF 和 Sherpa-ONNX 标点使用现有 CPU 入口。Nano、Paraformer 和 FSMN-VAD 通过服务目录下的 `voc_funasr_cpu.dll` 与宿主在同一进程运行，该 DLL 隔离了它们与 whisper.cpp 所用的两套静态 GGML。FastText 是文本前端的 CPU 依赖。
- `service/` 按模型族组织 API、会话和设备选择。模型服务负责接入 C ABI，按能力装载对应引擎的 DLL。RVC 的原生合成使用 LibTorch，ORT DirectML 路径使用 ONNX Runtime 模块。
- `training/` 继续拥有训练实现，现有 CUDA 训练入口由 `voc_torch_gpu.dll` 导出。通用解码、重采样、采集和播放由 `voc_audio.lib` 提供。

### 4.2 各模型复用的运行时与设备

表中记录源码已有路径和它们在目标结构中的归属。随包开放的组合取决于构建、权重、驱动及运行验收。辅助模型可随主模型在另一设备执行，例如 RVC CUDA 变声允许 FCPE 在 CPU 执行。

| 模型或实现 | 复用的运行时 | CPU 路径 | GPU 路径 |
| --- | --- | --- | --- |
| LongCat 3.5B | `backends/torch` 支撑 UMT5 和 VAE，`CPU LibTorch 下运行 DiT CPU AOTI | UMT5 与 VAE 使用 TorchScript，DiT 使用 CPU AOT 产物 | 当前交付使用 CPU |
| GSV v5dev | `backends/torch` 和 `models/gsv/common` | TorchScript、ATen | CUDA 合成，专用算子及图由 GSV 管理 |
| GSV v5turbo | 同 v5dev，共用 GSV 参考音和推理组件 | Turbo 权重及配置 | CUDA 合成走 Turbo 对应模型流程 |
| GSV 中文 RoBERTa | `backends/torch` 的 TorchScript | GSV 文本前端的特征模型 | 支持现有 CUDA 模型图，保留探测及 CPU 回退 |
| 中文 HuBERT Base | `backends/torch` 的 TorchScript | GSV 参考音、训练特征提取 | 使用当前 LibTorch 在进程内加载 `ssl.pt`，按设备和精度配置运行 |
| RVC v1 | `backends/torch` 的 ATen，已有 ONNX 图复用 `backends/onnxruntime` | 原生模型，256 维特征 | CUDA 原生模型，DirectML 按现有图组合分阶段执行 |
| RVC v2 | 同 v1，共用变声流程及后端 | 原生模型，768 维特征 | CUDA 原生模型，DirectML 按现有图组合分阶段执行 |
| HuBERT Base | `backends/torch` 的 ATen，支持图复用 `backends/onnxruntime` | RVC 原生内容特征 | CUDA 原生模型，已有对应 ONNX 图可走 DirectML |
| RMVPE | `backends/torch` 的 ATen，支持图复用 `backends/onnxruntime` | 原生音高模型 | CUDA 原生模型。DirectML 执行分数图，复用 CPU Mel 前端与译码 |
| FCPE | `backends/torch` 的 TorchScript，支持图复用 `backends/onnxruntime` | TorchScript 在 CPU 执行，包括 CUDA 变声中的该子阶段 | 兼容 ONNX 图可走 DirectML，按现有图选择规则启用 |
| Whisper GGML | `backends/ggml`，同类 GGML 权重规格共用 | whisper.cpp 与 GGML CPU | whisper.cpp 与 GGML CUDA，经 `voc_ggml_gpu.dll` |
| Whisper CTranslate2 | `backends/ctranslate2`，同类 CT2 权重规格共用 | 纯 CPU `voc_ct2_cpu.lib` | 经 `voc_ct2_gpu.dll`，CT2 会话选择 CUDA |
| Fun-ASR-Nano | `backends/ggml` 执行声学编码器，`backends/llama_cpp` 执行 Qwen 解码器 | `voc_funasr_cpu.dll`，使用 Nano 编码器和 Qwen3-0.6B GGUF | 当前保留 CPU 路径 |
| Paraformer | `backends/ggml` 加载权重并执行模型构建的计算图 | `voc_funasr_cpu.dll` | 当前保留 CPU 路径 |
| UniASR 粤语 | `backends/torch` 的 ATen | 原生 C++ 推理，复用可独立抽取的 checkpoint 读取能力 | 当前保留 CPU 路径 |
| FSMN VAD | `backends/ggml` | `models/fsmn_vad` 计算语音区间 | 与转写共享 CPU 后端 |
| Silero VAD | `backends/torch` 的 TorchScript | 本地 VAD CPU 会话 | 当前保留 CPU 路径 |
| wav2vec2 中文 CTC | `backends/torch` 的 TorchScript，保留现有原生 ATen 实现 | 中文 CTC 对齐 | CUDA 对齐保留现有 GSV DLL 能力，由对齐服务调用 |
| CT-Transformer 标点 | `backends/sherpa_onnx` | Sherpa ONNX C API CPU 会话 | 当前保留 CPU 路径 |
| FastText lid.176 | `FastText` | FastText CPU 预测 | 当前保留 CPU 路径 |
| G2PW | `backends/onnxruntime` | ORT CPU EP，供 GSV 中文前端使用 | 当前保留 CPU 路径 |
| 英文 Neural G2P | `models/neural_g2p/english` 的原生 C++ GRU | 原生 CPU | 当前保留 CPU 路径 |
| FRCRN | `backends/torch` 的 ATen | 原生降噪，现有调用来自 GSV 训练数据准备 | 现有 CUDA 路径迁入增强推理后由构建和设备能力决定 |
| BS-RoFormer | `backends/torch` 的 ATen，DirectML 计算复用 `backends/onnxruntime` | PyMSS 原生分离 | CUDA 和 DirectML，按现有模型配置启用 |
| Mel-Band RoFormer | 同 BS-RoFormer，共用 RoFormer 执行和分段组件 | PyMSS 原生分离 | CUDA 和 DirectML，按现有模型配置启用 |
| WaveDemucs、Demucs v3、HTDemucs | `backends/torch` 的 ATen，各变体保留图实现 | PyMSS 同一分离入口 | 按源码设备路径、权重和构建验收开放 CUDA |
| Conv-TasNet | `backends/torch` 的 ATen | PyMSS 原生分离 | 同上，按变体验收 CUDA |
| BandIt v1、BandIt v2 | `backends/torch` 的 ATen | PyMSS 原生分离 | 同上，按变体验收 CUDA |
| SCNet | `backends/torch` 的 ATen | PyMSS 原生分离 | 同上，按变体验收 CUDA |
| Apollo | `backends/torch` 的 ATen | PyMSS 原生分离 | 同上，按变体验收 CUDA |
| VR Separator | `backends/torch` 的 ATen | PyMSS 原生分离 | 同上，按变体验收 CUDA |

RVC 的 DirectML 离线和实时路径依现有实现分别调度。例如实时模式可在 GPU 执行特征提取，同时由 CPU 执行原生合成。ORT 的 DirectML EP 注册与配置由 `voc_onnxruntime_gpu.dll` 提供，RVC 模型和会话仍在宿主服务内组织。在无 CUDA 的 DirectML 机器验收设备和会话。CT2 的 CPU 与 CUDA 共用 Whisper 适配源码及权重格式，分别链接各自的引擎构建。

当前实现参考：[GGML CPU 静态目标](../code/backend/inference/backends/ggml/cpu.cmake)、[各 GPU 引擎目标](../code/backend/inference/backends/CMakeLists.txt)、[RVC 离线流程](../code/backend/inference/models/rvc/common/src/pipeline/offline.cpp)、[分离模型入口](../code/backend/inference/models/rvc/common/src/models/separation_model.cpp)、[FCPE 执行](../code/backend/inference/models/fcpe/fcpe.cpp)。

### 4.3 服务调用与链接关系

1. GUI 或 CLI 将合成、变声、识别等操作交给业务库。业务库准备音频、权重路径和业务选项，通过 C++23 模块调用 `inference/service`。GUI 通过 `voc_tasks.lib` 在后台发起加载和推理，将进度、结果和错误回传主线程。
2. 服务按**操作、模型及版本、引擎、权重和请求设备**查找可用能力。CPU、CUDA、DirectML 分别探测，区分 DLL 装载失败、设备不支持或模型未开放。自动设备选择保留各操作已有的顺序，显式设备请求按既有回退选项处理并返回实际设备。不同权重格式之间的切换由业务显式选择。
3. 静态 CPU 入口和 DLL 入口都创建相同模型族的内部会话。模型内部组合本模型的加载、前后处理和执行引擎，持有相应张量及临时资源。主程序与 DLL 各持有自己的运行时对象。
4. 服务缓存可复用的推理会话，键包含模型版本、已解析的权重标识、引擎、设备编号和精度。参考音等影响会话状态的输入也参与相应缓存的区分或失效。实时流、可变状态和取消按会话的并发语义处理。
5. DLL 经轻量 C ABI 返回能力、状态码和不透明句柄。缓冲区的归属和释放由 ABI 明确约定。宿主会话持有模块引用，先停止执行和回调，再释放会话及 DLL。C++ 模块类型、Torch 张量及智能指针在各自二进制内管理。沿用现有 ABI 和调用约定，需要扩展能力时按版本协商。

~~~text
GSV CPU、RVC CPU
业务 → 模型 service → voc_torch_cpu.lib → CPU LibTorch

GSV CUDA、RVC CUDA
业务 → 模型 service → voc_torch_gpu.dll → CUDA LibTorch

Whisper GGML / CT2
业务 → service/whisper → voc_ggml_cpu.lib 或 voc_ct2_cpu.lib
                        → voc_ggml_gpu.dll 或 voc_ct2_gpu.dll

RVC DirectML
业务 → service/rvc → voc_onnxruntime_cpu.lib → voc_onnxruntime_gpu.dll
                                            → ONNX Runtime DirectML EP
~~~

模型服务链接 CPU 静态库，GPU 会话按引擎装载 DLL。RVC 的 DirectML 会话仍由宿主持有，DirectML EP 的注册和执行设置由 ONNX Runtime GPU 模块提供。运行时根据模型和设备探测报告具体能力。

### 4.4 现有代码改造顺序与验收

1. **先提取已证实可复用的运行时。** 从 GSV 的 `script_module.cpp`、Silero VAD 和 LongCat 的 TorchScript 加载路径提取共同的加载、设备及执行辅助，保留各模型的张量形状、输出语义和特殊图处理。再拆分 whisper.cpp/CT2 的引擎会话与模型参数，统一可复用的 ORT 资源封装。按表归位模型实现，模型资产下载和用户路径管理由业务库负责。
2. **按推理引擎组织实现。** 引擎会话、设备参数、资源管理和 SDK 兼容归同一个引擎目录。CMake 分别选择 CPU 静态库和 GPU DLL 的 SDK。
3. **收敛宿主与 DLL 的依赖。** 宿主加载与任务调度位于模型服务。RVC 离线、实时与训练的 CPU 和 GPU 构建共用执行会话源码。DLL 适配器直接调用会话。业务层负责配置转换，音频库负责设备和音频流。RVC DirectML 的会话仍在宿主，执行提供程序接入 ONNX Runtime GPU 模块。[LibTorch 版 RVC 的构建目标](../code/backend/inference/service/rvc/gpu.cmake)
4. **分批切换业务调用。** 先切换 Whisper GGML/CT2，再切换 GSV 合成和 RVC 离线、实时变声，随后迁移其他识别、增强和辅助模型入口。将训练中使用的 FRCRN 归位到 FRCRN 模型和服务。宿主侧训练数据准备通过该服务调用，DLL 内的执行入口复用已链接的模型组件。保留现有权重、配置与用户数据的解析规则，以及已经发布的 C ABI。
5. **用现有 16 并行作业构建并验收。** 按第 7 节构建 Release 与 GPU。发布目录部署 GGML、CTranslate2、LibTorch 和 ONNX Runtime 的 GPU DLL。验证无 CUDA 时的静态 CPU 和 CT2 CPU、无 CUDA 环境中的 RVC DirectML、可用 CUDA 环境中的 GSV/RVC/Whisper，以及缺 DLL、ABI 版本不兼容、权重错误和显式设备不可用。对比迁移前后的既有输出和实时延迟，覆盖会话释放、取消、重新加载、界面切换与模型错误回传。再按具体模型与设备更新可用能力清单。

### 4.5 CTranslate2 纯 CPU 构建

- Release 使用 CTranslate2 v4.9.1 的 x64 `/MT` 静态目标。关闭 CUDA、cuDNN 和 HIP，CPU 的浮点矩阵运算使用现有 OpenBLAS，INT8 矩阵运算使用 Ruy。构建 CT2 无需安装 CUDA Toolkit。[CTranslate2 构建选项](https://github.com/OpenNMT/CTranslate2/blob/v4.9.1/docs/installation.md)
- 在 Release 中，设备选 `cpu` 或 `auto` 时，通过 `voc_ct2_cpu.lib` 的静态入口执行，复用现有 Whisper CT2 权重、Mel 特征和解码。显式选 `cuda` 时按需加载 `voc_ct2_gpu.dll`。
- 主程序通过 `VOC_CT2_CPU_ROOT` 链接本机 `ctranslate2-4.9.1-cpu-static-openblas` 目录中的预编译库。该 SDK 包含 CTranslate2、Ruy、cpu_features、cpuinfo、clog 和配套头文件，OpenBLAS 由 `OPENBLAS_ROOT` 提供。GPU 模块通过 `VOC_CT2_STATIC_ROOT` 使用独立的 `ctranslate2-4.9.1-static-openblas` SDK。CPU SDK 缺失时，CMake 从 `VOC_CT2_CPU_SOURCE` 指定的本地 4.9.1 源码（含子模块）以 16 个作业构建 Release，安装后清理临时构建目录。缺少本地源码会在配置阶段给出路径。
- 验收检查 CT2 目标的编译选项及链接依赖，确认未启用 CUDA。使用只有 Release 主程序的验证目录，分别以 `cpu` 和 `auto` 运行真实 Whisper CT2 权重，检查后端报告 CPU、转写成功以及标注文件产出。

本机验证使用独立的可执行文件目录及精简的系统 PATH，目录只含 `voc.exe` 和程序已有的 Intel OpenMP 运行库。Whisper `medium.en` 对同一段测试音频的 `cpu + int8` 与 `auto + float32` 转写均成功，各生成一份标注清单。静态归档及主程序的依赖检查均通过。

### 4.6 CTranslate2 CUDA 构建

- Release 构建的 GPU 阶段将 CUDA 版 CTranslate2 静态 SDK 和 Whisper CT2 的适配入口链接进 `voc_ct2_gpu.dll`。主程序查询该引擎的能力并打开 CT2 CUDA 会话，CUDA 运行依赖由目标机提供。
- 将 `out/gpu/bin/voc_ct2_gpu.dll` 与另外三个引擎模块部署到 `out/bin/`。CPU 主程序链接单独构建的 `voc_ct2_cpu.lib`。
- 本机在 RTX 5060 Laptop GPU 上，通过已部署的模块使用 Whisper `medium.en` 运行 `cuda + float16`，后端报告 CUDA，转写成功并生成标注清单。

### 4.7 Whisper 服务落地

- 业务通过 `import voc.inference.whisper;` 创建 `WhisperSession`。批量标注、切片、音色包评估和 CLI 使用统一的请求、结果和停止令牌。并行转写使用独立会话。Whisper 权重下载和预设归业务的资产库。
- GGML 的自动设备选择优先使用 CUDA，模块或设备不可用时使用 CPU。CT2 的 Release 构建在显式 CPU 或自动模式下使用静态 CPU 后端，显式 CUDA 使用 CTranslate2 自己的 DLL。GGML 的时间戳和 CT2 的语种检测与转写路由保留在原有使用路径。
- 两种引擎的宿主加载代码和 DLL 导出适配位于 `service/whisper/`。权重读取、CT2 特征和词表处理位于 `models/whisper/`，CPU 和 CUDA 编译各自选用的推理 SDK，分别共用 `backends/ggml/` 与 `backends/ctranslate2/` 中的引擎会话源码。GSV、RVC 等服务在后续模型迁移中继续按本节的目录边界落地。
- 转写结果缓存使用音频内容、模型文件的规范路径及文件版本、实际运行后端和解码选项。缓存版本更新后，旧缓存文件可保留。
- 本机以同一段测试音频对照了重构前后的标注输出，GGML 的 CPU、CUDA 和 CT2 的 CPU INT8、CUDA FP16 四条路径均一致。验证了 GGML 无 GPU DLL 时的自动回退与显式 CUDA 失败、GGML CUDA 的 token 时间戳，以及 CT2 在带 GPU DLL 和独立 CPU 环境下的 CPU 选择。Whisper 原有的 15 个 GPU ABI 导出保持一致。

## 5. 独立训练库

~~~text
code/backend/training/                         # voc_training.lib
├── training.ixx
├── service/
│   ├── types.ixx                          # 请求、进度、检查点和产物
│   ├── synthesis.ixx                      # 合成模型训练 API
│   └── conversion.ixx                     # 变声模型训练 API
├── synthesis/
│   └── gsv/
│       ├── common/
│       │   ├── dataset/
│       │   ├── gpt/
│       │   ├── sovits/
│       │   └── export/
│       ├── v5dev/
│       ├── v5turbo/
│       └── gpu_abi/
└── conversion/
    └── rvc/
        ├── common/
        │   ├── dataset/
        │   ├── features/
        │   ├── trainer/
        │   ├── index/
        │   └── export/
        ├── v1/
        ├── v2/
        └── gpu_abi/                       # RVC CUDA 训练入口
~~~

训练按业务、模型族、具体版本组织。训练库负责特征准备、模型训练、进度、取消、续训和权重导出。业务库负责选择用户素材、管理训练工程并登记产物。龙猫当前提供推理能力，训练目录随实际能力加入。

## 6. 业务库

~~~text
code/backend/workflows/
├── synthesis/                             # voc_synthesis.lib
│   ├── synthesis.ixx
│   ├── training.ixx                       # 微调请求和产物登记
│   ├── longcat/
│   └── gsv/
├── conversion/                            # voc_conversion.lib
│   ├── conversion.ixx
│   ├── training.ixx
│   ├── file/
│   └── realtime/
├── transcription/                         # voc_transcription.lib
├── enhancement/                           # voc_enhancement.lib
├── workshop/                              # voc_workshop.lib
│   ├── project/
│   ├── slicing/
│   ├── annotation/
│   └── voice_export/
├── assets/                                # voc_assets.lib
│   ├── models/
│   ├── voices/
│   └── history/
└── settings/                              # voc_settings.lib
    ├── settings.ixx
    └── compatibility/
~~~

依赖方向为 `GUI/CLI → workflows → inference/service、training/service、audio`。`foundation` 和 `tasks` 提供通用能力。业务请求和结果使用稳定的类型。

模型资产库负责 FunASR、Paraformer、UniASR、CT-Transformer 和 G2PW 的权重获取。GSV 合成在后台准备 G2PW，缺少可用权重时继续使用词典处理多音字。GSV 训练产物分别由 `gsv_training` 和 `gsv_training_cuda` 静态目标构建。

FRCRN、UVR HP2 和 UVR FoxJoy 的实现位于各自的模型目录。增强服务通过 `voc_audio_models` 静态库使用这些模型。中文 CTC 对齐及其 CUDA ABI 位于 `service/wav2vec2/`。

RVC 的音源分离、训练清单读写和说话人元数据读取通过 `voc_tasks` 执行。RVC 页面显示与当前模型或清单目录匹配的结果。音源分离状态由业务任务持有，页面切换期间仍能继续执行。

## 7. 部署权重与构建

~~~text
mkvoc/models/
├── longcat/longcat_3.5b/
├── gsv/
│   ├── v5dev/
│   ├── v5turbo/
│   ├── frontend/
│   ├── denoise/
│   ├── uvr/roformer/
│   ├── train/
│   └── training_base/
├── rvc/
│   ├── assets/
│   ├── models/
│   └── indices/
└── asr/
    ├── whisper/
    │   └── ct2/
    ├── funasr/
    ├── silero/
    └── wav2vec2/
~~~

项目根目录的 `models/` 保存权重和运行资源。`code/backend/inference/models/` 保存模型实现，用户训练产物放在根目录的 `training/`。发布时保留用户模型、音色、训练产物和 GUI 配置路径。

在项目根目录使用 CMake 4.5 或更高版本、Ninja 和 Visual Studio 2026 x64 开发者终端 直接配置并构建 Release，无需 CMake 预设。

~~~powershell
cmake -S code -B out/build/voc-ninja -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build out/build/voc-ninja --config Release --target voc_bundle --parallel 16
~~~

CMake 在配置时自动检测本机的 CUDA Toolkit。第一阶段使用 `out/build/voc-ninja/` 的缓存，以 16 个并行作业生成 `out/bin/voc.exe`。未检测到兼容的 Toolkit 时，部署 CPU 运行库后即完成构建。

检测到兼容的 Toolkit（与现有引擎 SDK 配套的 CUDA 13.x，最低 13.3）时，主程序构建成功后才开始第二阶段。CMake 在 `out/build/voc-ninja/gpu/` 独立配置 GPU 模块及其依赖，以 16 个并行作业在 `out/gpu/bin/` 生成 `voc_ggml_gpu.dll`、`voc_ct2_gpu.dll`、`voc_torch_gpu.dll` 和 `voc_onnxruntime_gpu.dll`。四个 DLL 全部构建成功后，统一复制到 `out/bin/`。

ONNX Runtime CPU 和 DirectML 的原生依赖分别发布到 `out/bin/onnxruntime-cpu/` 和 `out/bin/onnxruntime-directml/`。DirectML 的原生依赖与许可证默认取自 `out/deps/onnxruntime-directml`，可通过 `VOC_ORT_DML_ROOT` 指定目录。[Microsoft ONNX Runtime DirectML 1.20.1](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime.DirectML/1.20.1)

验收覆盖 GUI 启动退出、CLI 入口、后台任务取消与过期结果处理、音频重采样、真实模型推理、分引擎 DLL 能力查询和分引擎发布文件清单。记录实测覆盖范围及仍需功能验证的项目。

