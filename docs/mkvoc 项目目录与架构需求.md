# mkvoc 项目目录与架构需求

声匠把声音克隆、语音合成、变声、转写、音频处理和模型训练放在同一个桌面程序里。本文约定各层职责、源码落点和交付条件。具体的模型目录、服务图、设备支持与实测范围见[模型推理与训练设备架构](模型推理与训练设备架构.md)。

## 0. 开发约定

- 工程使用 C++23 命名模块和 `import std;`。接口、实现、测试和工具遵守相同约定。主程序与 GPU 插件共用一张 Ninja 构建图和本配置的标准库模块。Win32、第三方 SDK 与 C ABI 保留必要的头文件和链接约定。
- 用结构体表达状态，用组合划分职责，可在编译期确定的分派使用模板。文件名和模块名体现功能、模型或组件。资源句柄采用 RAII，所有权明确，静态共享对象要有线程安全的初始化与销毁策略。
- GUI 与 CLI 共用业务流程。同一功能的路径解析、设备选择和错误处理集中在对应的业务或服务层。模型、训练与计算库不依赖页面控件。
- 源码树按职责组织。设备、模型版本与权重格式有独立含义。在已有后端下实现所需模型，多个后端各自实现同一模型时分别归到对应目录。

## 1. 项目总目录

~~~text
mkvoc/
├── code/
│   ├── CMakeLists.txt              构建入口
│   ├── msvc.cmake                  MSVC 编译选项与模块支持
│   ├── app/                        主程序、界面、命令行与打包
│   ├── backend/                    业务、任务、音频、模型、服务和训练
│   ├── resources/                  运行资源、模型目录数据和许可
│   ├── tests/                      测试源码、测试样本与部署场景
│   └── tools/                      字形和参考数据工具
├── docs/                           现行文档、images/ 截图和 archive/ 历史资料
├── models/                         部署权重
├── training/                       用户的训练工程、断点和导出权重
├── voices/                         音色包
├── input/                          输入素材
├── output/                         处理结果
├── config/                         设置与窗口布局
├── build/                          独立开发构建树，产物随配置隔离
├── out/                            VS 默认产物、旧版布局和用户保存的音频
└── dist/voc/                       执行打包目标时生成
~~~

运行数据与源码分开管理。程序首先使用手动指定的有效路径，再按资源类别查找工作区和程序目录。缺少某一组权重时，应指出缺失的文件及受影响的功能。

## 2. 前端界面与命令行

[主程序入口](../code/app/main.cpp)在无参数时启动工作台，有子命令时进入 [CLI](../code/app/cli/)。[GUI](../code/app/gui/) 使用本地安装的 `Mk::mkui` 和 Assimp。

窗口模板描述导航和内容区域。页面模板声明参数、操作、进度与结果，由具名区域填充控件。页面用稳定 ID 分派，主题与公共组件统一颜色、字号、间距、DPI、焦点和禁用状态。宽窄窗口、滚动、波形编辑、深浅主题与多语种字体的验收见[工作台设计与验证](工作台设计与验证.md)。

## 3. 基础能力、后台任务与音频

| 目录 | 要求 |
| --- | --- |
| [foundation](../code/backend/foundation/) | `paths/` 和 `text/` 提供路径、文件访问、编码与文本处理。[标注模块](../code/backend/foundation/annotation.ixx)提供共享元数据接口 |
| [tasks](../code/backend/tasks/) | 执行队列、任务状态、停止令牌、异常、进度与结果回传共用一套任务控制 |
| [audio](../code/backend/audio/) | `buffer/`、`codec/`、`resample/`、`analysis/`、`devices/`、`playback/` 分别管理缓冲、编解码、重采样、分析、采集和播放 |

目录扫描、模型加载、推理、训练与波形计算在后台进行。主线程提交请求和应用结果。只禁用与任务冲突的控件，保留导航和取消。关页、切换工程或重复请求后，按页面实例和请求 ID 丢弃过期结果。实时回调负责收发音频缓冲，推理交给会话工作线程。

GSV 数据准备保留 float32 余量，降混并重采样到 32 kHz，再生成 HuBERT 需要的 16 kHz 输入。使用静态 libsoxr 或内部重采样实现，保持训练数据格式一致。

## 4. 模型推理

### 源码归属

| 位置 | 职责 |
| --- | --- |
| [inference/service/inference](../code/backend/inference/service/inference/) | 提供类型化推理接口，组织请求、会话、设备选择和结果 |
| [inference/service/runtime](../code/backend/inference/service/runtime/) | 供推理与训练共用，定位 GPU 服务 DLL，校验 ABI 和能力，管理模块生命周期 |
| [models](../code/backend/models/) | 按 `ggml/`、`ctranslate2/`、`torch/`、`onnxruntime/`、`native/` 放置模型、版本和组件。`detail/` 保存共用类型 |
| [inference/backends](../code/backend/inference/backends/) | 对接 SDK、执行计算图、管理设备、张量和底层会话 |

服务按操作、模型版本、权重、后端与请求设备查找能力，区分插件缺失、设备不可用和模型不支持。返回实际使用的设备与错误。复用会话时区分模型版本、权重标识、设备编号、精度与影响状态的参考音。并行请求隔离可变状态，取消和释放遵循会话的并发约定。

### 服务与二进制边界

CPU 实现通过静态库链接到调用方。GPU DLL 由[服务层的构建规则](../code/backend/inference/service/CMakeLists.txt)定义，业务和页面只调用服务。加载器核对 `voc_inference_gpu_open`，再绑定目标服务。跨 DLL 传递版本化的 C 接口、状态码、缓冲描述和不透明句柄。由分配方释放资源。会话结束前先停止计算和回调，保持模块引用有效。

- Whisper 通过 `WhisperSession` 服务处理批量标注、切片、评估和 CLI 转写。GGML 使用单文件权重，CT2 使用模型目录。并行转写使用独立会话。转写缓存按输入内容、模型文件与版本、实际后端及解码选项区分。
- CT2 CPU 静态 SDK 使用 OpenBLAS 与 Ruy，CPU 模式可独立构建和运行。含静态 CT2 的构建中，`auto` 使用 CPU，显式 `cuda` 使用 CT2 GPU 服务。GGML 自动模式优先 CUDA。
- FunASR Nano、Paraformer 和 FSMN VAD 使用 GGML。Nano 通过 llama.cpp 执行 Qwen 解码。CT-Transformer 的 Sherpa 标点处理属于模型层，张量计算交给 ONNX Runtime。
- ONNX Runtime CPU 静态链接。DirectML 版 ORT 静态并入 ONNX GPU 服务，调用 Windows 自带的 DirectML。RVC 特征提取和合成可分阶段选择设备。

## 5. 模型训练

[训练服务](../code/backend/inference/service/training/)向业务层提供设备查询、数据准备、启动、续训、取消、进度、错误和产物路径。CPU 入口静态链接，CUDA 训练与推理共用 `voc_torch_gpu.dll`，共用相同的模块加载器。

| 层次 | 职责 |
| --- | --- |
| [训练业务](../code/backend/training/) | [GSV](../code/backend/training/torch/gsv/) 负责清单、分桶和 GPT、SoVITS 调度。[RVC](../code/backend/training/torch/rvc/) 负责多说话人、索引、训练与续训计划。[公共调度器](../code/backend/training/common/schedule.cpp)组织批次、取消和指标回传 |
| [计算契约](../code/backend/compute/) | 以项目类型描述设备、随机排列、批次、执行请求和训练会话。业务代码只依赖这些契约，不直接引入第三方计算头文件、类型或别名 |
| [Torch 计算实现](../code/backend/inference/backends/torch/training/) | 持有设备张量、模型副本、梯度、优化器和 AMP 状态，执行特征计算、反向传播、参数更新与权重序列化 |

业务决定保存、恢复和发布的时机，后端负责按原格式读写。DLL 只传递约定的参数和句柄，插件分配的对象由对应插件释放。

## 6. 业务流程

[workflows](../code/backend/workflows/) 将用户选项转换为服务请求，登记生成结果和训练产物。

| 目录 | 业务 |
| --- | --- |
| `assets/{models,voices,history}`、`settings/` | 权重获取、音色、历史和路径设置 |
| `synthesis/{longcat,gsv}` | 声音克隆、合成、参考音与模型选择 |
| `conversion/{file,realtime}` | 文件变声与实时变声 |
| `enhancement/`、`transcription/` | 降噪、分离、识别和标注 |
| `workshop/{annotation,project,slicing,voice_export}` | 原文分段、识别与对齐、工程精修、校对、切片与音色包导出 |

切片流程按原文段号关联区间，识别草稿和源台词分别传递。时间轴的浏览手势不能改写区间。项目保存、GSV 清单和音色包导出使用同一份已确认的工程快照。具体操作见[切片编辑](工作台设计与验证.md#音色工坊的切片编辑)。

GSV 合成在后台准备 G2PW，权重不可用时可使用词典处理多音字。FRCRN 和 UVR 的模型实现归各自后端。RVC 分离任务的状态由业务任务持有，页面只显示与当前模型或清单目录匹配的结果。

## 7. 构建、部署与验收

[开发与测试指南](../code/README.md)给出可复现的 Release 命令。Release 默认输出到 `out/bin/`。隔离构建通过 `VOC_OUTPUT_ROOT` 指定独立产物目录。主工程按 CUDA Toolkit 13.3 的检测结果启用四个或零个 GPU 插件，默认目标、安装规则和 ABI 用例共用同一清单。`voc_package` 单独发布到 `dist/voc/`。构建和打包不得覆盖用户模型、训练、音色、素材与配置。

| 场景 | 验收条件 |
| --- | --- |
| 最小 CPU 部署 | 仅提供主程序、OpenMP 运行库和所需外部数据时，帮助、路径解析和 CPU 转写可用。显式请求缺失的 CUDA 服务应有明确错误 |
| GPU 服务 | 校验四个服务的文件、能力和 ABI。验证自动选择、设备不可用时的处理、错误插件及实际执行设备 |
| 推理与训练 | 使用真实音频与匹配权重，检查结果、取消、资源释放、训练进度、断点恢复与导出。逐项注明测试范围 |
| 工作台 | 验证启动和退出、任务冲突、过期结果、主题、窗口尺寸、音频播放与输入焦点 |
| 文件交付 | 核对媒体组件、第三方许可和插件依赖。只清理确认可再生成的目录，保留 `out/gui/` 与 `out/output_audio/` 中的用户数据 |
