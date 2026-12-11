# 声匠 · 音色克隆工作台

界面（mkui / ImGui）与推理引擎（LibTorch）合成**一个 CMake 工程、一个程序（voc.exe）**：
推理在本进程的工作线程上跑，没有子进程。同一个 exe 有两个入口——
无参数启动 GUI；带子命令（`selftest` / `vocsp` / `gsv-asr` / `gsv-models` 等）时进入控制台 CLI 模式。

界面与业务的分层、页面布局、后台任务约定和本机验证记录见[工作台设计与验证](../docs/工作台设计与验证.md)。

## 源码目录

| 目录 | 职责 |
| --- | --- |
| `app/main.cpp` | GUI 和 CLI 的共同入口 |
| `app/gui/` | 窗口、导航、页面布局模板、控件与页面任务回传 |
| `app/cli/` | 命令行参数与终端输出 |
| `backend/workflows/` | 合成、变声、转写、音色工坊、资产和设置业务 |
| `backend/inference/backends/` | 各 SDK 的通用会话、设备和执行能力 |
| `backend/inference/models/` | 各模型的权重、输入输出和推理组件 |
| `backend/inference/service/` | 应用侧的推理会话、设备选择和 GPU DLL 加载 |
| `backend/training/` | GSV 合成训练与 RVC 变声训练 |
| `backend/audio/` | 编解码、重采样、音频分析、设备和播放 |
| `backend/tasks/` | 后台执行、取消和结果回传 |

各模块的 `CMakeLists.txt` 声明本目录的目标、源文件和链接依赖。共享模块接口由所属目录的 `interfaces.cmake` 登记。主程序的两阶段部署入口在 `app/bundle.cmake`。

项目自有 C++ 接口在 `.ixx` 中声明，通过命名模块共享。各翻译单元用 `import std;` 引入标准库。外部 SDK 在使用处引入所需的声明或宏。

## 构建

在 Visual Studio 2026 的 x64 开发者终端进入 `code/`，使用 CMake 4.5+ 和 Ninja。CMake 根据 `import std;` 自动构建 MSVC 标准库模块。

```powershell
cmake -S . -B ../out/build/voc-ninja -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build ../out/build/voc-ninja --config Release --target voc_bundle --parallel 16
```

配置时自动检测 CUDA Toolkit。构建先生成 `../out/bin/voc.exe` 并部署 CPU 运行库。检测到兼容的 Toolkit 时，再用独立缓存 `../out/build/voc-ninja/gpu/` 配置 GPU 模块及其依赖，构建并部署四个引擎 DLL。两个构建阶段各使用 16 个并行作业。缺少兼容的 Toolkit 时自动跳过 GPU 阶段。

仅构建 CPU 主程序时，配置后指定 `--target voc`。

基础 SDK 来自 `C:\Cpp_Libs`（`include` + `lib` 直接引用，无 conan 痕迹），路径都可覆盖：

| 缓存变量 | 默认值 |
|---|---|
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
| `TVLIB_WITH_CUDA` | `OFF`（CPU 推理不链接 libtorch 的 CUDA 部分，见下） |
| `VOC_WHISPER_CUDA` | `OFF`（whisper.cpp ASR 走 CPU；ON 才用 CUDA 后端，exe 启动会依赖 CUDA DLL） |

工作台通过 `import mkui;` 使用已安装的 `Mk::mkui` 静态库。默认安装位置是 `C:/Cpp_Libs/mt/lib/Release/mkui`，其 Assimp 依赖由 CMake 在本地解析。几何缓存和字体接口的限制见[模块版 MKUI 适配报告](../docs/MKUI模块版适配报告.md)。

只支持 `/MT`（静态 CRT）：`C:\Cpp_Libs\mt` 下的预编译包都是 `/MT`，
Debug(`/MTd`) 会 CRT 冲突，因此工程只保留 `Release` / `RelWithDebInfo` 两种配置。

### 基础发行包（唯一 voc.exe，不需要 CUDA）

默认 `TVLIB_WITH_CUDA=OFF`：只链 CPU 部分（torch.lib / torch_cpu.lib / c10.lib），
`dumpbin /dependents out\bin\voc.exe` 里**不再出现** cudnn64_9 / cublas64_13 / cublasLt64_13 /
cufft64_12 / cusparse64_12 / cusolver64_12 / nvrtc64_130_0，没装 CUDA / 没 NVIDIA 驱动的机器也能启动。
主程序静态链接各引擎的 CPU 入口，模型服务按需加载对应的 GPU DLL。

### 发行与各引擎的 GPU 模块

GPU 阶段在 `../out/gpu/bin/` 构建 `voc_ggml_gpu.dll`、`voc_ct2_gpu.dll`、`voc_torch_gpu.dll` 和 `voc_onnxruntime_gpu.dll`，成功后部署到主程序同目录。LibTorch CUDA 模块提供 GSV 合成和训练、RVC 离线和实时变声及训练。ONNX Runtime 模块接入 DirectML，原生运行库由 `VOC_ORT_DML_ROOT` 指定。龙猫 3.5B 使用 CPU AOT。

从项目根目录运行以下命令，CMake 会先构建主程序和当前配置启用的引擎，再把可执行文件、运行库、第三方许可和使用说明打包到 `dist/voc/`。

```powershell
cmake --build out/build/voc-ninja --config Release --target voc_package --parallel 16
```

已有构建产物时，可用 `cmake --install out/build/voc-ninja --config Release --component VocRuntime --prefix D:/dist/voc` 安装到指定目录。发行规则见 [app/package.cmake](app/package.cmake)。CUDA 功能使用本机 NVIDIA 驱动和 CUDA 运行库。HuBERT 数据准备的 CPU 降混和重采样由 `voc_audio.lib` 提供。

### FunASR 转写与 GSV 推理运行时

Fun-ASR-Nano 和 Paraformer 使用 voc_funasr_cpu.dll 在工作台进程内转写。模型源码位于 `backend/inference/models/funasr` 和 `models/fsmn_vad`。服务组合模型，静态 `backends/ggml` 负责 CPU 图执行，`backends/llama_cpp` 为 Nano 提供 Qwen 解码会话，funasr/punc 中的 Sherpa-ONNX 和 ONNX Runtime 提供标点恢复。运行 voc gsv-asr --help 查看参数。

| CMake 缓存变量 | 离线构建使用的本地依赖 |
| --- | --- |
| `VOC_FUNASR_SOURCE_DIR` | 默认 `C:/Cpp_Libs/src/FunASR-a57c05bf`。使用 FunASR `runtime-llamacpp-v0.2.6` 的 `runtime/llama.cpp/` 和仓库根目录的 `LICENSE`。[上游源码](https://github.com/modelscope/FunASR/tree/a57c05bfe2a91b5e0cb0983479634eba3e28ede5/runtime/llama.cpp) |
| `VOC_LLAMA_ROOT` | 默认 `${CPP_LIBS_ROOT}/llamacpp-funasr-cpu-803b7fca`。使用上游固定的 llama.cpp 提交，以 Release、`/MT`、静态 CPU 后端和 AVX2 构建并安装其 CMake 包。[对应版本](https://github.com/ggml-org/llama.cpp/tree/803b7fcae893e9caaee3921779628fef83ac0965) |
| `VOC_SHERPA_ONNX_ROOT` | 默认 `${CPP_LIBS_ROOT}/sherpa-onnx-1.12.20`。使用 Windows x64 shared no-tts SDK 的头文件和 `lib/sherpa-onnx-c-api.dll`。标点 DLL 与工作台共用 `${CPP_LIBS_ROOT}/onnxruntime` 的 CPU 运行库。[SDK 发行版](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v1.12.20) |

GSV 合成使用当前 LibTorch 在进程内完成声学推理和自回归解码，批量解码的投影也由 LibTorch 计算。合成参考音和训练数据准备均在进程内加载 `ssl.pt` 提取 HuBERT 特征。训练数据准备页选择 CPU 时使用主程序链接的 LibTorch，选择 CUDA 或指定包含 CUDA 的分片时加载同进程的 `voc_torch_gpu.dll`。[参考音提取](backend/inference/models/gsv/common/reference_audio/features.cpp) · [训练设备选择](backend/training/service/prepare_dataset.cpp) · [训练特征提取](backend/training/synthesis/gsv/common/dataset/prepare_dataset.cpp)

## 界面（按模块导航）

侧栏按功能模块组织（Ctrl+1..4 = 龙猫 · 声音克隆 / GSV · 语音合成 / RVC · 变声 / 设置）：

~~~
龙猫：声音克隆 · 音色工坊（切片工作台 + 生成音色包） · 音色库 · 输出
GSV ：语音合成 · 数据工具 · 微调训练 · 输出
RVC ：变声 · 音源分离 · 模型工具 · 训练 · 实时变声 · 常见问题 · 输出
系统：运行日志 · 设置
~~~

顶栏面包屑显示「模块 › 页面」。输出按模块分目录（默认 <工作区>\out\output_audio\）：
longcat\（龙猫克隆）、gsv\（语音合成 + 数据工具产物）、rvc\（变声 / 分离）；各模块「输出」页只列本模块结果。
输出页支持 WAV / FLAC / MP3 / M4A / AAC / OGG / WMA：WAV 直接读文件头拿时长/采样率；
其它格式选中后用 Windows Media Foundation 解码出波形与时长，并可试听（内部转临时 WAV）。

页面内信息层级：音色库选中即加载参考音波形；音色工坊切片工作台空状态给输入/分析引导；
音色工坊切片工作台、RVC 变声/模型工具/分离/训练、实时变声、GSV 合成的参数卡全部为单张全宽 + 底部固定操作条，不再有右侧状态卡；阶段/进度/错误统一显示在窗口底部状态栏；运行日志支持级别筛选与告警计数。

窗口外壳：各模块子页面统一由侧栏导航切换（GSV / RVC 页面内不再重复放导航页签）；原生标题栏跟随应用主题（DWM，暗色不再出现白条），标题文字跟随「模块 › 页面」；
顶栏按统一间距 token 做流式排布（品牌 │ 面包屑 │ 右侧主题/帮助图标）；引擎与模型状态不占顶栏
（在底部状态栏与设置页展示）；侧栏 / 状态栏与顶栏使用同一条左右安全边距基线。
语音切片页（龙猫）：专业切片工作台——raw/<角色>/ 目录分析（有文本走 ASR+对齐，无文本自动/强制 ASR；可选 UVR 人声分离、FRCRN 降噪预处理，UVR 预设/降噪权重在工作台选择，CPU/CUDA/自动设备在设置→模型→推理设备统一设置），频谱+时间轴切点编辑（缩放/拖动/横向滚动/中键平移/seek）、区间↔文本列表自由滚动联动、异常检查、生成音色包（含 profile.pt）/ GSV 32k 清单 / 切点 JSON，可加载切点 JSON 恢复工程；音频解码与频谱后台加载，点分析不卡 UI；分析中按「全档 ASR 粗句 → 段级转写」流式显示草稿区间，仅 GPU 自动并行：短音频（<60s）串行；8GB 卡 1 worker，显存足够（通常 12GB+）才 2；岛级/段级共用 GPU 上下文池；CPU 主路径串行，`VOCSP_ASR_WORKERS` 可覆盖；
同一能力 CLI：voc.exe slice --raw <目录> --out <目录> [--preset quick|standard|high]。
模型路径自动探测与手动指定见下节。

## 模型加载（自动探测 / 手动指定）

设置页新增「模型」页签，按模块分组（每组带「恢复自动」+ 区块状态）：

| 分组 | 可指定路径 | 区块状态（缺失只影响对应功能） |
|---|---|---|
| 龙猫 LongCat | 模型目录 | text_encoder.pt / vae_encoder.pt / vae_decoder.pt / DiT 包（dit_*_pkg）/ umt5_spiece.model |
| GSV | 模型目录（v5turbo/v5dev）、文本前端、分离模型、微调底模 | ssl.pt / bert.pt / cfm.pt / vocoder.pt / vq.pt / t2s.pt |
| RVC | 包根目录（assets）、推理 .pth、检索 .index | hubert_base / rmvpe / assets/weights / 推理权重 |

默认自动探测：优先程序目录（voc.exe 所在目录）的 models\ 结构：

~~~
models\longcat\longcat_3.5b\
models\gsv\{v5turbo,v5dev,frontend,uvr,training_base}\
models\rvc\{assets,models,indices}\
models\asr\{whisper,silero,wav2vec2,funasr}\
~~~

找不到时回退旧工作区路径（exported_models、gsv_cpp/out/models、downloaded_models 等）。
手动指定写入 settings.ini；启动时校验，路径失效自动回退到自动探测结果（界面显示「手动/自动」）。
CLI 诊断：voc.exe models 打印解析路径与区块就绪状态（VOC_CLI_LOG 可落盘）；冒烟钩子
VOC_GUI_SETTINGS_TAB=model 让设置页直接打开「模型」页签（含按模型 CPU/CUDA 的设备矩阵）；原「生成」页签已隐藏，生成参数统一在声音克隆页。

## 运行

```powershell
out\bin\voc.exe
```

- 工作区自动发现：从 exe 所在目录向上找同时含 `exported_models` 与 `audio_text` 的目录。
- 设置与窗口布局：`<root>/out/gui/settings.ini`、`<root>/out/gui/layout.txt`。
- 生成结果：`<root>/out/output_audio/*.wav`（各引擎采样率不同：LongCat AudioDiT 24 kHz、RVC 32/40/48 kHz、GSV 48 kHz；默认 16 bit 单声道，RVC 输出格式/位深可选）。

## 变声（RVC，左侧「变声」页）

把任意音频（WAV/FLAC/MP3/M4A/AAC/WMA…）转成 RVC 模型的目标音色，引擎位于 `backend/inference/models/rvc/common`（进程内推理，无 Python / 无子进程）：

1. 选择输入音频（WAV/FLAC/MP3/M4A/AAC/WMA…；WAV 走内置读取器，非 WAV 走 Windows Media Foundation 解码）；
2. 选择 **RVC 包根目录**（含 `assets/hubert_base` 与 `assets/rmvpe`）、`.pth` 模型，可选 `.index`；
3. 调音高（半音）/ **f0 提取方法（rmvpe / pm / fcpe）** / 索引率 / 清辅音保护 / RMS 混合 / 说话人 / 输出重采样 / 设备，点「开始转换」；
4. 结果写入 `out/output_audio/<输入名>_rvc.wav`，同时进入「生成记录」，可直接试听。

- 模型按（根目录 + 模型 + 索引 + 设备 + 精度）缓存：**换音频不重新加载**，第二次转换只花推理时间；
- **多说话人**：模型 .pth 里带官方 `speaker_info`（`[{"id","name"}]，process_ckpt.py 导出）时，
  页面把「说话人 ID」滑条换成名字下拉框（只允许声明过的 ID）；没有 `speaker_info` 时按 `emb_g` 行数
  显示 0..min(n_spk-1,109) 滑条（官方 Ako 模型 = 0-108）；越界 ID 在后台 runner 里也会被拒绝；
- **推理精度（三态 auto/on/off，2026-11-25 起默认 auto）**：CUDA 设备旁「半精度」下拉默认 **auto**——按官方
  `configs/config.py:21-44` GPU 规则判定（sm>6.1 且显存+0.4GB≥4 → fp16；sm==6.1 / GTX16 系 → fp32），
  on/off 可强制；启用后 HuBERT/RMVPE/net_g 全部 half（官方同款范围）+ fp16 切段档 3/10/60/65。CPU 恒 fp32；
  CUDA 不可用/CPU 构建时自动回退。持久化到 settings.ini 的 `rvc_use_fp16`（旧 0/1 自动映射 off/on）；
  同分档纯精度对拍 fp16 vs fp32 实测 SNR 25.68dB / corr 0.998649（历史 task-13 口径 16.73dB / corr 0.9894、
  显存 2055→1121 MiB）；本机 RTX 5060 上 auto→fp16（**默认行为变化**，旧基线用 off 复现）；
- **推理索引（省略即自动匹配）**：索引行留空时按官方 `get_index_path_from_model` 规则在 `<RVC包>/assets/indices`、
  `<RVC包>/logs`、模型目录里自动找 `added_*` 索引（显式 trained→added 替换）；找不到时报可读错误（选索引或把
  索引率调 0）。「索引混合率」默认 **0.75**（官方默认）。
  细节见 [backend/inference/models/rvc/common/README.md](backend/inference/models/rvc/common/README.md)「推理索引自动匹配」；
- **f0 提取方法**：页面「f0 提取方法」下拉 = `rmvpe`（默认，稳定）/ `pm`（Praat AC 的 C++ 移植）/
  `fcpe`（torchfcpe 导出图），持久化到 settings.ini 的 `rvc_f0_method`（0/1/2）。pm 与官方 parselmouth 逐帧对拍一致（清浊 100%、f0 相对误差 ≤5.3e-6），语义比
  rmvpe 保守（真实语音清浊一致率 82.5%，双方都判浊的帧上 f0 中位差 0.106 半音）。实时变声支持这三种方法。实现见 [backend/inference/models/rvc/common/README.md](backend/inference/models/rvc/common/README.md)；
- **输入格式**：WAV 走原内置读取器（PCM16/24/32、float32/64、EXTENSIBLE，数值与以前逐位一致）；FLAC/MP3/M4A/AAC/WMA 等走 Windows Media Foundation（`backend/inference/models/rvc/common/src/core/audio_decode.cpp`，动态加载 mfplat/mfreadwrite，**零新增链接依赖**）。非 WAV 优先按 PCM16 解码 ⇒ **无损 FLAC 与等价 WAV 的转换输出 md5 完全相同**；MP3/AAC 有编码器 delay 不裁剪（约 20–40 ms 前置偏移，音高轮廓与 WAV 输入中位差 <0.1 半音）。错误（缺 MF/不支持容器/损坏）以可读中文进日志。详见 [backend/inference/models/rvc/common/README.md](backend/inference/models/rvc/common/README.md) 的「输入格式（多格式解码）」；
- 默认 CPU fp32（约 0.9× 实时）；CUDA 设备上精度默认 auto（新卡→fp16，见上）。要 GPU：构建时加 `-DTVLIB_WITH_CUDA=ON`（exe 会依赖 CUDA DLL），
  再把「推理设备」切到 CUDA；未启用 CUDA 的构建会**自动回退 CPU** 并在日志里说明原因；
- **输出格式（task-33）**：变声页支持 WAV、FLAC、MP3、M4A 和编码器探测。默认仍输出 **WAV 16-bit（旧行为不变）**；WAV 24-bit PCM / 32-bit float 纯 C++
  写出（16-bit 量化与旧路径逐位一致）；FLAC/MP3/M4A 走 Windows Media Foundation（动态加载，零新增
  链接依赖）：FLAC 无损（解码与 WAV16 逐样本一致）、M4A 为 AAC/MP4、MP3 因本机 SinkWriter 拒绝 PCM
  输入改用 MP3 编码器 MFT 直接写帧（双声道=单声道复制，约 1201 样本编码器 delay）。本机探测
  MP3/AAC/FLAC 编码器均可用；PyAV/soundfile 验证 6 种输出全部可解码（有损 SNR MP3 27.8dB /
  M4A 32.5dB）。批处理命名 `<stem>_rvc.<格式>`；`--wav-bits` 仅 WAV 生效。详见
  [backend/inference/models/rvc/common/README.md](backend/inference/models/rvc/common/README.md) 的「输出格式」节。
- 维护/冒烟用的环境变量：`VOC_RVC_AUTORUN=1` + `VOC_RVC_INPUT=<wav/flac/mp3…>` 会在启动后自动跑一次转换（参数取自设置）。
- **GUI 入口**：变声页已提供「模型工具」页签（merge / extract-small；Wave1 起支持 sr/f0/info/version 与
  extract 的 info/no-half）与目录批量转换（task-32）；「输出格式」下拉（WAV 16/24/32f、FLAC、MP3、M4A）+
  MP3/M4A 码率滑条（默认 WAV 16-bit，旧行为不变）**持久化**（`rvc_output_format`/`rvc_bitrate`；2026-11-25
  夜修复 save 缺键）；「进阶」折叠区含复现种子、CUDA 卡号、x_pad/x_query/x_center/x_max 切段覆盖与
  「探测输出格式编码器（--probe-formats）」按钮；索引行提示「留空=自动匹配」。

### 模型工具

变声页提供模型融合和小模型提取，分别调用 io::merge_models 和 io::extract_small_model。

- 与官方 `train/process_ckpt.py::merge / extract_small_model` **实际调用官方函数对拍：49 项检查全 PASS**
  （weight 逐张量 bitwise 全等、dtype 全 float16、无 enc_q、config/sr/f0/version/info/speaker_info 全等；
  alpha=0/1 分别恒等于 A/B 的 half 权重；官方 merge/extract 的 `sr` 是 UI 字符串 "48k"，本实现逐字段
  一致；官方 savee/trainer 的 `sr` 仍是 int 48000）；
- 产物 `torch.load` 可读、官方 net_g `load_state_dict(strict=False)` 仅缺 enc_q（官方推理同路径）；
  C++ 变声页的 `Synthesizer::load`对 extracted/merged 均成功变声
  （7.98s@48k，CUDA fp32 RTF≈0.16-0.19）；
- `--sr/--f0/--version` 默认从权重/metadata 推断（text 通道/ups+noise kernel 组合/NSF 结构），显式
  指定时校验一致；`--no-half` 仅供调试；`--force` 覆盖；`extract-small` 也接受 savee 输入（官方只
  接受训练检查点，属 C++ 扩展）；详见 [backend/inference/models/rvc/common/README.md](backend/inference/models/rvc/common/README.md) 的「模型工具」节。

## 训练（RVC，纯 C++）

左侧「训练」页用**纯 C++/LibTorch**（无 Python）微调 RVC 生成器：

1. 素材：选 mp4/mkv/m4a/wav（内部用 Media Foundation 解码到 48k）；
2. 数据集目录 / 模型输出目录（默认 `out/rvc_train/{dataset,models}`）；
3. **训练底模**：训练页「训练底模」选择带 enc_q 的 `.pth`（空 = 用「变声」页模型）。
   官方 pretrained G（`assets/pretrained_v2/f0G48k.pth`）用 `rvc_cpp/tools/ref/make_train_base.py` 转成
   `assets/weights/f0G48k_trainbase.pth`（560 张量：G + enc_q）；没有 enc_q 的底模会自动退回纯 GAN/L1（无 KL）；
4. 训练轮数 / batch / 学习率 / 保存频率 save_every_epoch / 数据集时长上限 / 最多段数 / 训练集类型（自动/单说话人目录/多说话人根）/ 设备（CPU/CUDA）/「GAN 微调」「训练后构建 index」→「开始训练」；CPU/CUDA 高级项含 AMP 三态、AMP 初始 scale、GPU 数据缓存预算。

产物：`out/rvc_train/models/rvc_<时间戳>.pth`（savee 格式，**「变声」页可直接加载**，Python torch.load 也兼容）
+ 官方工作流索引 `trained_IVF*.index` / `added_IVF*_Flat_nprobe_1_<模型名>_v2.index`（可被 Python faiss 与
C++ reader 读取；兼容 `get_index_path_from_model` 的 `_<experiment>_v2` 匹配），并额外留一个
`<模型名>.index` **硬链接**兼容别名（旧路径/文档继续可用）；带 enc_q 的底模训练出的 pth 保留 enc_q
（560 张量，≈144MB），既可直接推理，也可作为下一轮 KL 训练的底模；完成后点「用此模型」即可切到
变声页使用（同时设置 `.pth` + added `.index`）。

### 多说话人训练（2026-11-24 实现；2026-11-25 按官方 81eed5e 口径修正）

素材路径选**目录**时自动进入多说话人模式（目录结构 `<名称>_<ID>_<重复次数>/`，ID 0~109、repeat>=1；
官方 `tools/multispeaker.py` 约定）。训练页新增「多说话人训练集根目录」+「选择目录」按钮，以及「训练集类型」
下拉（0=自动 / 1=单说话人目录 / 2=多说话人根，对应官方 webui.py:2229-2235/2262-2266）。

- **官方已有该功能**：官方 commit `81eed5e` 即多说话人训练提交（webui.py:1169-1273 组装带 speaker_name/repeat 的
  6 字段 filelist、:1291-1296 多说话人 config 固定 `spk_embed_dim=110` + `speaker_info`；train.py:428-441 传 sid；
  train_index.py 逐说话人索引；docs/cn/cli.md:23-38/133-145）。旧文档「官方训练侧无实现」结论已勘误（见台账 §3.15/§3.43）；
- 扫描生成官方格式 `multispeaker_manifest.json`（`speakers[]` + `entries[]`，output_key 用 SHA-1 与官方同名）；
  数据集 manifest 每条样本带 `speaker_id`，repeat 作为过采样倍数（官方同义：filelist 行重复）；
- **emb_g 官方口径（Wave1）**：`n_spk=0`（默认 Auto）时多说话人 → `emb_g` 固定 **110 行**（`kOfficialSpkEmbedDim`）、
  `config[-3]=110`、`speaker_info` 只声明实际说话人；单说话人保持底模 emb_g 行数（与旧行为逐位一致）；显式 `n_spk>0`
  仍按旧 `max(id)+1`（可复现旧产物）。新行 = 原最后一行初始化（确定性；续训恢复后同样校准），每个 batch 按样本
  speaker_id 取行；导出 savee 时写 `{weight, config, info, sr, f0, version, speaker_info}`（官方 process_ckpt 字段）；
- 逐说话人 faiss 索引（`_spkid<id>` 后缀），多说话人不写单文件兼容别名；
- 验证：`rvc_test_train_multispeaker`（38 PASS，2026-11-24 实测；Wave1 断言已同步 Auto=110/显式覆盖但未重建）
  + `rvc_test_train_dataset` 的 `multispeaker_*` 用例（72 PASS 内，含 Auto=110、config[-3]=110、speaker_info）
  + GUI AUTORUN（2 说话人 repeat=3 → `added_..._spkid0.index`/`added_..._spkid2.index`，Python `torch.load` 校验通过）。
  细节见 [backend/inference/models/rvc/common/README.md](backend/inference/models/rvc/common/README.md) 的「多说话人训练」节与台账 §3.15/§3.43。

### 训练数据入口：官方 filelist/npy 互操作（2026-11-25 Wave1）

- 组装训练数据时可选官方布局：除私有 `manifest.json` 外，
  按官方 `webui.py:1169-1273` 布局写 `0_gt_wavs/1_16k_wavs/2a_f0/2b-f0nsf/3_feature{256,768}` + `filelist.txt`
  （5/6 字段、反斜杠双写、多说话人第 6 字段 speaker_name、repeat 行重复）+ `config.json`（多说话人 110 行 + speaker_info）；
- 训练库可直接读取官方 filelist。
- 索引训练可读取对应版本的官方 npy 特征目录。
- `--n-process N`（0=自动 ceil(n_cpu/1.5)、1=串行）用于 preprocess/prepare-dataset/extract-f0/extract-features 并行；串行/并行产物逐字节一致；
- 训练 AMP 三态默认 **Auto**（按官方 `get_training_dtype` GPU 规则选择，可在训练页手动开关）；
- 验证：`rvc_test_train_dataset` **72 PASS/0 FAIL**（官方布局读写、npy 与私有 feats 逐位一致、官方 filelist 直训 1 epoch、
  `multispeaker_*` Auto=110）；Python 官方 `load_filepaths_and_text` 验收 **4 布局 FAIL=0**。细节见 [backend/inference/models/rvc/common/README.md](backend/inference/models/rvc/common/README.md)。

实现（当前版本）：
- 训练链在 `backend/training/conversion/rvc`：数据集（HuBERT 768 / RMVPE f0 / 48k 波形 / log-mel，官方 mel 口径
  center=False + reflect pad、n_mels 32k=80/40k=125/48k=128，RVC 预处理 48Hz 高通 + 峰值归一化）+
  **官方 RVC 训练前向**（enc_q 后验 z → flow 正向 z_p → dec 吃 z；enc_p 先验 → KL）+ GAN（按底模版本选官方 MPD V1/V2）+
  mel L1 / 对抗 / 特征匹配 / RMS 响度辅助 + AdamW；前 1 个 epoch 只做 L1（GAN warmup）；
- KL 的 enc_q 输入是**线性幅度谱**（[B,1025,T]，训练时由 48k 波形现算）；
- 每步按官方 `train.segment_size` 表随机裁剪（32k/40k=12800、48k v1=11520、48k v2=17280 样本
  → 40/32/24/36 帧 @100Hz，随底模 metadata 的 version 选择）；判别器 real 输入用 dataset 里存的 48k 目标波形；
- **断点续训（P0-1）**：每 `save_every_epoch` 个 epoch 写官方格式 `G_<global_step>.pth`/`D_<global_step>.pth`
  （`{model, iteration, optimizer, learning_rate}`，Python torch.load / AdamW.load_state_dict 可读；
  `if_latest` 时固定 `G_2333333.pth`），`resume=auto` 时启动自动读数字最大的 ckpt 恢复
  net_g/net_d + AdamW 状态 + epoch/global_step，lr 按官方 ExponentialLR（epoch e = base×γ^(e-1)）延续；
  默认 `resume=off, checkpoint_dir=空` = 不写/不读 ckpt（旧行为不变）；训练页「断点续训」开关默认开，
  ckpt 目录=输出目录下 `ckpt_<时间戳>/`（每 epoch 约 G 431MB + D 817MB，页面有磁盘提示），
  并在输出目录写 `ckpt_latest.txt`（ckpt 目录/素材/底模 3 行）：下次同素材+同底模训练自动沿用该目录
  续训（跨应用重启有效，不会串到别的素材/底模）；
- **P1 训练对齐**：判别器按底模 version 选 MPD V1（7 子判别器）/V2（9 个）；梯度裁剪默认关（只打印
  grad_norm_g/grad_norm_d，官方 clip_grad_value_(…, None) 语义）；**底模直接吃官方 download 布局**
  `assets/pretrained_v1|v2/*.pth`（`{model, …}`，无 config、float16），自动推断 config/version/sr/f0
  （不再需要用 make_train_base.py 转 savee）；**导出 savee 对齐官方 process_ckpt**：字段
  `{weight, config, info, sr, f0, version}`、weight 去 enc_q、全部 float16；Wave1 补充官方 filelist/布局互操作与 AMP 默认 Auto（见上「训练数据入口」节）；
- **持久化开关（task-22）**：训练页「断点续训」与「梯度裁剪」写入 settings.ini 的 `rvc_train_resume`（默认 1=开）
  与 `rvc_train_grad_clip` / `rvc_train_grad_clip_value`（默认 0=关 / 1.0），重启保持；页面切换会把值同步到
  `set_rvc_train_{resume,grad_clip}_enabled`（headless AUTORUN 由 `App::init` 按设置镜像），
  `App::start_rvc_train()` 再把它们传给 `RvcTrainOptions`。默认值与旧会话级默认一致；
- **P1-8 训练性能开关接线（task-27；Wave1 扩展 AMP 三态）**：训练页「AMP」为三态下拉（0=官方 dtype 规则自动 / 1=强制开 /
  2=强制关；持久化 `rvc_train_amp_mode`，旧 `rvc_train_use_amp` 兼容镜像）+「AMP 初始缩放」滑条（`rvc_train_amp_init_scale`）
  +「GPU 数据缓存」开关 + 预算滑条（MB，0=不限；`rvc_train_cache_device`/`rvc_train_cache_max_mb`，默认 0/2048）；
  `App::start_rvc_train()` 写入 `RvcTrainOptions`（runner 探测实际 CUDA，非 CUDA 训练自动回退 fp32/不缓存并打 `[audit]`），
  CPU/CPU-only 构建页面控件置灰。
  实际生效结果（AMP 是否启用、缓存 MB、AMP 跳过 step）在训练结束时以 `[audit] 训练性能结果` 落盘。
  注意 GradScaler 起始 scale=65536：**极短训练（<~8 step）可能全程被跳过（生成器 step=0）**，需 ≥10-12 step
  才能看到 AMP 实际更新（与官方 Python GradScaler 同语义；短跑验证请断言 `generator_steps_applied>0`）。
- **P1-8 训练性能（AMP 默认 Auto，其余默认关）**：`TrainOptions.amp_mode`（Auto/On/Off；旧 `use_amp=true` 等价 On；
  CUDA fp16 autocast + 手写 GradScaler，官方 train.py 分区语义；非 CUDA 自动回退 fp32）与 `TrainOptions.cache_data_on_device`
  （数据集张量一次性搬 device，`cache_data_max_mb` 默认 2048 预算、超出回退 CPU）。LibTorch C++
  无 `torch::amp::GradScaler`，scaler 用 ATen `_amp_foreach_non_finite_check_and_unscale_` 向量化
  实现（init 65536/growth 2000/backoff 0.5，D/G 共用）。实测（48k v2、batch2、36 帧、12 steps，
  两次回归区间）：AMP 显存峰值 -20%（2803MB vs 3525MB）、wall 与 fp32 持平（6.74–7.18s vs
  5.90–6.93s，小段长 GPU 未饱和）、step1 loss 相对差 1.55%（<2%）；GPU cache wall 在噪声范围内
  （6.70–8.44s，无稳定加速），但 loss 与 fp32 逐位相同；AMP 导出 savee 可重载、AMP+断点续训可用。
  默认关不影响 fp32 数值路径与既有回归；详见 `backend/inference/models/rvc/common/README.md` 的「训练性能（P1-8）」节。
- **P1-8 AMP 小项（task-30）**：`TrainOptions.amp_init_scale`（默认 65536=官方；可调低让极短训练
  也产生有效 step，实测 512 + 4 step → 跳过 1 / 应用 3）；连续跳过 generator step ≥5 且尚无有效
  step 时打印「极短训练可能全部被跳过」warning，整轮 `generator_steps_applied==0` 再打「模型未更新」
  warning；`rvc_test_train_smoke` 的 AMP 用例断言 `generator_steps_applied>0`（默认 12 step 用例 +
  `amp_init_scale=512` 的 4 step 用例）并校验默认配置下出现短训练告警日志。训练页已暴露该参数（Wave1「AMP 初始缩放」滑条 256–1048576，默认 65536；AMP 强制关时置灰）。
- 训练完成自动构建 faiss index，对齐官方 `train/train_index.py` 工作流：
  `trained_IVF{n}_Flat_nprobe_1_<exp>_v2.index`（ntotal=0 的 quantizer）+ `added_IVF...`（全部特征，
  ID 稠密）+ `<模型名>.index` 硬链接别名；>200000 条特征先做 MiniBatchKMeans 预聚类
  （10000 中心、init=random、batch=256×cpu，niter/收敛可配），n_ivf 对预聚类后的中心数按官方公式；
  已有匹配 added 索引时跳过并链接、已有 trained 索引时复用其 centroids；可配置外部索引目录
  （`outside_index_root` 或环境变量 `RVC_OUTSIDE_INDEX_ROOT`）硬链接 added 索引；8192 条一批 add
  等价为一次性按倒排表写出（文件字节与官方 added 索引一致）；多说话人逐说话人索引已实现（`group_index_features` 按 speaker_id 分组写 `_spkid<id>`，见「多说话人训练」节）；
- 数据集构建默认官方 Slicer2 + 每切片 norm_write（训练页开关；关掉回退能量切段），其余预处理与官方 preprocess 对齐（与 Python 参考 max_abs 7.6e-6）；
- **采样率**：训练目标跟随底模 `sr`（当前支持 32k / 48k；40k 无 f0/v2 训练底模故未实测）。底模可直接用
  `assets/pretrained_v2/f0G32k.pth`（download 布局，自动推断）；也可用 make_train_base 转 savee。训练 mel 口径与官方 configs 对齐：32k = filter/win 1024、hop 320、n_mels 80；40k = 2048/400/125；48k = 2048/480/128（center=False、±2e-7、clamp 2e-6）；32k 用 `assets/pretrained_v2/f0G32k.pth` 转成训练底模：
  `python rvc_cpp/tools/ref/make_train_base.py --ckpt assets/pretrained_v2/f0G32k.pth --out assets/weights/f0G32k_trainbase.pth --version v2 --sr 32000 --f0 1`；
  KL 的线性谱 n_fft 会自动跟随 enc_q（32k→1024/513 bins，48k→2048/1025 bins）；32k 模型推理输出为 32k，变声页按「输出重采样」转成 48k。
- **高频保持（可选）**：训练页「高频保持（冻结底模蒸馏）」开关（或 `VOC_TRAIN_HF=1` + `VOC_TRAIN_HF_WEIGHT=<权重>`），用冻结底模对同一输入的 10 kHz 以上 mel 做蒸馏，缓解微调后高频变闷（sim 验证：高频 mel 到 base 距离 8.59→8.18 dB；λ 过大反而偏离底模）；
- **数据管线（默认开）**：训练页「官方 Slicer2 + 每切片归一化」开关（`VOC_TRAIN_OFFICIAL_SLICER=1`）：Slicer2（-42dB/min1500/min400/hop15/max_sil500）→ preprocess.py 的 3.7s/0.3s chunk → 每 chunk `norm_write`，与官方 preprocess.py 对齐；关掉则回到旧能量切段；
- **index 训练**：按官方 `train_index.py` 自动取 `n_ivf=max(1,min(16√N,N/39))`、faiss Clustering 默认 `niter=25`（小数据集不再固定 64）；
- 冒烟钩子：`VOC_TRAIN_AUTORUN=1` + `VOC_TRAIN_MEDIA=<mp4/wav>` + `VOC_TRAIN_BASE=<带 enc_q 的 pth>`
  （可配 `VOC_TRAIN_EPOCHS/MINUTES/SEGMENTS/DEVICE`）。
调试/自动化用的环境变量：

| 变量 | 作用 |
|---|---|
| `VOC_GUI_START_PAGE=0..10` | 启动页（0 声音克隆 / 1 音色库 / 2 输出 / 3 日志 / 4 设置 / 5 音色工坊 / 6 变声 / 7 训练 / 8 语音合成 / 9 实时变声 / 10 音色工坊（旧切片入口）） |
| `VOC_GUI_THEME=light|dark` | 启动主题 |
| `VOC_GUI_AUTORUN=1` | 用示例台词立即生成一次 |
| `VOC_LOG_FILE=<路径>` | 运行日志全量同步写文件（无控制台窗口时排查/审计用；关键决策行带 `[audit]` 前缀 + level 3） |
| `VOC_THREADS=<n>` | 覆盖推理线程数 |
| `VOC_CPU_ISA=avx512|avx2` | 强制 DiT 内核 ISA（默认按 CPUID 自动选；AVX2 机器自动走 AVX2 内核） |
| `VOC_ISA_OVERRIDE="10=avx2,16=avx512"` | 调试用：把单个 kernel 固定到某个 ISA（定位某个融合算子问题时用） |
| `VOC_DEBUG_PRED=1` | 调试用：打印每步 DiT 输出/潜变量的 shape、finite、min/max/rms |
| `VOC_RVC_AUTORUN=1` | 冒烟钩子：启动后自动跑一次 RVC 转换（参数取自设置，输入用 `VOC_RVC_INPUT`） |
| `VOC_RVC_INPUT=<wav/flac/mp3…>` | RVC 冒烟钩子的输入音频 |
| `VOC_TRAIN_AUTORUN=1` + `VOC_TRAIN_MEDIA/BASE/DATASET/OUTPUT/EPOCHS/MINUTES/SEGMENTS/DEVICE/HF/HF_WEIGHT/OFFICIAL_SLICER/SAVE_EVERY/AMP_MODE/AMP_INIT_SCALE/DATASET_MODE` | RVC 训练冒烟钩子（DATASET/OUTPUT 为多说话人验证新增；Wave1 增加 SAVE_EVERY/AMP_MODE/AMP_INIT_SCALE/DATASET_MODE；env 覆盖会在退出时写回 settings.ini，仅测试用） |
| `VOC_GSV_AUTORUN=N` | GSV 合成冒烟钩子（自动连续跑 N 次） |
| `VOC_GSV_MODELS/REF/TEXT/LANG/SPLIT/SPEED/SEED/DEVICE` | GSV 冒烟参数覆盖（DEVICE=cpu\|cuda） |
| `VOC_GSV_BATCH/RETURN_FRAGMENT/CACHE_DIT/CACHE_DIT_FN/CACHE_DIT_THRESHOLD/CACHE_DIT_WARMUP/CACHE_DIT_DOWNSAMPLE` | GSV 高级参数冒烟覆盖（Wave1 gui-wiring：batch、逐段返回、cache-dit 模式与参数） |
| `VOC_GSV_FLASH_OFF` / `VOC_GSV_GRAPH_OFF` | GSV 冒烟：关闭 FlashAttention / CUDA Graph（等价 GUI 进阶区取消勾选） |
| `GSV_GPU_DLL=<路径>` | 覆盖 gsv_gpu.dll 搜索路径（GSV GPU 路径调试） |
| `GSV_FP16_SKIP=ssl,vq,encp_s1,cfm,t2s,…` | GSV CLI/fp16 调试：指定模块强制 fp32（A/B 隔离） |
| `GSV_REFPREP_GPU=0` / `GSV_BERT_GPU=0` / `GSV_BERT_HALF=0` | GSV GPU 路径回退开关（复现 task-23 基线 / 隔离 bert half） |
| `GSV_ALLOW_TF32=1` | GSV GPU 显式允许 TF32（默认关，与官方一致） |

### 设置持久化与审计日志（task-22）

三个页面的关键开关持久化到 `out/gui/settings.ini`（默认保持旧行为；旧配置缺键时静默回退默认）：

| 键 | 默认 | 页面 | 说明 |
|---|---|---|---|
| `rvc_f0_method` | 0 | 变声 | f0 方法：0=rmvpe / 1=pm / 2=fcpe（Wave1 三方法齐全） |
| `rvc_index_rate` | 0.75 | 变声 | 索引混合率（官方默认；旧存档显式 0 会保留） |
| `rvc_use_fp16` | auto | 变声 | 精度三态 auto/on/off（旧 0/1 自动映射 off/on；CPU 恒 fp32） |
| `rvc_output_format` | 0 | 变声 | 0=WAV16/1=WAV24/2=WAV32f/3=FLAC/4=MP3/5=M4A（2026-11-25 修复写盘） |
| `rvc_bitrate` | 192 | 变声 | MP3/M4A 码率 kbps（32–512） |
| `rvc_seed` / `rvc_device_index` | -1 / 0 | 变声进阶 | 复现种子 / CUDA 卡号 |
| `rvc_x_pad/x_query/x_center/x_max` | -1 | 变声进阶 | 低显存切段覆盖（-1=自动档） |
| `rvc_train_resume` | 1 | 训练 | 断点续训（ckpt 指针 + 同素材/底模跨重启续训） |
| `rvc_train_grad_clip` / `_value` | 0 / 1.0 | 训练 | 梯度裁剪；关闭 = 官方 `clip_grad_value_(..., None)` 口径 |
| `rvc_train_save_every` | 5 | 训练 | 保存频率 save_every_epoch（官方 1..50） |
| `rvc_train_amp_mode` / `_init_scale` | 0 / 65536 | 训练 | AMP 三态（0 自动/1 开/2 关）/ GradScaler 初始 scale |
| `rvc_train_use_amp` | 0 | 训练 | 旧 AMP 开关（兼容镜像到三态） |
| `rvc_train_cache_device` / `_max_mb` | 0 / 2048 | 训练 | GPU 数据缓存开关 / 预算 MB（0=不限） |
| `rvc_train_dataset_mode` | 0 | 训练 | 训练集类型：0 自动 / 1 单说话人目录 / 2 多说话人根 |
| `gsv_use_fp16` | auto | 语音合成 | fp16 三态（CPU 恒 fp32；GPU DLL 经 ABI v2+ 传 precision 三态） |
| `gsv_batch_size/batch_threshold/split_bucket` | 1/0.75/true | 语音合成进阶 | 官方 TTS.run batch 参数 |
| `gsv_return_fragment` | false | 语音合成进阶 | 逐文本段返回（官方 return_fragment） |
| `gsv_cache_dit_mode` + fn/threshold/warmup/downsample | off / -1 / 0.02 / 8 / 4 | 语音合成进阶 | DiT 缓存（off/auto/f4/f8/f16） |
| `gsv_use_flash_attention` / `gsv_use_cuda_graph` | true / true | 语音合成进阶 | CUDA T2S attention / 单 token 解码图（CPU 无效） |
| `gsv_root` | <工作区>/gsv_cpp | 设置 | Wave1 起设置页可改（并派生模型目录） |

实现：`core/config.*` 读写/坏值回退（Wave1 补参数 clamp 与路径回退）；页面控件直接绑定 `AppConfig` 字段；
`App::init()` 把设置镜像到 `set_rvc_fp16_preference` / `set_rvc_train_{resume,grad_clip}_enabled`（headless AUTORUN 同样生效）；
`start_rvc` / `start_rvc_train` / `make_gsv_request` 把值传给 `RvcOptions` / `RvcTrainOptions` / `gsv::Request`；
训练性能相关键经 `start_rvc_train` 传给 `RvcTrainOptions`（AMP 三态/init scale/缓存/并行），runner 非 CUDA 时自动回退并审计；
GSV 进阶参数经 `make_gsv_request` 写入 `Request`（batch/return_fragment/cache_dit/flash/graph），CUDA 走 ABI v3 时忽略并提示。

审计日志：`VOC_LOG_FILE` 写全量运行日志；关键决策行额外带 `[audit]` 前缀并提升到 level 3（每次加载/操作只写一次，
不按 chunk/step 刷屏）：启动开关回读、RVC 精度请求/实际精度/fp16 切段分档/f0 方法/索引自动匹配/进阶参数（种子、卡号、x_*）、
RVC 训练工作流（save_every/训练集类型/AMP 三态）、续训/裁剪/判别器 MPD V1/V2/非 WAV 素材解码；
GSV fp16 三态/引擎 FP16 原因与模块表/高级参数（batch/threshold/split_bucket/return_fragment/cache-dit/FA/graph）/
非 WAV 参考音 Media Foundation 解码；训练性能另有请求/结果两行（AMP、GPU 缓存 MB、预算、AMP 跳过 step、生成器 step）。

## 语音合成（GPT-SoVITS v5，左侧「语音合成」页）

GSV 引擎源码已集成进 `code/backend/inference/models/gsv/common`，只编译 voc 实际使用的四个静态库：
`gsv_core` / `gsv_frontend` / `gsv_engine` / `gsv_checkpoint_io`；
`gsv_cpp` 原工程保持独立、不修改，不再要求先构建它。

- Open JTalk 和 fastText 优先链接本地预编译 SDK，也可用 `GSV_OPENJTALK_SOURCE` 和 `GSV_FASTTEXT_SOURCE` 指定本地源码。缺少依赖时，CMake 在配置阶段报告相应路径。
- CPU 基础构建仍然不链接 CUDA；GPU 合成由 `gsv_gpu.dll` 运行时模块提供；
- 模型路径仍按 `GSV_ROOT`/工作区自动探测，与源码构建无关。
- 页面参数：模型目录/版本（v5turbo / v5dev）、设备（CPU/CUDA）、参考音（WAV 或非 WAV，Wave1 起文件对话框放开）
  /参考文本/待合成文本、切分（cut0..cut5）、**Top-K / Top-P / 温度 / 重复惩罚 / 片段间隔 / 语速 / 随机种子**、
  **采样步数（默认/4/8/16/32）与 CFG（默认/0/1.0/1.3）**，以及「进阶」折叠区（官方 TTS.run 参数：batch/threshold/
  分桶/逐段返回/cache-dit(+fn/thr/warmup/ds)/FlashAttention/CUDA Graph）。
- **采样步数/CFG 为运行期参数**（`Request.sample_steps/cfg_rate`）：模型目录有匹配的已导出 CFM 变体时优先复用；
  无变体时由 CFM 单步前向执行运行时 Euler 采样（官方同口径；CUDA 会话走 `cfm_cuda.pt` 的 GPU 原生采样）。
- **fp16 三态持久化（task-22）**：页面「半精度 fp16」= auto/on/off（默认 auto），写入 settings.ini 的 `gsv_use_fp16`；
  传给 `gsv::Request.fp16`。CPU 引擎恒 fp32（官方 TTS_Config 同口径）；CUDA 引擎会话按 auto（官方 device_config
  规则）/on（强制，CPU 会 Warning 降级）/off。**gsv_gpu.dll ABI v2+ 已传 precision 三态**（模块 `gsv`）；
  旧 DLL（v1）收不到所选精度时回退 Auto。
- CUDA：通过 `gsv_gpu.dll` 动态加载（候选 = `GSV_GPU_DLL` → exe 同目录 → `<gsv_root>/out/bin`），缺失/无 GPU 自动回退 CPU；
  采样参数（top_p/temperature/repetition/fragment/sample_steps/cfg_rate）与 fp16 经 ABI v2/v3 传递；
  **ABI v3 仍不带 batch/return_fragment/cache-dit/FA/graph**——这些进阶项在 CPU/Engine 路径生效，CUDA 走 DLL 时忽略并打日志提示。
- 冒烟/回归：`VOC_GSV_AUTORUN=N` + `VOC_GSV_MODELS/REF/TEXT/DEVICE` 自动合成；
  gsv_cpp 侧 `tools/py/verify_gsv_parity.py` 可一键跑模型完整性 + probe-verify/run-bundle + 端到端/确定性/A-B 并生成
  `gsv_cpp/docs/verification_report.md`。
- 训练（S1/S2 C++ 训练循环）在 gsv_cpp 的 CLI：`gsv_infer --train-s1-data/--train-s1/--train-s2-data/--train-s2`；
  **Wave1 起 `--train-s2` 默认 LoRA(r=32)**（官方 v5 唯一入口，需 `--sovits-base` 同版底模；全参用 `--full-param`），
  `--amp auto|on|off`（CUDA 训练图不兼容 autocast 时自动回退 fp32）、官方 DistributedBucketSampler + `--data-workers` 默认开。
  参数与口径见 `gsv_cpp/docs/train_loop_alignment.md` §7、`s2_data_alignment.md`、`s2_finetune_export_chain.md` §10。

### GSV CLI 速查（fp16 全链 / GPU 模块 / return_fragment / batch）

GUI 语音合成页已覆盖常规采样参数 + Wave1「进阶」区（batch/逐段返回/cache-dit/FlashAttention/CUDA Graph，CPU/Engine 路径生效），
CUDA 走 `gsv_gpu.dll` 的 ABI v3 时这些进阶项被忽略（日志提示）；**fp16 全模块链、模型变体导出、GPU 模块调试与训练仍在**
`gsv_cpp` 的命令行引擎（`out/bin/gsv_infer.exe` = CPU；`out/bin/gsv_infer_gpu.exe` = CUDA）：

```powershell
cd gsv_cpp
$py = out\pyenv\venv\Scripts\python.exe
$cpu = out\bin\gsv_infer.exe
$gpu = out\bin\gsv_infer_gpu.exe
$base = @("--infer","--ref-audio","input\ref\ref.wav","--ref-text-file","input\ref\ref_text.txt",
          "--text-file","input\texts\test_zh_en.txt")

# fp16 三态（默认 auto；--fp16 强制 on；--no-fp16 强制 off；CPU 恒 fp32）
& $gpu @base --device cuda --fp16-auto --out out\tmp\gpu.wav

# return_fragment：文本段级返回（官方 TTS.run(return_fragment=True)），额外写 <out>_fragments\fragment_XXX.wav
& $cpu @base --return-fragment --out out\tmp\frag.wav

# batch T2S（阶段 1）：文本 chunk 按官方 to_batch 分组、一次批采样；VITS/CFM 仍逐 chunk 串行
& $cpu @base --batch-size 2 --batch-threshold 0.75 --split-bucket 0 --out out\tmp\batch.wav
```

- **fp16 / GPU 模块图（task-17/19/23/26）**：CUDA 会话若模型目录含 `t2s_gpu_half.pt`（t2s→GPU half）、
  `refprep_gpu.pt`（refprep→GPU fp32）、`bert_gpu.pt`（bert→GPU fp32/half）、`encp_s1_half.pt`、
  `cfm_cuda_half.pt`（half-safe 图）则加载，缺图自动回退 CPU/fp32 并 warn；**默认 fp32 会话从不加载这些图**，
  回归行为逐字节不变。实测（RTX 5060 8GB）fp16 全 half 显存峰值 **1.97→1.00 GiB（-49%）**，端到端约 **-11%~-25%**
  （t2s 0.84→0.37 s）；fp16 模块白名单/差异与 A/B 数值见 `gsv_cpp/docs/api.md` §9。
- **两种流式**：`--return-fragment` 是官方语义（逐文本段，段尾峰值归一化 + 9600 零样本静音，拼接结果与本进程
  非流式逐字节一致）；`--stream-dir` 是 C++ 扩展（逐 CFM 块低延迟），两者互斥。
- **batch（阶段 1+2）**：`--batch-size/--batch-threshold/--split-bucket` 只并行 T2S（官方 v5 同样如此）；batch=1 与
  原路径逐字节一致；batch>1 的 token 序列允许不同（批采样 RNG 顺序；官方亦然）；默认/流式/return_fragment 自动回退逐条；
  需要模型目录 `t2s_batch.pt`（`export_v5.py --batch-only` 导出；CUDA 会话优先 `t2s_batch_gpu_half.pt`）。
  **GPU 批 T2S 与 Engine 公共 batch API 均已实现**（见 `gsv_cpp/docs/batch_infer_design.md` §8/§8.4、`gsv_cpp/docs/api.md` §5）；
  Wave1 起 GUI「进阶」区已暴露 batch/return_fragment/cache-dit/FlashAttention/CUDA Graph（CPU/Engine 路径生效；CUDA DLL ABI v3 忽略并提示）。
- 回归：`& $py tools\py\verify_gsv_parity.py --report out\tmp\verify.md --json out\tmp\verify.json`
  （加 `--train-smoke` 打开训练冒烟；报告默认写 `gsv_cpp/docs/verification_report.md`）。

## 调用链

```
UI 线程                                 推理线程
  App::start_run()  ── tvlib::Runner::start ──▶  Runner::run
                                                  └─ tvlib::synthesize()   编排：校验/分块/写盘
                                                       └─ tvlib::detail::Backend   torch 后端（TorchScript + AOTI）
  App::poll()       ◀── 事件队列 ────────  Events{log, stage, step, saved}
  App::apply_event()                       （取消走 std::stop_token，步与步之间生效）
```

- LongCat 通过 `tvlib.runtime` 提供公开接口。`text_encoder/`、`dit/` 和 `vae/` 分别负责文本编码、DiT 计算和音频编解码，`src/model/` 负责合成编排。[LongCat 目录](backend/inference/models/longcat/longcat_3.5b/README.md)
- 阶段：加载 → 编码参考音 → 载入 DiT → 扩散采样 → 解码 → 保存。UI 的进度条与阶段条直接由事件驱动，不再解析 stdout 文本。
- 长文本：`Engine` 先按「单段容量 + token 预算」规划分段（整句优先，超长句按子句/词/字符降级，不丢字），
  再逐段生成、裁尾静音后拼接；`plan` / `chunk` 事件把段数与当前段号推给 UI，进度条按「已完成段数 + 段内步进」计算。
- 取消是协作式的：请求后在当前采样步结束时退出（不再强杀进程）。

## 命令行模式（voc.exe）

同一个 `voc.exe`：无参数启动 GUI，带子命令时以控制台模式运行，与 GUI 共用 `vocsp` 静态库：

````powershell`
out\bin\voc.exe selftest                                   # 自检（含 CUDA / 媒体解码 / profile 往返）
out\bin\voc.exe transcribe --audio out\output_audio\x.wav   # Whisper 转写任意音频（验证长文本是否每句都念全）
out\bin\voc.exe selftest --probe audio_text\raw\爱莉希雅\爱莉希雅.mp4 --whisper downloaded_models\whisper\ggml-large-v3.bin
out\bin\voc.exe vocsp --raw audio_text\raw --voices audio_text\voices --dry-run
# 完整参数（VAD / 对齐 / 质量闸门都可配，不再依赖环境变量）
out\bin\voc.exe vocsp --raw audio_text\raw --voices audio_text\voices --whisper downloaded_models\whisper\ggml-large-v3.bin --vad downloaded_models\silero\silero_vad.jit --vad-padding 0.02 --vad-gap 0.15 --vad-min-speech 0.25 --min-confidence 0.30 --min-snr 10
`````

- `vocsp`：从 `raw/{角色}/{角色}.mp4 + .txt` 生成音色包（Media Foundation 解码 → 能量谷顺序分割 → profile.pt）。
- Whisper 校验后端通过 `WHISPER_ROOT` 接入本地 SDK。构建规则见 [GGML CPU 后端](backend/inference/backends/ggml/cpu.cmake)。
- 没有 whisper 时用「时长贴合 + 静音程度」启发式打分，接口 `AsrVerifier` 不变。
## 运行期补丁

`backend/inference/backends/torch/link_stubs.cpp` 提供静态链接 libtorch 需要的三个补丁符号：CUPTI 桩、`fmt::vwindows_error`、
mimalloc 的对齐分配器实现。文件里有逐条说明，改链接参数前先读它。
命令行模式与 GUI 复用同一份源码与静态库。

## tvlib（文本生成音频库）

音频推理链已抽成子工程 `backend/inference/models/longcat/longcat_3.5b`，`voc` 通过公共接口调用，不再自己编译引擎源码：

- 构建主程序时一并生成 `../out/lib/tvlib.lib`（/MT，Release）。
- 单独构建静态库可运行 `cmake --build ../out/build/voc-ninja --config Release --target tvlib --parallel 16`。配置时传入 `-DTVLIB_BUILD_TOOLS=ON` 可启用示例工具 `tv_demo`。
- 已安装到 `C:\Cpp_Libs\mt\lib\Release\tvlib`（与其它预编译库同一套 include / lib / cmake 布局），外部工程直接：

```cmake
find_package(tvlib CONFIG REQUIRED)
target_link_libraries(app PRIVATE tvlib::tvlib)   # 链接参数由 tvlib 的 INTERFACE 带出
```

  重新安装（改过 tvlib 源码后）：

```powershell
cmake --install ..\out\build\voc-ninja --config Release --prefix C:/Cpp_Libs/mt/lib/Release/tvlib
```

### 常驻引擎：模型只加载一次

`tvlib::Engine` 把模型 + 音色常驻在对象里，连续生成不再重复加载（冷启动 20~40s → 只有第一次付）：

```cpp
tvlib::Engine engine;
engine.load(req, events);        // 一次，几十秒
for (auto& line : lines) {
    req.text = line;
    engine.generate(req, events);   // 每次几秒
}
```

- 换台词：直接 `generate()`；换音色：`load()` 只重新编码参考音；换模型：`load()` 才重载权重。
- `voc` 的 `App` 用的 `tvlib::Runner` 内部就持有一个 `Engine`，所以界面里连续生成时第一次之后都不再加载模型。
- 想立刻回收内存：`runner.reset()` / `engine.unload()`。

库的详细说明见 [backend/inference/models/longcat/longcat_3.5b/README.md](backend/inference/models/longcat/longcat_3.5b/README.md)。
