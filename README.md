# 声匠工作台

## 项目介绍

声匠是一款在 Windows 上运行的本地语音工作台。你可以用指定音色朗读文字，给已有录音换一个声音，也可以把长录音切成短句，校对台词后制作自己的音色包。

| 手头有什么 | 想做什么 | 从哪里开始 |
| --- | --- | --- |
| 音色包和一段新台词 | 用选定的音色生成 WAV | 龙猫 → 声音克隆 |
| 录音和对应原稿 | 调整切片边界，批量制作音色包 | 龙猫 → 切片编辑、批量音色包 |
| 一小段参考录音和逐字稿 | 用 GPT-SoVITS 合成新台词 | GSV → 语音工作台 → 语音合成 |
| 一批录音和标注 | 校对识别结果、准备数据集、微调模型 | GSV → 语音工作台 → 数据工具、微调训练 |
| 音频文件或麦克风输入 | 转换录音的音色，或实时变声 | RVC → 变声工具、实时变声 |

项目使用 C++23 开发，也是 [MKUI（imgui_mk）](https://github.com/Cialavl/imgui_mk) 桌面框架的示例应用。双击 `voc.exe` 打开图形界面，同一个程序也支持[命令行操作](code/README.md#运行和权重)。

## 安装部署

### 运行环境

- **系统**　Windows x64。图形界面需要支持 `VK_EXT_swapchain_maintenance1` 的 Vulkan 显卡驱动，使用 CPU 推理时也需要。只用命令行时无需初始化图形界面。
- **处理器**　龙猫（LongCat 3.5B）在 CPU 上合成语音，至少需要 AVX2 指令集。
- **可选加速**　CPU 主程序无需 CUDA。使用 CUDA 插件时需匹配的 NVIDIA 驱动与运行库，DirectML 插件使用 Windows 系统组件。详见[各模型支持的设备](docs/模型推理与训练设备架构.md)。

### 准备程序

**已有程序包**　把整个程序目录解压或复制到可写位置，保留 `voc.exe` 旁的 `libiomp5md.dll`、随包插件、子目录和许可文件。双击 `voc.exe` 启动。

**从源码构建**　准备 Visual Studio 2026 的 x64 MSVC 工具链、CMake 4.5 或更高版本以及 Ninja。先按[本地依赖清单](code/README.md#本地依赖)安装 MKUI、SDL3、Vulkan SDK、LibTorch、FFmpeg 等依赖。预设使用本机安装的 SDK，路径不同可在配置时用 `-D变量名=路径` 指定。

在仓库根目录打开 **x64 开发者 PowerShell**，执行以下命令。

```powershell
Set-Location .\code
cmake --preset default
cmake --build --preset install
Set-Location ..\dist\voc
.\voc.exe
```

默认安装目录为仓库下的 `dist/voc/`。需要自定义安装位置或单独编译后端时，参阅[开发与测试指南](code/README.md)。

### 配置模型和工作区

**程序、模型和音色包分开存放。** 模型负责生成或处理语音，音色包保存某个声音的特征和参考台词。只需准备要使用的功能对应的资源。

按 `Ctrl+4` 打开「设置」，在「常规」查看工作区、音色库和生成结果目录。独立部署时，可在 `voc.exe` 旁新建 `models/` 和 `voices/`。从源码安装到默认的 `dist/voc/` 时，工作区是仓库根目录。下表中的路径都相对于工作区。

| 用途 | 默认位置 | 需要准备的内容 |
| --- | --- | --- |
| 龙猫声音克隆 | `models/longcat/longcat_3.5b/` | 按 [LongCat 文件清单](code/backend/models/torch/longcat/longcat_3.5b/README.md)准备编码器、解码器、分词模型和 DiT 权重包 |
| 龙猫音色库 | `voices/` | 每个音色一个子目录，包含可读取的 `profile.pt` 和非空的 `source.txt` |
| GSV 合成 | `models/gsv/` | `v5turbo/` 或 `v5dev/` 模型目录，以及 `frontend/` 文本处理资源 |
| RVC 变声 | `models/rvc/` | `assets/` 下的基础资源和 `models/` 下的 `.pth` 音色模型，可选 `.index` 索引 |
| 语音识别与切片 | `models/asr/` | 按任务准备 Whisper、FunASR 等识别模型及人声检测资源 |

模型已放在其他磁盘时，可直接在「设置 → 模型与设备」选择对应目录，然后点「保存设置」。在 `voc.exe` 所在目录打开 PowerShell，运行 `.\voc.exe models` 可查看实际使用的路径。`MISS` 表示该项未找到，先检查当前任务需要的资源即可。

<details>
<summary>按需下载部分模型资源</summary>

以下命令会联网并写入工作区，按需选择其中一条。识别组包含多个模型，下载量较大。

```powershell
.\voc.exe gsv-models --group base   # GSV 训练底模
.\voc.exe gsv-models --group g2pw   # 中文多音字模型
.\voc.exe gsv-models --group uvr    # 音源分离模型
.\voc.exe gsv-models --group asr    # 语音识别资源
```

这些命令不包含龙猫模型、个人音色包或 RVC 音色模型。GSV 合成所需的版本目录和文本处理资源也要单独核对。

</details>

## 使用教程

点击左上角「目录」切换页面，按 `F1` 查看快捷键。请使用自己的录音或已获授权的声音素材。

### 用龙猫生成第一段语音

1. **选音色。** 打开「龙猫 → 音色库」，选中一个可用音色，点击「试听参考」，确认后点「设为当前音色」。音色库为空时，先[用录音制作音色包](#用录音制作音色包)。
2. **写台词。** 按 `Ctrl+1` 打开「声音克隆」，在「台词脚本」里试写一句“早上好，今天我们一起去海边吧”，也可以按 `Ctrl+O` 导入 TXT。
3. **加载模型。** 保留默认合成参数，点击「加载模型」或按 `Ctrl+L`。如果按钮显示「模型设置」，点进去选择包含 `text_encoder.pt` 和 `dit_lt256_pkg/` 的 `longcat_3.5b` 目录。
4. **生成并试听。** 等待「模型已就绪」，点击「开始生成」或按 `Ctrl+Enter`。完成后在「最近生成」试听。默认 WAV 文件保存在 `output/longcat/`。
5. **找到文件。** 打开「工作区 → 输出」，选中记录，点「所在目录」。如果任务失败，打开「工作区 → 运行日志」查看原因。

### 用录音制作音色包

先创建 `input/` 和 `voices/`。在 `input/` 下为每个角色建一个文件夹，放入一段录音和同名的 UTF-8 文本。文本按录音顺序填写，段落间留一个空行。

```text
input/
└── 旁白/
    ├── 旁白.wav
    └── 旁白.txt
```

1. 打开「龙猫 → 批量音色包」，将「素材目录」设为上面的 `input/`，将「输出音色库」设为 `voices/`。
2. 选择「标准」预设，点击「开始生成」。需要逐句校对文字或调整起止时间时，使用[切片编辑](docs/工作台设计与验证.md#音色工坊的切片编辑)。
3. 回到「音色库」，按 `Ctrl+R` 重新扫描。试听后选用新音色，再按上面的步骤生成语音。

### 用一段参考录音合成新台词

按 `Ctrl+2` 打开 GSV 的「语音合成」，选择模型和一段 **3～10 秒** 的参考音频。把录音中实际说的话填到「参考文本」，把希望生成的新台词写到「待合成文本」。确认两段文字的语言，点击「开始生成」。默认结果保存在 `output/gsv/`。

### 给已有录音或麦克风变声

- **文件变声**　按 `Ctrl+3`，选择输入音频和 RVC 的 `.pth` 模型，按需选择索引和输出格式，点击「开始转换」。默认结果保存在 `output/rvc/`。选择输入目录可批量转换。
- **实时变声**　打开「RVC → 实时变声」，选择模型、麦克风和输出设备，点击「开始实时变声」。建议戴耳机试听，避免麦克风再次收录扬声器的声音。

## 开源许可

声匠工作台采用 [Apache License 2.0](LICENSE)。下表列出主要第三方组件的许可，带链接的组件可直接查看许可原文。

| 用途 | 组件 | 许可 |
| --- | --- | --- |
| 桌面界面 | [Dear ImGui](https://github.com/Cialavl/imgui_mk/blob/master/imgui/LICENSE.txt) | MIT |
| 窗口与输入 | SDL3 | zlib |
| 合成、变声与分离 | [GPT-SoVITS](LICENSE.GPT-SoVITS.txt)、[RVC](code/resources/rvc/LICENSE)、[PyMSS](code/resources/rvc/pymss/LICENSE.PyMSS.txt) | MIT |
| 识别与推理 | FunASR、whisper.cpp、CTranslate2、[llama.cpp](code/backend/inference/backends/llama_cpp/LICENSE.llama.cpp.txt)、[ONNX Runtime](LICENSE.ONNXRuntime.txt) | MIT |
| 模型计算 | LibTorch（PyTorch）、OpenBLAS | BSD 3-Clause |
| 标点、分词与发音 | [sherpa-onnx](code/backend/models/onnxruntime/ct_transformer/LICENSE.sherpa-onnx.txt)、SentencePiece、[g2pk2](LICENSE.g2pk2.txt) | Apache License 2.0 |
| 日语发音 | [Open JTalk](LICENSE.OpenJTalk.txt) | BSD 3-Clause |
| 粤语拼音 | [ToJyutping](LICENSE.ToJyutping.txt) | BSD 2-Clause |
| 语言识别与配置解析 | [fastText](LICENSE.fastText.txt)、[yaml-cpp](code/resources/rvc/LICENSE.yaml-cpp.txt) | MIT |
| 音视频读写 | 当前构建使用的 FFmpeg、libsndfile | GNU LGPL 2.1 |

[MKUI](https://github.com/Cialavl/imgui_mk) 仓库目前未单独声明框架本身的许可。上表中 Dear ImGui 的 MIT 许可仅对应该组件。

其他声明见 [ONNX Runtime 第三方声明](NOTICES.ONNXRuntime.txt)及[安装规则](code/app/CMakeLists.txt)列出的随包文件，包括 `LICENSE.FFmpeg.txt` 和可选的 `COPYING.libsndfile`。模型权重、音色包和录音素材的授权范围请分别查阅其来源说明。
