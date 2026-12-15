声匠工作台

双击 voc.exe 打开工作台。图形界面需要支持 VK_EXT_swapchain_maintenance1 呈现栅栏的 Vulkan 显卡驱动，使用 CPU 推理时也一样。在程序目录打开 PowerShell 可运行以下命令。

  .\voc.exe --help     查看命令和参数
  .\voc.exe models     检查模型路径
  .\voc.exe selftest   检查音频和文本处理

工作台导航

点击左上角的「目录」显示或收起侧栏。侧栏按龙猫、GSV、RVC 和工作区分组，顶部工具随页面切换。窄窗中可用顶部下拉框切换工具。
按 Ctrl+1 打开声音克隆，Ctrl+2 打开语音合成，Ctrl+3 打开文件变声，Ctrl+4 打开设置。

GSV 标注校对

在 GSV 的「语音工作台」进入「数据工具」，选择「标注校对」。选择识别结果或浏览 .list、.jsonl 文件，点击「打开校对窗口」。
左侧选择条目，右侧可试听、定位、编辑文本和拆分音频。按 Ctrl 或 Shift 选择多条后可合并、删除。
按 Ctrl+S 保存。默认另存一份清单。选择「打开校对窗口并写回原件」且确认后，保存会修改原清单和编辑过的音频。

模型与文件

在设置页选择模型和音色目录。声音克隆页提示缺少模型文件时，点「模型设置」可直接进入「模型与设备」。手动指定的有效路径优先。自动查找使用工作区中的 models、voices 和 input 等目录。
models\asr 存放识别权重，models\gsv、models\rvc 和 models\longcat 分别存放合成、变声和克隆模型。
运行 .\voc.exe gsv-models --group asr 可获取识别资源，可能需要联网并写入模型目录。
处理结果默认写入 output，训练工程和日志写入 training，界面设置及布局写入 config。
GSV 微调导出的权重写入 training\gsv 对应的权重目录；RVC 训练和模型工具导出的推理模型默认写入 RVC 模型根下的 models（默认加载优先查找的位置），可在界面修改路径。
WAV 由程序直接读取，其他音频和视频中的音轨由内置 FFmpeg 解码。解码失败会显示源文件和原因，不会切换到系统解码器。

龙猫工具

展开左侧目录中的「龙猫」，选择「切片编辑」或「批量音色包」。按 F1 查看快捷键。
在「切片编辑」选择素材根目录。每个角色建一个子目录，放入音频或视频和同名 TXT，台词用空行分段。
右栏显示素材原文，修改 TXT 后点「重读原文」。左栏按时间显示识别结果。点击任一侧已关联的行可定位音频。
「按原文对齐」保留原句顺序、标点与大小写。没有原稿时可直接识别音频。选中切片后点「修改文本」可直接修订左栏显示的识别文本，保存后识别显示与导出台词同步更新，后续导出以修改后的文本为准；也可在「调整边界」的编辑区修订台词。撤销可恢复修改前的文字。
切割线可在播放栏切换显隐。拖动时间轴可平移。修改起止位置请选中切片，点击「调整边界」，预听后应用。
保存工程时请保留源音频。识别缓存可以重建，工程和原始素材需要另行保管。

设备选择

主程序提供静态 CPU 入口。请保留程序旁的 libiomp5md.dll 和第三方许可证文件。
LongCat 使用 CPU 上的 AVX2 或 AVX512 内核。GGML 识别的自动模式优先使用 CUDA。
静态 CPU 版 CTranslate2 的自动模式使用 CPU，需要 GPU 时显式选择 CUDA。
中文标点自动模式优先使用 DirectML，无法使用时回到 CPU。

程序按需加载下列服务。CUDA 需要匹配的 NVIDIA 驱动与运行库。

  voc_ggml_gpu.dll          Whisper GGML、FunASR Nano、Paraformer、FSMN VAD
  voc_ct2_gpu.dll           Whisper CTranslate2 与词元翻译
  voc_torch_gpu.dll         LibTorch 推理、GSV 和 RVC 训练
  voc_onnxruntime_gpu.dll   ONNX 推理，调用 Windows 自带的 DirectML

使用 CPU 时无需这些 GPU 插件。若某个功能不可用，请先检查对应模型、设备选择和运行日志。
发行包内容与运行前提

以下四类信息请分开核对，不要用同一句话概括：

  随包文件       voc.exe、libiomp5md.dll、本次构建启用的服务插件、第三方许可证和本说明。
                 部分 CUDA 运行库属于可选安装，安装脚本找不到时不会失败；DirectML 由 Windows
                 系统组件提供，不随包分发。安装到默认发行目录时会在 dist/.voc-files 记录本次清单，
                 但不会删除输出目录里的历史文件，所以不能只看目录内容判断本包范围。
  运行前提       CPU 主程序不需要 CUDA；图形界面需要支持 VK_EXT_swapchain_maintenance1 的
                 Vulkan 驱动；CUDA 插件需要匹配的 NVIDIA 驱动与 cuBLAS / cuDNN / cuFFT /
                 cuSPARSE / cuSOLVER / NVRTC 等运行库；DirectML 插件使用系统 DirectML.dll。
                 缺少运行库时对应插件会被禁用并给出诊断，其余功能仍可用。
  版本声明       程序与插件的实际版本以随包构建记录为准。SDK 目录名和库文件名里的提交号属于
                 开发侧构建输入，不能单独证明本包里的二进制来自哪个提交。
  诊断顺序       先看设置页的模型与设备选择，再看运行日志中的插件加载/能力检查结果；缺少插件
                 不等于程序损坏。
