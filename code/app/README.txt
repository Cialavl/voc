声匠工作台

双击 voc.exe 启动图形界面。运行 voc.exe --help 查看命令行用法。
在设置中选择模型目录和音色目录。可用 voc.exe gsv-models --group asr 安装或校验识别权重。

主程序提供 CPU 推理。Intel OpenMP 运行库 libiomp5md.dll 可放在 voc.exe 同目录，
也可通过目标机的 Intel oneAPI 运行库提供。CPU 推理可在无 CUDA 环境下运行。
支持 AVX2 和 AVX512 的机器会自动选择对应的 LongCat CPU 内核。

voc_*_gpu.dll 是按需加载的引擎。使用 CUDA 功能需要兼容的 NVIDIA 驱动和 CUDA 运行库。
onnxruntime-cpu 和 onnxruntime-directml 目录分别存放 ONNX Runtime 的 CPU 和 DirectML 运行库。
media 目录存放音频处理组件。voc_funasr_cpu.dll 在进程内运行 Nano 和 Paraformer，funasr/punc 目录提供中文标点。
GSV 通过当前 LibTorch 在进程内运行 HuBERT、声学模型和自回归解码。CUDA 合成使用 voc_torch_gpu.dll。
运行 voc.exe separate --help 查看 PyMSS 分离用法，命令行和图形界面共享进程内服务。
