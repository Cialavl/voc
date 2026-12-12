# RVC 的 ONNX 资产与 DirectML

工作台通过 `voc_onnxruntime_gpu.dll` 调用 Windows DirectML。离线导出使用 Python 参考工程。运行时的资产规则见[资产解析](../../../../../onnxruntime/rvc/dml_assets.cpp)和[检查点合成](../../../../../onnxruntime/rvc/checkpoint_synthesis.cpp)。

## 目录与匹配规则

默认位置为 `<RVC 包根>/assets/onnx/`，可指定其他 ONNX 根目录。

~~~text
assets/onnx/
├── hubert.onnx、hubert.meta.json         共享内容特征图和导出信息
├── rmvpe.onnx、rmvpe.meta.json           共享音高图和导出信息
├── fcpe.onnx                             可选 FCPE 音高图
├── <推理权重文件名去掉扩展名>/
│   ├── net_g.onnx                        当前权重的合成图
│   └── net_g.meta.json                   当前合成图的模型签名
├── manifest.json                         导出清单
└── export_report.json                    导出与对照结果
~~~

共享图按模型子目录、ONNX 根目录、根目录上一级的顺序查找。单模型布局可直接在 ONNX 根目录放置 `net_g.onnx` 和 `net_g.meta.json`。元数据应与当前权重的版本、F0、采样率、说话人数、隐层通道、文本通道和上采样倍率一致。

使用已加载的原始检查点创建会话时，如果合成图和签名都不存在，可由检查点路径构造网络。只有一个文件存在会被判为资产不完整。使用预导出的合成图时，模型与签名必须成对。共享 HuBERT 和 RMVPE 图单独检查。

## 从参考工程导出

在安装了参考工程依赖、PyTorch、NumPy、ONNX、ONNX Runtime 和音频读取库的 Python 环境中操作。参考工程需要提供 `infer/` 和 `assets/`。在 mkvoc 根目录运行下面的示例，将示例盘符和权重名换成实际路径。使用独立的导出目录便于检查结果。

~~~powershell
$tool = '.\code\backend\models\torch\rvc\common\tools\dml\export_rvc_onnx.py'
$ref = 'D:\RVC-Reference'
python $tool --rvc-root $ref --onnx-dir 'D:\RVC-Export\onnx' --audio '.\code\tests\fixtures\sample.wav' --models hubert,rmvpe,net_g --net-g-checkpoint "$ref\assets\weights\voice.pth"
~~~

[导出脚本](export_rvc_onnx.py)支持 `--net-g-checkpoints` 传入逗号分隔的多组权重，`--variants` 选择参考工程中的变体，`--golden-dir` 导出参考张量。默认跳过已有图和配套元数据，`--force` 会覆盖目标。`--models net_g` 可以单独导出合成图。

该脚本会跳过 FCPE。使用 DirectML 的 FCPE 路径时需另备符合输入 `audio`、输出 `f0_hz` 约定的 ONNX 图。[FCPE 参考工具](../ref/export_fcpe.py)导出 TorchScript 权重。

## 校验

[注意力导出适配](attention_patch.py)以张量运算表达相对位置变换，避免把跟踪样本的帧数固化到模型中。[资产工具](dml_assets.py)记录布局与图签名。

默认 `--verify` 对比 PyTorch 与 ORT CPU 输出。合成图按 `max(40, T/2 取整)`、`T`、`2T` 检查不同帧长，核对 `dynamic_frames` 中的最大绝对误差和信噪比。导出校验不覆盖实际 DirectML 设备，还需在目标机器用相同模型、音频和参数做推理对照。
