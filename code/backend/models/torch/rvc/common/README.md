# RVC 模型与服务

本目录保存 RVC 的 Torch 共用实现。版本差异位于 [v1](../v1/) 和 [v2](../v2/)。合成、特征提取和音高计算可以分阶段选择后端。工作台的入口见 [RVC 页面](../../../../../app/gui/pages/rvc/)。

## 如何定位代码

| 功能 | 源码 |
| --- | --- |
| 模型类型、推理、音频与工具 | [模块接口](rvc.ixx)、[内部接口](include/)、[实现](src/) |
| 文件变声、实时会话、分离和模型工具 | [Torch 推理实现](../inference/) · [推理服务](../../../../inference/service/inference/rvc/) |
| DirectML 图、检查点合成、图签名与资产查找 | [ONNX Runtime 模型](../../../onnxruntime/rvc/) |
| 训练计划、说话人、断点与索引 | [训练业务](../../../../training/torch/rvc/) |
| 数据集清单 JSON 编解码（目标 `voc_rvc_manifest`，模块 `voc.data.rvc_manifest`） | [training_manifest.cpp](src/io/training_manifest.cpp) |
| 训练会话、网络、特征与权重序列化 | [项目契约](../../../../compute/) · [RVC 训练实现](../training/) · [通用并行原语](../../../../inference/backends/torch/training/) |
| 请求、取消、进度和设备分派 | [训练服务](../../../../inference/service/training/) |
| 文件与实时业务流程 | [变声业务](../../../../workflows/conversion/) |
| 组件对照、音频与模型测试 | [测试代码](test/)、[Python 参考工具](tools/ref/README.md) |

## 权重与设备

默认包根为 `models/rvc/`。可在设置中指定包根、推理模型和检索索引。自动查找先检查 `models/` 与 `indices/`，再检查 `assets/weights/` 与 `assets/indices/`。内容特征使用 HuBERT，音高算法按所选模型与参数配置。

| 运行方式 | 所需资源 |
| --- | --- |
| Torch CPU | 主程序中的 CPU 入口、模型 `.pth` 与对应特征资源 |
| Torch CUDA | `voc_torch_gpu.dll`，推理与 RVC 训练共用同一服务插件 |
| DirectML | `voc_onnxruntime_gpu.dll` 和[匹配的 ONNX 资产](tools/dml/README.md)。特征提取与合成可分别使用不同设备 |
| FCPE | Torch 读取 `assets/fcpe/fcpe.pt`，DirectML 使用 `assets/onnx/fcpe.onnx` 或显式指定的图 |

训练默认读取 `training/rvc/dataset/`，导出的推理模型默认写入模型根下优先加载的 `models/rvc/models/`（相对 RVC 根为 `models/`）；模型工具的融合、提取与说明产物也默认导出到这里，可在界面改写路径。训练工程、日志和断点仍在 `training/rvc/`。选择与版本、采样率、音高条件匹配的底模。恢复训练要保留原数据与断点。推理权重、训练断点和检索索引用途不同，变声页面应选择推理权重和相应索引。

## 构建与验证

按[工作台开发指南](../../../../../README.md)构建。`voc.exe models` 可检查权重查找结果。需要验证训练或实时音频时，参考 `voc.exe --help` 中的 `selftest --rvc-train` 与 `selftest --rvc-duplex`，为测试指定独立输出位置。音频设备、模型、底模和输入素材应与测试参数匹配。

需要数值对照时，在已有的工作台构建树中启用 `-DRVC_BUILD_DEV_TESTS=ON`，按 [CMake 中实际注册的目标](CMakeLists.txt)选择 `rvc_test_audio`、`rvc_test_index`、`rvc_test_hubert` 等。部分目标还需要外部参考工程、训练数据或 CUDA。工作台的常规 CTest 不包含这些对照任务。

算法对照、训练参数和早期专项测试见 [RVC 原工程技术记录](../../../../../../docs/archive/RVC原工程技术记录.md)。设备覆盖与当前验证范围见[模型推理与训练设备架构](../../../../../../docs/模型推理与训练设备架构.md)。
