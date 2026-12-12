# RVC 参考张量工具

此目录用于离线导出和数值对照。工作台运行模型时无需启动 Python。脚本依赖外部 RVC 参考工程中的 `infer/`、`assets/` 及相应 Python 依赖，包括 PyTorch、NumPy 和 SciPy。

## 导出与检查

在 mkvoc 根目录执行示例，替换参考工程路径。导出脚本切换到参考工程后解析相对输出路径，使用绝对路径可以明确结果位置。

~~~powershell
$tool = '.\code\backend\models\torch\rvc\common\tools\ref\dump_reference.py'
python $tool --rvc-root 'D:\RVC-Reference' --out 'D:\RVC-Check\reference' --seconds 3.2 --seed 20261121
~~~

[dump_reference.py](dump_reference.py)默认读取 `assets/pretrained_v2/f0G48k.pth`、`assets/rmvpe/rmvpe.pt` 和 `assets/hubert_base`，可通过 `--model`、`--rmvpe`、`--hubert` 指定其他文件或目录。`--index` 指定检索索引，索引不存在时跳过带索引的推理对照。

输出包含原始张量、描述形状和类型的 `manifest.json` 以及记录权重结构的 `checkpoint.txt`。使用[组件测试](../../test/)比较时，应保持权重、音频长度和随机种子一致。

## 专项工具

- [解码](dump_decode_reference.py)、[实时处理](dump_realtime_reference.py)和[音高](dump_pm_reference.py)可分别导出中间结果。
- [权重检查](inspect_pth.py)用于查看检查点结构。[FCPE 导出](export_fcpe.py)生成 TorchScript 模型。
- DirectML 所用图的导出和签名校验见 [ONNX 资产说明](../dml/README.md)。
