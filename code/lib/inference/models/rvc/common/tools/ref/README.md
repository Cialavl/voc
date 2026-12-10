# Reference harness（临时 Python 参考环境）

只用于两件事：导出 Python 侧的逐层参考张量、生成 C++ 对齐测试的输入/噪声。
**不是运行时依赖**——C++ 引擎不会调用 Python。

## 环境

```powershell
cd rvc_cpp/tools/refenv
pixi install
pixi run pip install -r requirements-ref.txt
```

## 导出参考张量

在仓库根目录：

```powershell
pixi run --manifest-path rvc_cpp/tools/refenv/pixi.toml python rvc_cpp/tools/ref/dump_reference.py --out rvc_cpp/out/ref
```

产物是裸 little-endian 张量 + `manifest.json`（shape/dtype），C++ 测试直接读。
`checkpoint.txt` 是 Python 读 `.pth` 的摘要，用来对照 `rvc_cli --probe`。
