# RVC DirectML（ONNX Runtime）导出工具与第三后端资产

本目录是 **RVC DirectML 第三后端**（task-8 原型 → task-11 Wave2 集成）的离线工具：
把官方 RVC 的三类网络导出成 ONNX，并把资产按固定布局放到 `<rvc_root>/assets/onnx/`，
供 `rvc_cli convert --device dml`（C++ ONNX Runtime DirectML EP）加载执行。

运行期分工与官方 DML 路径一致：**HuBERT / RMVPE 网络 / net_g 走 ORT-DML，其余（音频
解码、重采样、48Hz 高通、mel 前端、f0 后处理/量化、faiss 索引、特征混合、RMS、切段、
输出编码、worker 协议）仍是 torch CPU / 纯 C++ 实现**。设计细节与验收数据见
`docs/audit/wave2_dml-integration.md`；可行性/原型数据见 `docs/audit/wave1_dml-proto.md`。

## 目录布局（C++ 与导出脚本的约定，改动需两边同步）

默认资产根 `<rvc_root>/assets/onnx`（`--onnx-dir` 可覆盖）：

```
<onnx_root>/
  hubert.onnx             HuBERT/ContentVec 图（一次前向同时输出 v1=256 / v2=768）
  hubert.meta.json        输入输出名、帧数公式、torch vs ORT-CPU 校验数值
  rmvpe.onnx              RMVPE 网络（mel → 360 维 salience；mel 与 decode 留在 CPU）
  rmvpe.meta.json         mel 参数（1024/160/128/fmin30/fmax8000、32 帧对齐）/阈值/校验
  manifest.json           索引：图清单 + 每个 net_g 模型的签名（C++ 加载不依赖它）
  export_report.json      本次导出的完整报告（含每张图的 max_abs/SNR）
  <model_stem>/           **每个 .pth 一张 net_g 图**（emb_g 权重/行数烘焙在图里）
    net_g.onnx
    net_g.meta.json       version/f0/sr/n_spk/inter/text_channels/upsample + sha256
```

C++ 侧加载时用 `net_g.meta.json` 的六项签名（`version/f0/sr/n_spk/inter_channels/
text_channels/upsample_rate_product`）与 `.pth` 的 config 对拍，不匹配会给出「请对该模型
重新导出」的可读错误（不会把别的模型的图套到当前模型上）。共享图的 meta 只做记录/提示。

## 脚本

| 文件 | 作用 |
|---|---|
| `export_rvc_onnx.py` | 导出 hubert / rmvpe / net_g（多模型）为 ONNX，写 meta.json + manifest，默认 `--verify` 做 torch vs ORT-CPU 自检（含动态帧数自检） |
| `dml_assets.py` | 布局常量 + meta.json 生成（被导出脚本 import；字段与 C++ `include/rvc/models/dml/dml_assets.hpp` 对应） |
| `attention_patch.py` | **导出期修复**：把官方相对位置注意力（data-dependent pad 会被 trace 长度固化）重写为 matmul/gather/arange 的等价实现，见下节 |
| `capture_rvc_dml_ref.py` | （wave1 原型）官方 torch-directml 中间张量/耗时抓取 |
| `compare_onnx_runtime.py` | （wave1 原型）C++ 原型输出与 torch/ORT-CPU/官方 DML 的数值汇总 |
| `run_ort_proto.ps1` | （wave1 原型）用 golden 张量驱动 `out/tmp/dml_proto` 的独立测量程序 |

## 环境依赖

- 导出：RVC 参考仓库的 refenv（Python 3.12、torch 2.4.1+cpu、transformers 4.49、librosa、soundfile）。
- 项目内 overlay（不改系统 Python）：
  - `out/pyenv/dml_onnx`：onnx 1.23.2 + ml_dtypes 0.5.1；
  - `out/pyenv/rvc_runtime`：onnxruntime（核验图用；导出后自检只用到 CPU EP）；
  - `out/pyenv/rvc_directml`（可选）：torch_directml 0.2.5，仅供官方 DML 参考抓取。
- C++ 运行期：`onnxruntime.dll` = **Microsoft.ML.OnnxRuntime.DirectML 1.20.1**
  （本工作区 `out/tmp/gsv_foxjoy/runtime/dml/runtimes/win-x64/native/onnxruntime.dll`，
  FileVersion 1.20.20241119.10；ORT_API_VERSION=20）。DirectML.dll 是 Windows 10 1903+/11
  系统组件，不需要打包。

## 用法

### 1) 导出共享图 + 内置 48k 变体（最低验收集，约 970 MB）

```powershell
$env:PYTHONPATH = "out\pyenv\dml_onnx;out\pyenv\rvc_runtime"
<refenv-python> code/lib/rvc/tools/dml/export_rvc_onnx.py ^
    --rvc-root Retrieval-based-Voice-Conversion-WebUI ^
    --variants v1-48k-f0,v2-48k-f0
```

输出到 `Retrieval-based-Voice-Conversion-WebUI/assets/onnx/`：
hubert.onnx 378.5 MB、rmvpe.onnx 361.7 MB、v1-48k-f0/net_g.onnx 110.4 MB、
v2-48k-f0/net_g.onnx 115.3 MB（合计约 966 MB + 参考仓库原有文件不动）。

### 2) 用户自己的模型（每个要跑 DML 的 .pth 必须单独导一张 net_g 图）

```powershell
<refenv-python> code/lib/rvc/tools/dml/export_rvc_onnx.py --rvc-root <RVC> ^
    --models net_g --net-g-checkpoint <用户模型.pth> [--onnx-dir <已有资产根>]
```

已有 hubert/rmvpe/其它模型图时只补 net_g（默认跳过已存在的图，`--force` 重导）。

### 3) C++ 侧运行

```powershell
out\bin\rvc_cli.exe convert --model <模型.pth> --input in.wav --output out.wav ^
    --device dml --onnx-dir <rvc_root>/assets/onnx --seed 42 --index-rate 0
```

- `--device dml` / `dml[:N]`：第三后端（默认 adapter 0）；DML 固定 fp32（官方口径）。
- `--onnx-dir`：资产根（默认由 `--hubert-dir` 推导出 `<RVC包>/assets/onnx`）。
- `--dml-ort-dll`：显式 onnxruntime.dll；否则按 `RVC_DML_ORT_DLL` → exe 同目录 →
  `<RVC包>/assets/onnx` → `--onnx-dir` → 开发期 `out/tmp/gsv_foxjoy/...` → 系统 的顺序搜索，
  并用 `OrtGetApiBase()->GetApi(20)` 校验版本（System32 的 Windows ML ORT 1.17 会被拒绝）。
- `--on-fallback cpu|error`：资产/ORT/DML 不可用时，默认 `error` 报错退出；`cpu` 会 warn 并
  回退到现有 torch CPU 路径（输出与 `--device cpu` 逐字节一致）。
- 模块级自检（不新增测试 exe）：

```powershell
out\bin\rvc_cli.exe dml-probe --model <模型.pth> --input <音频> ^
    --hubert-dir <RVC包>/assets/hubert_base --rmvpe <RVC包>/assets/rmvpe/rmvpe.pt ^
    --onnx-dir <RVC包>/assets/onnx --seed 42
```

## 关键修复：net_g 图的动态帧数（task-11 发现）

wave1 原型 net_g 图只在 **traced T=198 帧** 上正确：官方 `infer/module/attentions.py` 的
`_relative_position_to_absolute_position` / `_absolute_position_to_relative_position`
（以及 `_get_relative_embeddings`）用 `int(x.size(2))` 这类 **data-dependent Python int**
计算 `F.pad` 的 pad 量与 view 边界；`torch.onnx.export` 会把这些 int 固化成 trace 长度上的
常量，而相邻的 Reshape 目标形状却是动态的 → 任意其它 T 都会在第一个 attention layer
报 `Reshape size mismatch`（CPU EP 与 DML EP 同错；实测 T=198 OK、T=256/352/704/902 全崩）。

修复：导出时用 `attention_patch.dynamic_attention` 把 attention 前向重写成只含
matmul / gather / arange / clamp / masked_fill 的等价实现（相对 key 用
`q·emb_rel_k^T` 一次 matmul + gather；相对 value 用 21 个平移 gather 求和），导出的图在
任意 T 上正确。`--verify` 新增 **dynamic_frames 自检**（traced/2、traced、traced×2 三个帧数
用 ORT CPU 对拍 torch），并断言 patch 后模型 vs 未 patch 官方 `infer()` 的
max_abs ≤ 1e-5 / SNR ≥ 100 dB（只差浮点归约顺序）。

## 自检（--verify，默认开）

每张图导出后自动用 ORT CPU EP 跑同一输入，与 torch 参考算 max_abs / SNR，并写进 meta 与
export_report.json；net_g 还断言「导出包装 vs 官方未改动 infer()」= 逐位一致（max_abs=0）。
参考阈值（wave1 设计 §8.5，留 2x 余量）：hubert v1/v2 ≥105 dB、rmvpe ≥115 dB、
net_g ≥75 dB。导出实测（2026-11-26，task-11）：

| 图 | torch vs ORT-CPU max_abs | SNR | 导出耗时 |
|---|---|---|---|
| hubert v1 | 2.46e-5 | 113.8 dB | 3.3 s |
| hubert v2 | 3.77e-5 | 108.5 dB | — |
| rmvpe | 1.13e-6 | 120.1 dB | 2.6 s |
| net_g Ako_v2_48k（patch 后） | 5.61e-5 | 96.0 dB | 4.6 s |
| net_g v1-48k-f0（patch 后） | 2.49e-6 | 111.1 dB | 4.7 s |
| net_g v2-48k-f0（patch 后） | 1.02e-4 | 90.4 dB | 4.8 s |

net_g 均额外做 **动态帧数自检**（同一张图在 traced/2、traced、traced×2 帧上与 torch 对拍，
全部 PASS，例如 Ako_v2_48k：99 帧 114.7 dB / 198 帧 99.7 dB / 396 帧 95.8 dB）；
patch 后 attention vs **未 patch 的官方 `infer()`** 为 max_abs ≤1e-5 / SNR ≥100 dB
（仅浮点归约顺序差异，不是逐位）。三张 net_g 的 `--verify` 全流程约 40 s；
首次全量导出（含 hubert/rmvpe）约 54 s。

## 限制与未完成

- **fp16 ONNX 图未导出**（DML EP 支持 fp16、体积可减半；本轮 fp32 已验证）。
- **FCPE 网络未 ONNX 化**：`--f0-method fcpe` 在 DML 模式下仍是 TorchScript CPU
  （导出脚本会明确跳过 fcpe 并提示）。
- **AMD/Intel 真机未验收**：本机只有 NVIDIA（DX12 上的 DML EP），数值/性能结论不外推。
- **任意 .pth 开箱即用**仍要求先离线导出 net_g（官方 torch_directml 无此步骤 —— 这是与
  官方 DML 的既有可用性差距，已记录在台账）。
- 新增资产约 1.03 GB（≤2 GB 预算），放在参考仓库 `assets/onnx/`；不修改/删除参考仓库
  原有文件，重新生成方式即上面的导出命令（`--force` 覆盖）。
