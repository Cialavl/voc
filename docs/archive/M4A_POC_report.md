# M4-a POC 报告：S1（GPT/AR）训练前向 = 可微 TorchScript 图 + C++ autograd 单步训练

任务：task-7 / 队员 m4-poc
日期：2026-11-21

## 结论（先给答案）

**走 TorchScript 路线成立，M4/M5 不需要用 torch::nn 重写 S1 模型。**

- S1 的训练前向（`Text2SemanticDecoder.forward_old`：一次 teacher-forcing 前向 + cross_entropy）
  已导出为**可微 TorchScript 图** `out/models/train/s1_train_fwd.pt`（311.78 MB）；
- C++（LibTorch 2.15.0 /CPU）加载后 `requires_grad` 295/295 开启，
  `forward → backward → 3×SGD → 存 ckpt` 全链路跑通，**10/10 校验项 OK**；
- C++ 写出的 `s1_poc_step3.pt` 被 Python 用**仓库训练代码**
  `Text2SemanticLightningModule.load_state_dict(strict=True)` 直接加载成功
  （295 个 key 全命中、0 missing / 0 unexpected），且用仓库 eager `forward_old`
  在回读权重上复现 C++ step3 后 loss 到 **rel 9.09e-8**。

## 产物

| 文件 | 大小 | 说明 |
|---|---|---|
| `tools/py/export_s1_train.py` | 30.7 KB | 导出脚本（加载 s1v3.ckpt → 等价可脚本化模块 → script → 保存 + 探针 + config + 回读校验） |
| `out/models/train/s1_train_fwd.pt` | 311.78 MB | 可微 TorchScript：5 张量输入 → (loss, acc)；参数名与 ckpt 的 295 个 key 完全一致（带 `model.` 前缀） |
| `out/models/train/train_probe.pt` | 0.87 MB | 612 项：随机 batch + eager/脚本图参考 + 295 个逐参数梯度范数 + 3 步 SGD 参考 |
| `out/models/train/config.json` | 2.9 KB | vocab/phoneme_vocab/EOS/max_sec/dims/torch 版本/输入输出规格/优化器参考 |
| `out/models/train/s1_poc_step3.pt` | 296.13 MB | **C++ 存回**：`{"weight": {295 keys fp32}, "config": config.json 原文, "info": "gsv_cpp M4-a poc"}` |
| `src/train/s1_poc.hpp/.cpp` | 30.6 KB | `gsv_infer --train-poc` 实现（加载/开梯度/前向/反向/3 步 SGD/存 ckpt/回读自检） |
| `out/probe/verify_s1_poc_ckpt.py` | 8.7 KB | 回读校验脚本（任务 C） |

改动文件仅：`tools/py/export_s1_train.py`（新增）、`src/train/**`（新增）、
`src/main.cpp`（只加 `--train-poc` 分发/帮助行）、`CMakeLists.txt`（src/train 加入 gsv_core glob）。
**仓库 GPT-SoVITS 未写入任何文件**（导出脚本 `sys.dont_write_bytecode=True`；按 mtime 扫描确认无新文件）。

## 复现命令

```powershell
cd ..\gsv_cpp
# 1) 导出（15.62s）
& .\out\pyenv\venv\Scripts\python.exe tools\py\export_s1_train.py
# 2) 构建（12 并行）
cmake --preset release
cmake --build --preset release --parallel 12
# 3) C++ 训练 POC（7.89s，默认 <工程根>/out/models/train，也可 --models 指定）
.\out\bin\gsv_infer.exe --train-poc
# 4) Python 回读校验
& .\out\pyenv\venv\Scripts\python.exe out\probe\verify_s1_poc_ckpt.py
```

## Python 侧（可微图是否成立）

假 batch（真实形状、合法随机）：B=2，phoneme [88,72]，semantic [220,180]，bert[2,1024,88]；
eval 模式；eager 参考用仓库 `forward_old`。

| 指标 | eager（仓库 forward_old） | 脚本图 | 差异 |
|---|---|---|---|
| forward loss（sum CE） | 3106.48999023 | 3106.49023438 | abs 2.44e-4 / **rel 7.86e-8** |
| forward acc（top-3 micro） | 0.0025 | 0.0025 | 一致 |
| backward 总梯度范数 | 3209.660704 | 3209.726221 | **rel 2.04e-5** |
| 有梯度/非零参数 | 295/295 | 295/295 | 一致 |

- 重新加载 .pt：loss 与导出前 **delta = 0.000e+00**（<1e-6 达标），backward 可用，295/295 非零。
- 脚本化耗时 0.30~0.33s；参数名对拍 ckpt=295 / script=295，**missing=0 extra=0**。
- 3 步参考 SGD（lr=1e-4，momentum=0）：**3106.4902 → 2849.8608 → 2749.6648**；
  步后（no_grad）loss=2687.4651 acc=0.0225。lr=1e-3 实测会发散（见风险），故 POC 取 1e-4。
- `train()` 冒烟：loss=2709.8201 ≠ eval 值 → dropout 在脚本图里生效（M4 可用）。

## C++ 侧（gsv_infer --train-poc，LibTorch 2.15.0 CPU）

总耗时 **7.89s**（干净环境；与 --probe-verify 并发时 16.4s，属 CPU 争用）。

| 阶段 | 结果 |
|---|---|
| jit::load | 0.12s；参数 295 个 / 77,606,402 numel（与 probe 一致） |
| requires_grad | 加载时已开启 295 个；本次设置成功 **295/295（100%）** |
| forward | loss=3106.49047852（vs 脚本图 **rel 7.86e-8**，vs eager 1.57e-7），0.40s |
| backward | 295/295 有梯度且非零，总范数 3209.595654（vs 脚本图 rel 4.07e-5，vs eager 2.03e-5），0.64s |
| 逐参数梯度 | 295/295 命中（rel≤1e-2）；最差 6.28e-4（ar_text_position.alpha，小张量） |
| 前 3 层抽样梯度范数 | L0 attn 334.866 / L1 attn 432.337 / L2 attn 575.395；L0 lin1 204.043 / L1 287.261 / L2 563.233；bert_proj 41.400；predict 665.357（与 probe 参考逐项一致到 ~1e-4） |
| 3 步 SGD | **3106.4905 → 2849.8591 → 2749.6289**（单调下降）；grad_norm 3209.60→1506.66→1083.00；每步与 probe 参考 rel 7.9e-8 / 6.0e-7 / 1.3e-5 |
| step3 后（no_grad） | loss=2687.39355469 acc=0.0225（vs probe final rel 2.66e-5） |
| 存 ckpt | 296.13 MB、295 个 weight key、0.78s；`pickle_save` 后立即 `pickle_load` 回读：295 条、抽样 4 张量最大绝对差 0.000e+00 |

汇总 10 项：参数个数/req_grad 覆盖/loss(脚本图)/loss(eager)/梯度覆盖/逐参数梯度/3 步 loss/loss 单调/step后 loss/ckpt 回读 **全部 [ OK ]，exit code 0**。

## 任务 C：Python 回读 C++ ckpt

- `torch.load` 0.11s；顶层 keys = `{weight, config, info}`；info=`gsv_cpp M4-a poc`；
  config 是 config.json 原文，json 可解析（vocab_size=1025 / phoneme_vocab_size=732 / EOS=1024 / max_sec=57 / torch=2.7.1+cu128）。
- weight：295 项，全 fp32 CPU，numel 77,606,402；**key 集合与 s1v3.ckpt 完全一致**；**295/295 参数被更新**。
- 逐 key 比对（原 ckpt 为 fp16，按 fp32 比较 max|delta|）：
  bert_proj.weight 2.72e-4 / ar_text_embedding 1.11e-4 / ar_text_position.alpha 9.32e-5 /
  L0 attn 1.21e-3 / L0 lin1 1.26e-3 / L0 norm2.bias 2.12e-4 / L23 attn 5.29e-3 /
  L23 lin2 7.52e-4 / predict 1.08e-2；变化最大 L23.lin1 2.94e-2。
- **`Text2SemanticLightningModule(...).load_state_dict(weight, strict=True)` → All keys matched successfully**
  （missing=0 / unexpected=0；ckpt 无 optimizer 状态，本 POC 用外部 SGD，M4 正式训练需另行保存/重建优化器状态）。
- 回读权重上跑仓库 eager `forward_old`：loss=**2687.39379883** vs C++ step3 后 **2687.39355469**
  → |delta| 2.44e-4 / **rel 9.09e-8**；backward 可用（295/295 非零，总范数 1072.07）。

## 不可脚本化点与「最小修补」（全部只在导出脚本内存内，不改仓库）

1. `x_len = x_lens.max()`（0 维张量）被用于切片 / `torch.zeros` 尺寸 → 脚本图里改显式 `int(...item())`。
2. `make_pad_mask*` 里 `max(max_len, lengths.max())`（Python `max(int, Tensor)`）→ 用显式 int max_len 重写等价 mask。
3. 仓库自定义 `TransformerEncoder.forward(src: Tensor)` 实际以 tuple `(xy_pos, None)` 调用；
   `LayerNorm.forward` 有 `isinstance(input, tuple)` 分支；
   `MultiheadAttention.forward` 含 f-string、`query is key` 身份判断、`torch.overrides`、NestedTensor、
   `_native_multi_head_attention` → 这一族类整体不可脚本化（官方 export_torch_script.py 也是绕开它们重写）。
   **做法**：用原始 Parameter 重建等价可脚本化模块（embedding / 位置编码 / post-LN block / 注意力），
   数学与 forward_old 逐步对应（注意力 SDPA + 加性 -inf mask ≡ MHA baddbmm+softmax）；
   参数名保持原结构，故脚本图 state_dict key 与 ckpt 完全一致。
4. `torchmetrics.MulticlassAccuracy` 不可脚本化 → 在图内手写 top-3 micro accuracy（ignore_index=EOS，口径一致）。
5. torch 2.7 TorchScript 要求 `F.dropout` 的 `p` 是 float；s1v3 config `model.dropout=0(int)` 会让
   `nn.Dropout.p` 变 int 而报错 → 构造前 `float()`（脚本里保留防御性修补循环）。
6. TorchScript nn.Module 内 `ModuleList` 只能字面量下标 → 改为 `for layer in self.layers` 迭代。
7. **TorchScript + `c10::InferenceMode` 不兼容**：会报
   "Inference tensors cannot be saved for backward"（torch 2.7 与 LibTorch 2.15 均复现，
   Python `torch.inference_mode()` 同样失败）→ 对这张图只能用 `NoGradGuard`/no_grad，
   不能用项目推理路径 `ScriptModule::forward` 里的 InferenceMode guard。M4 需注意。
8. 3 步后 loss 对照的容差：跨 torch 版本（2.7.1 → 2.15.0）backward 差异会随 SGD 步数累加，
   step3 后 loss rel 1.3e-5、final rel 2.7e-5 → 判据分两级：首步（权重相同）1e-5，累计步 1e-3。

## 额外证据：动态形状（M4 真训练需要）

导出的图对变 batch / 变长度可用（Python 侧实测，fwd+bwd、295/295 梯度非零）：
- B=1, x=40, y=90 → loss 716.4711
- B=3, x=[50,33,41], y=[130,90,110] → loss 2620.0771
- B=2, x=[112,96], y=[300,256] → loss 4346.8833

## 回归

`gsv_infer --probe-verify` 重跑：**8/8 层一致（Parity 口径）**，exit 0，行为未变（原 6 层 exact + ssl/refprep tol）。

## 剩余风险 / M4 需要补的工作

1. **优化器**：官方用自定义 `ScaledAdam`（参数缩放 + clipping_scale=2.0）+ WarmupCosineLRSchedule，
   C++ 侧需移植（`AR/modules/optim.py`，26KB）或改用 AdamW + grad clip 调参；POC 的 SGD lr=1e-3
   在 B=2 小 batch + sum-reduction loss 上实测第 3 步发散，1e-4 才稳定 → 真实训练必须按官方 lr/调度/裁剪来。
2. **数据管线**：需 C++ 侧 dataset/collate（phoneme/bert feature/semantic tsv+npy 或预计算张量）；POC 用探针 batch。
3. **性能/设备**：CPU 单步 B=2/308 token ≈ 0.40s fwd + 0.64s bwd；官方 batch=5、max_sec=57（semantic ≤1425）
   的注意力代价约再大一个数量级 → CPU 全量微调不可行，M4 需 CUDA 版 LibTorch 构建（工程已有 `GSV_WITH_CUDA`
   开关，但静态 /MT CUDA 包是否齐备需确认）。
4. **dropout / train 模式**：脚本图 `train()` 时 dropout 生效（已冒烟），但 POC 一致性对照全在 eval；
   正式训练不要拿 eval 参考值当预期。
5. **DPO 分支**（`config.train.if_dpo` 的 `forward`）未覆盖（`make_reject_y` 含 Python 随机/控制流不可脚本化）。
6. 脚本图是 forward_old 的**等价重写**（~200 行），仓库训练前向若变更需同步导出脚本；参数名结构已锁死。
7. ckpt 兼容：C++ 存的是 fp32（296 MB），官方 S1 ckpt 约定是 fp16（155 MB）；
   若要回灌官方推理/继续训练，写 ckpt 时可按官方 `s1_train.py` 的 `.half()` 约定再存一次（load 端会自动 cast）。
8. 跨版本数值漂移随训练步数累积（POC 3 步 rel~1e-5），长训练不保证与 Python 端逐位一致。

## 关键日志（原文节选）

- Python：`script forward : loss=3106.49023438 acc=0.00250000 (delta_loss_vs_eager=2.441e-04)`
  / `reload forward : loss=3106.49023438 ... delta(vs export)=0.000e+00`
  / `step 1: loss=3106.49023438 ... step 3: loss=2749.66479492`
- C++：`forward: loss=3106.49047852 acc=0.002500 (0.40s)`
  / `backward: 295/295 个参数有梯度（非零 295 个），总梯度范数 3209.595654（0.64s）`
  / `step 3: loss=2749.62890625 grad_norm=1083.000081`
  / `=== train-poc 通过 ===`（exit 0）
- 回读：`load_state_dict(strict=True) -> <All keys matched successfully>`
  / `eager forward_old: loss=2687.39379883 ... -> rel=9.085e-08`
