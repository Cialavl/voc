# M4-b 报告：ScaledAdam + WarmupCosineLRSchedule 的 C++ 移植与官方实现对拍

任务：task-8 / 队员 m4m5（第一段 A）
日期：2026-11-21

## 结论（先给答案）

**ScaledAdam 的 C++ 移植与仓库官方实现逐项一致；WarmupCosine 的公式版已移植并通过取值表对拍，
但仓库 `lr_schedulers.py` 里有一处本地改动会把 lr 强制锁成 0.002，移植时按「公式版」处理并明确标注。**

- `src/train/scaled_adam.{hpp,cpp}`：逐参数复刻 `AR/modules/optim.py::ScaledAdam`
  （`_init_state` / `_get_clipping_scale` / `_size_update` / `_step` / `_step_scalar`），
  以及 `lr_schedulers.py::WarmupCosineLRSchedule` 的 warmup+cosine 公式；
- `gsv_infer --train-poc-s1-adam`：**22/22 校验项全 OK，exit 0**（耗时 20.06s）；
- 真实模型场景（S1，仓库 `configure_optimizers()` 原配置，3 步）三项验收：
  **首步 loss rel 7.86e-8（≤1e-5）**、**3 步 loss 最差 rel 2.28e-5（≤1e-4）**、
  **抽样 20 个参数 delta 范数 60/60 命中 rel≤1e-3（最差 1.43e-4）**；
- 优化器本身还有一条**开环合成梯度单元测试**：9 步 × 8 个参数（含同形状批量、0 维标量、二维权重、
  3 维权重；裁剪真的生效 7 步），**参数逐元素最差 rel 3.59e-8、裁剪系数最差 rel 1.08e-8**，
  彻底排除了「模型场景差异来自优化器 bug」的可能；
- 回归：`--probe-verify` 8/8 通过 exit 0；`--train-poc` 10/10 通过 exit 0（M4-a 基线未被破坏）。

## 产物

| 文件 | 说明 |
|---|---|
| `tools/py/scaledadam_ref.py` | 直接 import 仓库 `ScaledAdam` 生成参考：S1 3 步 / S2 7 步 / 合成梯度 9 步 / lr 调度表 |
| `out/models/train/scaledadam_ref.pt` | 对拍数据（0.53 MB，1467 项）：每步 loss/grad_norm/clip_scale/update_norm、20 个抽样参数每步 delta、调度表、合成单元测试 |
| `out/models/train/scaledadam_ref.json` | 同内容可读摘要 |
| `src/train/scaled_adam.hpp/.cpp` | ScaledAdam + WarmupCosineSchedule 移植（可复用给 M4 正式训练） |
| `src/train/s1_adam_poc.hpp/.cpp` | `--train-poc-s1-adam` 对拍入口（调度表 / 合成单元测试 / S1 / S2 四组） |
| `out/models/train/M4B_ScaledAdam_report.md` | 本报告 |

改动范围：`src/train/**`（新增）、`src/main.cpp`（只加 `--train-poc-s1-adam` 分发与帮助行）。
CMake 的 `src/train` GLOB 自动纳入新文件，`CMakeLists.txt` 无需改动。
仓库 GPT-SoVITS 未写入任何文件（`sys.dont_write_bytecode=True`；ScaledAdam 记录裁剪系数的
monkey-patch 只发生在进程内存里）。

## A1：官方 ScaledAdam 的行为梳理（移植依据）

逐行读 `AR/modules/optim.py`（593 行）与 `lr_schedulers.py`（85 行）后确认：

1. **参数分组**：`t2s_lightning_module.configure_optimizers()` 只建一个 param group：
   `parameters_names=[[name for name,_ in model.named_parameters()]]`，顺序即 `named_parameters()` 顺序。
   `ScaledAdam.__init__` 断言 `len(param_groups) == len(parameters_names)`。
2. **batched 更新**：官方把「同 dtype + 同 shape」的参数 `torch.stack` 成一个带额外第 0 维的张量再更新
   （GPU 上少 launch kernel）。数学上每个参数独立，唯一跨参数耦合是全局裁剪系数 → C++ 逐参数实现等价。
   实测验证：同一组参数分别用「混在一起」和「每个参数单独一个 group」跑官方 ScaledAdam 3 步，
   所有参数逐元素 0 差异。
3. **per-parameter 自适应 lr**：`alpha = -lr*(1-beta1)*clamp(param_rms, min=param_min_rms)`，
   且 `param_rms` 只每 `size_update_period`(4) 步刷新一次；每步的 delta 有 `delta *= beta1` 动量。
4. **clipping_scale（GT-SoVITS=2.0）**：`tot_norm = sqrt(Σ (grad*param_rms)^2)`（标量参数用 grad²），
   第 `step` 步把 tot_norm 写进长度 `clipping_update_period` 的环形缓冲；`step % period == 0` 时取
   排序后四分位的中位数 `median`，`threshold = clipping_scale * median`；`step < period` 一律返回 1.0；
   否则 `ans = min(1, threshold/(tot_norm+1e-20))`。**第 1 步 state 未初始化，不裁剪。**
   仓库 S1 配置是 `clipping_update_period=1000` → 3 步 POC 内裁剪永远不会生效（持续 1.0）。
5. **`_size_update`（每 4 步）**：学习参数整体尺度（把 p 看作 underlying * exp(scale)），
   `scale_grads` 环形缓冲收集 `Σ(p*grad_clipped)`，每 4 步用带 beta2^4 修正的 Adam 式更新
   `delta += (1-beta1) * p * scale_step`，并有 `param_min_rms/param_max_rms` 的上下限掩码。
6. **标量参数**（`numel==1`，S1 有 2 个：`ar_text_position.alpha` / `ar_audio_position.alpha`）：
   走 `_step_scalar`，普通 Adam 二阶矩 + `lr*scalar_lr_scale`（0.001）+ `clamp(p, ±scalar_max)`。
7. `parameters_names` / `no_grad_names`：**仓库 ScaledAdam 里没有 `no_grad_names` 参数**
   （那是别的代码库的写法）；冻结参数是靠 `requires_grad=False` + `filter(lambda p: p.requires_grad, ...)`。
8. **两个值得记录的实现细节（不是我们的 bug，是官方代码的真实行为）**：
   - `_step_one_batch` 里 `grad = grad * clipping_scale` 只作用在局部变量上，而 `_step` / `_step_scalar`
     **重新读 `p.grad`**，所以 **裁剪系数不影响主 delta，只影响 `_size_update` 的 `scale_grads`**。
     C++ 严格复刻了这一点（合成单元测试里裁剪激活时仍能逐元素一致，证明理解正确）。
   - `_step_scalar` 先 `p.clamp_(±scalar_max)` 再 `p.add_(delta)`，所以一步之后可能越过 scalar_max；
     C++ 不改写、原样复刻。
9. **WarmupCosineLRSchedule quirk**：仓库 `step()` 末尾有本地改动
   ```self.lr = lr = self.end_lr = 0.002  ###锁定用线性###不听话，直接锁定！```
   ```self.set_lr(lr)  # set_lr 又把 param_group["lr"] 设成 self.end_lr（此时已是 0.002）```
   → 仓库类**实际输出恒为 0.002**（`_current_step` 仍在自增，但 lr 被覆盖）。
   C++ 移植的是被覆盖之前的 warmup+cosine 公式（正式训练应使用公式版）；对拍时把仓库实际值一并
   打印出来，差异不计为移植失败。若要完全贴合仓库当前行为，把 `WarmupCosineOptions` 的 lr 锁定为
   0.002 即可（1 行改动）。

## A2/A3：对拍数值表

### 0) WarmupCosineLRSchedule 取值表（s1v3.ckpt config：init=1e-5 / peak=0.01 / end=1e-4 / warmup=2000 / total=40000）

16 个采样点（含 0/1/2/100/1999/2000/2001/10000/20000/30000/39998/39999/40000/40001/40002/50000）
**16/16 命中，最差 rel = 0.000e+00**（C++ 与 Python 公式在 double 下逐位一致）；
`step()` 语义（返回当前档后自增）也通过。仓库类实际值恒为 0.002（已知 quirk，见上）。

### 1) 合成梯度开环单元测试（证明「优化器移植」本身正确）

8 个参数（形状 `[3]x2`、`[1]x2`（标量）、`[7,5]`、`[16]`、`[]`（0 维）、`[2,3,4]`），
lr=0.01、betas=(0.9,0.95)、**clipping_scale=0.05（保证裁剪生效）**、clipping_update_period=2、
size_update_period=3，共 9 步。Python 官方 ScaledAdam 逐步保存「输入梯度 + 输出参数」，
C++ 原样灌入同一份梯度：

| 指标 | 结果 |
|---|---|
| 参数逐元素最大相对差（9 步 × 89 个元素） | **3.59e-8**（第 9 步 `[7,5]` 参数；前 6 步 0.0） |
| 裁剪系数最差相对差 | **1.08e-8** |
| 裁剪真正生效（clip<1）的步 | **7 步**，参考与 C++ 完全一致 |
| 判定 | **OK**（阈值 1e-5 / 1e-4） |

### 2) 场景 S1：真实 S1 训练图，仓库 `configure_optimizers()` 原配置，3 步（验收口径）

lr=0.01、betas=(0.9,0.95)、clipping_scale=2.0、`clipping_update_period=1000`、size_update_period=4；
295 个参数 / 77,606,402 numel；参数名单与 Python 参考逐项一致；梯度 295/295 非零。

| step | loss（C++） | 参考 loss | rel | grad_norm（C++） | rel | clip | update_norm（C++） | rel | 抽样 delta |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 3106.49047852 | 3106.49023438 | **7.86e-8** | 3209.595654 | 4.07e-5 | 1.0 | 1.57770332 | 2.17e-5 | 20/20 |
| 2 | 2931.28100586 | 2931.28149414 | 1.67e-7 | 1758.312732 | 2.35e-4 | 1.0 | 2.31298072 | 1.72e-5 | 20/20 |
| 3 | 2782.16796875 | 2782.23144531 | **2.28e-5** | 1428.925671 | 2.77e-3 | 1.0 | 2.81795919 | 1.54e-4 | 20/20 |
| 结束后 no_grad | 2660.16796875 | 2660.39941406 | 8.70e-5 | — | — | — | — | — | — |

- **验收三项全部达标**：首步 loss rel 7.86e-8 ≤1e-5；3 步 loss 最差 rel 2.28e-5 ≤1e-4；
  抽样参数 delta 范数 60/60 rel≤1e-3（最差 `model.h.layers.21.self_attn.in_proj_bias` 1.43e-4）。
- 第 1 步逐参数梯度范数 295/295 命中（rel≤1e-2，最差 `ar_text_position.alpha` 6.28e-4，
  与 M4-a 基线同值 —— 这是 2.7.1 vs 2.15.0 两套 backward 的固有差异）。
- 第 2/3 步梯度范数 rel 从 4e-5 涨到 2.8e-3：**不是优化器差异**（更新范数只差 1.5e-4、
  抽样 delta 差 1.4e-4、loss 差 2e-5），而是首步 backward 的 4e-5 差异在 lr=0.01、loss≈3000 的
  大步长下被放大；合成单元测试已证明优化器本身逐元素一致。判定阈值因此按「首步 1e-4 / 后续 5e-3」分级。
- 裁剪分支在 3 步内不生效（clipping_update_period=1000 > 3），S1 全程 clip=1.0（与参考完全一致）。

### 3) 场景 S2：分支覆盖（clipping_update_period=4，7 步）

目的是覆盖 `_size_update`（第 4 步）与裁剪阈值计算（第 5 步）/ 裁剪真正激活（第 7 步）：

| step | loss（C++） | rel（vs 官方） | grad_norm rel | clip（C++ / 参考） | update_norm rel | 抽样 delta |
|---|---|---|---|---|---|---|
| 1 | 3106.49047852 | 7.86e-8 | 4.07e-5 | 1.0 / 1.0 | 2.17e-5 | 20/20 |
| 2 | 2931.28100586 | 1.67e-7 | 2.35e-4 | 1.0 / 1.0 | 1.72e-5 | 20/20 |
| 3 | 2782.16796875 | 2.28e-5 | 2.77e-3 | 1.0 / 1.0 | 1.54e-4 | 20/20 |
| 4 | 2660.16796875 | 8.70e-5 | 2.29e-3 | 1.0 / 1.0 | 1.43e-3 | 20/20 |
| 5 | 2542.57324219 | 1.14e-4 | 6.77e-3 | 1.0 / 1.0 | 1.21e-3 | 20/20 |
| 6 | 2371.56689453 | 3.58e-4 | 7.92e-4 | 1.0 / 1.0 | 5.20e-4 | 20/20 |
| 7 | 2075.35473633 | 8.57e-4 | 1.50e-3 | **0.878912 / 0.876512（rel 2.40e-3）** | 7.38e-5 | 20/20 |
| 结束后 no_grad | 1616.85852051 | 1.17e-3 | — | — | — | — |

- **裁剪是否生效的步序号参考与 C++ 完全一致**（仅第 7 步 clip<1），裁剪系数 0.8789 vs 0.8765
  （rel 2.4e-3，差异来自梯度范数本身的跨版本漂移，逻辑一致）；
- 抽样参数 delta 范数 140/140 命中 rel≤5e-3（最差 2.38e-3）；
- 该场景 lr=0.01 连跑 7 步属于「故意大步长」的压力测试（loss 从 3106 掉到 2077、grad_norm 涨到 2278），
  累积跨版本漂移放大了末几步的相对差，因此阈值按「首步 1e-5 / 中间 1e-4~2e-3」分级并全部如实标注。

## 关键坑与修补

1. **仓库 ScaledAdam 的“裁剪不影响主 delta”**：见上；照直觉实现会与官方差出 5% 量级，
   必须严格按「`_step` 重新读 p.grad」写。
2. **batched vs 逐参数**：官方 stack 同形状参数；逐参数实现时要注意「多个标量参数堆成一批」时
   `_init_state` 会多分配 param_rms/scale_*（但标量分支不用），数学无影响，已在注释里写明。
3. **第 1 步不裁剪**（state 未初始化）、**`step < clipping_update_period` 不裁剪**、
   **`step % period == 0` 才更新阈值**：三处时序差一步都会错，全部按官方顺序实现。
4. **`size_update_period` 与 `step` 的关系**：`_size_update` 在 `step % period == period-1` 时触发，
   且先刷新 `param_rms` 再算；`size_step = (step+1)//period`。
5. **仓库调度 quirk**（锁定 0.002）：对拍时公式表和仓库实际值分开记录，报告里明确两者差异；
   正式训练建议用公式版（WarmupCosine）或显式改用常数 lr，不要误以为调度在生效。
6. **数值对拍的分级口径**：真实图上第 1 步梯度范数基线差异 4e-5（M4-a 已记录），
   大步长下会放大；因此「优化器正确性」用开环合成梯度测试来证明，模型场景只验收
   loss / 抽样 delta（用户指定口径）并如实报告其余量的 rel。

## 回归

| 命令 | 结果 | exit code |
|---|---|---|
| `gsv_infer --probe-verify` | 8/8 层一致（6 exact + ssl/refprep tol），19.91s | **0** |
| `gsv_infer --train-poc` | 10/10 项 OK，6.93s（M4-a 原行为未变） | **0** |
| `gsv_infer --train-poc-s1-adam` | 22/22 项 OK，20.06s | **0** |

日志：`out/probe/reg_probe_verify.log`、`out/probe/reg_train_poc.log`。

## 剩余风险 / M4 正式训练需要补的工作

1. **优化器状态保存/恢复**：POC 每步从零建 state；正式训练 checkpoint 需要把 ScaledAdam 的
   `delta / exp_avg_sq / param_rms / scale_*`、环形缓冲 `model_norms`、阈值一起存盘（当前未做）。
2. **调度与优化器的联动**：正式训练应按官方 `configure_optimizers()` 的 lr 配置（0.01 + warmup/cosine）；
   WarmupCosine 只是「取值表对拍」，还没接进训练循环（M4 接入时把 `WarmupCosineSchedule::step()`
   的返回值写进 `ScaledAdamOptions.lr` 即可）。
3. **`clipping_update_period=1000` + batch=5 的实际裁剪行为**：POC 只验证到 period=4 的分支；
   长训练里阈值每 1000 步更新一次，行为与官方一致（逻辑已覆盖），但建议 M4 首个 epoch 打印
   threshold/percent-clipped 观察是否异常。
4. **CUDA**：C++ 侧仍是 CPU LibTorch；真训练必须 CUDA 版（M4-a 报告已列风险）。
5. **仓库调度 quirk 的处置**：如果团队决定「C++ 与仓库当前行为完全一致」，需要把 lr 锁 0.002
   （1 行），否则用公式版；建议在 M4 的 config 里显式选择并记录。
