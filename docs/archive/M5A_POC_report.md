# M5-a POC 报告：S2（SoVITS v5turbo / CFM）可微训练前向 = TorchScript 图 + C++ 训练链路

任务：task-8 / 队员 m4m5（第二段 B）
日期：2026-11-21

## 结论（先给答案）

**S2 训练前向导出为可微 TorchScript 成立，C++ 侧 forward/backward/3 步 SGD/存 ckpt 全链路跑通，
且 C++ 存的 ckpt 能被 Python 用官方 SynthesizerTrnV3.load_state_dict(strict=True) 直接加载。**

- tools/py/export_s2_train.py 把仓库 SynthesizerTrnV3.forward（v5turbo，CFM 流匹配 loss）
  导出为 **可微 TorchScript** out/models/train/s2_train_fwd.pt（1469.66 MB），
  681 个参数名与 s2Gv5turbo.pth["weight"] 完全一致（missing=0 / extra=0）；
- Python 侧：同权重同 seed 下，脚本图 loss 与 **仓库 eager 原模型** rel **2.07e-7**、
  backward 总梯度范数 rel **5.16e-6**、逐参数梯度 419/419 命中（最差 5.5e-6）；
- C++ 侧：gsv_infer --train-poc-s2 **14/14 校验项 OK，exit 0**（21.04s）：
  forward loss vs 脚本图 rel 1.31e-6 / vs eager rel 1.52e-6，梯度覆盖 419/419、逐参数梯度 419/419，
  3 步 SGD loss rel 1.3e-6~3.9e-6、抽样参数 delta 23/23，结束后 loss rel 1.36e-6；
- Python 回读 C++ ckpt：torch.load 成功，顶层 {weight, config, info}，681 key 与原 ckpt
  **missing=0 / extra=0**，load_state_dict(strict=True) -> All keys matched successfully，
  419 个有梯度的参数被更新（另有 11 个因 lr=1e-6 的更新小于 fp32 ULP 而数值不变），
  回读权重跑 eager forward 与 C++ step3 后 loss rel **1.53e-6**（≤1e-5）；
- 动态形状冒烟通过：B=1/B=2、变 T_ssl/T_y/T_mel/T_text 均能 forward+backward（419 个非零梯度），同种子逐位复现；
- 回归：--probe-verify 8/8 exit 0，--train-poc 10/10 exit 0，--train-poc-s1-adam 22/22 exit 0。

**M5 可行性结论：S2 训练前向可以走「TorchScript 可微图 + C++ autograd/优化器」路线，
不需要用 torch::nn 重写 22 层 DiT + enc_p + WN。** 真正上训练还差：数据管线、CUDA、优化器状态、
train() 模式语义（dropout）与官方对齐（见「剩余风险」）。

## 产物

| 文件 | 大小 | 说明 |
|---|---|---|
| tools/py/export_s2_train.py | 57 KB | 导出脚本：加载 s2Gv5turbo.pth -> 重建可脚本化等价模块 -> script -> 保存 + 探针 + 回读校验（另有 --verify-ckpt 回读模式） |
| out/models/train/s2_train_fwd.pt | 1469.66 MB | 可微 TorchScript：8 张量 + use_grad_ckpt -> loss（标量）；681 个参数 key 与官方 ckpt 一致 |
| out/models/train/s2_train_probe.pt | 1.44 MB | 假 batch + eager/脚本图 loss/grad + 逐参数梯度 + 冻结标记 + 3 步 SGD 参考（2178 项） |
| out/models/train/s2_config.json | — | s2Gv5turbo.pth["config"] 原文（C++ 存进 ckpt 的 "config"） |
| out/models/train/s2_export_meta.json | — | 导出摘要（冻结清单 / 参考值 / 抽样参数 / 耗时），人读用 |
| src/train/s2_poc.hpp/.cpp | — | --train-poc-s2 实现（加载/开梯度/前向/反向/3 步 SGD/存 ckpt/结果 json） |
| out/models/train/s2_poc_step3.pt | 1461.54 MB | **C++ 存回**：{"weight": 681 项 fp32, "config": s2_config.json 原文, "info": "gsv_cpp M5-a poc"} |
| out/models/train/s2_poc_result.json | — | C++ 侧最终 loss / 每步 loss·grad_norm·update_norm（供 Python 回读对比） |
| out/models/train/M5A_POC_report.md | — | 本报告 |

改动范围：tools/py/export_s2_train.py（新增）、src/train/s2_poc.{hpp,cpp}（新增）、
src/main.cpp（只加 --train-poc-s2 分发/帮助行）。CMake 的 src/train GLOB 自动纳入。
**仓库 GPT-SoVITS 零写入**：导出/验证窗口（18:14 之后）扫描全仓库无任何文件 mtime 变化
（sys.dont_write_bytecode=True；不 import inference_webui）。

## S2 训练前向的结构与冻结（复刻仓库 SynthesizerTrnV3.forward）

输入假 batch（真实形状，与 module/data_utils.py::TextAudioSpeakerCollateV3 的 padding 规则一致）：

| 张量 | 形状 | 说明 |
|---|---|---|
| ssl | [1, 768, 66] | 50Hz HuBERT 特征（collate 补偶数） |
| y / spec | [1, 1025, 66] | 32k/640=50Hz 频谱，filter_length=2048 -> 1025 通道 |
| mel | [1, 100, 132] | 归一化 [-1,1] 的 100 维 mel |
| text | [1, 24] int64 | 音素 id |
| ssl/y/mel_lengths | | 64 / 64 / 120 |

前向链路（与仓库逐行对应）：
ref_enc(y[:, :704], y_mask) -> ge（MelStyleEncoder，704 维频谱 -> [B,512,1]）；
冻结区 no_grad 内：ssl_proj(k2s2) -> quantizer(RVQ 最近邻) -> x2 上采样 ->
enc_p（encoder_ssl/encoder_text 带 window=4 相对位置注意力 + MRTE + encoder2 + proj）；
bridge + x2 -> wns1（weight_norm WN，8 层，g=ge.detach()）-> 与 mel 对齐后
CFMV5.forward：随机 t/x0 -> xt = x0 + t*vt、prompt 区清零 ->
22 层 DiT（AdaLN-Zero + rope + 相对/全注意力 + ConvNeXt 文本块，dim=1024/heads=16/depth=22）预测速度场 ->
MSELoss 只对 [prompt_len, x_lens) 帧求平均 -> loss（标量）。

冻结分类（probe 的 frozen_flags，按 C++ named_parameters() 顺序）：

| 类别 | 数量 | 内容 |
|---|---|---|
| flag=0 冻结 | 242 | ssl_proj 2 + quantizer 4（原为 buffer）+ enc_p 235 + cfm.estimator.rotary_embed.inv_freq 1（原为 buffer，图里当常量） |
| flag=2 未用 | 2 | linear_mel.weight/bias（仓库构造了但 forward 不用，官方也永远没有梯度） |
| flag=1 可训练标记 | 437 | ref_enc 18 + bridge 2 + wns1 55 + cfm.estimator 362 |
| **实际有梯度** | **419** | 437 中减去 ref_enc 18（官方 forward 里 ge 在 WN 的 g.detach() / no_grad 之间被截断，eager 也没有梯度）和 linear_mel 2 |

> 注意：官方训练时 ref_enc 虽然 requires_grad=True，但梯度永远为 None —— 这是仓库
> Encoder.forward 里 g = g.detach() 导致的真实行为，不是本 POC 的偏差
> （eager 与脚本图的有梯度集合都是 419 个，missing=0 unexpected=0）。

## B1：Python 侧导出与重载校验（tools/py/export_s2_train.py）

| 指标 | eager 原模型 | 脚本图 | 差异 |
|---|---|---|---|
| forward loss | 1.72458565 | 1.72458601 | abs 3.6e-7 / **rel 2.07e-7** |
| backward 总梯度范数 | 67.20081631 | 67.20116330 | **rel 5.16e-6** |
| 有梯度参数 | 419 | 419 | 集合完全一致（missing=0 unexpected=0） |
| 逐参数梯度范数 | — | — | 419/419 命中（rel<=1e-2），最差 bridge.0.weight 5.54e-6 |
| 重载 .pt 后 loss | — | 1.72458601 | delta vs 导出前 **0.000e+00** |
| 重载后 backward | — | 419 非零 | 集合与导出前一致 |

3 步参考 SGD（lr=1e-6，只更新 419 个有梯度的参数；每步的随机 prompt/noise 由 RNG 顺序决定）：

| step | loss | grad_norm | update_norm |
|---|---|---|---|
| 1 | 1.72458601 | 67.20115965 | 6.725e-5 |
| 2 | 2.33421183 | 196.50129268 | 1.9653e-4 |
| 3 | 1.78182399 | 72.13814416 | 7.218e-5 |
| 结束后（final_seed，no_grad） | 1.39846623 | — | — |

导出耗时 21.13s；.pt 1469.66 MB；save 1.18s。

## B2：C++ 侧 --train-poc-s2（14/14 OK，exit 0，总耗时 21.04s）

| 阶段 | 结果 |
|---|---|
| jit::load | 0.67s；681 个参数，参数名单与 Python 参考逐项一致；numel 383,082,217（与参考一致） |
| 冻结标记 | 可训练 437 / 冻结 242 / 未用 2，与参考一致 |
| forward | loss=1.72458827（1.08s）；vs 脚本图 **rel 1.31e-6**；vs eager **rel 1.52e-6** |
| backward | 419/681 个参数有梯度（非零 419），总范数 67.203386（0.75s），vs 脚本图 **rel 3.31e-5** |
| 梯度覆盖 | 有梯度集合与参考完全一致（419/419；ref_enc 18 + linear_mel 2 预期无梯度） |
| 逐参数梯度 | **419/419 命中**（rel<=1e-2），最差 bridge.0.weight 3.73e-5；抽样 23/23 |
| 3 步 SGD（lr=1e-6） | loss **1.72458827 / 2.33422089 / 1.78182685**（rel 1.31e-6 / 3.88e-6 / 1.61e-6） |
| 每步梯度范数 | 67.203376 / 196.500325 / 72.138982（rel 3.30e-5 / 4.93e-6 / 1.16e-5） |
| 每步全局更新范数 | 3.335e-5 / 9.848e-5 / 3.602e-5 |
| 抽样参数 delta | 每步 23/23 命中（首步 rel<=1e-3，后续 rel<=1e-2） |
| step3 后（final_seed，no_grad） | loss=1.39846814，vs 参考 rel **1.36e-6** |
| 存 ckpt | 1461.54 MB，681 个 weight key，5.05s；pickle_save -> pickle_load 回读 681 条 OK |

汇总 14 项：参数名单 / 冻结标记 / numel / loss(脚本图) / loss(eager) / 梯度总范数 / 梯度覆盖集合 /
逐参数梯度 / 抽样梯度 / 3 步 loss / 3 步梯度范数 / 抽样 delta / 结束后 loss / ckpt 回读
**全部 [ OK ]，exit code 0**。

## B3：Python 回读 C++ ckpt（tools/py/export_s2_train.py --verify-ckpt，4.57s）

- torch.load 成功：顶层 keys = ['weight', 'config', 'info']；weight 681 项；
  info='gsv_cpp M5-a poc'；config 可解析（s2Gv5turbo.pth["config"] 原文）；
- **key 对齐**：原 ckpt 681 / 生成 681，**missing=0 / extra=0**（含 5 个原 buffer：
  quantizer 的 inited/cluster_size/embed/embed_avg 与 rotary_embed.inv_freq）；
- 参数更新：408/681 项被更新（冻结 242 项 + ref_enc 18 + linear_mel 2 恒为 0；另有 11 个有梯度参数
  因 lr=1e-6 的更新小于 fp32 ULP 数值未变）。抽样：bridge.0.weight 7.51e-7、
  wns1.pre.weight 1.86e-7、cfm.estimator.proj_out.weight 5.50e-8、
  cfm.estimator.transformer_blocks.0.attn.to_q.weight 1.86e-8、冻结项 0；
- **SynthesizerTrnV3.load_state_dict(weight, strict=True) -> All keys matched successfully**；
- 回读权重 + final_seed 跑 **eager 原模型 forward**：loss=**1.39846599** vs C++ step3 后
  **1.39846814** -> **rel 1.534e-6（<=1e-5 达标）**。

## 动态形状冒烟（M5 真训练需要）

对导出图（reload 后，eval 模式，仅可训练参数 requires_grad）实测：

| 形状 | loss | 非零梯度参数 |
|---|---|---|
| B=1, ssl=106, y=106, mel=212, text=30 | 1.5387670 | 419 |
| B=2, ssl=106, y=106, mel=212, text=30（不同 lengths） | 1.3293178 | 419 |
| B=1, ssl=130, y=130, mel=260, text=40 | 1.1635475 | 419 |
| B=2 同种子两次 | 1.3885686 / 1.3885686 | 419（逐位一致） |

## 关键坑与修补（全部只在导出脚本内存内解决，不改仓库）

1. **几乎所有仓库模块都不可直接脚本化**：attentions.Encoder/MultiHeadAttention（None 属性 + 相对位置 +
   方法属性）、FFN（self.padding 是 bound method）、Conv1dGLU（torch.split 关键字参数）、
   WN/Encoder（weight_norm hook）、MelStyleEncoder 的 MultiHeadAttention/ScaledDotProductAttention、
   MRTE（test=None）、TextEncoder.forward（大量 Optional/streaming 参数）、CFM/CFMV5（autocast/
   no_grad/eval 混用 + 逐行 tensor 切片）、DiT（x_transformers 的 RotaryEmbedding/AttnProcessor 对象、
   einops 类型注解）。做法与 M4-a 一致：**用原始 Parameter 重建等价可脚本化模块**，参数名/结构保持，
   只重写 forward 数学（SDPA、rope、相对位置窗口、WN 的 weight_norm 显式重算、RVQ 最近邻等）。
2. **最隐蔽的坑：forward 签名里的 None 默认值**。AdaLayerNormZero.forward(x, emb=None) 与
   ScaledDotProductAttention/MHA.forward(..., mask=None) 能把模块 script 成功，但 **jit save 报
   "strides() called on an undefined Tensor"**（TorchScript 把 None 默认值存成 undefined tensor 常量）。
   修法：给这两个模块写无默认参数的等价包装（参数名不变），见 ScriptAdaLayerNormZero /
   ScriptMelStyleAttention。
3. **ModuleList 动态下标不可脚本化**（self.attn_layers[i]）：改为 zip(...) 并行迭代 / 顺序循环；
   M4-a 已记录的同类坑。
4. **weight_norm 不可脚本化**：wns1 的 17 个 conv 改成显式持有 weight_g/weight_v/bias 并用
   w = v * (g / ||v||) 重算（参数名完全一致，weight_g/weight_v 就是 ckpt 的 key）。
5. **x_transformers 的 rope**：RotaryEmbedding 是第三方模块（forward_from_seq_len 返回 (freqs, 1.0)），
   这里把 inv_freq 保留为参数（对齐 ckpt key），forward 里用 t*inv_freq 复现 freqs，
   并按 apply_rotary_pos_emb 的真实语义实现（rotate_half 是 interleave 版：stack((-x2,x1),-1)；
   freqs 只有 64 维，**只旋转 q/k 的前 64 维**）。
6. **quantizer 的 4 个 buffer**（inited/cluster_size/embed/embed_avg）在 ckpt 里：导出图里改成
   requires_grad=False 的 Parameter 才能进 C++ 的 named_parameters 并在 ckpt 里对齐 key；
   forward 只做 eval 分支（最近邻 + embedding）。
7. **Dropout.p 为 int**（torch 2.7 script 要求 float）：内存内统一 float() 修补 1 个，与 M4-a 同。
8. **ref_enc 没有梯度**：官方 Encoder.forward 里 g = g.detach()，加上 freeze_quantizer 的 no_grad
   截断，ref_enc 的 ge 不参与任何可训练路径 —— 导出图与 eager 的有梯度集合必须都是 419 个，
   coverage 校验按这个口径写（不能拿 flag=1 的 437 当期望）。
9. **RNG 顺序必须两边一致**：图里随机数顺序是 prompt_len 的 torch.rand([B]) -> CFM 的
   torch.rand([b]) -> torch.randn_like(x1)。Python 与 C++ 用同一 seed 时（torch 2.7.1 vs
   LibTorch 2.15.0）实测 **CPU RNG 逐位一致**，3 步 SGD 的 loss 能对到 1e-6；SGD 前后用
   seed/final_seed 两个独立种子把对拍阶段隔开，避免 RNG 状态含糊。
10. **CFM loss 的等价改写**：仓库按 for i in range(b): loss += MSE(vt_pred[i,:,pl_i:xl_i], vt[...])
    逐行切片（tensor 值当切片下标 -> 不可脚本化）；改成 mask 选择 + 按行求均值，
    注意 MSELoss 的分母是 100 * (x_lens - prompt_lens)（最初漏乘 100，loss 正好差 100 倍，
    对拍立刻暴露）。

## 性能（CPU / LibTorch 2.15，8 线程）

| 阶段 | 耗时 |
|---|---|
| 导出（加载 730MB ckpt + eager fwd/bwd + script + 重载 + 3 步参考） | 21.1s |
| C++ 加载 1469.66MB 图 | 0.67s |
| C++ forward（B=1，mel 132） | 1.08s |
| C++ backward | 0.75s |
| C++ 3 步 SGD（含 3 次 fwd/bwd + 存 1.46GB ckpt + pickle 回读） | 21.0s |
| Python 回读 ckpt + eager forward | 4.6s |

## 回归

| 命令 | 结果 | exit code |
|---|---|---|
| gsv_infer --probe-verify | 8/8 层一致（6 exact + ssl/refprep tol） | **0** |
| gsv_infer --train-poc | 10/10 项 OK（M4-a 原行为未变） | **0** |
| gsv_infer --train-poc-s1-adam | 22/22 项 OK | **0** |
| gsv_infer --train-poc-s2 | 14/14 项 OK | **0** |

日志：out/probe/reg_probe_verify_final.log、out/probe/reg_train_poc_final.log。

## 剩余风险 / M5 正式训练需要补的工作

1. **train() 模式与官方语义不一致**：官方 S2 训练是 net_g.train()，forward 里会把
   ssl_proj/quantizer/enc_p 强制 .eval()（dropout=0.1 关闭），而 ref_enc/wns1/DiT 的 dropout 生效。
   导出图里无法在 forward 内 .eval() 子模块；当前 POC 全程 eval 对拍。M5 正式训练若要 train()，
   需要把冻结的三个子模块在图外固定成 eval（例如导出时把它们的 Dropout 直接换成恒等、或给这些
   子模块 override train()），否则 enc_p 的 dropout 会在 train() 下开启，与官方不一致。
2. **CUDA**：仍是 CPU LibTorch；DiT 22 层/B=8 真实训练必须 CUDA 版 LibTorch（M4-a 已列风险）。
3. **数据管线**：需要 C++ 侧 ssl/spectrogram/mel/phoneme 的预处理与 collate（与
   TextAudioSpeakerLoaderV3/CollateV3 完全同口径：ssl 50Hz、spec 1025 通道、mel 100 通道
   归一化、padding 规则），POC 用的是随机假 batch。
4. **优化器**：S2 官方用 AdamW(lr=1e-4, betas=(0.8,0.99), eps=1e-9) + ExponentialLR(0.999875) +
   clip_grad_value_(None)（只求范数不裁剪）。本 POC 只用 lr=1e-6 的普通 SGD 验证链路；
   M5 需要移植 AdamW/调度（可直接复用 LibTorch 的 torch::optim::AdamW）。
5. **use_grad_ckpt**：导出图忽略该参数（恒等价 False 路径）；官方 config 的 grad_ckpt 若为 True，
   需要另找方案（torch.utils.checkpoint 不可脚本化）。
6. **ckpt 约定**：官方 savee() 存 fp16（730MB），C++ 存的是 fp32（1461MB）；回灌官方训练/推理时
   可按官方约定 .half() 后另存。Python 回读已证明 681 key 与 strict=True 兼容。
7. **图是 forward 的等价重写**（约 700 行 Python）：仓库 forward 若变更需同步导出脚本；
   参数名结构已锁死（681 key 全对齐）。长期维护成本要在 M5 计划里体现。
