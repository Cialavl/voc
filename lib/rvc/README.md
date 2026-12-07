# rvc —— RVC 变声推理引擎（合并自 RVC WebUI 仓库的 rvc_cpp/）

这是从 [RVC WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) 的 `rvc_cpp/`
合并进 voc 工程的 C++ 推理实现，**不依赖 Python**，只需要 RVC 包的 assets 与 `.pth` 模型。

## 组成

| 目标 | 产物 | 说明 |
| --- | --- | --- |
| `rvc` | `out/lib/rvc.lib` | 静态库：音频 DSP、`.pth` 读取（zip+pickle）、net_g、HuBERT、RMVPE、pm（Praat AC）f0、离线 pipeline、实时引擎、faiss 索引、worker IPC 协议 |
| `rvc_cli` | `out/bin/rvc_cli.exe` | 命令行转换（单文件/批量、`--device cuda`、`--fp16 auto\|on\|off`、**`--index` 可省略（官方规则自动匹配）**、`--list-speakers`、`--sid` 校验；convert/merge/extract-small/show-info/change-info/separate 均有 `--help`） |
| `rvc_worker` | `out/bin/rvc_worker.exe` | RVCRealtimeVST 的原生 worker（共享内存 + 命名事件协议） |

## 构建

在工作区根目录构建 Release 的 `rvc_cli`、`rvc_api` 和 `rvc_worker` 后，可用以下命令安装 Windows 原生运行目录。

```powershell
cmake --install out/build/voc --config Release --component RvcRuntime --prefix dist/rvc
```

此目录包含三个可执行文件及其运行库。本机 CUDA 13 构建共 22 个文件，约 3.10 GiB。模型和索引通过原有参数指定，无须复制到运行目录。CPU 和 CUDA 均在仅保留 Windows 系统路径的环境中完成了真实模型推理，GPU 使用本机已安装的 NVIDIA 驱动。

在 `voc/code` 目录（与 voc 一起构建）：

```powershell
cmake --preset release
cmake --build --preset release --target rvc_cli rvc_worker --parallel 12
```

或在完整构建里一起出：`cmake --build --preset release`。
需要 voc 现有的依赖（`C:\Cpp_Libs` 的 /MT 静态 LibTorch、Boost、OpenBLAS、CUDA 13.3）。
默认链接 CUDA 版 libtorch（`RVC_WITH_CUDA=1`），fp16 与 CUDA Graph 可用；运行时需要目标机有 CUDA 运行时 DLL
（cublas/cudnn 等），或按项目约定自行决定打包方式。

## C++ 训练链（rvc_train，纯 C++/LibTorch）

从命令行单独准备训练数据集。`--input` 可重复指定音频，`--input-dir` 按文件名遍历目录的直接子文件，`--speaker-root` 用于多说话人目录。WAV 使用原有读取器，其他媒体由系统 Media Foundation 解码。

```powershell
out/bin/rvc_cli.exe prepare-dataset --rvc-root Retrieval-based-Voice-Conversion-WebUI --input input/ref.wav --out-dir out/rvc_train/prepared --f0-method pm
```

该命令完成切段、HuBERT 和音高特征提取，写出训练使用的 `manifest.json` 与 `feats`。现有输出默认保留，显式传 `--overwrite` 可重建。

也可把数据准备拆成独立的原生进程。以下各步共用同一个工作目录，F0 和 HuBERT 在预处理之后可按任意顺序运行。

```powershell
out/bin/rvc_cli.exe preprocess --input path/to/ref.wav --out-dir out/rvc_train/staged --f0-method pm
out/bin/rvc_cli.exe extract-f0 --out-dir out/rvc_train/staged
out/bin/rvc_cli.exe extract-features --out-dir out/rvc_train/staged --rvc-root Retrieval-based-Voice-Conversion-WebUI --device cuda
out/bin/rvc_cli.exe assemble-dataset --out-dir out/rvc_train/staged
```

预处理记录采样率、特征版本、F0 方法和说话人，后续步骤读取这些设置。RMVPE 提取需要 `--rvc-root`，也可选择 CUDA。`--f0-method none` 可跳过音高提取。组装输出位于 `out/rvc_train/staged/dataset/manifest.json`，可用于 `train-model` 和 `train-index`。各阶段完成后才发布输出，已发布的阶段目录会保留。修改预处理设置时请使用新的工作目录。
**官方 filelist / npy 布局互操作（2026-11-25，Wave1）**

- `assemble-dataset --official-layout [--config-template <config.json>]`：在私有 `manifest.json` 之外，按官方
  `webui.py:1169-1273` 写 `0_gt_wavs/1_16k_wavs/2a_f0/2b-f0nsf/3_feature{256,768}` + `filelist.txt`（5/6 字段、
  反斜杠双写、多说话人第 6 字段 speaker_name、repeat 行重复）+ `config.json`（多说话人 `spk_embed_dim=110` + `speaker_info`；
  单说话人沿用官方模板 109）；
- `train-model --filelist <filelist.txt>`（与 `--manifest` 二选一）：直接按官方 filelist 训练；
  `train-index --feature-dir <3_feature*> [--speaker-manifest <json>]` 可用官方 npy 目录建索引；
- `--n-process N`（0=自动 `ceil(n_cpu/1.5)`、1=串行）用于 preprocess/prepare-dataset/extract-f0/extract-features 并行，
  串行/并行产物逐字节一致；
- 训练精度 `TrainAmpMode{Auto,On,Off}` 默认 **Auto**（官方 `get_training_dtype` GPU 规则；`--amp` 强制开 / `--no-amp` 强制关）；
- 验证：`rvc_test_train_dataset` **72 PASS / 0 FAIL**（官方布局读写、npy 与私有 feats 逐位一致、官方 filelist 直训 1 epoch、
  多说话人 Auto=110、并行一致性）；Python 官方 `load_filepaths_and_text` 验收 **4 布局 FAIL=0**。

从清单（或官方 filelist）启动原生训练并导出推理模型。多说话人的 ID 和名称从清单/文件第 6 字段读取。配置 `--checkpoint-dir` 后可使用 `--resume auto` 自动接续同一目录的检查点，`--epochs` 为目标总轮数。

```powershell
out/bin/rvc_cli.exe train-model --manifest out/rvc_train/prepared/manifest.json --base-model Retrieval-based-Voice-Conversion-WebUI/assets/pretrained_v2/f0G48k.pth --output out/rvc_train/demo.pth --checkpoint-dir out/rvc_train/checkpoints --resume auto --device cuda
```

```powershell
out/bin/rvc_cli.exe train-index --manifest out/rvc_train/prepared/manifest.json --out-dir out/rvc_train/indices --name demo
```

索引命令读取原生训练清单并写出 FAISS 兼容的 `trained_*.index` 和 `added_*.index`。多说话人按 ID 分组，文件名带 `_spkid` 后缀。再次运行会复用已有索引。

训练页「训练音高提取」支持 RMVPE（默认）和 PM。库入口为 `DatasetOptions.f0_method`。
PM 使用源项目训练提取参数，按 10 ms 帧距居中补齐后对清音帧插值。数据集 manifest 记录实际方法；
选择 PM 或不带音高的底模时，训练数据集不需要 RMVPE 权重。
命令行和桌面的离线变声按实际使用的音高方法加载权重。无 F0 模型直接跳过音高提取，PM 无需音高模型，FCPE 只读取 FCPE 模型。

| 模块 | 内容 |
| --- | --- |
| `include/rvc/train/features.hpp` | librosa Slaney mel filterbank、官方 mel 口径（center=False + reflect pad (n_fft-hop)/2、sqrt(+2e-7)、ln(clamp 2e-6)，n_mels 32k=80/40k=125/48k=128，可 autograd）、训练段长表、f0→RVC coarse/fine pitch |
| `include/rvc/train/dataset.hpp`（支持官方 Slicer2+每切片 norm_write 的 `official_slicer` 模式） | 素材 → 48k/16k 重采样、能量切段、HuBERT/RMVPE/mel 特征、manifest + feats 二进制 |
| `include/rvc/train/netg_train.hpp` | 可训练 net_g（weight_g/weight_v 原始 schema，前向折叠；与推理 `Synthesizer::infer_stages` 逐阶段 max_abs=0） |
| `include/rvc/train/discriminators.hpp` | RVC 官方判别器 MPD V1/V2、MSD、GAN 损失（feature/discriminator/generator loss） |
| `include/rvc/train/posterior_encoder.hpp` | RVC PosteriorEncoder(enc_q) + 官方 KL 损失；`NetG::prior/flow_forward/dec/speaker_embedding` 训练分解 API |
| `include/rvc/train/netg_train.hpp` | 可训练 net_g + Prior/flow_forward/flow_reverse/dec（官方训练前向，agent 已与 Python 逐项对齐） |
| `include/rvc/train/trainer.hpp` | 微调循环（mel L1 + GAN warmup/对抗/特征匹配/RMS 辅助 + AdamW + RVC 段长裁剪 + 导出 .pth，可选 auto index；**断点续训**：官方格式 G_/D_ ckpt 自动恢复；**P1**：按底模版本选 MPD V1/V2、梯度默认不裁剪只统计 norm、支持官方 download 底模布局、savee 导出对齐 process_ckpt；**P1-8**：可选 CUDA AMP(fp16 autocast+手写 GradScaler) 与 GPU 数据缓存） |
| `include/rvc/io/checkpoint_writer.hpp` | 纯 C++ 写 `torch.save` 兼容 .pth（zip+pickle），Python torch.load 可读 |
| `include/rvc/index/index_writer.hpp`（+ `index_naming.hpp`） | faiss IndexIVFFlat 写入器 + 官方 `train_index.py` 工作流（预聚类 / train_ivf / from_centroids / npy / 官方命名），可被 C++ reader 与 Python faiss 读取 |

开发期测试（需 `-DRVC_BUILD_DEV_TESTS=ON`；参考张量默认在 `<voc>/out/ref`，RVC 仓库/assets 可用
`RVC_ROOT` 等环境变量覆盖）：
`rvc_test_checkpoint_writer`、`rvc_test_train_features`（官方 mel 公式对拍）、`rvc_test_train_dataset`、
`rvc_test_train_smoke`（48k/32k 建数据集 + 1 epoch 训练 + 导出可重载）、
`rvc_test_train_resume`（中断→自动续训 / 1+1 vs 2 epoch / if_latest / 默认行为，见下节）、
`rvc_test_train_netg`、`rvc_test_train_discriminators`、`rvc_test_index_writer`、
`rvc_test_train_posterior`、`rvc_test_train_netg_decomp`，全部通过。

### faiss 索引工作流（对齐官方 train/train_index.py）

`include/rvc/index/index_writer.hpp` 在原有一步式 `build_ivf_index`（确定性 k-means + 逐字节稳定
输出，现有测试全部保留）之外，补齐官方两阶段工作流：

- `precluster_features(vectors, options, log)`：官方 `big_npy.shape[0] > 200000` 时先跑
  MiniBatchKMeans（默认 n_clusters=10000、batch_size=256×cpu、init=随机不重复行、max_iter=100、
  tol=1e-4、seed=1234），返回 `[clusters, d]` 中心；N ≤ threshold 时原样返回规整后的特征
  （`clustered=false`）。
- `train_ivf(vectors, IvfBuildOptions, trained_out)`：只训练 IndexIVFFlat 的 centroids，并写
  faiss 1.16 兼容的 `trained_IVF{n}_Flat_nprobe_{p}_..._v1|v2.index`（ntotal=0、is_trained=1、
  quantizer=centroids、DirectMap NoMap、ArrayInvertedLists "full" 且 nlist 个 size 全 0，
  等价官方 `faiss.write_index(index, trained_path)`），返回 centroids 张量。
- `build_ivf_index_from_centroids(vectors, centroids, out)`：按已有 centroids 把全部向量分到最近
  倒排表，写与 `build_ivf_index` 完全同格式的 `added_IVF*.index`（对齐官方 `index.add` +
  `faiss.write_index`；空倒排表允许，nlist 以 centroids.size(0) 为准）。
- `load_trained_centroids(trained_index)`：读 trained 索引的 quantizer `[nlist, d]`。
- `save_features_npy(vectors, out)`：写 numpy .npy v1.0（官方 `total_fea.npy`，float32/C order、
  header 64 字节对齐，Python `np.load` 可读）。
- `include/rvc/index/index_naming.hpp`：官方索引命名
  `{trained|added}_IVF{n}_Flat_nprobe_{p}_{experiment}_{v1|v2}[_spkid{id}].index` 的
  `make_ivf_index_name` / `parse_ivf_index_name`（从右侧解析 spkid→版本→可含下划线的
  experiment；关键字大小写不敏感）/ `matches_index_for_experiment`，与
  `infer/vc/utils.py::get_index_path_from_model` 的 experiment/version 匹配语义一致。
- `FaissIndex::centroids()`：读回 index.quantizer 的 `[nlist, d]` 中心。

与 sklearn / faiss 的已知差异（只做工作流对齐，不追求逐位一致）：

- C++ 预聚类 init 是「随机不重复行」，每轮有放回采样 batch，按 cluster 计数做
  `(count·center + batch_sum)/(count + batch_count)` 增量平均；距离用 GEMM（BLAS float 舍入
  路径与 sklearn 不同），因此中心与 sklearn MiniBatchKMeans 不逐位相同，只保证「同输入 + 同参数 +
  同 seed 结果确定」。
- 官方 faiss 对全空倒排表的 trained 索引写 "sprs" + 空表；这里按约定写 "full" + nlist 个 0，
  Python faiss.read_index 与本地 reader 均可正常读取。
- 新增路径复用同一份序列化代码，`build_ivf_index_from_centroids` 与 `build_ivf_index` 的
  added 索引字节格式完全一致。`rvc_test_index_writer` 覆盖：命名 roundtrip/匹配、预聚类触发与
  确定性、trained 索引读回（FaissIndex::load / load_trained_centroids）、from_centroids 重建与
  自查询 top1、空倒排表、npy magic/version/header/对齐/小端数据。

### 推理侧 P1：speaker_info / 离线 fp16 / rvc_cli（2026-11-23，task-13）

**speaker_info（多说话人）**：官方 `train/process_ckpt.py::savee` 会在 .pth 顶层写
`speaker_info = [{"id": int, "name": str}, ...]`；`include/rvc/io/checkpoint.hpp` 新增
`speaker_count(checkpoint)`（emb_g.weight 行数，缺失时回退 config[15]）与
`parse_speaker_info(checkpoint, n_spk)`（与官方 process_ckpt / infer/vc/modules 同语义：
id ∈ [0, min(n_spk,110))、非空名字、重复 id 只留首个、按 id 升序；字段缺失/类型不符静默跳过）。
`rvc_cli --list-speakers --model M.pth` 打印版本/采样率/f0 与 `id\t名字`（无声明时打印
`speakers: 0-N`）；convert 的 `--sid` 在声明了 speaker_info 时只接受声明集合（未显式给出时默认最小
声明 id），否则要求 `0 <= sid < n_spk`，越界 exit 2 并列出可用 ID。GUI（变声页）在模型声明
speaker_info 时用下拉框显示名字（`inspect_rvc_model_speakers` 按模型路径缓存），否则沿用
`0..min(n_spk-1,109)` 的滑条；推理前 rvc_runner 再做一次同样的 sid 校验。

**离线切段**：`apply_device_chunk_profile` 按 `configs/config.py::device_config` 选择
`x_pad/x_query/x_center/x_max`。默认 fp32 为 **1/6/38/41**，fp16 为 **3/10/60/65**。
当所选 CUDA 设备的 `int(总显存 GiB + 0.4) <= 4` 时使用 **1/5/30/32**。CLI 的显式参数逐项覆盖档位。
构造函数校验「三模型 device/dtype
与 options 一致、fp16 必须 CUDA」；精度决策自 2026-11-25 起为**三态 auto/on/off**（默认 auto =
官方 `configs/config.py:21-44::get_device_dtype_sm` 规则，见下文「推理精度 auto「）：
rvc_runner 在 CUDA 真正可用时把 HuBERT/RMVPE/net_g 全部 `to(device, half)`（官方同款范围），
CUDA 不可用则回退 CPU fp32 并打日志；缓存 key 带精度/卡号/实际索引，切换精度会重载模型。
CLI：`--fp16 auto|on|off`（`--half` = on 的旧别名；on 必须配合 `--device cuda`，CPU 上 exit 2）、
`--seed N` 固定 torch RNG（复现/fp16-fp32 对拍）、`--x-pad/--x-query/--x-center/--x-max` 显式分档
（让 fp16/fp32 使用同一分块，只比较精度差异）。旧调用方兼容：`RvcOptions.use_fp16=true` /
`set_rvc_fp16_preference(true)` 仍视为强制 on（`RvcOptions.fp16_mode` 为空时按旧 bool 语义）。

实测（RTX 5060 Laptop 8GB，Ako_v2_48k_infer，input/ref/ref.wav，同 seed 1234、同 fp16 分档 3/10/60/65）：
fp32 与 fp16 音频均 7.04 s / 337920 样本；**fp16 vs fp32：SNR 16.73 dB、corr 0.989383396**
（差异来自官方 fp16 同时作用于 net_g/HuBERT/RMVPE：半精度 f0/特征量化被解码放大；README 的 1.05e-3
是 net_g 单模块口径）；同 seed 同精度两次运行逐样本一致；**显存增量 fp32 2055 MiB → fp16 1121 MiB（-45%）**。
注意 CPU fp32 与 CUDA fp32 之间也会差 8 dB（CPU/CUDA RNG 流不同），因此 fp16 对拍必须同设备同 seed 同分档。
GUI：变声页设备选项旁的「半精度」三态下拉（auto/on/off）持久化到 `settings.ini` 的 `rvc_use_fp16`；2026-11-25 起
默认为 **auto**（按官方 GPU 规则自动判定，见「推理精度 auto」节；页面三态由 gui-wiring task-7 接线，旧 0/1 配置自动映射 off/on）。

### 推理索引自动匹配（官方 get_index_path_from_model，2026-11-25）

`infer/cli.py:138-157::resolve_index` + `infer/vc/utils.py:7-57` 的 C++ 等价实现于
`include/rvc/index/index_match.hpp` + `src/index/index_match.cpp`：

- **experiment 名**：模型文件名去掉扩展名后剥掉 `_e<N>_s<N>` 后缀（大小写不敏感）；
- **搜索根（按优先级）**：`<RVC包>/assets/indices`（官方 outside_index_root）→ `<RVC包>/logs`
  （官方 index_root）→ 模型所在目录（C++ 便利回退，社区包常把索引与模型放一起）；
- **候选过滤**：只收 `*.index`，跳过名字含 `trained` 的；解析名字末尾 `_spkid<N>`，目标说话人
  `sid` 给定时跳过 `_spkid` 不等的（官方 target=None 时只收无后缀的，同语义）；
- **匹配条件**：`standard_match`（索引名以 `{experiment}_added_` 开头，或含 `_{experiment}_v1|v2`）
  或 `exact_model_match`（模型 stem 出现在索引名里），与官方逐行等价；
- **排序**：官方 score 元组 `(说话人匹配, standard 优先, 根优先级, -mtime, 路径小写)` 取最小
  （标准命名优先、新索引优先、路径兜底确定性）。

接线：

- CLI `convert`：省略 `--index` 且 `--index-rate > 0`（默认 0.75）时自动匹配；`--index-root` 覆盖
  搜索根；显式 `--index` 仍优先，且文件名含 `trained` 时替换成 `added`（官方 `.replace` 语义）；
  `--index-rate 0` 时官方 `resolve_index` 提前返回空 → 不使用索引（显式 `--index` 也忽略）；
  找不到 → **exit 2** 并打印 experiment、sid 与已搜索的根（官方 CLI 同样报错退出）。
- voc 变声页 / rvc_runner：`rvc_index` 留空时同一套规则自动匹配（根 = 页面「RVC 包根目录」/
  `assets/indices`、`logs` + 模型目录），日志 `[audit] 索引：自动匹配 → …`；**自动匹配没有结果时
  按官方 WebUI（webui.py:249-254）语义打 `[warn]` 并「不使用索引继续推理」**；只有显式填写的索引路径
  不存在时才报错。官方 WebUI 的自动填索引（`infer/vc/modules.py:207-210`）由此覆盖。
- 库层 `OfflinePipeline::process`：未传索引时**静默跳过检索**（官方 `infer/vc/pipeline.py:177-181`）；
  `rvc_api` 的自动匹配无结果同样 `[warn]` + 继续（HTTP 200），显式 index 不存在返回 400。
  （CLI 保持严格：官方 `infer/cli.py::resolve_index` 在 index_rate>0 且无可用索引时直接报错退出。）

实测（2026-11-25，CPU fp32，Ako_v2_48k + `added_IVF256_Flat_nprobe_1_Ako_v2_48k_v2.index`；
RVC 包根/模型/logs 用临时目录 + 硬链接构造；输入 `out/tmp/rvc_decode_refs/speech44k.wav`，seed 42）：

| 用例 | 命令要点 | 结果 |
|---|---|---|
| 省略 `--index`（默认 0.75） | `convert … Ako_v2_48k.pth` | exit 0；`索引：自动匹配 → …added_IVF256…index（experiment=Ako_v2_48k，standard-match+exact-model-match）`；d=768 ntotal=10000 nlist=256；输出 md5 `9EB3FA0D…` |
| 显式同一索引 | `--index <同一 added> --index-rate 0.75` | exit 0；输出 md5 **与自动匹配逐字节相同** `9EB3FA0D409F4E4ADC5DF2966E20589C`（675,884 B，7.04 s @48k） |
| 关闭检索 | `--index-rate 0` | exit 0；md5 `F89B4D07C5EE31A88AE23C1477525196`（与 0.75 不同，符合预期） |
| 找不到索引 | `--index-root <空目录>` | exit 2；打印「未找到与模型 …（experiment="Ako_v2_48k"）和说话人 0 匹配的 added 索引；已搜索：…」+ 提示 |
| 显式 trained→added | `--index trained_IVF10_…index --index-rate 0.5` | exit 0；日志「索引：…added_IVF10_…index（显式）」，加载 d=768 ntotal=402（替换生效） |
| 非官方命名模型 | `Ako_v2_48k_infer.pth`（索引名不含 `_infer`） | exit 2（官方规则同样不匹配：`exact_model_match` 需要模型 stem 出现在索引名里） |

索引缺失的分层语义（2026-11-26 对齐官方）：库层 `OfflinePipeline` 静默跳过（官方 pipeline.py）；
CLI 严格报错 exit 2（官方 cli.py）；GUI/rvc_api 自动匹配无结果 → `[warn]` + 不使用索引继续（官方 WebUI）。

已知口径：官方 experiment 名来自模型文件名，因此模型需按 `<实验名>.pth` 命名才能命中
`{experiment}_added_*` / `_{experiment}_v1|v2` 索引；`*_infer.pth` 这类保存名在官方 WebUI 里同样
不会自动匹配（需手动填索引或把索引率调 0）。C++ 额外把模型目录作为最后一个搜索根（社区包布局）。

### 推理精度 auto / on / off（官方 get_device_dtype_sm，2026-11-25）

`include/rvc/core/precision.hpp` + `src/core/precision.cpp` 实现官方 `configs/config.py:21-44`
的 dtype 规则（设备仍由调用方显式选择，库内不偷偷换设备）：

- 设备信息用 CUDA runtime `cudaGetDeviceCount/cudaGetDeviceProperties`（lib/rvc 恒 `RVC_WITH_CUDA=1`，
  voc 主 exe 链接同一份对象，无新增依赖）；
- `mem_gb = total_memory/1024^3 + 0.4`、`sm = major + minor/10`：
  `mem_gb < 4 || sm < 5.3` → fp32（官方会落 CPU；本实现保持调用方设备、只把精度退回 fp32 并注明）；
  `sm == 6.1` 或 GTX16 系（名字含 `16dd` 且 `sm == 7.5`）→ CUDA fp32；`sm > 6.1` → CUDA fp16；
- 三态 `PrecisionMode{Auto,On,Off}`；`parse_precision_mode` 接受 `auto/on/off`（另兼容
  `true/false/1/0` 便于旧配置迁移）；与 gsv_cpp 的 `resolve_fp16_auto`（GPT-SoVITS fp16）同口径。

接线：CLI `--fp16 auto|on|off`（默认 auto；`--half` = on 的旧别名，强制 fp16）；on 必须 CUDA
（CPU 上 exit 2），auto+CPU 恒 fp32；rvc_runner `RvcOptions.fp16_mode`（默认 auto，空串 = 旧
`use_fp16`/进程偏好语义，旧调用方 `use_fp16=true` 仍视为 on），决策写 `[audit] 精度：…` 日志；
随后 `apply_device_chunk_profile` 按实际 dtype 选 1/6/38/41（fp32）或 3/10/60/65（fp16）档。

实测（RTX 5060 Laptop GPU，7.93 GiB，sm 12.0；Ako_v2_48k；speech44k.wav；seed 42；index-rate 0）：

| 用例 | 命令要点 | 决策日志 | 推理耗时 |
|---|---|---|---|
| auto（默认） | `--device cuda --fp16 auto` | `官方规则：NVIDIA GeForce RTX 5060 Laptop GPU sm 12.0>6.1 且显存 7.93 GiB 满足 ≥4 → CUDA fp16` | 1.30 s（首次 CUDA 运行含预热 15.5 s） |
| off | `--device cuda --fp16 off` | `显式 fp32（--fp16 off）：…（sm 12.0，显存 7.93 GiB）` | 1.55 s |
| on | `--device cuda --fp16 on` | `显式 fp16（--fp16 on）：…` | 1.30 s |
| auto 在 CPU | 默认 `--device cpu` | `CPU 设备：官方 CPU 恒 fp32` | 5.85 s |

- **auto ≡ on**：两者输出 md5 相同 `35F7616183D6F882BE113D4571503B54`（均走 fp16 自动档 3/10/60/65）；
- fp16 vs fp32 各自自动分档（3/10/60/65 vs 1/6/38/41）：波形 SNR **-4.14 dB** / corr **-0.299** ——
  差异主要来自**切段边界不同**（分档影响分段拼接相位），不是纯精度差异；
- 同分档纯精度对拍（均 3/10/60/65、同 seed 42）：**SNR 25.68 dB / corr 0.998649 / max_abs 0.2009**
  （fp16 md5 `35F76161…` vs fp32 md5 `ADAC9177…`；历史 task-13 同口径为 16.73 dB / 0.989383，差异来自
  输入/随机样本不同，两者都是「fp16 同时作用于 net_g/HuBERT/RMVPE 后经生成器放大」的口径）；
- **行为变化**：CUDA 上默认从 fp32 变 fp16（本机 RTX 5060 满足 sm>6.1）；旧行为可用 `--fp16 off`
  （CLI）或 GUI 三态选 off 复现；CPU 默认不变（恒 fp32）。

### 断点续训（P0-1，官方 ckpt 格式）

行为对齐官方 `train/train.py:246-258` + `train/utils.py::save_checkpoint`：

- 每 `save_every_epoch` 个 epoch（库默认 1；训练页/GUI 默认 5、官方范围 1..50）在 `checkpoint_dir` 写
  `G_<global_step>.pth` / `D_<global_step>.pth`（`global_step = epoch × steps_per_epoch`）；
  `if_latest=true` 时固定写 `G_2333333.pth` / `D_2333333.pth`（官方同款）。
- 文件内容是新旧通吃的官方 `torch.save` 结构
  `{'model': state_dict, 'iteration': epoch, 'optimizer': AdamW.state_dict(), 'learning_rate': 基础 lr}`
  （另有 Python 会忽略的 `cpp_meta`：kind/global_step/epochs 等）。`model` 是**训练态**权重
  （weight_g/weight_v 原始 schema，含训练后的 enc_q.*），Python `torch.load` +
  `官方 net_g.load_state_dict(strict=True)` + `torch.optim.AdamW.load_state_dict()` 均实测可用。
- `resume=Off`（默认）/ `Auto`（目录里有 G_*.pth 就续，官方默认语义）/ `On`（必须续，找不到报错）。
  续训恢复：net_g/net_d 权重、G/D 两个 AdamW 的 state+param_groups、epoch、global_step；
  lr 与官方等价：epoch e 的 lr = `learning_rate × lr_decay^(e-1)`（ExponentialLR，首 epoch 不 decay）。
- 中断语义：取消（`std::stop_token`）/进程退出发生在 batch 边界时不保存，下一次从**最近一个
  epoch 边界**的 ckpt 继续（与官方一致：official 只在 epoch 末存 ckpt）。
- 与官方的一处有意差异：C++ 每 epoch 以 `(seed, epoch)` 重置 RNG，使「中断续训」与「不中断训练」
  的随机序列（crops/shuffle/dec 噪声/判别器更新）一致、可复现；官方只在启动 seed 一次，官方续训
  与不中断训练并不逐位一致。GPU 卷积/atomic 的 run-to-run 噪声使最终模型仍有 ~3e-4 差异
  （`rvc_test_train_resume` 用「同配置重复跑」基线对比：续训差异≈基线噪声）。
- 默认行为不变：`checkpoint_dir` 为空且 `resume=Off` 时不写任何 G_/D_ ckpt（只写原有 savee
  `output_model`）；`save_every_weights=true` 时另存 `<output stem>_e<epoch>_s<global_step>.pth`。
- Python 校验脚本：`code/lib/rvc/test/inspect_train_checkpoint.py`（见文件头注释）；实测：
  G ckpt 560 张量 / optimizer 560 state / 663 params，D ckpt 165/165，四键齐全，AdamW round-trip
  max_abs=0，官方 net_g load_state_dict(strict=True) 通过。
- 已知差异：C++ 的优化器参数包含「net_g 里未使用的 enc_q 原始副本」+ 独立的 posterior 参数
  （663 项），与官方单模型 560 参数的顺序/布局不同，因此 ckpt 的 model 严格兼容 Python，但
  optimizer 的整数 param 序号只在 C++ 训练器内一一对应（Python 侧仅验证格式可 load，不做跨语言
  续训）；判别器用 MPD V2 固定结构，无 spectral-norm buffer。

### 训练侧 P1 对齐（P1-3/P1-4/P1-9）

- **判别器版本**：按底模 `version` 选择，v1 底模 → `MultiPeriodDiscriminator`（1×S+6×P，7 个子判别器），
  v2 → `MultiPeriodDiscriminatorV2`（1×S+8×P，9 个），与官方 `train/train.py:71-82,221` 一致；日志打印子判别器数量。
- **梯度裁剪**：默认 `grad_clip=0` = 不裁剪，只打印 `grad_norm_g/grad_norm_d`（对齐官方
  `commons.clip_grad_value_(params, None)` 只统计 norm 的行为）；`grad_clip>0` 恢复旧的 norm 裁剪开关。
- **底模布局**：`src/train/base_model.cpp` 支持官方 download 布局 `{'model': {...}, 'iteration', 'learning_rate'}`
  （`assets/pretrained_v1/v2/*.pth`，无 config、float16、含 enc_q）：从权重形状推断 18 项 config、version、
  采样率、if_f0、spec_channels，匹配 RVC 官方 5 种发布结构（v1/v2 × 32k/40k/48k），非标准结构明确报错；
  savee/webui 布局仍按 config 直接使用。单说话人训练（sid=0）不需要官方的 emb_g 扩行逻辑。
- **savee 导出**：对齐官方 `train/process_ckpt.py:31-69`——字段顺序
  `{weight, config, info, sr, f0, version}`、weight **剔除 enc_q** 且全部转 **float16**（单说话人无 speaker_info）。
  导出后 C++ `io::load_checkpoint` / 训练 `NetG::load` / 推理 `Synthesizer::load(+infer)` 均可用；
  Python `torch.load` 字段/dtype/config 与官方 process_ckpt 逐项一致（实测：field order/dtype/key set/config 全等，
  官方 net_g `load_state_dict(strict=False)` 仅缺 enc_q）。

### 训练性能（P1-8：AMP fp16 + GPU 数据缓存）

`TrainOptions` AMP/cache 相关字段（2026-11-25 更新：`amp_mode` 默认 **Auto** = 官方
`train/train.py:45-46::get_training_dtype` 的 GPU 规则；旧 `use_amp=true` 等价 On；
CLI `--amp` 强制开 / `--no-amp` 强制关；详见 rvc-train task-5 报告）：
- `amp_mode`/`use_amp`：CUDA 上按官方 `train.py` 语义启用 fp16 autocast + GradScaler；非 CUDA 自动回退 fp32 并打 warning。
- `amp_init_scale`（默认 65536.0F = 官方）：GradScaler 初始 loss scale，可调低让**极短训练**也能
  产生有效 step（如 512）；仅在 `use_amp` 时生效，内部 clamp 到 [1, 1e9]。
- `cache_data_on_device`：把数据集 hubert/spec/pitch/pitchf/f0/audio 一次性搬 device（官方
  `if_cache_data_in_gpu`），每 epoch 只 shuffle 索引、每 batch 从 device 切片（D2D）；
  `cache_data_max_mb`（默认 2048）为缓存预算，超出自动回退 CPU + warning。

实现（`src/train/trainer.cpp`）：
- LibTorch 2.15 C++ 前端**没有** `torch::amp::GradScaler`；autocast 底层可用
  `at::autocast::set_autocast_enabled(at::kCUDA, ...)`（TLS dispatch key），用 RAII `AutocastGuard`
  复刻官方分区（`train.py:456-527`）：G/D forward 在 autocast 内，mel L1/KL/discriminator/feature/
  adversarial loss 在 `autocast(enabled=False)` 的 fp32 区（`decoded.float()` 后再算 mel）。
- GradScaler 手写：与 Python 内部同款 ATen 向量化算子
  `_amp_foreach_non_finite_check_and_unscale_`（一次 CUDA kernel 完成 unscaled + 非有限检查，
  避免逐参数 `isfinite().item()` 同步；实测 663 参数逐项同步会让 4 步 AMP 从 ~2s 涨到 ~48s）；
  init_scale 取 `TrainOptions.amp_init_scale`（默认 65536）、growth_interval=2000、growth=2、
  backoff=0.5，D/G 共用一个 scaler、G 步后 `update()`；发现 inf/nan → 跳过该 `optimizer.step()`
  并 zero_grad（下界 scale=1）。
- 极短训练告警：连续跳过 generator step ≥5 且尚无有效 step 时打印 warning（提示可能全部被跳过，
  建议 ≥10-12 step 或调低 `amp_init_scale`）；整轮结束若 `generator_steps_applied==0` 再打印一次
  「模型未更新」warning。
- 与官方 GradScaler 的差异：① 只检查梯度是否有限（官方还检查参数）；② 无 `unscale_` 二次调用
  检查；③ 检查点不保存 scaler 状态（官方 ckpt 也不保存）；④ 跳过 step 时显式 zero_grad。

实测（RTX 5060 Laptop；48k v2 savee 底模，batch=2、36 帧、12 steps，warmup 后 2 轮取最小值）：

| 配置 | wall (12 steps) | cudaMalloc 池峰值 | step1 loss | amp_skips / applied steps |
|---|---|---|---|---|
| fp32 | 5.90–6.93s | 3525 MB | 77.6396–77.6402 | — |
| AMP | 6.74–7.18s | 2803 MB (-20%) | 78.8464（相对差 1.55%，<2%） | 7 / 5 |
| GPU cache | 6.70–8.44s | 3731 MB | 77.6396（与 fp32 逐位相同） | — |
| AMP + cache | 6.80–6.96s | 3010 MB | 78.8464（<2%） | 7 / 5 |
| AMP，`amp_init_scale=512`（4 steps 短训练） | 2.74s（4 steps） | 3090 MB | 77.7492 | **1 / 3** |

> wall 为两次独立全量回归各取「2 轮最小值」的区间；本机 GPU 小样本 + 后台负载会让单次读数
> 波动 ±20%（cache 两次分别为 6.70s / 8.44s），故**不宣称稳定加速**，只给显存与数值一致性的
> 确定结论。

- AMP 导出 savee 可被 `NetG::load` 重载（half/去 enc_q 规则不变）；AMP + 断点续训实测可续（run2
  `resumed_from_epoch=1`）。
- 结论/限制：本仓库训练段仅 36 帧 × batch2，GPU 远未饱和，autocast 的 cast/dispatch 开销基本抵消
  fp16 卷积收益 → **小样本下 AMP 不加速**（主要收益是显存 -20%）；官方 `fp16_run` 在更大 batch /
  更长训练下才有吞吐收益。GPU 数据缓存对「每 batch 数据量小」的单说话人数据集提升有限（~3%），
  数据量更大或 H2D 更慢时更明显；缓存本身不改数学路径（step1 loss 逐位相同）。
- **短训练语义**：默认 init_scale=65536 时 RVC GAN 前几步梯度在 fp16 下溢出，12 step 中约 7 步被
  GradScaler 跳过（applied=5）；<~8 step 的短训练可能 **一次都不更新**。task-30 起：连续跳过 ≥5 时
  告警；需要短训练也更新时把 `amp_init_scale` 调低（实测 512 + 4 step → 跳过 1 / 应用 3，2.74s）。
  `rvc_test_train_smoke` 的 AMP 用例断言 `generator_steps_applied>0`（12 step 默认用例 +
  4 step / init_scale=512 用例），并校验默认配置下出现短训练告警日志。应用层已暴露该参数：训练页「AMP 初始缩放」
  滑条（256–1048576，默认 65536；AMP 强制关时置灰）；CLI 为 `rvc_cli train-model --amp-init-scale <N>`。
- 默认全关（放弃旧行为之外的新默认），不改变 fp32 数值路径；回归见仓库测试（`rvc_test_train_smoke`
  的 P1-8 段在 CUDA 上跑上述基准，CPU 构建跳过）。

已知限制：训练器按官方 ExponentialLR 做 lr_decay；训练 mel 口径按官方 configs 对齐
（32k：n_fft/win=1024、hop=320、n_mels=80；40k：2048/400/125；48k：2048/480/128；
center=False + reflect pad (n_fft-hop)/2、sqrt(re²+im²+2e-7)、ln(clamp(·,2e-6))，官方 hann 窗的
float32 量化噪声见 test_train_features 的 exact/f32 双参考）；训练段长按官方 train.segment_size 表
（32k/40k=12800、48k v1=11520、v2=17280）；训练器支持可选高频蒸馏（冻结底模 teacher，`lambda_hf`）；
训练采样率跟随底模（32k/48k 已实测；40k 无 f0/v2 训练底模）；32k 时 KL 线性谱 n_fft 跟随 enc_q
（513 bins→1024）；KL 需要带 enc_q 的训练底模；数据集切段可选官方 Slicer2 模式（official_slicer=true，
默认在 voc 训练页开启）或旧能量启发式；判别器不落盘；训练质量仍取决于数据量与 epochs。
## 多说话人训练（2026-11-24 实现；2026-11-25 按官方 81eed5e 口径修正）

官方参考仓库 commit `81eed5e` 本身就是「更新多说话人训练 webui，提供 cli 命令」提交：`webui.py:1169-1273`/`1214-1242`
组装带 `speaker_name`/`repeat` 的 6 字段 filelist，`:1291-1296` 多说话人 config 固定 `spk_embed_dim=110` 并写 `speaker_info`；
`train/train.py:428-441` 把逐样本 sid 传入 net_g；`train/train_index.py:105-249` 按说话人建索引；`docs/cn/cli.md:23-38/133-145`
有官方多说话人流程。C++ 已实现该功能，Wave1 起默认口径与官方一致（旧文档「官方训练侧不存在」的结论不实，见台账 §3.15/§3.43）。

### 数据目录约定（官方 multispeaker_manifest 规则）

```
<训练集根目录>/
  爱莉希雅_0_1/   # <名称>_<ID>_<重复次数>：ID 0~109，repeat>=1，同 ID 名称一致，目录需有音频
      a.wav
  另一位_2_2/
      b.wav
```

- 扫描/校验（官方 `build_manifest_from_root`）：子文件夹名 `^(.+)_(\d+)_(\d+)$`、ID 0~109、repeat>=1、
  名称非空且不含 `|`/换行、同 ID 名称一致、至少一个受支持音频（wav/flac/mp3/m4a/ogg/opus/aac/wma/mp4/mkv）；
  任一无效 → 报错并列出无效目录名。
- 清单 `multispeaker_manifest.json`（写进数据集目录，字段与官方同名）：`version/source/root/speakers/entries`，
  entry = `{path, speaker_name, speaker_id, repeat, output_key}`，`output_key` 与官方一致
  `ms%04d_s%03d_<sha1(path)前10位>`（内部实现 SHA-1，无 OpenSSL 依赖）。
- **repeat 语义**：该说话人音频的采样过采样倍数（构建数据集时每个 entry 处理 repeat 次）。官方同义：
  `webui.py:1213,1240-1242` 把同一行 `opt.extend([line] * repeat)` 重复写进 filelist，`docs/cn/cli.md:62` 明文
  「重复次数只在最终 filelist.txt 中重复训练记录」；C++ 写官方布局时同样「产物一份 + filelist 行重复」。

### 训练行为

- 数据集：`DatasetOptions.speaker_root` 非空 → 多说话人模式（忽略 `wavs`）；manifest 写
  `multispeaker=true`、`speakers[{id,name}]`，每条样本带 `speaker_id`；`load_sample_speakers()` 可单独取 id 列表。
- **emb_g 官方口径（Wave1）**：`TrainOptions.n_spk` 默认 **0=Auto**——数据集声明多说话人 → 官方常量
  `kOfficialSpkEmbedDim=110` 行（`config[-3]=110`），单说话人 → 保持底模 emb_g 行数（与旧行为逐位一致）；
  显式 `n_spk>0` 走旧 `max(speaker_id)+1`（允许 ID 不连续，缺失行保留初始化值，可复现旧产物）。
  行数调整时**保留旧行、新行用原最后一行初始化**（确定性、可复现），缩容保留前 n 行；
  **必须在创建优化器之前完成**（AdamW 状态按参数顺序恢复）；续训旧 ckpt 按 ckpt 行数恢复后按本次目标行数 resize。
- 每个 batch 按样本 `speaker_id` 构造 `sid` 张量（单说话人全 0，旧行为逐位不变）；
  训练日志打印样本分布、空说话人告警、`[audit] emb_g 行数决策`。
- 导出 savee：`config[-3] = n_spk`（Auto 多说话人=110）、顶层写 `speaker_info=[{id,name}…]`（官方 process_ckpt.savee 字段），
  weight 仍剔除 enc_q + float16；Python `torch.load` / 官方 `infer/vc/modules.normalized_speaker_info` 可直接读。
- 逐说话人 faiss 索引（官方 `train_index.py`）：
  - 单说话人数据集 → 1 个索引，文件名无 `_spkid` 后缀（旧行为）；
  - 多说话人 → 每个非空说话人一个 added/trained 索引，文件名追加 `_spkid<id>`；
    复用/跳过匹配同样是「同 experiment + version + spkid」；
    多说话人时不写 `<模型名>.index` 兼容别名（避免歧义）。注意：官方 `train_index.py` 本身只写 added/trained，
    没有 legacy 别名逻辑（旧文档引用的「target_speaker_id=None 分支」是推理侧匹配语义，不是索引生成分支，已勘误）。

### 入口

- voc 训练页：「训练集类型」下拉（0 自动 / 1 单说话人目录 / 2 多说话人根）+「多说话人训练集根目录」+「选择目录」按钮；
  选中后 `rvc_train_media` 指向该目录，runner 按类型自动识别（单文件素材路径行为不变）。
- 自动化钩子（仅测试）：`VOC_TRAIN_AUTORUN=1` + `VOC_TRAIN_MEDIA=<根目录>` + `VOC_TRAIN_DATASET=<数据集目录>` +
  `VOC_TRAIN_OUTPUT=<模型目录>`；Wave1 另加 `VOC_TRAIN_SAVE_EVERY/AMP_MODE/AMP_INIT_SCALE/DATASET_MODE`。
  注意这些 env 覆盖会被应用在退出时持久化到 settings.ini（仅用于自动化，正常使用请改 GUI 设置）。

### 验证

- `rvc_test_train_multispeaker`（**38 PASS / 0 FAIL**，CPU，2026-11-24 实测；Wave1 断言已同步 Auto=110/显式覆盖
  但未重建）：扫描（2 说话人 0=Alice/2=Bob）、数据集 speaker_id 分布、训练 savee、推理 sid 差异化；
  其中 emb_g/config[-3] 的数值为当时旧口径（`(3,256)`/`config[-3]=3`），当前默认 Auto 为 110 行。
- `rvc_test_train_dataset`（**72 PASS / 0 FAIL**，2026-11-25 构建）新增 `multispeaker_official_filelist`/`multispeaker_train_auto`/
  `multispeaker_emb_g_official`/`multispeaker_config_dim_official`/`multispeaker_speaker_info`：验证官方 6 字段 filelist、
  Auto=110 行、config[-3]=110、speaker_info 2 项（同一库代码，替代未重建的 multispeaker 测试断言）。
- GUI AUTORUN 实测（2026-11-24，CPU，2 说话人 repeat=3、4 段、1 epoch，7 s）：旧口径 `emb_g 3 行` → `added_..._spkid0/2.index`；
  Python `torch.load` 校验 `PY_VERIFY_OK`。Wave1 后默认产物为 emb_g=110 行（可用显式 n_spk 复现旧值）。
- 单说话人回归：`rvc_test_train_dataset/train_smoke/train_resume` 等全部旧测试不变（见验证状态节）。

## 在 voc 界面里使用（左侧「变声」页）

1. 选择输入音频（WAV/FLAC/MP3/M4A/AAC/WMA…；页面已放开非 WAV，MF 解码）；
2. 选择 RVC 包根目录（含 `assets/hubert_base`、`assets/rmvpe`）与 `.pth` 模型（可选 `.index`）；
3. 设置音高 / **f0 提取方法（rmvpe / pm / fcpe）** / 索引率 / 清辅音保护 / RMS 混合 / 说话人 ID / 输出重采样 / 设备 / 输出格式，点「开始转换」；
4. 结果写入 `out/output_audio/<输入名>_rvc.wav`，并进入「生成记录」。

- 引擎按（根目录 + 模型 + 实际索引 + 设备 + 精度 + CUDA 卡号）缓存模型：换音频不重新加载；
- **索引可留空**（2026-11-25 起）：未选 `.index` 时按官方 `get_index_path_from_model` 规则自动匹配
  `<RVC包>/assets/indices`、`<RVC包>/logs`、模型同目录里的 `added_*` 索引；**找不到时打 `[warn]` 并
  不使用索引继续推理**（官方 WebUI webui.py:249-254 语义；把「索引率」调 0 可显式关闭检索）；
  仅显式填写的索引路径不存在时报错；
- **fp16 默认 auto**（2026-11-25 起）：按官方 `configs/config.py:21-44` 的 GPU 规则判定（详见下文
  「推理精度 auto」）；页面选 CUDA 时新卡默认 fp16、Pascal SM6.1/GTX16 系 fp32，CPU 恒 fp32；
- 设备选择不变：页面可选 CPU / CUDA；CUDA 真正不可用（无 CUDA 链接/驱动）时 runner 分配探测失败
  自动回退 CPU fp32 并写日志；
- 冒烟钩子：`VOC_RVC_AUTORUN=1` + `VOC_RVC_INPUT=<wav>`（参数取自 `out/gui/settings.ini`）。

## 用法（rvc_cli）

```powershell
out\bin\rvc_cli.exe convert `
  --model  <RVC包>\assets\weights\xxx.pth `
  --hubert-dir <RVC包>\assets\hubert_base `
  --rmvpe <RVC包>\assets\rmvpe\rmvpe.pt `
  --input  in.wav --output out.wav `
  --pitch 0 --protect 0.33 --device cuda

# 索引：--index 可省略（官方规则自动匹配 added_*；index-rate 默认 0.75 = 官方默认）
out\bin\rvc_cli.exe convert ... --index added_xxx.index --index-rate 0.75   # 显式索引
out\bin\rvc_cli.exe convert ...                                            # 自动匹配（省略 --index）
out\bin\rvc_cli.exe convert ... --index-root D:\indices                     # 指定自动匹配搜索根
out\bin\rvc_cli.exe convert ... --index-rate 0                               # 关闭检索（等同官方 --index-rate 0）
#   显式 --index 指向 trained_*.index 时自动换成同目录 added_*.index（官方 resolve_index 语义）

# 多说话人：列出 speaker_info / 校验 sid（声明了 speaker_info 时只接受声明集合）
out\bin\rvc_cli.exe convert --model xxx.pth --list-speakers
out\bin\rvc_cli.exe convert ... --sid 5

# f0 方法：rmvpe（默认）/ pm（Praat AC）/ fcpe（torchfcpe 导出图，需 assets/fcpe/fcpe.pt）
out\bin\rvc_cli.exe convert ... --f0-method pm

# 精度三态（官方 GPU 规则 auto 默认；--half 是 on 的旧别名）：
#   auto = 显存+0.4>=4GiB 且 sm>6.1 → fp16；sm==6.1 / GTX16 系 → fp32；CPU 恒 fp32
out\bin\rvc_cli.exe convert ... --device cuda --fp16 auto --seed 1234
out\bin\rvc_cli.exe convert ... --device cuda --fp16 off                 # 强制 fp32
out\bin\rvc_cli.exe convert ... --device cuda --fp16 on --seed 1234      # 强制 fp16（CPU 上 exit 2）
out\bin\rvc_cli.exe convert ... --device cuda --fp16 on --x-pad 3 --x-query 10 --x-center 60 --x-max 65
#   --seed 固定 RNG；--x-* 显式切段分档（让 fp16/fp32 用同一分块，只比较精度差异）

# 各子命令帮助（官方 argparse 语义：打印并 exit 0）
out\bin\rvc_cli.exe convert --help
out\bin\rvc_cli.exe merge --help
out\bin\rvc_cli.exe extract-small --help
out\bin\rvc_cli.exe show-info --help
out\bin\rvc_cli.exe change-info --help
out\bin\rvc_cli.exe separate --help

# 输出格式：--format wav|flac|mp3|m4a；WAV 位深 16/24/32f（默认 wav 16-bit，旧行为不变）
out\bin\rvc_cli.exe convert ... --format wav --wav-bits 24 --output out.wav
out\bin\rvc_cli.exe convert ... --format flac --output out.flac
out\bin\rvc_cli.exe convert ... --format mp3 --bitrate 192 --output out.mp3
out\bin\rvc_cli.exe convert ... --format m4a --out-dir out_dir      # 目录批处理同理
out\bin\rvc_cli.exe --probe-formats                                  # 探测系统 MF 编码器

# 模型工具（官方 WebUI「模型融合 / 提取小模型」的 C++ 等价）
out\bin\rvc_cli.exe merge --model-a a.pth --model-b b.pth --out merged.pth --alpha 0.5 --info "merged"
out\bin\rvc_cli.exe extract-small --model G_2333333.pth --out small.pth --sr 48k --version v2 --f0 1

# 自检 / 查看 .pth 结构
out\bin\rvc_cli.exe
out\bin\rvc_cli.exe --probe model.pth
```

`--device cuda` 下精度三态：默认 `--fp16 auto` 按官方 GPU 规则判定（本机新卡→fp16）；`--fp16 off` 强制 fp32，`--fp16 on` / `--half`（旧别名）三者都切 CUDA fp16（官方同款范围）。
实时 worker 在 CUDA 上默认 **fp16 + CUDA Graph**（原生 torch half，无自定义量化），可用
`RVC_WORKER_DISABLE_FP16=1` / `RVC_WORKER_DISABLE_CUDA_GRAPH=1` 关闭。

### 目录批处理（`--input` 目录 / `--recursive` / `--overwrite`）

```powershell
# 目录批量：输出 <out>\<stem>_rvc.wav（模型只加载一次）
out\bin\rvc_cli.exe convert --model M.pth --hubert-dir D --rmvpe R.pt `
  --input in_dir --out-dir out_dir --seed 42

# 递归子目录：输出保留相对子目录结构（out_dir\sub\x_rvc.wav）
out\bin\rvc_cli.exe convert ... --input in_dir --out-dir out_dir --recursive --seed 42

# 已存在输出：默认跳过并计数；--overwrite 覆盖重算
out\bin\rvc_cli.exe convert ... --input in_dir --out-dir out_dir --overwrite
```

语义（对齐官方 `infer/cli.py::collect_jobs`，差异见后）：

- `--input` **单文件**：`--output <file.wav>` 原样写出；`--output` 是已存在目录或给 `--out-dir <dir>` 时 →
  `<dir>/<stem>_rvc.wav`。
- `--input` **目录**：`--out-dir` 或 `--output` 作为输出目录（自动创建）；只收
  `wav/wave/flac/mp3/m4a/aac/wma/mp4`，其余文件忽略；按路径排序处理。
- 命名：`<stem>_rvc.wav`；同一目录下同 stem 不同扩展名（如 `a.wav`+`a.flac`）用
  `<stem>_<ext>_rvc.wav` 避免互相覆盖。
- `--recursive`：递归扫描并保留相对子目录结构；只对目录形式 `--input` 有效（否则 exit 2）。
- **失败不中断整批**：逐文件错误写 stderr，末尾汇总「成功 / 跳过 / 失败」并列出失败文件；
  **全部成功 exit 0，有失败 exit 1**（跳过不算失败）。
- 批处理时**每个文件前重置 `--seed`**，因此同一文件的批量结果与单独跑逐字节一致。
- `--list-speakers` 行为不变。

与官方 `infer/cli.py` 的差异：① 官方遇到已存在输出直接报错退出，本实现默认**跳过并计数**
（`--overwrite` 覆盖）；② 输出命名默认 `<stem>_rvc.wav`（与 voc 变声页一致），`--format` 指定时
为 `<stem>_rvc.<ext>`；③ 输出格式已对齐（见下节「输出格式」：wav 16/24/32f + MF flac/mp3/m4a，
默认仍为 wav 16-bit，旧行为不变）。

验证（task-28，2026-11-23，混合格式素材 `out/tmp/rvc_batch`）：批量与逐个单文件输出 **md5 全部相同**
（wav/flac/mp3 + 同 stem 冲突，5/5）；递归输出 `sub1/`、`sub2/deep/` 结构正确；默认跳过 5 个已存在
输出，`--overwrite` 成功重算 5 个；损坏 mp3 失败 1 但不中断其余 5 个、汇总后 exit 1；空目录 /
`--recursive` 配单文件 / 缺输出参数 → exit 2 且错误可读。
## 模型工具（官方 process_ckpt 对齐）

```powershell
rvc_cli show-info --model model.pth
rvc_cli change-info --model model.pth --out model_with_info.pth --info "新的模型说明"
```

`show-info` 显示模型说明、采样率、音高引导和版本。 `change-info` 保留权重和其他字段，默认拒绝覆盖已存在的文件。
桌面应用「变声 → 模型工具」也提供这两个操作，输入取模型 A。

官方 WebUI 的「模型融合 / 提取小模型」对应 `train/process_ckpt.py::merge / extract_small_model`，
C++ 侧由 `include/rvc/io/model_tools.hpp` + `src/io/model_tools.cpp` 实现，`rvc_cli` 提供两个子命令：

### merge --model-a A --model-b B --out C [--alpha 0.5] [--info text] [--sr 48k] [--f0 0|1] [--version v1|v2] [--force]

- 官方语义：两个 savee 检查点，**剔除 enc_q 后**按 `alpha × A + (1-alpha) × B` 逐张量 float32 插值，
  结果统一转 **float16**；`emb_g.weight` 行数不同时取两者前 `min(rows)` 行插值（官方同）；
- 结构必须一致（key 集合相同，否则报错并列出差异示例）；A 必须为 savee（含 `config`，官方同样要求
  `ckpt1["config"]`）；输出 `config` 取 A；`sr/f0/version` 默认取 A 的 metadata/结构推断，显式给出时
  校验与结构一致（不一致报错，避免产出不可加载模型）；`info` 原样写入；
- `speaker_info`：A/B 都存在且 normalize（官方语义：id∈[0,109]、名字非空、去重、按 id 升序）后
  完全相等且非空时保留（官方同）；
- alpha 范围 [0,1]；`--out` 已存在需 `--force`。

### extract-small --model X --out Y [--sr 48k|40k|32k] [--f0 0|1] [--version v1|v2] [--info text] [--no-half] [--force]

- 输入可以是 savee（`weight`+`config`）或官方训练检查点（`{"model": ...}`）；
- 剔除 `enc_q*`、权重转 **float16**（`--no-half` 仅调试用）；
- `config` 按官方 `process_ckpt.extract_small_model` 的**硬编码表**重写（48k/40k/32k × v1/v2；
  40k 与官方一致不区分版本、kernels 为 4 项 `[16,16,4,4]`）；
- `sr/version/f0` 默认从权重推断（`enc_p.emb_phone` 输入通道 256/768 → v1/v2；`dec.ups.N`/
  `dec.noise_convs.N` kernel 组合匹配官方 5 种结构 → 32k/40k/48k；`dec.m_source` 存在性 → f0），
  显式给出时校验一致；`info` 默认官方中文文案「从训练检查点提取的模型」；
- `speaker_info`：读取输入同目录 `config.json` 的 `speaker_info`（官方行为），normalize 后非空才写入。

验证（`out/ref/ckpt_tools/verify_model_tools.py`，实际调用官方 `process_ckpt.merge /
extract_small_model` 到临时目录后与 C++ 产物逐字段对比）：**49 项检查全部 PASS**。

- merge（alpha=0.5 与带 speaker_info 用例）：顶层键/weight 键集合/dtype（全 float16）全等；**逐张量
  `torch.equal` 全等（max_abs=0）**；config/sr/f0/version/info/speaker_info 全等；alpha=1 / alpha=0
  分别与 A/B 去掉 enc_q 后的 half 权重逐张量相同（457 张量 exact）；
- extract-small（**训练检查点输入** + savee 输入两例）：键集合/dtype/enc_q 剔除/config/sr/f0/version/info
  与官方全等，权重逐张量相同；
- 官方 `infer.module.models` net_g `load_state_dict(strict=False)`：unexpected=0、missing 仅 `enc_q*`
  （官方推理同样用 strict=False）；C++ `Synthesizer::load` + `rvc_cli convert`（=== 变声页加载路径）
  对 extracted / merged 产物均成功产出 7.98s@48k wav（CUDA fp32，RTF≈0.16-0.19）。

限制/注意：

- 输出字段顺序固定为 savee 规范 `weight, config, info, sr, f0, version[, speaker_info]`（官方
  merge/extract 的 dict 插入顺序略有差异，`torch.load` 语义相同）；
- **`sr` 字段类型**：官方 merge/extract 把 UI 采样率字符串（"48k"/"40k"/"32k"）原样写进 `sr`，
  而官方 savee/trainer 写 int；C++ 为「逐字段一致」在 merge/extract 产物中也写字符串
  （`WritableCheckpoint::sr_override`），savee/trainer 仍写 int；两者加载都只看 config[17]；
- merge 要求 A 为 savee（官方同样要求 `ckpt1["config"]`）；多说话人 `emb_g` 行数不一致的融合结果
  可能无法直接加载（官方同样如此，建议只用同结构模型融合）；
- C++ extract-small 额外支持 **savee 输入**（官方 extract_small_model 只接受训练检查点，savee 会因把
  `weight` dict 当张量而报错）；相同权重集下与官方结果一致（验证脚本用 `{"model": savee["weight"]}`
  包装成训练检查点后对拍）。

## 音源分离（`separate`，PyMSS 原生实现）

对齐官方 `tools/pymss` 的 5 个预设与自定义 Roformer（详见台账 §3.41/§3.42）：

```powershell
# 预设（five: dereverb-less-aggressive-18.8050 / dereverb-anvuew-19.1729 /
#        vocals-bs-roformer-368 / vocals-bs-roformer-317 / karaoke-mel-roformer-10.1956）
out\bin\rvc_cli.exe separate --input <音频或目录> --out-dir <目录> --preset <预设> --models-dir <权重目录>

# 自定义 Roformer（ckpt + 同名/显式 yaml）
out\bin\rvc_cli.exe separate --input in.wav --out-dir out --model <模型.ckpt> --config <配置.yaml>

# 独立 PyMSS 模型目录与音轨集成
out\bin\rvc_cli.exe pymss list --category dereverb --json
out\bin\rvc_cli.exe pymss download UVR-DeNoise-Lite --source modelscope --model-dir <权重目录>
out\bin\rvc_cli.exe pymss info model_bs_roformer_ep_368_sdr_12.9628 --model-dir <权重目录>
out\bin\rvc_cli.exe pymss infer model_bs_roformer_ep_368_sdr_12.9628 -i in.wav -o out --model-dir <权重目录>
out\bin\rvc_cli.exe pymss ensemble track1.wav track2.wav -o mix.wav -a avg_fft -w 1 3
out\bin\rvc_cli.exe pymss workflow init -o workflow.yaml
out\bin\rvc_cli.exe pymss workflow validate -c workflow.yaml --model-dir <权重目录>
out\bin\rvc_cli.exe pymss workflow run -c workflow.yaml -i in.wav -o results --model-dir <权重目录>
out\bin\rvc_cli.exe pymss serve --model-dir <权重目录> --device cuda --webui --port 8000
```

- 选项：`--device cpu|cuda[:N]`、`--overlap-size`/`--batch-size`（沿用 PyMSS 样本级重叠与分段尾部加权）、
  `--format wav|flac|mp3|m4a`、独立音轨目录；输出命名取预设音轨名（官方同款）。
- 发行包从可执行文件旁的 `pymss/model_catalog.json` 读取 319 项预设。`--catalog` 可指定目录文件。`infer` 支持 BS-Roformer、Mel-Band Roformer、VR、Demucs、SCNet、HTDemucs、Bandit v1/v2、Apollo 和 TasNet。Apollo 会优先读取同名的 `.pymss_state_dict.pt`，也可直接读取原始训练权重。
- 发行包 319 项目录中 255 份可执行权重已在本机 CPU、CUDA 各完成 619 条音轨的逐权重对拍（全部 ≥60 dB，最低 69.76 dB）；其余 64 项为旧 Demucs/TasNet 与 VR 预设，按各自入口完成逐轨对照。合并模型（逐层旋转表不同）按源项目共享参数的加载语义归一。复现记录见 [逐权重验收](../../../out/reports/native_software/results.md)。
- 从源码构建 PyMSS 的 CPU/CUDA 发行运行时，设置 `RVC_PYMSS_LIBTORCH` 为 LibTorch 2.7.1/cu128 SDK 根目录，`RVC_PYMSS_NOTICES` 指向其许可证目录。`RVC_PYMSS_YAML_ROOT` 指向以 `/MD` 编译的静态 yaml-cpp 0.8 SDK（本机为 `C:\Cpp_Libs\md\Release\yaml-cpp`，默认值已写在 `lib/rvc/CMakeLists.txt`），供旧 Demucs YAML 组合模型使用；主库 `rvc` 用的 `/MT` yaml-cpp 另由 `RVC_YAML_ROOT` 指向 Paddle 自带 SDK。安装 `RvcRuntime` 组件会一同安装原生工作进程、目录和依赖库。需要复现固定 cuDNN 算法的波形对照时，设置 `RVC_PYMSS_CUDNN_BENCHMARK=0`。默认值沿用源版的 cuDNN 自动测速。
- `ensemble` 提供四种波形算法和四种频域算法。YAML 工作流可引用前一步的音轨。两族 Roformer 均可启用 TTA。缓存可用 `PYMSS_MODEL_DIR` 指定。
- 打开 `http://127.0.0.1:8000/ui/` 可选择模型、上传 WAV 并下载音轨 ZIP。程序调用可向 `/v1/models/load` 提交模型名称，再向 `/v1/audio/separations` 提交 JSON 或原始 PCM。使用载入模型的采样率，JSON 可返回浮点 PCM，ZIP 支持 PCM、WAV 和 FLAC。`--api-key` 可启用 Bearer 验证。
- `pymss infer` 可用 `--save-as-folder` 按输入分目录，`--wav-bit-depth PCM_24` 和 `--flac-bit-depth PCM_16` 控制位深。`--param batch_size=2` 和 `--param overlap_size=176400` 控制原生 Roformer 的分块推理。
- RVC 离线 CUDA 默认使用 eager。设置 `RVC_OFFLINE_CUDA_GRAPH=1` 后，同形状的合成块可回放已捕获的图。
- AMD 离线转换可在 CLI 或 HTTP 指定 `dml:1` 等实际 DXGI 适配器，模型需要与权重匹配的 ONNX。HTTP 的 `onnx_dir` 可指定图目录，`/info` 返回实际执行后端。
- 数据准备的 `--feature-devices` 和 `--pitch-devices` 分别控制特征设备和单独的 RMVPE 设备。支持 `0-0-1` 或 `cuda:0,dml:1`，按样本序号分片。HTTP 对应 `feature_devices` 与 `pitch_devices`，单卡也可只传 `feature_device`。
- 桌面端「变声 → 音源分离」复用同一 C++ 流程（五预设 + 自定义 Roformer、CPU/CUDA、四格式、双音轨目录、
  后台进度与窗口边界取消；FLAC 输出 PCM24）。

## 输出格式（--format：WAV 16/24/32f + MF FLAC/MP3/M4A，task-33）

对齐官方 `infer/cli.py --format wav/flac/mp3/m4a`；**默认仍是 wav 16-bit（旧行为不变）**。

```powershell
out\bin\rvc_cli.exe convert ... --format wav --wav-bits 16|24|32f --output x.wav
out\bin\rvc_cli.exe convert ... --format flac --output x.flac
out\bin\rvc_cli.exe convert ... --format mp3  --bitrate 192 --output x.mp3
out\bin\rvc_cli.exe convert ... --format m4a --output x.m4a
out\bin\rvc_cli.exe --probe-formats        # 探测本机 Media Foundation 编码器
```

格式解析顺序（对齐官方）：`--format` 显式指定 > 输出扩展名（.wav/.flac/.mp3/.m4a）> 默认 wav；
批处理输出命名 `<stem>_rvc.<格式扩展名>`（--format 缺省时仍为 `_rvc.wav`）。`--wav-bits` 只对
WAV 生效（与其它格式同用会 exit 2）；`--bitrate` 仅 mp3/m4a（32-512 kbps，默认 192）。

### WAV 位深（纯 C++，不依赖 MF）

| `--wav-bits` | 编码 | 量化口径 | 实测（7.98s @48k 单声道） |
|---|---|---|---|
| 16（默认） | PCM 16-bit | 与旧 `core::save_wav_pcm16` **逐位一致**（peak/0.99 缩放 + 向零截断） | 766,124 B；PyAV pcm_s16le / soundfile PCM_16 |
| 24 | PCM 24-bit | 同口径 ×2^23 | 1,149,164 B；pcm_s24le / PCM_24；与 16 最大差 3.04e-05（<1 LSB16） |
| 32f | IEEE float32 | **原始 float32（不缩放）** | 1,532,204 B；pcm_f32le / FLOAT；与 16 最大差 <0.001 |

### Media Foundation 编码器探测结论（Windows 11 本机）

- `MFTEnumEx`（MFT_CATEGORY_AUDIO_ENCODER，按输出 subtype 过滤）：**MP3 编码器 MFT 1 个、
  AAC 编码器 MFT 1 个、FLAC 编码器 MFT 1 个**（WMA 1 个；PCM/float 0 个——编码器目标是压缩格式）。
- 运行时试写（`rvc_cli --probe-formats`，0.05s 静音）：**flac / mp3 / m4a 全部可用**（本机各写出
  121 / 1920 / 1745 字节）。
- 不同 Windows 版本/精简版（Windows N 需 Media Feature Pack）编码器可用性可能不同；探测失败时
  `--probe-formats` 会打印每个格式的 HRESULT 与替代方案。

### 实现与验证（PyAV 1.x / soundfile 解码）

| 格式 | 实现 | 大小 | PyAV codec / 采样率 / 声道 / 时长 | 与 WAV16 的一致性 |
|---|---|---|---|---|
| wav16 | 纯 C++ | 766,124 B | pcm_s16le / 48k / 1 / 7.980s | 基准 |
| wav24 | 纯 C++ | 1,149,164 B | pcm_s24le / 48k / 1 / 7.980s | 最大差 3.04e-05（<1 LSB16） |
| wav32f | 纯 C++ | 1,532,204 B | pcm_f32le / 48k / 1 / 7.980s | 最大差 <0.001（16-bit 含 0.99 峰值缩放） |
| flac | MF SinkWriter（FLAC encoder） | 403,631 B | flac / 48k / 1 / 7.980s | **与 WAV16 逐样本相同（max_abs=0）**，SNR 84.7 dB |
| mp3 | **直接驱动 MP3 编码器 MFT** | 318,720 B | mp3float / 48k / **2** / 7.968s | SNR 27.8 dB（对齐延迟 **1201 samples**） |
| m4a | MF SinkWriter（AAC encoder + MP4） | 194,246 B | aac / 48k / 1 / 8.000s | SNR 32.5 dB（含 ~20ms AAC padding） |

- **FLAC**：编码输入为 PCM16（与 WAV16 同一量化器），无损 ⇒ 解码与 WAV16 逐样本一致；
- **M4A**：AAC 编码器 + MP4 SinkWriter；部分系统只认 `.mp4` 扩展名，失败时自动写临时 `.mp4` 再改名
  `.m4a`；payload type / profile 按系统支持自动回退（ADTS 1 / raw 0）；
- **MP3**：本机 MP3 容器 SinkWriter **拒绝 PCM16 输入**（`SetInputMediaType` = 0xC00D36B4
  `MF_E_INVALIDMEDIATYPE`，多组 media type 变体均失败）；但 MP3 编码器 MFT 存在，MP3 文件本身就是
  MPEG-1/2 Layer III 帧序列（无容器），因此改为 `MFTEnumEx` 枚举编码器 → `IMFTransform` 直接喂
  PCM16、接 MP3 帧顺序写文件；编码器类型用 `GetOutputAvailableType / GetInputAvailableType` 原生
  协商（系统 MP3 编码器只接受 2 声道输出 ⇒ **输出为双声道（单声道复制）**，并带约 1201 样本编码器
  delay，未裁剪）。
- 批处理：`--format mp3 --out-dir <dir>` 两个输入 → `sample_a_rvc.mp3` / `sample_b_rvc.mp3`，均
  7.968s@48k 可解码；单文件与批处理使用同一写出路径。

### 限制

- FLAC/MP3/M4A 依赖 Windows Media Foundation 编码器（mfplat/mfreadwrite 动态加载，**零新增链接
  依赖**）；非 Windows 或系统无对应编码器时返回可读错误并建议 `--format wav` + ffmpeg/PyAV 转码；
- MP3 优先保持输入声道数。本机已验证单声道，如系统编码器仅支持双声道则复制单声道输入。MP3 有编码器 delay；M4A 有 AAC padding；FLAC 为 16-bit 无损
  （不保留 24-bit）；
- WAV 24/32f 与 16-bit 使用同一 0.99 峰值缩放口径（32f 例外：写未缩放原始 float）；
- 应用层（变声页 GUI）已暴露格式选择（下拉：WAV 16/24/32f、FLAC、MP3、M4A；另提供 MP3/M4A 码率滑条），默认仍 WAV 16-bit；`--probe-formats` 可诊断本机能力。

### 推理输入重采样（审计 #18，2026-12-03）

离线变声的桌面、CLI 和 HTTP 入口使用原生 C++ 的 16 kHz 多相 Kaiser 滤波器。采样相位、首尾镜像和刷新长度按源项目的 FFmpeg 解码行为处理。训练预处理和输出采样率转换仍使用各自原有路径。

真实语音从 32、44.1 和 48 kHz 转换后，每组都与参考得到相同的 112800 个采样点，最大绝对误差 1.1921e-7，最低信噪比 143.73 dB。另外 72 个输入覆盖 8 至 384 kHz、非标准采样率、极短音频和尾部刷新。回归要求长度一致、最大绝对误差不超过 2e-6，有信号的用例信噪比至少 110 dB。[语音](../../../out/reports/native_demucs_v5/resample_speech.log) · [边界](../../../out/reports/native_demucs_v5/resample_edges.log)

重新生成语音参考并运行原生测试：

```powershell
out/pyexport/.venv/Scripts/python.exe code/lib/rvc/test/dump_resample_reference.py `
    --source out/tmp/rvc_decode_refs/speech44k.wav --out out/tmp/w1_rvc_infer/resample_refs --rates 44100,48000,32000
$env:RVC_RESAMPLE_REF_DIR = "out/tmp/w1_rvc_infer/resample_refs"; out/bin/rvc_test_norm_pcm16.exe
```

未设置 `RVC_RESAMPLE_REF_DIR` 时该段 SKIP，不影响原有 14 项量化/归一化回归。

### CLI 帮助与默认值（2026-11-25，task-4）

- `convert / merge / extract-small / show-info / change-info --help` 打印子命令帮助并 **exit 0**
  （官方 argparse 语义；审计 A3「convert --help → 未知参数 exit 1」已修复）；separate 原有帮助。
- 顶层帮助修正过期表述（原「输出恒为 16-bit PCM WAV」；已支持 `--format`/`--wav-bits`）、补
  separate 子命令，并列出 convert 的官方默认值：`--index-rate 0.75`、`--index` 可省略（自动匹配）、
  `--fp16 auto|on|off`（auto = 官方 GPU 规则）、`--half`（旧别名）、`--index-root`、`--seed`
  （固定 RNG，复现/对拍）、`--x-pad/--x-query/--x-center/--x-max`（显式切段分档）。
- 参数范围校验对齐官方 `infer/cli.py:224-231`：index_rate/rms_mix 0..1、protect 0..0.5、
  resample_sr 为 0 或 ≥16000；`--fp16 on` + CPU → exit 2。
- 未知参数错误附带「<子命令> --help 查看用法」提示；CLI 的 `--index`/`--index-root` 路径走
  `rvc::core::utf8_path`（中文路径）。
- 训练子命令帮助同步 rvc-train task-5 的新参数（`--n-process`、`--official-layout`、`--filelist`、
  `--no-amp`、`--feature-dir` 等，详见帮助）。

## pm（Praat AC）f0 方法（对齐官方 pm 分支）

官方 RVC 的 `pm` 就是 Praat 的自相关基频法：`infer/vc/pipeline.py::get_f0` 对 16 kHz 音频调用
`parselmouth.Sound(x, 16000).to_pitch_ac(time_step=0.01, voicing_threshold=0.6, pitch_floor=50, pitch_ceiling=1100)`，
再按 `p_len` 居中补零、清音帧线性插值、按半音移调、量化到 255 桶。本工程把它移植为**纯 C++（不依赖
parselmouth / Python）**：

| 项 | 位置 / 取值 |
| --- | --- |
| 实现 | `include/rvc/models/pm.hpp` + `src/models/pm.cpp`（`rvc::models::pm::pitch_ac`）|
| 移植来源 | Praat 源码 `fon/Sound_to_Pitch.cpp`（`Sound_into_PitchFrame` + `Sound_to_Pitch_any(AC_HANNING)`）、`fon/Pitch.cpp`（`Pitch_pathFinder` Viterbi）、`melder/NUMinterpol.cpp`（`NUM_interpolate_sinc` / `NUMimproveExtremum`）、`dwsys/NUM2.cpp`（`NUMminimize_brent`）|
| 分析窗 | 3 个最低频周期 = 3/50 = 0.06 s → 958 采样（@16 kHz，偶数化），Hann `0.5-0.5cos(2πi/(N+1))`；先减局部均值（前后各一个最长周期）|
| ACF | FFT 自相关定理（`nsampFFT = 2048`）+ 除以窗自相关（Praat `windowR` 偏置修正）|
| 候选 | 滞后 2..321 的局部极大（>0.5·voicing）→ 抛物线初估频率 → `sinc(30)` 估强度 → 至多 15 个候选（Praat 按 ceiling/floor=22 提高上限）→ `sinc(70)` + Brent 精修 |
| 路径 | Viterbi：`octaveCost=0.01`、`octaveJumpCost=0.35`、`voicedUnvoicedCost=0.14`、`silenceThreshold=0.03`、`voicingThreshold=0.6` |
| 帧布局 | 帧数 `floor((duration-0.06)/0.01)+1`，首帧中心 0.03 s（Praat `Sampled_shortTermAnalysis` 对称布局）；清音帧输出 0 |
| 与 pipeline 衔接 | `OfflineOptions::f0_method = "pm"`；`p_len` 居中补零按官方 `np.pad` 语义（pm 帧数恒为 `p_len-5` → 左补 3/右补 2），之后 uv 插值/移调/粗量化与 rmvpe 路径完全共用 |

接线：
- CLI：`out\bin\rvc_cli.exe convert ... --f0-method pm|fcpe`（默认 rmvpe；fcpe 需 `--fcpe <fcpe.pt>` 或默认 assets/fcpe/fcpe.pt）；
- voc 变声页：「f0 提取方法」下拉（rmvpe（默认，稳定）/ pm（Praat AC）/ fcpe（torchfcpe 导出图）），持久化到
  `out/gui/settings.ini` 的 `rvc_f0_method`（0=rmvpe、1=pm、2=fcpe），经 `RvcRunner` 传给 pipeline。

### 与官方 parselmouth 的逐帧对拍（parselmouth 0.4.7 = Praat 本体）

参考数据用 `tools/ref/dump_pm_reference.py` 生成（信号先量化成 16-bit PCM WAV，两侧输入逐字节一致，
`rvc_test_pm` 直接读回比较）：

| 用例 | 帧数一致 | 清浊一致率 | f0 相对误差 max（‰） | pm 耗时 |
|---|---|---|---|---|
| sine_220（220 Hz+谐波，前 0.5 s 静音）| ✅ 195 | 100% | 0.0027 | 14.5 ms |
| harm_120（120 Hz 6 次谐波）| ✅ 195 | 100% | 0.0007 | 11.8 ms |
| chirp_100_400（100→400 Hz 扫频）| ✅ 295 | 100% | 0.0043 | 40.9 ms |
| harm_missing_fundamental（150 Hz 只含 2/3 次谐波）| ✅ 195 | 100% | 0.0006 | 46.8 ms |
| noise（白噪声）| ✅ 195 | 100%（全清音）| — | 8.2 ms |
| silence（全静音）| ✅ 94 | 100%（全清音）| — | 0.0 ms |
| voiced_unvoiced_mix（200 Hz / 清音交替）| ✅ 145 | 100% | 0.0039 | 11.9 ms |
| speech_ref（真实语音 4 s）| ✅ 395 | 100% | 0.0053 | 48.9 ms |

结论：**清浊判决逐帧完全一致、f0 相对误差 ≤ 5.3e-6**（只剩 double FFT 舍入量级），即与 Praat 参考
实现等价。`rvc_test_pm` 含 8 项自检 + 32 个对拍 PASS 项；参考目录缺失时只跑自检（`[SKIP]`）。

### pm vs rmvpe（真实语音统计，供选型参考）

同一段 4 s 语音（v2-48k 模型，CPU fp32）：清浊一致率 **82.53%**（pm 判浊 209 帧 / rmvpe 278 帧，
pm 更严格）；双方都判浊的 209 帧上 f0 中位差 **0.106 半音**、±1 半音内 **89.95%**、倍频错误率
**6.22%**（rmvpe 更容易在噪声/气声段给出音高）。选 pm 得到的是 Praat 语义的"保守浊音"轮廓。

### 端到端 A/B（同模型/参数/seed，仅 f0 方法不同）

| 输入 | rmvpe | pm | 结论 |
|---|---|---|---|
| sine_220.wav（2 s）| 输出 f0 中位 **219.78 Hz**（p10–p90 219.57–222.70）| 输出 f0 中位 **220.01 Hz**（219.85–220.46）| 两者都还原目标音高，pm 更紧 |
| speech16k.wav（4 s）| 3.98 s，RMS 0.0826 | 3.98 s，RMS 0.0874（+0.49 dB）| 时长一致；输出 f0 轮廓中位差 0.108 半音 |

说明：两条输出的**波形级** SNR 很低（约 -2.4 dB）是 RVC 生成器对音高/相位极敏感的正常现象，不作为
质量指标；比较口径用音高轮廓 + 响度。

### 复现

```powershell
# 1) 生成 parselmouth 参考（RVC 的 pixi 参考环境已带 parselmouth 0.4.7）
& "<RVC>\rvc_cpp\tools\refenv\.pixi\envs\default\python.exe" `
    code\lib\rvc\tools\ref\dump_pm_reference.py --out out\tmp\rvc_pm_ref\refs

# 2) 自检 + 逐帧对拍
$env:RVC_PM_REF_DIR = "out\tmp\rvc_pm_ref\refs"; out\bin\rvc_test_pm.exe

# 3) CLI A/B（同一模型/输入，只换 --f0-method）
out\bin\rvc_cli.exe convert --model <RVC>\assets\weights\variants\v2-48k-f0.pth `
  --hubert-dir <RVC>\assets\hubert_base --rmvpe <RVC>\assets\rmvpe\rmvpe.pt `
  --input out\tmp\rvc_pm_ref\refs\speech16k.wav --output out\tmp\pm.wav --f0-method pm --seed 42
```

限制 / 风险：
- pm 在 **CPU（double）** 上计算（与 Praat 一致）；GPU 推理时音频先拷回 host（4 s ≈ 49 ms，相对 net_g
  的秒级推理可忽略）；CUDA fp16 下 pm 同样在 CPU 上算（不影响结果）；
- **fcpe 已支持**（官方 WebUI 的 pm/rmvpe/fcpe 三种方法齐全）：用 torchfcpe 0.0.4 内置权重导出 TorchScript 图 `assets/fcpe/fcpe.pt`（`code/lib/rvc/tools/ref/export_fcpe.py`），C++ 端 `models/fcpe.*` 直接加载；测试 `rvc_test_fcpe`（自检 + 与 Python 参考逐帧对拍，见「fcpe」节）；
- 实时 worker（VST）支持 RMVPE、FCPE 和 PM，详见下文对应章节；
- 对拍基准是 parselmouth 打包的 Praat 版本（0.4.7 ≈ Praat 6.4.x）；与更新版 Praat 的差异未验证
  （Praat master 的 AC 路径仅有等价舍入写法变化）。

## fcpe（torchfcpe 导出图）f0 方法

官方 WebUI 的第三种 f0 方法（`infer/vc/pipeline.py:112-123`：`FCPEInfer.infer(sr=16000,
decoder_mode="local_argmax", threshold=0.006)`）。C++ 侧用 TorchScript 图直接运行，不依赖 Python。

- **权重/导出**：torchfcpe 0.0.4 内置 `fcpe_c_v001.pt`（40.2 MB wheel）。导出脚本
  [tools/ref/export_fcpe.py](tools/ref/export_fcpe.py) 把「wav2mel（STFT+librosa mel+log）+
  CFNaiveMelPE + local_argmax 解码」整体 trace 成一张图：
  `wav16k [1,N] -> f0 [1,T,1]`（Hz；清音 0；T = N/160+1，100 fps）；导出时自检
  traced vs 原生 torchfcpe **max|Δ| = 0**。产物：`<rvc_root>/assets/fcpe/fcpe.pt`（41.7 MB）。
- **依赖安装（一次性，项目内，不改系统 Python）**：
  `gsv_cpp\out\pyenv\venv\Scripts\python.exe -m pip install --no-deps --target out\pyenv\fcpe_pkgs
  -i https://pypi.tuna.tsinghua.edu.cn/simple torchfcpe einops local-attention hyper-connections`；
  导出脚本自动把 `out/pyenv/fcpe_pkgs` 加入 sys.path（可用 `FCPE_PKGS_DIR` 覆盖）。
- **C++**：[include/rvc/models/fcpe.hpp](include/rvc/models/fcpe.hpp) / [src/models/fcpe.cpp](src/models/fcpe.cpp)
  （`torch::jit::load`，固定 CPU+float32；4 s 音频约 55–85 ms）；
  `OfflineOptions.f0_method = "fcpe"` 时由 `OfflinePipeline` 调 `Fcpe::infer`，再走与 pm/rmvpe
  相同的 uv 插值/移调/255 桶量化路径；缺失模型给出可读错误（`--fcpe` 或 assets/fcpe/fcpe.pt）。
- **CLI / GUI**：`rvc_cli convert ... --f0-method fcpe`（`--fcpe <file>` 可覆盖路径）；
  变声页 f0 下拉第三项「fcpe（torchfcpe）」。
- **验证**（`rvc_test_fcpe`，参考由 export_fcpe.py --ref-dir 生成，参考 f0 基于与 C++ 完全相同的
  PCM16 量化音频）：
  - 自检：帧数公式 N/160+1；220 Hz 正弦中位 219.984 Hz（浊音 100%）；静音全清音；
  - 对拍：sine_220 帧数一致、**清浊一致率 100%**、f0 相对误差 max 4.2‰ / mean 0.72‰；
    speech_like（带噪声谐波）帧数一致、清浊一致率 **97.51%**、f0 相对误差 mean 2.17‰ / max 26.5‰；
    silence 全清音一致。
  - 差异说明：C++ LibTorch 2.15 与本机 Python torch 2.7 的 float32 FFT/矩阵乘舍入不同，
    **近阈值帧可能清浊翻转**（强周期信号逐帧一致；带噪信号约 2–3% 帧）；参考 f0 已用同一份
    PCM16 量化音频计算以排除量化影响。端到端 `--f0-method fcpe` 与 rmvpe 同模型同 seed：
    RTF 0.835 vs 0.880（CPU，48k，3.66 s 输出）。
- 模型输入固定为 16 kHz，输出 f0 为 100 fps，与 RVC 的 RMVPE/PM 输出帧率一致。

### 实时（VST worker）fcpe

- 在插件的 **F0 Method** 选择 **FCPE**（协议值 `1`）。含 f0 的模型首次使用 FCPE 时从
  所选 RVC 根目录加载 `assets/fcpe/fcpe.pt`，之后各块复用同一个模型。缺失权重时，worker
  通过 `Status::Error`、`status_text` 和日志报告路径。
- 按 `infer/rtrvc.py::RVC.get_f0_fcpe` 取最后 `block_frame_16k + 800` 个采样，使用
  `local_argmax` 和阈值 `0.006`，插值清音帧后按 `pitch - formant` 移调，再更新流式 pitch 缓存。
- CPU 和 CUDA 模式通过 LibTorch 在 CPU 上计算 FCPE。选择 DirectML 适配器时，默认权重会配对同一资产根目录的 `assets/onnx/fcpe.onnx`。也可以在 CLI 显式指定 `--f0-method fcpe --fcpe <图路径> --device dml:1`。自定义 TorchScript 权重使用原文件。
- 已核对的 ONNX 文件为 43,612,026 字节，SHA-256 为 `b7e4f3871b10641869b7ac5a2d56ed94deb37552c0336d77e17ad6e66760adf0`。权重来自 torchfcpe 0.0.4，ONNX 导出由 gzivdo 发布。[模型卡](https://huggingface.co/gzivdo/fcpe-onnx/blob/main/README.md) · [上游许可证](https://github.com/CNChTu/FCPE/blob/main/LICENSE)

从 voc 工作区生成对照数据（`<参考环境 Python>` 需安装 RVC 依赖与 torchfcpe 0.0.4）：

```powershell
$vocRoot = (Get-Location).Path
$rvcRoot = Join-Path $vocRoot 'Retrieval-based-Voice-Conversion-WebUI'
$env:RVC_RT_REF_DIR = Join-Path $vocRoot 'out/tmp/rvc_realtime_fcpe/ref'
$env:RVC_WORKER_EXE = Join-Path $vocRoot 'out/bin/rvc_worker.exe'
$env:CUDA_VISIBLE_DEVICES = '-1'
& '<参考环境 Python>' code/lib/rvc/tools/ref/dump_realtime_reference.py `
    --rvc-root $rvcRoot --out $env:RVC_RT_REF_DIR --f0-method 1
Push-Location $rvcRoot
& "$vocRoot/out/bin/rvc_test_realtime.exe"
& "$vocRoot/out/bin/rvc_test_worker.exe"
Pop-Location
```

### 实时（VST worker）pm

实时路径与离线是**不同参数**（官方 infer/rtrvc.py::RVC.get_f0 的 pm 分支，逐行对齐）：

| 项 | 实时 pm（rtrvc.py:161-188） | 离线 pm（pipeline.py:78-93，见上一节） |
| --- | --- | --- |
| pitch_floor | **65** | 50 |
| pitch_ceiling / time_step / voicing | 1100 / 0.01 / 0.6 | 同 |
| 输入 | 每块取最后 `block_frame_16k + 800` 个采样（rmvpe 才是 5120 对齐再 −160） | 整段（高通 + 3 s 反射 pad） |
| pad | 左 370 / 右 371（`ceil(1.5/65*16000)`、+1）后做 AC | 无（外部整段 pad） |
| p_len | `len(x)//160 + 1`；f0 帧不足尾部补 0、超出截断 | `p_len` 居中补零（左 3/右 2） |
| 后处理 | uv 线性插值 → ×2^(key/12) → get_f0_post（255 桶 round） | 同（uv/移调/桶化） |

实现：`include/rvc/pipeline/realtime.hpp::RealtimeF0 realtime_pm_f0(audio_16k, key_shift)`
（CPU，Praat 同款 double ACF；2400 采样/块 ≈ 0.3 ms）；`RealtimeEngine::infer` 按
`RealtimeParams::f0_method` 分派：
- **协议/插件枚举（与 RVCRealtime.cpp:156 的 `InitEnum("F0 Method", 0, {"RMVPE","FCPE","PM"})` 一致）**：
  `0 = rmvpe`（默认）、`1 = fcpe`、`2 = pm`；
- 未知的 f0 方法会使 worker 置 `Status::Error` 并写 `status_text`/`<config>.log`；
- 旧客户端兼容：字段自协议 v1 起就是 offset 64 的 int32，默认 0=rmvpe，未改线格式。

验证（2026-11-23，任务 task-21）：

| 项目 | 方法 | 结果 |
| --- | --- | --- |
| f0 级参数对齐 | `rvc_test_realtime_pm` vs **官方 `infer/rtrvc.py::RVC.get_f0(pm)`**（`__new__` 绕过模型加载，直接跑官方代码）参考：14 用例（8 个流式块 + 4 个移调 + 纯音 + 静音） | 14/14 用例帧数一致、**coarse 桶全部一致**（0 mismatch）、fine 最大 |Δ| ≤0.002 Hz（相对 ≤3.0e-6）；另在**引擎实际窗口**（从官方 worker 内部抓取的 12 个 block window）上同样 coarse 0 mismatch、fine ≤4.4e-6 |
| 音频级端到端 | `rvc_test_realtime`（`RVC_RT_REF_DIR` 指向 pm 参考）vs **官方 Python worker** 的逐块输出（12 块，注入同一噪声序列） | rmvpe baseline **2.36e-5**；pm CPU/GPU fp32 **1.46e-2 / 1.44e-2**（blocks 0–6 ≤2.6e-4；block 7 起 SOLA 选帧出现 **+1 采样**翻转，移位后互相关 **1.0000**、内容一致） |
| worker smoke | `rvc_test_worker`（`RVC_WORKER_EXE`/`RVC_RT_REF_DIR` 指向 voc worker + pm 参考），真实子进程 IPC | rmvpe CPU fp32 **2.36e-5** / GPU fp16 **2.51e-2**；pm CPU fp32 **1.46e-2** / GPU fp32 **1.44e-2**（均 PASS） |
| 实时 pm vs 离线 pm 统计（同一 4 s 语音） | 流式 pm（floor 65、逐块 pad）拼出轮廓 vs 离线 pm（floor 50、整段） | 离线浊音帧中实时同判浊 **97.6%**；双方都浊帧 \|半音差\| median **0.46 st** / p95 **1.82 st** |
| 实时 pm vs rmvpe 输出 A/B（官方 worker 同输入同噪声） | pm/rmvpe 两套参考输出的音高轮廓/响度 | 时长同为 1.2 s；输出 f0 轮廓（parselmouth 复分析）**浊音一致 100%**、中位差 **0.034 半音**（320.37 vs 320.65 Hz）；RMS +0.16 dB（0.1371 vs 0.1349） |
| 协议 | `rvc_test_protocol`（含新增 `f0_method` 默认值/旧客户端语义/`=2` roundtrip） | 14/14 PASS |
| 回归 | `rvc_test_realtime`（默认 rmvpe 参考，容差 1e-3） | 全部 PASS（realtime output **2.36e-5**），pm 改动未影响 rmvpe 路径 |

> 波形级 SNR（-3.9 dB / corr -0.21）不作为质量指标：RVC 生成器对输入音高的粗桶/相位极敏感，
> f0 轮廓差 0.03 半音即可让波形去相关。

复现：

```powershell
# 1) 官方 rtrvc pm f0 参考（需 RVC 的 pixi 参考环境）
& "<RVC>\rvc_cpp\tools\refenv\.pixi\envs\default\python.exe" `
    code\lib\rvc\tools\ref\dump_realtime_pm_reference.py `
    --rvc-root Retrieval-based-Voice-Conversion-WebUI --out out\tmp\rvc_realtime_pm\refs

# 2) 官方 Python worker 的 pm 音频参考（12 块 × 100 ms，48 kHz）
cd <RVC>; python rvc_cpp\tools\ref\dump_realtime_reference.py `
    --out <voc>\out\tmp\rvc_realtime_pm\refs_audio_pm --f0-method 2

# 3) 构建（独立目录，避免与 out/build/voc 抢 out/lib/rvc.lib）
cmake -S code -B out/build/voc_realtime -G "Visual Studio 18 2026" -A x64 `
    -DRVC_BUILD_DEV_TESTS=ON -DRVC_BUILD_TRAIN=OFF
cmake --build out/build/voc_realtime --config Release `
    --target rvc_worker rvc_test_realtime rvc_test_worker rvc_test_protocol rvc_test_realtime_pm --parallel 12

# 4) 跑（在 RVC 仓库根目录执行，assets/ 与 rvc_cpp/out/ref 用相对路径）
$env:RVC_RT_REF_DIR = "<voc>\out\tmp\rvc_realtime_pm\refs_audio_pm"
$env:RVC_WORKER_EXE = "<voc>\out\bin\rvc_worker.exe"
<voc>\out\bin\rvc_test_realtime.exe        # pm 音频级对拍
<voc>\out\bin\rvc_test_worker.exe          # pm worker smoke
<voc>\out\bin\rvc_test_realtime_pm.exe     # f0 级 + 统计一致性
<voc>\out\bin\rvc_test_protocol.exe        # 协议（含 f0_method=2 roundtrip / 默认 0）
```

限制 / 风险：
- pm 在 CPU 计算（与 Praat 一致）；GPU 推理时每块多一次 16 kHz 窗口拷回 host（2400 样本，<1 ms），
  不影响 CUDA Graph（graph 只覆盖 HuBERT/net_g）；
- worker 仍会加载 RMVPE 权重（配置里有 rmvpe 路径；pm 不用它），RMVPE 模型很小，开销可忽略；
- 实时 pm 的 f0 语义是"每块独立 pad"，因此块边界与离线整段结果存在 ~0.5 半音级差异（上表统计已量化），
  属官方 rtrvc 本身的行为，不是移植误差；
- **CUDA FP16 + PM** 使用 HuBERT SDPA，并以模型精度折叠位置卷积权重。SineGen 的谐波源噪声保持 FP32，
  检索结果按 HuBERT 特征精度混合。CUDA Graph 按解码帧数缓存，调整共振峰后会使用相应的图。
- 真实语音 32 块、48 kHz、同一噪声序列对拍，默认参数、仅调整共振峰、仅启用检索、同时调整共振峰和
  启用检索的 max_abs 分别为 **0.00741 / 0.00952 / 0.00971 / 0.00883**。默认和组合用例的原生 eager
  与 CUDA Graph 输出逐位一致。
- 旧的周期性合成信号参考使用 CPU FP32，跨精度时 SOLA 的近等高峰可能选中不同周期。CUDA FP16 的逐样本
  回归使用 `tools/ref/dump_realtime_reference.py --input-wav <wav> --f0-method 2 --require-cuda-fp16`，
  参考脚本关闭源项目 CUDA Graph 以逐块捕获噪声。`rvc_test_worker` 通过 `RVC_RT_REF_DIR` 加载参考，
  并校验原生 worker 确实进入 FP16。参考采集工具仅用于开发期验收。

### 输入格式（多格式解码）

推理输入（CLI `--input` 与 voc 变声页）不再只收 WAV：

| 扩展名 | 解码路径 | 说明 |
| --- | --- | --- |
| `.wav` / `.wave` | 内置 `core::load_wav`（原路径） | PCM16/24/32、IEEE float32/64、WAVE_FORMAT_EXTENSIBLE；**行为/数值与以前逐位一致**，不依赖 Media Foundation |
| `.flac` / `.mp3` / `.m4a` / `.aac` / `.wma`（及 MF 支持的其它容器，如 `.mp4`） | **Windows Media Foundation**（`src/core/audio_decode.cpp`） | 动态加载 `mfplat.dll`/`mfreadwrite.dll`（LoadLibrary + 函数指针 + 本地 GUID），**不新增链接依赖**；输出单声道 float32 + 源采样率，再走既有 16 kHz 重采样/峰值归一化（方案移植自 gsv_cpp 已验证实现） |

- `rvc::core::load_audio()` 是统一入口：WAV 分支直接调 `load_wav`（代码路径不变）；非 WAV 才走 MF。
- 非 WAV 解码**优先请求 PCM16** 输出（与 WAV 路径同 `sample/32768` 口径），因此**无损格式（FLAC）解码结果与等价 WAV 逐位一致**（端到端 convert 输出 md5 相同）；编解码器不支持 PCM16 转换时才回退 MF float32。
- 错误可读：缺 MF（Windows N 版）/ 不支持容器 / 损坏文件 → 中文错误（路径 + HRESULT + 处理建议）；扩展名不是 `.wav` 但内容是 RIFF/WAVE 时自动回退 WAV 解码。
- **已知限制**：MP3/AAC 的编码器 delay/priming **MF 不裁剪**（实测 MP3 前置多 ~1729–1911 采样 @44.1 kHz ≈ 39–43 ms、AAC/M4A 多 1024 采样 ≈ 23 ms；ffmpeg 解码会裁剪）。因此同一条语音用 mp3 输入时转换输出比 WAV 输入长约 20–40 ms；**音高轮廓与 WAV 输入一致**（见下表）。波形级 SNR 对损失性输入无意义（RVC 生成器对输入相位/音高敏感，与 pm/rmvpe 的 A/B 同理）。

验证（2026-11-23，task-24；参考用 PyAV/ffmpeg 独立解码，`tools/ref/dump_decode_reference.py` 生成）：

| 项目 | 结果 |
| --- | --- |
| WAV 原路径回归 | `load_audio(wav)` 与 `load_wav(wav)` **逐位一致**（16k/44.1k 两用例）|
| 解码器级（无损） | FLAC 16k / FLAC 44.1k：帧数一致 + **逐位一致（max_abs = 0）**；soundfile(libsndfile) 与 PyAV 交叉也逐位一致 |
| 解码器级（有损，最佳对齐 SNR） | MP3(192k) **70.8 dB**；M4A/AAC(192k) **105 dB**（≈PCM16 量化极限；0 延迟差来自编码器 delay，分别 1729/1024 采样）|
| 端到端 convert | 16k 与 44.1k 上 **WAV 与 FLAC 输入输出 md5 完全相同**（`--seed 42`）；mp3/m4a/aac 均 exit 0 |
| MF 与原路径等价 | 非 WAV 经 `--dump-wav` 落成普通 PCM16 WAV 再 convert，与直接喂原文件 **输出 md5 相同**（mp3/m4a/aac 三例）|
| 有损输入端到端 | 输出时长 7.08/7.06 vs WAV 7.04 s（delay 所致）；输出音高轮廓对 WAV 输入 **中位差 0.038 半音（mp3）/ 0.075 半音（m4a/aac）**，对齐偏移 +4/+2 帧（10 ms 帧）|
| 错误路径 | 损坏/不存在/不支持容器 → 可读中文错误 + HRESULT + 建议（`rvc_test_audio_decode` 与 CLI 均实测）|
| 应用层 | 变声页文件对话框过滤 + 标签「输入音频（WAV/FLAC/MP3/M4A…）」；`VOC_RVC_AUTORUN=1` + mp3 输入跑通（日志「输入：mp3，44100 Hz，312816 采样」→ 输出 7.1 s）|

复现：

```powershell
# 1) 生成参考（PyAV；gsv_cpp 的 pyenv 已带 av）
& gsv_cpp\out\pyenv\venv\Scripts\python.exe code\lib\rvc\tools\ref\dump_decode_reference.py `
    --out out\tmp\rvc_decode_refs

# 2) 解码器级对拍（WAV 原路径逐位 / FLAC 逐位 / MP3·M4A 对齐 SNR）
$env:RVC_DECODE_REF_DIR = "out\tmp\rvc_decode_refs"; out\bin\rvc_test_audio_decode.exe

# 3) 端到端：FLAC 与 WAV 输入输出 md5 应相同
out\bin\rvc_cli.exe convert --model <RVC>\assets\weights\variants\v2-48k-f0.pth `
  --hubert-dir <RVC>\assets\hubert_base --rmvpe <RVC>\assets\rmvpe\rmvpe.pt `
  --input out\tmp\rvc_decode_refs\speech16k.flac --output out.flac.wav --seed 42
out\bin\rvc_cli.exe convert ... --input out\tmp\rvc_decode_refs\speech16k.wav --output out.wav.wav --seed 42
```

## 原生 HTTP API（`rvc_api`，2026-11-26 Wave2 task-12）

官方 RVC WebUI 用 Gradio 的 api_name 把推理 / 模型工具 / 分离能力暴露成 REST；本工程新增
`rvc_api.exe` 作为 C++ 等价的可编程入口（对应 RVC 审计矩阵 #5「RVC HTTP/Gradio API」，P2/M）。
服务静态链接 rvc 引擎（运行期不依赖 Python），HTTP 栈为 Boost.Beast / Boost.Asio（header-only）+ Boost.JSON；
形态与 `gsv_api_v2` 一致：**单线程 accept、请求串行执行**，进程内维护默认模型/索引状态，
`/control` 支持退出与「按原命令行重启」。

### 构建与启动

```powershell
cmake -S code -B out\build\w2_http -G "Visual Studio 18 2026" -A x64 -DTVLIB_WITH_CUDA=ON
cmake --build out\build\w2_http --config Release --target rvc_api --parallel 12
# → out\bin\rvc_api.exe（默认端口 9890；gsv_api_v2 用 9880，互不冲突）

out\bin\rvc_api.exe --host 127.0.0.1 --port 9890 --rvc-root <RVC包根> --device cpu --fp16 auto
#   [--models-dir <目录>] [--index-root <目录>] [--hubert-dir <目录>] [--rmvpe <pt>] [--fcpe <pt>]
#   [--pymss-models <目录>] [--model <默认模型.pth>] [--index <默认索引.index>]
#   [--max-body-mb 64] [--help]
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--host` / `--port` | 127.0.0.1 / 9890 | 监听地址（只接受 IP；localhost 归一为 127.0.0.1） |
| `--rvc-root` | 当前目录 | 官方 RVC 包根，用于推导下面四项默认路径 |
| `--models-dir` | `<root>/assets/weights` | `GET /models` 扫描目录、相对输出名的落点 |
| `--index-root` | 官方默认根 | 覆盖索引自动匹配搜索根（默认 `assets/indices` + `logs` + 模型目录） |
| `--hubert-dir` / `--rmvpe` / `--fcpe` | `<root>/assets/{hubert_base,rmvpe/rmvpe.pt,fcpe/fcpe.pt}` | 引擎资产 |
| `--pymss-models` | `<root>/assets/pymss_weights` | `POST /separate` 的 5 预设权重目录 |
| `--model` / `--index` | 空 | 默认模型/索引；启动时校验，坏值直接拒绝启动（exit 2） |
| `--device` / `--fp16` | cpu / auto | 默认推理设备与精度三态；fp16 auto = 官方 GPU 规则 |
| `--max-body-mb` | 64 | 请求体上限（multipart 上传音频走内存缓冲） |

### 端点

| 方法 | 路径 | 参数 | 返回 |
| --- | --- | --- | --- |
| GET | `/health` | — | `{status,service,version,uptime_sec}` |
| GET | `/info` | — | 版本/设备列表（CPU+CUDA 名称·SM·显存）/默认模型与索引/索引搜索根/引擎状态/端点清单/请求体上限 |
| GET | `/models` | `dir`、`refresh` | 扫描目录下 `*.pth`（官方 infer_refresh）；每个模型含 version/sr/f0/info/speaker_count/speakers + 自动匹配索引（官方 infer_check_index 语义） |
| GET/POST | `/set_model` | `model`，可选 `index` | 运行期切换默认模型（官方 infer_change_voice）；不传 `index` 时恢复自动匹配；坏模型/坏索引 → 400 |
| GET/POST | `/set_index` | `index` | 切换默认索引（空字符串 = 自动匹配）；返回 d/ntotal/nlist/nprobe |
| GET/POST | `/unload` | — | 释放引擎会话（官方 infer_clean） |
| GET/POST | `/convert` | JSON 或 multipart 或 GET query（见下） | 有 `output` → JSON 元数据；无 → 音频字节流（audio/wav 等） |
| GET/POST | `/convert_batch` | `input` 目录或 `inputs` 数组 + `out_dir` + `recursive`/`overwrite` + 推理参数 | 逐文件结果汇总（total/success/skipped/failed/results） |
| GET/POST | `/merge` | `model_a`、`model_b`、`out`；`alpha`、`version`、`sr`、`f0`、`info`、`force` | 官方 ckpt_merge（别名 ckpt_a/ckpt_b/name_to_save） |
| GET/POST | `/extract-small` | `model`、`out`；`version`、`sr`、`f0`、`info`、`half`、`force` | 官方 ckpt_extract |
| GET/POST | `/show-info` | `model` | 官方 ckpt_show：`text`（与 rvc_cli 同文案）+ info/sr/f0/version/speaker_info |
| GET/POST | `/change-info` | `model`、`info`；`out`、`force` | 官方 ckpt_modify（`out` 空 = 原地改写） |
| POST | `/separate` | `preset`、`input`、`out_dir`（或 primary/secondary）、`models_dir`、`format`、`bitrate`、`overlap_size`、`batch_size`、`device` | 官方 pymss_separate 的 5 预设（默认 flac） |
| POST | `/train_preprocess` | `experiment` 或 `dataset_dir`，另传 `input_dir`、`speaker_root` 或 `speaker_manifest` | 202，返回预处理任务 ID |
| POST | `/train_extract_f0_feature` | 实验目录，支持 `f0_method`、`version`、`device` 和 `n_process` | 202，提取 F0 与 HuBERT 并组装数据集 |
| POST | `/train_start` | 实验目录、`base_model`，可选 `output_model`、`epochs`、`batch_size`、`resume` 和保存参数 | 202，返回模型训练任务 ID |
| POST | `/train_start_all` | 预处理、特征和训练参数 | 202，最终结果含模型及各说话人的索引 |
| POST | `/multispeaker_manifest_submit` | 实验目录和 `rows` 数组。每行含 `path`、`speaker_name`、`speaker_id`、`repeat` | 200，返回清单、有效音频数和忽略的行号 |
| GET / POST | `/train_status?id=N` / `/train_cancel` | 取消时在 JSON 中传 `id` | 返回任务状态。状态为 `completed` 时包含 `result` |
| GET | `/control?cmd=restart` 或 `/control?cmd=exit` | — | 原命令行重启 / 退出（也接受 `command` 参数名） |

`/convert` 参数（JSON 字段 / query 参数 / multipart 表单同名）：
`model`（缺省用 `--model`）、`index`（缺省用 `--index`，否则官方规则自动匹配）、`index_root`、
`input`（本地路径；multipart 时用文件 part `input`/`file`/`audio`）、`output`（省略 = 直接返回音频字节）、
`pitch`、`f0_method`（rmvpe/pm/fcpe）、`index_rate`（默认 0.75）、`protect`（0.33）、`rms_mix`（默认 1.0，也接受 `rms_mix_rate`）、
`resample_sr`、`sid`/`speaker`/`speaker_name`、`device`、`fp16`、`seed`、`format`（wav/flac/mp3/m4a）、`wav_bits`（16/24/32）、`bitrate`、`x_pad/x_query/x_center/x_max`。
默认值/范围校验与 `rvc_cli convert` 完全一致（index_rate/rms_mix 0..1、protect 0..0.5、resample_sr 0 或 ≥16000、
fp16=on 需 CUDA、wav_bits 16/24/32、bitrate 32..512）。

### 与官方 api_name 的对应

| 官方 api_name（webui.py） | rvc_api 端点 | 状态 |
| --- | --- | --- |
| infer_clean | GET/POST `/unload` | ✅ |
| infer_refresh | GET `/models` | ✅ |
| infer_check_index / infer_check_index_batch | `/models` 的 `index` 字段 + `/convert` 自动匹配失败信息 | ✅（等价语义，非独立端点） |
| infer_convert | GET/POST `/convert` | ✅ |
| infer_convert_batch | GET/POST `/convert_batch` | ✅ |
| infer_change_voice | GET/POST `/set_model` | ✅ |
| infer_change_speaker_index_slider / _dropdown | `/set_index` + `convert` 的 `sid`/`speaker_name` | ✅ |
| pymss_separate | POST `/separate` | ✅（5 预设；无浏览器进度条） |
| ckpt_merge / ckpt_modify / ckpt_show / ckpt_extract | `/merge` / `/change-info` / `/show-info` / `/extract-small` | ✅ |
| train_preprocess / train_extract_f0_feature / train_start / train_start_all / multispeaker_manifest_submit | 同名 POST 端点 | ✅ |

19 个官方 api_name 均有可编程等价入口。训练端点由 `RVC_BUILD_TRAIN` 控制，使用同一套原生数据集、训练和索引实现。旧训练数据可用 `manifest` 或 `filelist` 直接提交。

### 错误与限制

- 错误统一 `{"message": "..."}` + HTTP 状态：400 参数/文件错误、404 未知端点、405 方法不允许、413 请求体超限、
  415 不支持的 Content-Type、500 服务端内部错误、503 CUDA 设备不可用。
- 单线程串行执行（与 `gsv_api_v2` 一致）：一次只能处理一个请求，长任务（`/separate`、首次 `/convert` 加载模型）
  会阻塞后续请求；并发服务的部署场景建议前面放反代并只暴露给可信客户端。
- 索引语义（2026-11-26 对齐官方 WebUI）：未传 `index` 时按模型/说话人自动匹配；匹配不到 → `[warn]`
  并「不使用索引继续推理」（200）；显式 `index` 指向不存在的文件 → 400。
- 无鉴权，默认只监听 127.0.0.1。对外监听需自行加认证/防火墙。
- multipart 一次只接受一个音频文件，请求体默认 ≤64 MiB（`--max-body-mb`）；编码中转使用 `%TEMP%` 临时文件，
  请求结束即删除。
- `/models` 结果按（路径, size, mtime）缓存；`refresh=true` 强制重扫。
- `/merge` / `/extract-small` 的 `summary.sr` 反映产物顶层元数据：官方 extract 把 `sr` 写成字符串（如 "48k"），
  此时为 `null`；模型采样率以 `config[-1]` 为准（与 rvc_cli 的 `[模型工具] ... sr=48000` 一致）。
- 训练任务在后台执行。任务运行期间可查询进度或取消，重复提交返回 409。取消在当前数据处理步骤或训练批次完成后生效。

### 验证（2026-11-26 实跑）

- 构建：锁内 `cmake --build out\build\w2_http --config Release --target rvc_api --parallel 12` → `BUILD_EXIT=0`；
  产物 `out\bin\rvc_api.exe` 490,062,336 B（2026-11-26 15:31:13），MD5 `58863D1C97BD4C7987076F38B982A203`。
- 端到端验收脚本 `out\tmp\w2_rvc-http\run_tests.ps1`：**58 PASS / 0 FAIL**（日志 `tests.log`），覆盖
  /health /info /models、convert（JSON/GET/multipart）与 rvc_cli **md5 逐字节一致**、/set_model 后转换、/set_index
  + index_rate 0.75、/merge /extract-small /show-info /change-info 与 rvc_cli 产物 md5 一致、错误码 400/404/405/415 类、
  /convert_batch 与 CLI 批量 md5 一致、/separate 5 预设之一与 CLI md5 一致、/control restart（新 PID 存活）与 exit（进程退出）。
- 关键 md5：convert（CPU fp32，seed 42，index_rate 0）API=CLI=`F89B4D07C5EE31A88AE23C1477525196`；
  index_rate 0.75（显式索引）API=CLI=`9EB3FA0D409F4E4ADC5DF2966E20589C`；merge=`7A44C877FAFBC4AA7C9479C7B020BF56`；
  extract-small=`475603437C01536F09FFBBAEFFF37DB7`；change-info=`26816BED00F643F8C009B1998D499BAC`；
  separate 两轨=`E2C85EF053813BD24BF3899D2F1318A5` / `32F4CB983248282A71F3206EAAB95607`。
- 逐项证据与命令原文：`docs/audit/wave2_rvc-http.md`。

## 验证状态（在 RVC 仓库完成）

- 逐层数值对齐：HuBERT 2.2e-5/2.6e-5、RMVPE 5.6e-5/1e-6/6.1e-5、net_g 5e-7..1.9e-6（fp32）；
- 离线 pipeline 端到端 int16：2 LSB（无索引）/ 4 LSB（index 0.75）；
- 10 个模型变体（v1/v2 × 32k/40k/48k × f0/nof0）全部通过；
- GPU fp16：net_g 音频 1.05e-3（vs fp32）；实时 12 块 fp16 2.44e-2（容差内）；
- 推理侧 P1 实测（2026-11-23）：speaker_info 解析 / --list-speakers / sid 校验全过（无声明 Ako=0-108；
  注入 0/5/7 声明模型正确过滤重复与越界）；离线 fp16 vs fp32 同 seed 同分档 SNR 16.73 dB /
  corr 0.9894、显存 2055→1121 MiB（-45%）；训练 autorun 产出的 trained/added/legacy 索引均可被
  Python faiss 1.16 读取（added d=768 ntotal=487 nlist=12），legacy `<模型>.index` 为硬链接；
- pm（Praat AC）移植（2026-11-23）：与 parselmouth 0.4.7 逐帧对拍 **清浊 100% 一致、f0 相对误差
  ≤5.3e-6**（8 用例：正弦/谐波/扫频/缺基频/噪声/静音/清浊交替/真实语音）；`rvc_test_pm` 自检 + 对拍
  32 PASS；端到端 pm vs rmvpe 时长一致（3.98 s）、正弦输出 f0 220.01 vs 219.78 Hz；
- 实时 pm（task-21，2026-11-23）：f0 与官方 `infer/rtrvc.py::RVC.get_f0(pm)` 逐帧对拍
  （14 用例 + 12 个引擎实际窗口）**coarse 全一致、fine 相对误差 ≤4.4e-6**；音频级 pm 参考（官方 Python
  worker，12 块）CPU/GPU fp32 **≤1.5e-2**（SOLA +1 采样翻转，移位后 corr 1.0000）、rmvpe 回归 2.36e-5；
  实时 pm vs 离线 pm 统计：浊音一致 97.6%、|半音差| median 0.54 / p95 2.22；协议 15/15；worker
  smoke pm CPU/GPU fp32 PASS；实时 FCPE 的独立对拍见上文；
- 多格式输入（task-24，2026-11-23）：WAV 原路径与 `load_wav` 逐位一致；**FLAC 16k/44.1k 解码与 PyAV 逐位一致且端到端输出 md5 与 WAV 相同**；MP3/M4A 最佳对齐 SNR 70.8/105 dB；非 WAV→PCM16 WAV→convert 与原文件 convert md5 相同；mp3/m4a/aac 端到端输出音高轮廓对 WAV 中位差 0.04–0.08 半音（delay 20–40 ms 不裁剪）；
- CUDA Graph：与 eager 逐位一致；实时 steady 47.5→29.5 ms/100ms 块；
- worker IPC E2E：28.4 ms/块，VST2 插件级 E2E 80/80 块湿声。

- **推理索引自动匹配 + index_rate 默认 0.75（2026-11-25，task-4）**：新匹配器与显式索引输出
  **逐字节相同**（md5 `9EB3FA0D409F4E4ADC5DF2966E20589C`；7.04 s@48k，CPU fp32，seed 42）；
  省略 --index 自动命中 `added_IVF256_Flat_nprobe_1_Ako_v2_48k_v2.index`（standard+exact match）；
  负例 exit 2 并打印搜索根；trained→added 替换生效（ntotal=402）；
- **推理精度三态 auto/on/off（2026-11-25，task-4）**：RTX 5060 Laptop sm12.0/7.93 GiB 上 auto→fp16
  （决策日志原文见「推理精度 auto」节）；auto 与 on 输出 md5 相同 `35F76161…`；`--half` 旧别名修复后
  与 `--fp16 on` 同分档输出逐字节相同；同分档纯精度 fp16 vs fp32 SNR **25.68 dB** / corr **0.998649**；
  CPU auto 恒 fp32；
- **输入重采样对拍（审计 #18，2026-11-25）**：C++ vs 官方 ffmpeg(-ar 16000) 44.1k→16k SNR **44.03 dB**
  （48k 42.66、32k 49.92）；端到端 A/B（44.1k 内部重采样 vs ffmpeg 预转 16k 输入）RVC 输出 SNR
  **17.78 dB** / corr 0.991662；结论=保留自实现（非低成本对齐，见「输入重采样差异评估」节）；
- **CLI 帮助/默认值（2026-11-25，task-4）**：convert/merge/extract-small/show-info/change-info/separate
  `--help` 全部 exit 0；官方参数范围校验（cli.py:224-231）与 fp16 on+CPU 拒绝路径 exit 2。
  `rvc_test_norm_pcm16` 新增 3 项 resample 对拍（未设 `RVC_RESAMPLE_REF_DIR` 时 SKIP），原 14 项回归不变。

完整测试（含 Python 参考张量生成）仍在 RVC 仓库的 `rvc_cpp/` 里：voc 内默认不构建这些测试（`RVC_BUILD_TESTS=OFF`）。
