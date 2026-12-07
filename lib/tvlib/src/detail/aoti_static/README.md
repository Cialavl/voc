# AOTI 静态模型（内编进 tvlib）

这里放的是 AOTI 导出包里的 **生成 C++ 源码**，静态编译进 `tvlib.lib`，
从而让 `voc.exe` / `tv_demo.exe` 直接跑 DiT，**不再需要在 PATH 上找 `torch_cpu.dll` / `c10.dll`**。

## 双 ISA（AVX512 + AVX2）

DiT 内核有两份：AVX512 版（16 lane）和 AVX2 版（8 lane）。
**wrapper 只有一份**（ISA 无关的图执行胶水），kernel 调用由 `dit_lt256_dispatch.cpp`
在运行期按 CPU 能力转发：

| 文件 | 来源 / 作用 |
|---|---|
| `dit_lt256_wrapper.cpp` | AVX512 包的 `*.wrapper.cpp`（图执行 + 常量信息，ISA 无关） |
| `dit_lt256_kernel.cpp` | AVX512 包的 `*.kernel.cpp`，编 AVX512 |
| `dit_lt256_kernel_avx2.cpp` | AVX2 导出包的 `*.kernel.cpp`，编 AVX2 |
| `dit_lt256_consts.cpp` | 手写：`_binary_constants_bin_start[0]` = 权重 blob 字节数（13584068864） |
| `aoti_kernel_prefix_avx512.h` / `aoti_kernel_prefix_avx2.h` | **生成**：给两份 kernel 的 `cpp_fused_*` 符号加前缀（CMake 用 `/FI` 强包含） |
| `dit_lt256_dispatch.h` / `.cpp` | **生成**：CPUID 检测 + `VOC_CPU_ISA` 覆盖 + 22 个 kernel 的无前缀转发 |

选择规则（`dit_lt256_dispatch.cpp`）：

1. 默认优先 AVX512（要求 CPUID F/DQ/BW/VL + OS 打开 ZMM 状态），否则回退 AVX2；
2. 环境变量 `VOC_CPU_ISA=avx512|avx2` 可强制指定（调试/验证用；CPU 不支持会直接报错，不会跑错内核）；
3. 连 AVX2 都没有的机器给出明确报错（本版本不支持纯 SSE）；
4. 调试用 `VOC_ISA_OVERRIDE="10=avx2,16=avx512"` 可把单个 kernel 固定到某个 ISA（定位某个 kernel 出问题时用，正式发布不要设）。

当前实际 ISA 会打印在 `tv_demo --selftest` 的最后一行（`DiT 内核 ISA：AVX512/AVX2`），
模型加载日志里也会出现 `内编模型就绪（7 输入 / 2 输出，AVX512 内核，…）`。

## 生成参数

- `LT=TL=256`，torch **2.15.0+cpu**（与 `C:\Cpp_Libs\mt\lib\Release\libtorch` 静态包版本一致）
- AVX512：默认（`ATEN_CPU_CAPABILITY` 不设，codegen 自动选 AVX512），编译用 `/arch:AVX512 /DCPU_CAPABILITY_AVX512`
- AVX2：`ATEN_CPU_CAPABILITY=avx2`（强制 inductor 用 8 lane 向量），编译用 `/arch:AVX2 /DCPU_CAPABILITY_AVX2`
- 两边权重 blob 必须完全相同（大小 13,584,068,864 字节）；运行期只读一份 blob，两份 kernel 共用

导出环境（旧 pixi 环境随依赖迁移已删除，本次在工程内重建）：

```powershell
# 一次性：out\pyexport\.venv  （python 3.11 + torch 2.15.0+cpu + transformers 5.3.0 + numpy）
# AVX512 包（原始）与 AVX2 包分别在各自进程里导出，AVX2 导出前设：
$env:ATEN_CPU_CAPABILITY = "avx2"
```

AVX2 导出脚本：`out/tmp/export_dit_lt256_avx2.py`（只从 .pt2 里抽 `*.kernel.cpp` / `*.wrapper.cpp` / metadata，不落 13GB blob）。

## 模型包重新导出后

1. 跑 `tools/ModelConversion/export_dit_lt128.py`（AVX512，默认参数 `--lt 256 --tl 256`）→ 用新包里的
   `*.wrapper.cpp` / `*.kernel.cpp` 覆盖本目录两个文件；
2. 跑 AVX2 导出（`ATEN_CPU_CAPABILITY=avx2`）→ 覆盖 `dit_lt256_kernel_avx2.cpp`；
3. 跑 `python tools/ModelConversion/gen_aoti_dispatch.py` 重新生成前缀头与 dispatch（kernel 名可能变）；
4. 更新 `dit_lt256_consts.cpp` 里的 blob 字节数（新 `*_weights.blob` 的文件大小，小端 8 字节）；
5. 重编。运行时若 blob 大小对不上，`AotiStaticRunner` 会直接报明确错误（不会回退动态 .pyd）。

## 编译要求（CMake 已设置，见 tvlib/CMakeLists.txt）

- wrapper：`/openmp /DUSE_MMAP_EXTERNAL`
- AVX512 kernel：`/arch:AVX512 /DCPU_CAPABILITY_AVX512 /DCPU_CAPABILITY=AVX512 /openmp /FI aoti_kernel_prefix_avx512.h`
- AVX2 kernel：`/arch:AVX2 /DCPU_CAPABILITY_AVX2 /DCPU_CAPABILITY=AVX2 /openmp /FI aoti_kernel_prefix_avx2.h`
- 链接：tvlib 已有的静态 libtorch（`/WHOLEARCHIVE:torch_cpu.lib` 等）与 `link_stubs.cpp`
  （`sleef.lib` 里 f8/f16 两套符号都在，两版 kernel 都能链）

> **必须加 `-DCPU_CAPABILITY=AVX512` / `-DCPU_CAPABILITY=AVX2`（踩过的坑，别删！）**
>
> AOTI 生成的代码里，PyTorch 头文件的 `CPU_CAPABILITY` **是一个字面 namespace 名（宏故意不定义）**，
> 所以 AVX512/AVX2 两份 kernel 的 `at::vec::CPU_CAPABILITY::*` 内联/模板符号（`Vectorized<float>::exp`、
> `welford_combine`、`vec_shuffle_down` 等）**mangled 名字完全相同**。两份 kernel 链进同一个 exe 时，
> 链接器按 COMDAT 只保留其中一份实现（实际是 AVX512 的那份），AVX2 kernel 调到它 → welford 归一化
> 算出 NaN → 整段输出变成静音。
>
> 定义 `CPU_CAPABILITY` 宏后 namespace 变成 `at::vec::AVX512` / `at::vec::AVX2`，符号彻底分开。
> 这是 PyTorch 自己多 ISA 编译的标准做法；**单 ISA 包（旧版只有 AVX512）不需要"同名除外"**，
> 但一旦一个 exe 里放两份，就必须加。
