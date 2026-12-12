# LongCat DiT 静态内核

[DiT 构建规则](../dit.cmake)将 LT=256、TL=256 的图执行代码和两套 CPU 内核编入 `tvlib`。运行时从模型包读取权重，使用编译进库的 AOTI 接口。权重与内核需要匹配。

## 文件职责

| 源码 | 作用 |
| --- | --- |
| [dit_lt256_wrapper.cpp](dit_lt256_wrapper.cpp) | 图执行逻辑及常量信息，两种指令集共用 |
| [dit_lt256_kernel.cpp](dit_lt256_kernel.cpp) | AVX512 内核，16 路向量 |
| [dit_lt256_kernel_avx2.cpp](dit_lt256_kernel_avx2.cpp) | AVX2 内核，8 路向量 |
| [dit_lt256_dispatch.ixx](dit_lt256_dispatch.ixx)、[实现](dit_lt256_dispatch.cpp) | 检查 CPU 与操作系统状态，转发到对应的内核符号 |
| [dit_lt256_consts.cpp](dit_lt256_consts.cpp) | 用 8 字节小端整数记录权重 blob 的大小，当前为 13,584,068,864 字节 |
| [aoti_static_runner.cpp](../aoti_static_runner.cpp) | 加载模型包、校验与执行 |

## 选择指令集

默认 `VOC_CPU_ISA=auto`。CPU 支持 AVX512 F、DQ、BW、VL 且系统启用了 ZMM 状态时优先使用 AVX512，否则选 AVX2。最低要求 AVX2。可设置 `VOC_CPU_ISA=avx2` 或 `VOC_CPU_ISA=avx512` 做对照，强制使用不支持的指令集会报错。`VOC_ISA_OVERRIDE` 仅用于定位单个内核，例如 `10=avx2`。

## 编译参数

| 源文件 | MSVC 选项 |
| --- | --- |
| AVX512 内核 | `/arch:AVX512 /DCPU_CAPABILITY_AVX512 /DCPU_CAPABILITY=AVX512 /openmp` |
| AVX2 内核 | `/arch:AVX2 /DCPU_CAPABILITY_AVX2 /DCPU_CAPABILITY=AVX2 /openmp` |
| 共用 wrapper | `/openmp /DUSE_MMAP_EXTERNAL` |

`CPU_CAPABILITY` 将 ATen 向量模板分别放入 `at::vec::AVX512` 和 `at::vec::AVX2` 命名空间。缺少该定义时，同名实例可能在链接时合并，导致 AVX2 路径错误调用另一种向量宽度的实现。

## 更换模型包

1. 在匹配的 PyTorch CPU 导出环境中保留相同的 LT 和 TL，为两种指令集分别生成内核。AVX2 导出使用 `ATEN_CPU_CAPABILITY=avx2`。导出工具独立于工作台构建。
2. 核对 wrapper、两套内核及函数签名。分别使用 `avx512_` 和 `avx2_` 前缀，按新签名同步分发声明和转发。
3. 按实际 `*_weights.blob` 文件大小更新常量，核对模型包形状、输入和输出。
4. 重新构建，在具备对应指令集的机器上分别执行真实音色合成，检查输出时长、有限数值与波形。仅运行示例程序的文本自检不足以验证 DiT。
