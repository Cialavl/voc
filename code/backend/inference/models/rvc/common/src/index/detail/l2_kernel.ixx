export module rvc.index.detail.l2_kernel;
import std;

export extern "C++" {

namespace rvc::index::detail {

/// 平方 L2 距离，与 faiss 1.16 的 fvec_L2sqr<SIMDLevel::NONE> 逐 bit 一致。
///
/// 为什么不用 double 算：faiss-cpu 1.16 的 Windows wheel 只编了
/// SIMDLevel::NONE（faiss.SIMDConfig.has_dynamic_dispatch() == False，
/// compiled_simd_levels() == NONE），fvec_L2sqr 是一条普通的 float 归约
/// 循环（platform_macros.h 给 MSVC 加 float_control(precise, off)），
/// MSVC 把它自动向量化成“2 路 SSE 累加器、8 个部分和（下标 mod 8）、
/// 树形合并、标量尾循环”。实测（rvc_cpp/out/ref/index 的 scores 与
/// 大量随机/极端输入逐 bit 对比）该运算次序无法用更高精度代替：
/// 对 d=768、距离 ~130 的结果，double 累加与 faiss 差 ~3e-5，超过本模块
/// 测试要求的 1e-5。因此这里用 SSE2 intrinsics 显式固定同样的运算次序。
///
/// 参考布局（= faiss 实测行为）：
///   p[j] = 按 i % 8 分组、组内按 i 递增累加的 sum((x-y)^2)
///   vector = ((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7))
///   尾巴（d % 8）从 vector 起按标量顺序继续累加
///
/// x86-64 的基线指令集就是 SSE2，不需要 /arch 开关；非 x86 平台走等价的
/// 标量实现（同样固定运算次序）。
float l2_squared(const float* x, const float* y, std::int64_t d) noexcept;

}  // namespace rvc::index::detail

}
