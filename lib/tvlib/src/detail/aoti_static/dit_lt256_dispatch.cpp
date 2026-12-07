// 由 tools/ModelConversion/gen_aoti_dispatch.py 生成，勿手改。
#include "detail/aoti_static/dit_lt256_dispatch.h"

#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#if defined(_M_X64) || defined(__x86_64__)
#include <intrin.h>
#endif

namespace tvlib::detail {
namespace {

bool cpu_has_avx2() {
#if defined(_M_X64) || defined(__x86_64__)
    int r[4]{};
    __cpuid(r, 1);
    const bool osxsave = (r[2] & (1 << 27)) != 0;
    const bool avx = (r[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6) != 0x6) return false; // XMM + YMM 状态
    __cpuidex(r, 7, 0);
    return (r[1] & (1 << 5)) != 0; // AVX2
#else
    return false;
#endif
}

bool cpu_has_avx512() {
#if defined(_M_X64) || defined(__x86_64__)
    int r[4]{};
    __cpuid(r, 1);
    const bool osxsave = (r[2] & (1 << 27)) != 0;
    const bool avx = (r[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    // XMM(1) + YMM(2) + opmask(5) + ZMM_Hi256(6) + Hi16_ZMM(7)
    if ((xcr0 & 0xE6) != 0xE6) return false;
    __cpuidex(r, 7, 0);
    const bool f = (r[1] & (1 << 16)) != 0;
    const bool dq = (r[1] & (1 << 17)) != 0;
    const bool bw = (r[1] & (1 << 30)) != 0;
    const bool vl = (r[1] & (1 << 31)) != 0;
    return f && dq && bw && vl; // kernel 用 16 lane float + mask，保守要求 F/DQ/BW/VL
#else
    return false;
#endif
}

AotiIsa select_isa() {
    const bool avx512 = cpu_has_avx512();
    const bool avx2 = cpu_has_avx2();

    const char* forced = std::getenv("VOC_CPU_ISA");
    std::string want;
    if (forced != nullptr) {
        for (const char* p = forced; *p != 0; ++p) want.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }

    if (!want.empty() && want != "auto") {
        if (want == "avx512") {
            if (!avx512) throw std::runtime_error("VOC_CPU_ISA=avx512，但当前 CPU 不支持 AVX512（F/DQ/BW/VL + OS ZMM 状态）");
            return AotiIsa::Avx512;
        }
        if (want == "avx2") {
            if (!avx2) throw std::runtime_error("VOC_CPU_ISA=avx2，但当前 CPU 不支持 AVX2");
            return AotiIsa::Avx2;
        }
        throw std::runtime_error("VOC_CPU_ISA 取值无效：" + want + "（可选 auto|avx512|avx2）");
    }

    if (avx512) return AotiIsa::Avx512;
    if (avx2) return AotiIsa::Avx2;
    throw std::runtime_error("当前 CPU 不支持 AVX2，DiT 内核最低要求 AVX2（本版本暂不支持纯 SSE 机器）");
}

// 调试用：VOC_ISA_OVERRIDE="3=avx2,15=avx512" 可临时把单个 kernel 固定到某个 ISA（默认跟随 aoti_active_isa）
enum class IsaForce : std::uint8_t { Default = 0, Avx512 = 1, Avx2 = 2 };

const std::array<IsaForce, 22> &isa_overrides() {
    static const std::array<IsaForce, 22> table = [] {
        std::array<IsaForce, 22> t{};
        const char *env = std::getenv("VOC_ISA_OVERRIDE");
        if (env == nullptr) return t;
        std::string s(env);
        std::size_t pos = 0;
        while (pos < s.size()) {
            const std::size_t comma = s.find(',', pos);
            std::string item = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            const std::size_t eq = item.find('=');
            if (eq != std::string::npos) {
                const int idx = std::atoi(item.substr(0, eq).c_str());
                const std::string isa = item.substr(eq + 1);
                if (idx >= 0 && idx < 22) t[static_cast<std::size_t>(idx)] = (isa == "avx2") ? IsaForce::Avx2 : IsaForce::Avx512;
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        return t;
    }();
    return table;
}

} // namespace

// 调试用：按 kernel 序号决定走 AVX2 还是 AVX512（VOC_ISA_OVERRIDE 可单个覆盖）。
bool kernel_uses_avx2(int idx) {
    switch (isa_overrides()[static_cast<std::size_t>(idx)]) {
    case IsaForce::Avx2: return true;
    case IsaForce::Avx512: return false;
    default: return aoti_active_isa() == AotiIsa::Avx2;
    }
}

AotiIsa aoti_active_isa() {
    static const AotiIsa isa = select_isa();
    return isa;
}

const char* aoti_isa_name(AotiIsa isa) { return isa == AotiIsa::Avx512 ? "AVX512" : "AVX2"; }

const char* aoti_active_isa_name() { return aoti_isa_name(aoti_active_isa()); }

} // namespace tvlib::detail

extern "C" {

// ---- AVX512 kernel 声明 ----
void avx512_cpp_fused__to_copy_arange_cos_exp_logical_not_602cc3c7_0(const float* in_ptr0, const bool* in_ptr1, const float* in_ptr2, float* out_ptr1, float* out_ptr2, float* out_ptr3);
void avx512_cpp_fused__unsafe_view_silu_1(float* in_out_ptr0);
void avx512_cpp_fused__unsafe_view_convolution_logical_no_95ace9c7_2(float* in_out_ptr0, const bool* in_ptr0, float* out_ptr0);
void avx512_cpp_fused_native_layer_norm_transpose_3(const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, float* out_ptr0, float* out_ptr1, float* out_ptr2);
void avx512_cpp_fused__unsafe_view_add_div_linalg_vector_24767cd1_4(float* in_out_ptr0, const float* in_ptr0, const float* in_ptr1, float* out_ptr0, float* out_ptr1);
void avx512_cpp_fused__unsafe_view_add_convolution_transpose_5(float* in_out_ptr0, const float* in_ptr0, float* out_ptr0);
void avx512_cpp_fused_silu_6(float* in_out_ptr0);
void avx512_cpp_fused__to_copy__unsafe_view_add_div_logic_ec4946cc_7(const bool* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, const int64_t* in_ptr4, float* out_ptr0, float* out_ptr1, float* out_ptr2);
void avx512_cpp_fused_logical_not_masked_fill_unsqueeze_8(const bool* in_ptr0, const float* in_ptr1, const float* in_ptr2, float* out_ptr0, float* out_ptr1);
void avx512_cpp_fused__unsafe_view_logical_not_masked_fil_10b04025_9(const bool* in_ptr0, const float* in_ptr1, const float* in_ptr2, float* out_ptr0, float* out_ptr1);
void avx512_cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_10(const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, float* out_ptr0, float* out_ptr1, float* out_ptr2);
void avx512_cpp_fused__unsafe_view_add_cat_mean_mul_neg_p_67fd7d87_11(const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, float* out_ptr0, float* out_ptr1, float* out_ptr2, float* out_ptr3, float* out_ptr4, float* out_ptr5);
void avx512_cpp_fused__scaled_dot_product_flash_attention_4dcc881a_12(float* in_out_ptr0, float* in_out_ptr1, const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, const float* in_ptr4, const float* in_ptr5, const bool* in_ptr6, float* out_ptr0);
void avx512_cpp_fused__unsafe_view_add_mul_split_unsqueeze_view_13(float* in_out_ptr0, const float* in_ptr0, const float* in_ptr1, const float* in_ptr2);
void avx512_cpp_fused__unsafe_view_add_logical_not_masked_42d9f4a7_14(float* in_out_ptr0, const bool* in_ptr0, const float* in_ptr1);
void avx512_cpp_fused__scaled_dot_product_flash_attention_4dcc881a_15(float* in_out_ptr0, float* in_out_ptr1, const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, const float* in_ptr4, const float* in_ptr5, const bool* in_ptr6, float* out_ptr0, float* out_ptr1);
void avx512_cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_16(const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, float* out_ptr0, float* out_ptr1, float* out_ptr2);
void avx512_cpp_fused__unsafe_view_gelu_17(float* in_out_ptr0);
void avx512_cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_18(float* in_out_ptr0, const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, const float* in_ptr4, float* out_ptr0, float* out_ptr1, float* out_ptr2);
void avx512_cpp_fused__unsafe_view_add_mul_split_unsqueeze_view_19(float* in_out_ptr0, const float* in_ptr0, const float* in_ptr1, const float* in_ptr2);
void avx512_cpp_fused__scaled_dot_product_flash_attention_4dcc881a_20(float* in_out_ptr0, float* in_out_ptr1, const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, const float* in_ptr4, const float* in_ptr5);
void avx512_cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_21(const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, const float* in_ptr4, const float* in_ptr5, const float* in_ptr6, float* out_ptr0, float* out_ptr1, float* out_ptr2);

// ---- AVX2 kernel 声明 ----
void avx2_cpp_fused__to_copy_arange_cos_exp_logical_not_602cc3c7_0(const float* in_ptr0, const bool* in_ptr1, const float* in_ptr2, float* out_ptr1, float* out_ptr2, float* out_ptr3);
void avx2_cpp_fused__unsafe_view_silu_1(float* in_out_ptr0);
void avx2_cpp_fused__unsafe_view_convolution_logical_no_95ace9c7_2(float* in_out_ptr0, const bool* in_ptr0, float* out_ptr0);
void avx2_cpp_fused_native_layer_norm_transpose_3(const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, float* out_ptr0, float* out_ptr1, float* out_ptr2);
void avx2_cpp_fused__unsafe_view_add_div_linalg_vector_24767cd1_4(float* in_out_ptr0, const float* in_ptr0, const float* in_ptr1, float* out_ptr0, float* out_ptr1);
void avx2_cpp_fused__unsafe_view_add_convolution_transpose_5(float* in_out_ptr0, const float* in_ptr0, float* out_ptr0);
void avx2_cpp_fused_silu_6(float* in_out_ptr0);
void avx2_cpp_fused__to_copy__unsafe_view_add_div_logic_ec4946cc_7(const bool* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, const int64_t* in_ptr4, float* out_ptr0, float* out_ptr1, float* out_ptr2);
void avx2_cpp_fused_logical_not_masked_fill_unsqueeze_8(const bool* in_ptr0, const float* in_ptr1, const float* in_ptr2, float* out_ptr0, float* out_ptr1);
void avx2_cpp_fused__unsafe_view_logical_not_masked_fil_10b04025_9(const bool* in_ptr0, const float* in_ptr1, const float* in_ptr2, float* out_ptr0, float* out_ptr1);
void avx2_cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_10(const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, float* out_ptr0, float* out_ptr1, float* out_ptr2);
void avx2_cpp_fused__unsafe_view_add_cat_mean_mul_neg_p_67fd7d87_11(const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, float* out_ptr0, float* out_ptr1, float* out_ptr2, float* out_ptr3, float* out_ptr4, float* out_ptr5);
void avx2_cpp_fused__scaled_dot_product_flash_attention_4dcc881a_12(float* in_out_ptr0, float* in_out_ptr1, const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, const float* in_ptr4, const float* in_ptr5, const bool* in_ptr6, float* out_ptr0);
void avx2_cpp_fused__unsafe_view_add_mul_split_unsqueeze_view_13(float* in_out_ptr0, const float* in_ptr0, const float* in_ptr1, const float* in_ptr2);
void avx2_cpp_fused__unsafe_view_add_logical_not_masked_42d9f4a7_14(float* in_out_ptr0, const bool* in_ptr0, const float* in_ptr1);
void avx2_cpp_fused__scaled_dot_product_flash_attention_4dcc881a_15(float* in_out_ptr0, float* in_out_ptr1, const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, const float* in_ptr4, const float* in_ptr5, const bool* in_ptr6, float* out_ptr0, float* out_ptr1);
void avx2_cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_16(const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, float* out_ptr0, float* out_ptr1, float* out_ptr2);
void avx2_cpp_fused__unsafe_view_gelu_17(float* in_out_ptr0);
void avx2_cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_18(float* in_out_ptr0, const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, const float* in_ptr4, float* out_ptr0, float* out_ptr1, float* out_ptr2);
void avx2_cpp_fused__unsafe_view_add_mul_split_unsqueeze_view_19(float* in_out_ptr0, const float* in_ptr0, const float* in_ptr1, const float* in_ptr2);
void avx2_cpp_fused__scaled_dot_product_flash_attention_4dcc881a_20(float* in_out_ptr0, float* in_out_ptr1, const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, const float* in_ptr4, const float* in_ptr5);
void avx2_cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_21(const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, const float* in_ptr4, const float* in_ptr5, const float* in_ptr6, float* out_ptr0, float* out_ptr1, float* out_ptr2);

// ---- 无前缀转发（wrapper 调这些）----
void cpp_fused__to_copy_arange_cos_exp_logical_not_602cc3c7_0(const float* in_ptr0, const bool* in_ptr1, const float* in_ptr2, float* out_ptr1, float* out_ptr2, float* out_ptr3) {
    if (!::tvlib::detail::kernel_uses_avx2(0))
        avx512_cpp_fused__to_copy_arange_cos_exp_logical_not_602cc3c7_0(in_ptr0, in_ptr1, in_ptr2, out_ptr1, out_ptr2, out_ptr3);
    else
        avx2_cpp_fused__to_copy_arange_cos_exp_logical_not_602cc3c7_0(in_ptr0, in_ptr1, in_ptr2, out_ptr1, out_ptr2, out_ptr3);
}
void cpp_fused__unsafe_view_silu_1(float* in_out_ptr0) {
    if (!::tvlib::detail::kernel_uses_avx2(1))
        avx512_cpp_fused__unsafe_view_silu_1(in_out_ptr0);
    else
        avx2_cpp_fused__unsafe_view_silu_1(in_out_ptr0);
}
void cpp_fused__unsafe_view_convolution_logical_no_95ace9c7_2(float* in_out_ptr0, const bool* in_ptr0, float* out_ptr0) {
    if (!::tvlib::detail::kernel_uses_avx2(2))
        avx512_cpp_fused__unsafe_view_convolution_logical_no_95ace9c7_2(in_out_ptr0, in_ptr0, out_ptr0);
    else
        avx2_cpp_fused__unsafe_view_convolution_logical_no_95ace9c7_2(in_out_ptr0, in_ptr0, out_ptr0);
}
void cpp_fused_native_layer_norm_transpose_3(const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, float* out_ptr0, float* out_ptr1, float* out_ptr2) {
    if (!::tvlib::detail::kernel_uses_avx2(3))
        avx512_cpp_fused_native_layer_norm_transpose_3(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2);
    else
        avx2_cpp_fused_native_layer_norm_transpose_3(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2);
}
void cpp_fused__unsafe_view_add_div_linalg_vector_24767cd1_4(float* in_out_ptr0, const float* in_ptr0, const float* in_ptr1, float* out_ptr0, float* out_ptr1) {
    if (!::tvlib::detail::kernel_uses_avx2(4))
        avx512_cpp_fused__unsafe_view_add_div_linalg_vector_24767cd1_4(in_out_ptr0, in_ptr0, in_ptr1, out_ptr0, out_ptr1);
    else
        avx2_cpp_fused__unsafe_view_add_div_linalg_vector_24767cd1_4(in_out_ptr0, in_ptr0, in_ptr1, out_ptr0, out_ptr1);
}
void cpp_fused__unsafe_view_add_convolution_transpose_5(float* in_out_ptr0, const float* in_ptr0, float* out_ptr0) {
    if (!::tvlib::detail::kernel_uses_avx2(5))
        avx512_cpp_fused__unsafe_view_add_convolution_transpose_5(in_out_ptr0, in_ptr0, out_ptr0);
    else
        avx2_cpp_fused__unsafe_view_add_convolution_transpose_5(in_out_ptr0, in_ptr0, out_ptr0);
}
void cpp_fused_silu_6(float* in_out_ptr0) {
    if (!::tvlib::detail::kernel_uses_avx2(6))
        avx512_cpp_fused_silu_6(in_out_ptr0);
    else
        avx2_cpp_fused_silu_6(in_out_ptr0);
}
void cpp_fused__to_copy__unsafe_view_add_div_logic_ec4946cc_7(const bool* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, const int64_t* in_ptr4, float* out_ptr0, float* out_ptr1, float* out_ptr2) {
    if (!::tvlib::detail::kernel_uses_avx2(7))
        avx512_cpp_fused__to_copy__unsafe_view_add_div_logic_ec4946cc_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2);
    else
        avx2_cpp_fused__to_copy__unsafe_view_add_div_logic_ec4946cc_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2);
}
void cpp_fused_logical_not_masked_fill_unsqueeze_8(const bool* in_ptr0, const float* in_ptr1, const float* in_ptr2, float* out_ptr0, float* out_ptr1) {
    if (!::tvlib::detail::kernel_uses_avx2(8))
        avx512_cpp_fused_logical_not_masked_fill_unsqueeze_8(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1);
    else
        avx2_cpp_fused_logical_not_masked_fill_unsqueeze_8(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1);
}
void cpp_fused__unsafe_view_logical_not_masked_fil_10b04025_9(const bool* in_ptr0, const float* in_ptr1, const float* in_ptr2, float* out_ptr0, float* out_ptr1) {
    if (!::tvlib::detail::kernel_uses_avx2(9))
        avx512_cpp_fused__unsafe_view_logical_not_masked_fil_10b04025_9(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1);
    else
        avx2_cpp_fused__unsafe_view_logical_not_masked_fil_10b04025_9(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1);
}
void cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_10(const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, float* out_ptr0, float* out_ptr1, float* out_ptr2) {
    if (!::tvlib::detail::kernel_uses_avx2(10))
        avx512_cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_10(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2);
    else
        avx2_cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_10(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2);
}
void cpp_fused__unsafe_view_add_cat_mean_mul_neg_p_67fd7d87_11(const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, float* out_ptr0, float* out_ptr1, float* out_ptr2, float* out_ptr3, float* out_ptr4, float* out_ptr5) {
    if (!::tvlib::detail::kernel_uses_avx2(11))
        avx512_cpp_fused__unsafe_view_add_cat_mean_mul_neg_p_67fd7d87_11(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5);
    else
        avx2_cpp_fused__unsafe_view_add_cat_mean_mul_neg_p_67fd7d87_11(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5);
}
void cpp_fused__scaled_dot_product_flash_attention_4dcc881a_12(float* in_out_ptr0, float* in_out_ptr1, const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, const float* in_ptr4, const float* in_ptr5, const bool* in_ptr6, float* out_ptr0) {
    if (!::tvlib::detail::kernel_uses_avx2(12))
        avx512_cpp_fused__scaled_dot_product_flash_attention_4dcc881a_12(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0);
    else
        avx2_cpp_fused__scaled_dot_product_flash_attention_4dcc881a_12(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0);
}
void cpp_fused__unsafe_view_add_mul_split_unsqueeze_view_13(float* in_out_ptr0, const float* in_ptr0, const float* in_ptr1, const float* in_ptr2) {
    if (!::tvlib::detail::kernel_uses_avx2(13))
        avx512_cpp_fused__unsafe_view_add_mul_split_unsqueeze_view_13(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2);
    else
        avx2_cpp_fused__unsafe_view_add_mul_split_unsqueeze_view_13(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2);
}
void cpp_fused__unsafe_view_add_logical_not_masked_42d9f4a7_14(float* in_out_ptr0, const bool* in_ptr0, const float* in_ptr1) {
    if (!::tvlib::detail::kernel_uses_avx2(14))
        avx512_cpp_fused__unsafe_view_add_logical_not_masked_42d9f4a7_14(in_out_ptr0, in_ptr0, in_ptr1);
    else
        avx2_cpp_fused__unsafe_view_add_logical_not_masked_42d9f4a7_14(in_out_ptr0, in_ptr0, in_ptr1);
}
void cpp_fused__scaled_dot_product_flash_attention_4dcc881a_15(float* in_out_ptr0, float* in_out_ptr1, const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, const float* in_ptr4, const float* in_ptr5, const bool* in_ptr6, float* out_ptr0, float* out_ptr1) {
    if (!::tvlib::detail::kernel_uses_avx2(15))
        avx512_cpp_fused__scaled_dot_product_flash_attention_4dcc881a_15(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1);
    else
        avx2_cpp_fused__scaled_dot_product_flash_attention_4dcc881a_15(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1);
}
void cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_16(const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, float* out_ptr0, float* out_ptr1, float* out_ptr2) {
    if (!::tvlib::detail::kernel_uses_avx2(16))
        avx512_cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_16(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr2);
    else
        avx2_cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_16(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr2);
}
void cpp_fused__unsafe_view_gelu_17(float* in_out_ptr0) {
    if (!::tvlib::detail::kernel_uses_avx2(17))
        avx512_cpp_fused__unsafe_view_gelu_17(in_out_ptr0);
    else
        avx2_cpp_fused__unsafe_view_gelu_17(in_out_ptr0);
}
void cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_18(float* in_out_ptr0, const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, const float* in_ptr4, float* out_ptr0, float* out_ptr1, float* out_ptr2) {
    if (!::tvlib::detail::kernel_uses_avx2(18))
        avx512_cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_18(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2);
    else
        avx2_cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_18(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2);
}
void cpp_fused__unsafe_view_add_mul_split_unsqueeze_view_19(float* in_out_ptr0, const float* in_ptr0, const float* in_ptr1, const float* in_ptr2) {
    if (!::tvlib::detail::kernel_uses_avx2(19))
        avx512_cpp_fused__unsafe_view_add_mul_split_unsqueeze_view_19(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2);
    else
        avx2_cpp_fused__unsafe_view_add_mul_split_unsqueeze_view_19(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2);
}
void cpp_fused__scaled_dot_product_flash_attention_4dcc881a_20(float* in_out_ptr0, float* in_out_ptr1, const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, const float* in_ptr4, const float* in_ptr5) {
    if (!::tvlib::detail::kernel_uses_avx2(20))
        avx512_cpp_fused__scaled_dot_product_flash_attention_4dcc881a_20(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5);
    else
        avx2_cpp_fused__scaled_dot_product_flash_attention_4dcc881a_20(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5);
}
void cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_21(const float* in_ptr0, const float* in_ptr1, const float* in_ptr2, const float* in_ptr3, const float* in_ptr4, const float* in_ptr5, const float* in_ptr6, float* out_ptr0, float* out_ptr1, float* out_ptr2) {
    if (!::tvlib::detail::kernel_uses_avx2(21))
        avx512_cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_21(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, out_ptr2);
    else
        avx2_cpp_fused__unsafe_view_add_mul_native_layer_n_011f9786_21(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, out_ptr2);
}

} // extern "C"
