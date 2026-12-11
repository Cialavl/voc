module;
// ============================================================================
// src/frontend/zh/zh_internal.cpp —— 字符类判定的零散实现
// ============================================================================

module gsv.frontend;
import std;
import gsv.frontend.zh;

extern "C++" {
namespace gsv::frontend::zh {

bool is_py_space(char32_t cp) noexcept {
    switch (cp) {
        case 0x09: case 0x0A: case 0x0B: case 0x0C: case 0x0D: case 0x20:
        case 0x85: case 0xA0: case 0x1680: case 0x2028: case 0x2029:
        case 0x202F: case 0x205F: case 0x3000:
            return true;
        default:
            return cp >= 0x2000 && cp <= 0x200A;
    }
}

bool is_py_numeric(char32_t cp) noexcept {
    // Python str.isnumeric() 在 CJK 基本区里为 True 的 54 个码点（实测 python3.11：
    // [c for c in range(0x4E00,0x9FA6) if chr(c).isnumeric()]），外加 〇(U+3007)。
    // tone_sandhi._yi_sandhi / _neural_sandhi 的“数字串/量词”判定依赖它。
    static constexpr std::array<char32_t, 55> kCjkNumeric = {{
        0x3007, 0x4E00, 0x4E03, 0x4E07, 0x4E09, 0x4E5D, 0x4E8C, 0x4E94, 0x4E96, 0x4EBF,
        0x4EC0, 0x4EDF, 0x4EE8, 0x4F0D, 0x4F70, 0x5104, 0x5146, 0x5169, 0x516B, 0x516D,
        0x5341, 0x5343, 0x5344, 0x5345, 0x534C, 0x53C1, 0x53C2, 0x53C3, 0x53C4, 0x56DB,
        0x58F1, 0x58F9, 0x5E7A, 0x5EFE, 0x5EFF, 0x5F0C, 0x5F0D, 0x5F0E, 0x5F10, 0x62FE,
        0x634C, 0x67D2, 0x6F06, 0x7396, 0x767E, 0x8086, 0x842C, 0x8CAE, 0x8CB3, 0x8D30,
        0x9621, 0x9646, 0x964C, 0x9678, 0x96F6,
    }};
    {
        std::size_t lo = 0;
        std::size_t hi = kCjkNumeric.size();
        while (lo < hi) {
            const std::size_t mid = lo + (hi - lo) / 2;
            if (kCjkNumeric[mid] < cp) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < kCjkNumeric.size() && kCjkNumeric[lo] == cp) {
            return true;
        }
    }
    // Python str.isnumeric() 的常用子集：ASCII/全角数字、上标/下标/分数、带圈数字。
    if (cp >= U'0' && cp <= U'9') {
        return true;
    }
    if (cp >= 0xFF10 && cp <= 0xFF19) {
        return true;
    }
    if (cp >= 0x00B2 && cp <= 0x00B3) {  // ² ³
        return true;
    }
    if (cp == 0x00B9 || cp == 0x00BC || cp == 0x00BD || cp == 0x00BE) {  // ¹ ¼ ½ ¾
        return true;
    }
    if (cp >= 0x2070 && cp <= 0x2079) {  // ⁰..⁹
        return true;
    }
    if (cp >= 0x2080 && cp <= 0x2089) {  // ₀..₉
        return true;
    }
    if (cp >= 0x2150 && cp <= 0x2189) {  // 分数 / 罗马数字
        return true;
    }
    if (cp >= 0x2460 && cp <= 0x249B) {  // ①..⑳
        return true;
    }
    if (cp >= 0x24EA && cp <= 0x24FF) {
        return true;
    }
    if (cp >= 0x2776 && cp <= 0x2793) {
        return true;
    }
    if (cp >= 0x3192 && cp <= 0x3195) {
        return true;
    }
    if (cp >= 0x3220 && cp <= 0x3229) {
        return true;
    }
    if (cp >= 0x3251 && cp <= 0x325F) {
        return true;
    }
    if (cp >= 0x3280 && cp <= 0x3289) {
        return true;
    }
    if (cp >= 0x32B1 && cp <= 0x32BF) {
        return true;
    }
    return false;
}

}  // namespace gsv::frontend::zh
} // extern "C++"
