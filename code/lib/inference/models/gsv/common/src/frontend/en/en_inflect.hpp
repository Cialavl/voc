// ============================================================================
// src/frontend/en/en_inflect.hpp —— inflect 7.6.0 数字读法的受控移植
//
// 只移植 GPT-SoVITS/text/en_normalization/expend.py 用到的调用组合：
//   number_to_words(num) / number_to_words(num, andword="") /
//   number_to_words(num, andword="", zero="oh", group=2) / ordinal(num|word)
// 其余参数（comma=","、decimal="point"、one="one"、threshold=None）固定为默认值。
// 与 Python 一致：数字超过 inflect 的 mill 表（12 项，~10^36）返回 Error。
// ============================================================================
#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "frontend/frontend_types.hpp"

namespace gsv::frontend::en {

// 对应 inflect.engine().number_to_words(num, group=group, andword=andword, zero=zero)。
// num 为十进制数字串（可带 2 字符序数后缀 st/nd/rd/th，与 expand_ordinal 的入参一致）。
std::optional<Error> inflect_number_to_words(std::string_view num, int group, std::string_view andword,
                                             std::string_view zero, std::string* out);

// 对应 inflect.engine().ordinal(num)：num 为数字串时补 "st/nd/rd/th"；
// 为英文数词串（如 "three"）时转成 third/first/...。
std::optional<Error> inflect_ordinal(std::string_view num, std::string* out);

}  // namespace gsv::frontend::en
