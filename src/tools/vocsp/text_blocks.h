#pragma once
// 台词文本处理：空行分块、入库前规范化、相似度用的去标点归一。
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace voc::vocsp {

// 按空行分段（等价 re.split(r'\n\s*\n', text.strip())）
std::vector<std::string> split_blocks(std::string_view text);

// 入库文本：ASCII 小写、弯引号/书名号→空格、连续空白压成一个空格
std::string normalize_text(std::string_view text);

// 匹配用：去掉空白、ASCII 标点与 CJK/全角标点区间
std::string clean_for_match(std::string_view text);

// 清理后的码点数（等价 Python len(clean_for_match(x))）
std::int64_t count_chars(std::string_view text);

} // namespace voc::vocsp
