#pragma once
// 台词规范化与时长估计：清洗引号/空白/大小写，按字符数估算语音时长。
#include <cstdint>
#include <string>
#include <string_view>

namespace tvlib::detail::text {

// 读一个 UTF-8 码点并前进 i（调用方保证 i < s.size()；非法序列按 1 字节吞掉）
std::uint32_t next_code_point(std::string_view s, std::size_t& i);

// 台词清洗：弯引号/省略号/全角括号 → 空格，连续空白压成一个空格，ASCII 大写转小写。
// 模型训练语料是小写 + 空格分隔，规范化能显著减少异常停顿。
std::string normalize(std::string_view in);

// 估算语音时长（秒）：中文 0.21s/字、英文 0.082s/字符，超出 max_seconds 时截断。
double approx_seconds(std::string_view text, double max_seconds);

} // namespace tvlib::detail::text
