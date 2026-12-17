export module voc.foundation.text;
import std;

// 文本工具：UTF-8/GBK 互转、UTF-8 校验、文件读写、格式化。
// 工程内所有字符串一律 UTF-8；只有 Win32 API 边界才转 UTF-16。

export namespace voc {

std::string trim_copy(std::string_view s);
bool is_valid_utf8(std::string_view s);
std::string gbk_to_utf8(std::string_view s);

std::optional<std::string> try_read_text_file(const std::string& path);
std::string read_text_file(const std::string& path);              // BOM/UTF-8/GBK 自动识别
bool write_text_file(const std::string& path, std::string_view utf8);
bool append_text_file(const std::string& path, std::string_view utf8);

std::size_t utf8_count(std::string_view s);
// 读一个 UTF-8 码点并前进 i（非法序列按 1 字节吞掉，返回 U+FFFD）
std::uint32_t utf8_next(std::string_view s, std::size_t& i);
std::wstring utf8_to_wide(std::string_view s);
std::string wide_to_utf8(std::wstring_view w);
// UTF-8 → 系统 ANSI 代码页（torch / sentencepiece 等窄字符文件 API 需要）
std::string utf8_to_ansi(std::string_view s);
std::string shorten_utf8(std::string_view s, std::size_t max_chars);

// 秒 → "1:23.4" / "12.3s" 之类的紧凑显示
std::string format_clock(double seconds);
std::string format_bytes(std::uint64_t bytes);
std::string format_stamp(std::int64_t unix_seconds, const char* pattern = "%Y-%m-%d %H:%M");

} // namespace voc
