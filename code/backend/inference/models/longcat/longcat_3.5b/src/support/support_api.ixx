export module tvlib.support;
import std;

export extern "C++" {

// 路径工具（库内部）：全部以 UTF-8 string 表示，内部用 Win32 宽字符 API，避免 ANSI 代码页乱码。

namespace tvlib::detail {

// UTF-8 → std::filesystem::path。
// 注意：fs::path(std::string) 会按 ANSI(GBK) 解读，中文路径必须走这个函数。
std::filesystem::path to_path(std::string_view utf8);

std::string path_parent(const std::string& p);
bool is_directory(const std::string& p);
bool ensure_directory(const std::string& p);

} // namespace tvlib::detail

// 文本工具（库内部）：UTF-8/GBK 互转、UTF-8 校验、文件读取、编码计数。
// 库内所有字符串一律 UTF-8；只有 Win32 API 边界才转 UTF-16。

namespace tvlib::detail {

std::string trim_copy(std::string_view s);
bool is_valid_utf8(std::string_view s);
std::string gbk_to_utf8(std::string_view s);

std::string read_text_file(const std::string& path);   // BOM/UTF-8/GBK 自动识别

std::size_t utf8_count(std::string_view s);

std::wstring utf8_to_wide(std::string_view s);
std::string wide_to_utf8(std::wstring_view w);

} // namespace tvlib::detail

}
