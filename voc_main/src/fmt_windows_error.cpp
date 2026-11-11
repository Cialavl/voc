// fmt_windows_error.cpp
// torch_cuda.lib(c10_cuda driver_api.cpp) 会引用 fmt 的 vwindows_error，
// 而 torch_cpu.lib 里已经内嵌了 fmt 的大部分实现（再链 fmt.lib 会重复定义）。
// 这里只补这一个符号，避免链接 fmt.lib。

#include <fmt/format.h>

#include <string>
#include <system_error>

namespace fmt {
inline namespace v12 {

std::system_error vwindows_error(int error_code, string_view fmt_str, format_args args) {
    std::string message = fmt::vformat(fmt_str, args);
    return std::system_error(error_code, std::system_category(), message);
}

}  // namespace v12
}  // namespace fmt
