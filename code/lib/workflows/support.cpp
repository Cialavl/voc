#include "lib/workflows/support.h"
#include "lib/foundation/text/text.h"
#include <chrono>
#include <windows.h>

namespace voc {
// 读取环境变量并以 UTF-8 返回：CRT 的 getenv 会把中文按 ANSI（GBK）转成窄字节，
// 直接当 UTF-8 用会打不开中文路径；这里统一用宽字符读取再转 UTF-8。
std::string env_utf8(const char *name) {
    const std::wstring wide_name = utf8_to_wide(name);
    wchar_t buffer[32768];
    const DWORD length =
        GetEnvironmentVariableW(wide_name.c_str(), buffer, static_cast<DWORD>(std::size(buffer)));
    if (length == 0 || length >= std::size(buffer))
        return {};
    return wide_to_utf8(std::wstring_view(buffer, length));
}

double now_since_start() {
    using Clock = std::chrono::steady_clock;
    static const auto origin = Clock::now();
    return std::chrono::duration<double>(Clock::now() - origin).count();
}
} // namespace voc
