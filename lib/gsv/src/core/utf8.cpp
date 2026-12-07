// ============================================================================
// gsv_cpp —— src/core/utf8.cpp
// ============================================================================
#include "core/utf8.hpp"

#include <windows.h>

#include <stdexcept>
#include <string>
#include <system_error>

namespace gsv::utf8 {
namespace {

std::wstring utf8_to_wide(std::string_view text) {
    if (text.empty()) {
        return {};
    }
    const int src_len = static_cast<int>(text.size());
    const int len = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), src_len, nullptr, 0);
    if (len <= 0) {
        throw std::system_error(::GetLastError(), std::system_category(), "MultiByteToWideChar(UTF-8) 失败");
    }
    std::wstring wide(static_cast<std::size_t>(len), L'\0');
    (void)::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), src_len, wide.data(), len);
    return wide;
}

std::string wide_to_codepage(const std::wstring& wide, unsigned int code_page, DWORD flags) {
    if (wide.empty()) {
        return {};
    }
    const int src_len = static_cast<int>(wide.size());
    const int len = ::WideCharToMultiByte(code_page, flags, wide.data(), src_len, nullptr, 0, nullptr, nullptr);
    if (len <= 0) {
        throw std::system_error(::GetLastError(), std::system_category(), "WideCharToMultiByte 失败");
    }
    std::string narrow(static_cast<std::size_t>(len), '\0');
    (void)::WideCharToMultiByte(code_page, flags, wide.data(), src_len, narrow.data(), len, nullptr, nullptr);
    return narrow;
}

}  // namespace

std::filesystem::path to_path(std::string_view text) { return std::filesystem::path(utf8_to_wide(text)); }

std::filesystem::path to_path(const char* text) { return to_path(std::string_view(text == nullptr ? "" : text)); }

std::filesystem::path to_path(const std::string& text) { return to_path(std::string_view(text)); }

std::string to_utf8(const std::filesystem::path& path) {
    // 非 Windows 由 path::value_type 决定；本工程只支持 Windows，这里显式用宽字符转换。
    return wide_to_codepage(path.wstring(), CP_UTF8, 0);
}

std::string to_ansi(const std::filesystem::path& path) {
    return wide_to_codepage(path.wstring(), CP_ACP, WC_NO_BEST_FIT_CHARS);
}

}  // namespace gsv::utf8
