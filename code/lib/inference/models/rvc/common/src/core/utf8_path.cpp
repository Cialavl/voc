#include "rvc/core/utf8_path.hpp"
#include "rvc/core/output_path.hpp"

#if defined(_WIN32)
#include <windows.h>
#endif

#include <string>

namespace rvc::core {

std::filesystem::path utf8_path(std::string_view text) {
    if (text.empty()) {
        return {};
    }
#if defined(_WIN32)
    const int narrow_size = static_cast<int>(text.size());
    const int wide_size = MultiByteToWideChar(CP_UTF8, 0, text.data(), narrow_size, nullptr, 0);
    if (wide_size <= 0) {
        return std::filesystem::path(std::string(text));   // 非法 UTF-8：退回原生解释
    }
    std::wstring wide(static_cast<std::size_t>(wide_size), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), narrow_size, wide.data(), wide_size);
    return std::filesystem::path(wide);
#else
    return std::filesystem::path(std::string(text));
#endif
}

bool OutputPathLess::operator()(const std::filesystem::path& left,
                                const std::filesystem::path& right) const {
#if defined(_WIN32)
    const auto comparison = CompareStringOrdinal(left.c_str(), -1, right.c_str(), -1, TRUE);
    if (comparison != 0) return comparison == CSTR_LESS_THAN;
#endif
    return left < right;
}

}  // namespace rvc::core
