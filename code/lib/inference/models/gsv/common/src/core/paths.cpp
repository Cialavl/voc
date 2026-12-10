// ============================================================================
// gsv_cpp —— src/core/paths.cpp
// ============================================================================
#include "core/paths.hpp"

#include <windows.h>

#include <string>
#include <system_error>
#include <vector>

namespace gsv::core {
namespace {

std::filesystem::path module_file_name() {
    std::vector<wchar_t> buffer(1024);
    for (;;) {
        const DWORD length = ::GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (length == 0) {
            throw std::system_error(::GetLastError(), std::system_category(), "GetModuleFileNameW 失败");
        }
        if (length < buffer.size()) {
            return std::filesystem::path(std::wstring(buffer.data(), length));
        }
        buffer.resize(buffer.size() * 2);
    }
}

bool is_project_root(const std::filesystem::path& dir) {
    std::error_code ec;
    return std::filesystem::exists(dir / "CMakeLists.txt", ec) &&
           std::filesystem::is_directory(dir / "out" / "models", ec);
}

bool has_cmake_lists(const std::filesystem::path& dir) {
    std::error_code ec;
    return std::filesystem::exists(dir / "CMakeLists.txt", ec);
}

}  // namespace

std::filesystem::path executable_path() { return module_file_name(); }

std::filesystem::path executable_dir() { return module_file_name().parent_path(); }

std::filesystem::path project_root() {
    const std::filesystem::path exe_dir = executable_dir();
    std::filesystem::path cursor = exe_dir;
    for (int depth = 0; depth < 6 && !cursor.empty(); ++depth) {
        if (is_project_root(cursor)) {
            return cursor;
        }
        if (!cursor.has_parent_path()) {
            break;
        }
        cursor = cursor.parent_path();
    }
    cursor = exe_dir;
    for (int depth = 0; depth < 6 && !cursor.empty(); ++depth) {
        if (has_cmake_lists(cursor)) {
            return cursor;
        }
        if (!cursor.has_parent_path()) {
            break;
        }
        cursor = cursor.parent_path();
    }
    return exe_dir;
}

std::filesystem::path default_models_dir(std::string_view version) {
    const std::filesystem::path from_root = project_root() / "out" / "models" / std::string(version);
    std::error_code ec;
    if (std::filesystem::is_directory(from_root, ec)) {
        return from_root;
    }
    const std::filesystem::path from_cwd = std::filesystem::current_path(ec) / "out" / "models" / std::string(version);
    if (!ec && std::filesystem::is_directory(from_cwd, ec)) {
        return from_cwd;
    }
    return from_root;
}

std::filesystem::path clean_input_path(const std::filesystem::path& raw) {
    const auto text = raw.wstring();
    constexpr auto trim = L" '\"\r\n\u202a";
    const auto begin = text.find_first_not_of(trim);
    if (begin == text.npos) return {};
    std::filesystem::path path(text.substr(begin, text.find_last_not_of(trim) - begin + 1));
    path.make_preferred();
    while (path.has_relative_path() && !path.has_filename()) path = path.parent_path();
    return path;
}

std::filesystem::path resolve_output_path(const std::filesystem::path& raw) {
    if (raw.is_absolute()) {
        return raw;
    }
    std::error_code ec;
    const std::filesystem::path cwd = std::filesystem::current_path(ec);
    if (ec) {
        return raw;
    }
    return cwd / raw;
}

}  // namespace gsv::core
