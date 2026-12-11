module;

#include <windows.h>

module tvlib.runtime;
import std;
import tvlib.support;

extern "C++" {
namespace tvlib::detail {
namespace {

std::string normalize_sep(std::string p) {
    std::replace(p.begin(), p.end(), '/', '\\');
    while (p.size() > 3 && (p.back() == '\\' || p.back() == '/')) p.pop_back();
    return p;
}

DWORD attributes_of(const std::string& path) {
    return GetFileAttributesW(utf8_to_wide(path).c_str());
}

} // namespace

std::filesystem::path to_path(std::string_view utf8) {
    return std::filesystem::path(utf8_to_wide(std::string(utf8)));
}

std::string path_parent(const std::string& p) {
    const std::string n = normalize_sep(p);
    const std::size_t pos = n.find_last_of("\\");
    if (pos == std::string::npos) return {};
    if (pos == 2 && n.size() > 1 && n[1] == ':') return n.substr(0, 3);
    return n.substr(0, pos);
}

bool is_directory(const std::string& p) {
    const DWORD a = attributes_of(p);
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY) != 0;
}

bool ensure_directory(const std::string& p) {
    if (p.empty()) return false;
    if (is_directory(p)) return true;
    const int n = CreateDirectoryW(utf8_to_wide(p).c_str(), nullptr);
    return n != 0 || GetLastError() == ERROR_ALREADY_EXISTS;
}

} // namespace tvlib::detail
} // extern "C++"
