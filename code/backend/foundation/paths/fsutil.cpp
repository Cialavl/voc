module;
#include <windows.h>


module voc.foundation.paths;
import std;
import voc.foundation.text;

namespace voc {
namespace {

std::int64_t filetime_to_unix(const FILETIME& ft) {
	ULARGE_INTEGER u{};
	u.LowPart = ft.dwLowDateTime;
	u.HighPart = ft.dwHighDateTime;
	constexpr std::int64_t kEpochDiff = 116444736000000000LL;   // 1601-01-01 → 1970-01-01（100ns）
	return static_cast<std::int64_t>((u.QuadPart - kEpochDiff) / 10000000LL);
}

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

// 输出尚不存在时也要去重，不能依赖进程的 C locale 或现有文件句柄。
std::string path_case_key(std::wstring_view path) {
	if (path.empty()) return {};
	const auto map = [&](wchar_t* buffer, int capacity) {
		return LCMapStringEx(LOCALE_NAME_INVARIANT, LCMAP_UPPERCASE, path.data(),
			static_cast<int>(path.size()), buffer, capacity, nullptr, nullptr, 0);
	};
	const int length = map(nullptr, 0);
	if (!length) throw std::system_error(GetLastError(), std::system_category(), "路径大小写映射失败");
	std::wstring key(length, L'\0');
	if (!map(key.data(), length)) throw std::system_error(GetLastError(), std::system_category(), "路径大小写映射失败");
	return wide_to_utf8(key);
}

std::string exe_directory() {
	wchar_t buf[MAX_PATH * 2]{};
	const DWORD len = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(std::size(buf)));
	if (len == 0) return {};
	std::wstring dir(buf, len);
	const std::size_t pos = dir.find_last_of(L"\\/");
	if (pos == std::wstring::npos) return wide_to_utf8(dir);
	return wide_to_utf8(dir.substr(0, pos));
}

std::string path_join(const std::string& a, const std::string& b) {
	if (a.empty()) return normalize_sep(b);
	if (b.empty()) return normalize_sep(a);
	std::string out = a;
	const char last = out.back();
	if (last != '\\' && last != '/') out += '\\';
	return normalize_sep(out + b);
}

std::string path_parent(const std::string& p) {
	const std::string n = normalize_sep(p);
	const std::size_t pos = n.find_last_of("\\");
	if (pos == std::string::npos) return {};
	if (pos == 2 && n.size() > 1 && n[1] == ':') return n.substr(0, 3);
	return n.substr(0, pos);
}

std::string path_filename(const std::string& p) {
	const std::string n = normalize_sep(p);
	const std::size_t pos = n.find_last_of("\\");
	return pos == std::string::npos ? n : n.substr(pos + 1);
}

std::string path_stem(const std::string& p) {
	const std::string f = path_filename(p);
	const std::size_t pos = f.find_last_of('.');
	return pos == std::string::npos ? f : f.substr(0, pos);
}

std::string path_extension(const std::string& p) {
	const std::string f = path_filename(p);
	const std::size_t pos = f.find_last_of('.');
	if (pos == std::string::npos) return {};
	std::string ext = f.substr(pos);
	std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
	return ext;
}

bool path_exists(const std::string& p) {
	if (p.empty()) return false;
	return attributes_of(p) != INVALID_FILE_ATTRIBUTES;
}

bool is_directory(const std::string& p) {
	const DWORD a = attributes_of(p);
	return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY) != 0;
}

bool ensure_directory(const std::string& path) {
    if (path.empty()) return false;
    std::error_code error;
    const auto directory = to_path(path);
    std::filesystem::create_directories(directory, error);
    return !error && std::filesystem::is_directory(directory, error);
}

std::vector<DirEntry> list_directory(const std::string& dir) {
	std::vector<DirEntry> out;
	if (dir.empty()) return out;
	WIN32_FIND_DATAW fd{};
	const std::wstring pattern = utf8_to_wide(path_join(dir, "*"));
	HANDLE h = FindFirstFileW(pattern.c_str(), &fd);
	if (h == INVALID_HANDLE_VALUE) return out;
	do {
		const std::wstring name(fd.cFileName);
		if (name == L"." || name == L"..") continue;
		DirEntry e;
		e.name = wide_to_utf8(name);
		e.path = path_join(dir, e.name);
		e.directory = (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
		e.size = (static_cast<std::uint64_t>(fd.nFileSizeHigh) << 32) | fd.nFileSizeLow;
		e.write_time = filetime_to_unix(fd.ftLastWriteTime);
		out.push_back(std::move(e));
	} while (FindNextFileW(h, &fd));
	FindClose(h);
	return out;
}

std::uint64_t file_size(const std::string& path) {
	WIN32_FILE_ATTRIBUTE_DATA data{};
	if (!GetFileAttributesExW(utf8_to_wide(path).c_str(), GetFileExInfoStandard, &data)) return 0;
	return (static_cast<std::uint64_t>(data.nFileSizeHigh) << 32) | data.nFileSizeLow;
}

std::string find_workspace_root() {
	const auto exe = exe_directory();
	auto workspace = [](const std::string& dir) {
		return is_directory(path_join(dir, "input")) || is_directory(path_join(dir, "voices")) ||
			is_directory(path_join(dir, "models")) || path_exists(path_join(dir, "config/settings.ini"));
	};
	// An out/bin build or dist/voc package can contain fallback resources of its own.
	// Prefer its workspace, but do not escape a standalone portable installation.
	auto parent = path_parent(exe);
	if (path_filename(exe) == "bin" && path_filename(path_parent(parent)) == "out")
		parent = path_parent(parent); // out/<config>/bin
	if ((path_filename(exe) == "bin" && path_filename(parent) == "out") ||
		(path_filename(exe) == "voc" && path_filename(parent) == "dist")) {
		const auto root = path_parent(parent);
		if (workspace(root) || is_directory(path_join(root, "code/backend"))) return root;
	}
	std::string legacy;
	auto probe = exe;
	for (int i = 0; i < 8 && !probe.empty(); ++i) {
		if (workspace(probe)) return probe;
		if (legacy.empty() && is_directory(path_join(probe, "exported_models")) &&
			is_directory(path_join(probe, "audio_text"))) legacy = probe;
		const auto next = path_parent(probe);
		if (next == probe) break;
		probe = next;
	}
	return legacy.empty() ? exe : legacy;
}

} // namespace voc
