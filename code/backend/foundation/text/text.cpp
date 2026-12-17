module;
#include <windows.h>

#include <cstdio>
#include <ctime>

module voc.foundation.text;
import std;

namespace voc {
namespace {
bool is_ws(unsigned char c) {
	return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}
} // namespace

std::string trim_copy(std::string_view s) {
	std::size_t a = 0, b = s.size();
	while (a < b && is_ws(static_cast<unsigned char>(s[a]))) ++a;
	while (b > a && is_ws(static_cast<unsigned char>(s[b - 1]))) --b;
	return std::string(s.substr(a, b - a));
}

bool is_valid_utf8(std::string_view s) {
	std::size_t i = 0;
	while (i < s.size()) {
		const unsigned char c = static_cast<unsigned char>(s[i]);
		if (c < 0x80) { ++i; continue; }
		int len = 0;
		if (c >= 0xC2 && c <= 0xDF) len = 2;
		else if (c >= 0xE0 && c <= 0xEF) len = 3;
		else if (c >= 0xF0 && c <= 0xF4) len = 4;
		else return false;
		if (i + static_cast<std::size_t>(len) > s.size()) return false;
		for (int k = 1; k < len; ++k)
			if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return false;
		if (len == 3) {
			const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
			if (c == 0xE0 && c1 < 0xA0) return false;
			if (c == 0xED && c1 >= 0xA0) return false;
		}
		if (len == 4) {
			const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
			if (c == 0xF0 && c1 < 0x90) return false;
			if (c == 0xF4 && c1 >= 0x90) return false;
		}
		i += static_cast<std::size_t>(len);
	}
	return true;
}

std::wstring utf8_to_wide(std::string_view s) {
	if (s.empty()) return {};
	const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
	if (n <= 0) return {};
	std::wstring w(static_cast<std::size_t>(n), L'\0');
	MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
	return w;
}

std::string wide_to_utf8(std::wstring_view w) {
	if (w.empty()) return {};
	const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
	if (n <= 0) return {};
	std::string s(static_cast<std::size_t>(n), '\0');
	WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
	return s;
}

std::string utf8_to_ansi(std::string_view s) {
	if (s.empty()) return {};
	const std::wstring w = utf8_to_wide(s);
	if (w.empty()) return {};
	const int n = WideCharToMultiByte(CP_ACP, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
	if (n <= 0) return std::string(s);
	std::string out(static_cast<std::size_t>(n), '\0');
	WideCharToMultiByte(CP_ACP, 0, w.data(), static_cast<int>(w.size()), out.data(), n, nullptr, nullptr);
	return out;
}

std::string gbk_to_utf8(std::string_view s) {
	if (s.empty()) return {};
	const int wn = MultiByteToWideChar(936, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
	if (wn <= 0) return std::string(s);
	std::wstring w(static_cast<std::size_t>(wn), L'\0');
	MultiByteToWideChar(936, 0, s.data(), static_cast<int>(s.size()), w.data(), wn);
	return wide_to_utf8(w);
}

std::optional<std::string> try_read_text_file(const std::string& path) {
	std::ifstream f(utf8_to_wide(path), std::ios::binary);
	if (!f) return {};
	std::string bytes;
	char chunk[8192];
	while (f) {
		f.read(chunk, sizeof(chunk));
		bytes.append(chunk, static_cast<std::size_t>(f.gcount()));
	}
	if (f.bad() || !f.eof()) return std::nullopt;
	if (bytes.size() >= 3 && static_cast<unsigned char>(bytes[0]) == 0xEF
		&& static_cast<unsigned char>(bytes[1]) == 0xBB && static_cast<unsigned char>(bytes[2]) == 0xBF)
		bytes.erase(0, 3);
	else if (bytes.size() >= 2 && static_cast<unsigned char>(bytes[0]) == 0xFF
		&& static_cast<unsigned char>(bytes[1]) == 0xFE)
		bytes = wide_to_utf8(std::wstring_view(reinterpret_cast<const wchar_t*>(bytes.data() + 2),
			(bytes.size() - 2) / 2));
	if (is_valid_utf8(bytes)) return bytes;
	return gbk_to_utf8(bytes);
}

std::string read_text_file(const std::string& path) {
	return try_read_text_file(path).value_or(std::string{});
}

bool append_text_file(const std::string& path, std::string_view utf8) {
	std::ofstream f(utf8_to_wide(path), std::ios::binary | std::ios::app);
	if (!f) return false;
	f.write(utf8.data(), static_cast<std::streamsize>(utf8.size()));
	return static_cast<bool>(f);
}

bool write_text_file(const std::string& path, std::string_view utf8) {
	std::ofstream f(utf8_to_wide(path), std::ios::binary | std::ios::trunc);
	if (!f) return false;
	f.write(utf8.data(), static_cast<std::streamsize>(utf8.size()));
	return static_cast<bool>(f);
}

std::uint32_t utf8_next(std::string_view s, std::size_t& i) {
	const auto c = static_cast<unsigned char>(s[i]);
	if (c < 0x80) { ++i; return c; }
	if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
		auto cp = static_cast<std::uint32_t>(c & 0x1F);
		cp = (cp << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
		i += 2;
		return cp;
	}
	if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
		auto cp = static_cast<std::uint32_t>(c & 0x0F);
		cp = (cp << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
		cp = (cp << 6) | (static_cast<unsigned char>(s[i + 2]) & 0x3F);
		i += 3;
		return cp;
	}
	if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
		auto cp = static_cast<std::uint32_t>(c & 0x07);
		cp = (cp << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
		cp = (cp << 6) | (static_cast<unsigned char>(s[i + 2]) & 0x3F);
		cp = (cp << 6) | (static_cast<unsigned char>(s[i + 3]) & 0x3F);
		i += 4;
		return cp;
	}
	++i;
	return 0xFFFD;
}

std::size_t utf8_count(std::string_view s) {
	std::size_t n = 0;
	for (const char ch : s)
		if ((static_cast<unsigned char>(ch) & 0xC0) != 0x80) ++n;
	return n;
}

std::string shorten_utf8(std::string_view s, std::size_t max_chars) {
	if (max_chars == 0) return {};
	std::size_t count = 0, cut = s.size(), i = 0;
	while (i < s.size()) {
		const unsigned char c = static_cast<unsigned char>(s[i]);
		std::size_t len = 1;
		if ((c & 0xE0) == 0xC0) len = 2;
		else if ((c & 0xF0) == 0xE0) len = 3;
		else if ((c & 0xF8) == 0xF0) len = 4;
		if (count == max_chars) { cut = i; break; }
		++count;
		i += len;
	}
	if (cut >= s.size()) return std::string(s);
	return std::string(s.substr(0, cut)) + "...";
}

std::string format_clock(double seconds) {
	if (seconds < 0) seconds = 0;
	const int total = static_cast<int>(seconds + 0.5);
	const int m = total / 60;
	const int s = total % 60;
	char buf[32];
	if (m > 0) std::snprintf(buf, sizeof(buf), "%d:%02d", m, s);
	else std::snprintf(buf, sizeof(buf), "%ds", s);
	return buf;
}

std::string format_bytes(std::uint64_t bytes) {
	char buf[48];
	if (bytes >= 1024ull * 1024ull)
		std::snprintf(buf, sizeof(buf), "%.1f MB", static_cast<double>(bytes) / (1024.0 * 1024.0));
	else if (bytes >= 1024)
		std::snprintf(buf, sizeof(buf), "%.0f KB", static_cast<double>(bytes) / 1024.0);
	else
		std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
	return buf;
}

std::string format_stamp(std::int64_t unix_seconds, const char* pattern) {
	const std::time_t t = static_cast<std::time_t>(unix_seconds);
	std::tm tm{};
	localtime_s(&tm, &t);
	char buf[64];
	std::strftime(buf, sizeof(buf), pattern, &tm);
	return buf;
}

} // namespace voc
