module;
#include <windows.h>
module voc.workflows.app_log;
import std;
import voc.foundation.paths;

namespace voc {

namespace {

double default_log_clock() {
	using Clock = std::chrono::steady_clock;
	static const auto origin = Clock::now();
	return std::chrono::duration<double>(Clock::now() - origin).count();
}

} // namespace

double AppLog::now() const {
	return clock_ ? clock_() : default_log_clock();
}

void AppLog::append_log(std::string text, int level) {
	// 无控制台窗口时的排查手段：VOC_LOG_FILE=<路径> 把运行日志同步落到文件
	static const auto log_path = [] {
		std::wstring path(32768, L'\0');
		const auto size = GetEnvironmentVariableW(L"VOC_LOG_FILE", path.data(), static_cast<DWORD>(path.size()));
		path.resize(size < path.size() ? size : 0);
		return std::filesystem::path(path);
	}();
	if (!log_path.empty()) {
		std::ofstream f(log_path, std::ios::app);
		f << text << '\n';
		f.close();
		if (!f) std::cerr << "无法写入 VOC_LOG_FILE\n";
	}

	LogLine l;
	l.text = std::move(text);
	l.level = level;
	l.at = now();
	log_lines.push_back(std::move(l));
    ++revision;
	while (log_lines.size() > capacity) log_lines.pop_front();
}

void AppLog::append_audit(std::string text) { append_log("[audit] " + std::move(text), 3); }

void AppLog::append_audit_once(const std::string& key, std::string text) {
	if (audit_recorded(key)) return;
	audit_keys_.push_back(key);
	append_audit(std::move(text));
}

bool AppLog::audit_recorded(const std::string& key) const {
	return std::find(audit_keys_.begin(), audit_keys_.end(), key) != audit_keys_.end();
}

void AppLog::log_ui(std::string text, int level) { append_log(std::move(text), level); }

} // namespace voc
