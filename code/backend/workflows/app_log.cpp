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
	static const std::string log_path = [] {
		const char* env = std::getenv("VOC_LOG_FILE");
		return env ? std::string(env) : std::string();
	}();
	if (!log_path.empty()) {
		std::ofstream f(to_path(log_path), std::ios::app);
		if (f) f << text << '\n';
	}

	LogLine l;
	l.text = std::move(text);
	l.level = level;
	l.at = now();
	log_lines.push_back(std::move(l));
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
