export module voc.workflows.app_log;
import std;
import voc.foundation.paths;

export namespace voc {

struct LogLine {
	std::string text;
	int level = 0;   // 0 普通 1 阶段 2 步进 3 警告 4 错误 5 成功
	double at = 0.0;
};

// 主运行日志组件：拥有最近 600 行环形日志、审计去重键与 VOC_LOG_FILE 落盘。
// 时间基准可注入（工作区使用 now_since_start，
// CLI 检查可注入确定性时钟）。线程约定与旧实现一致：由宿主线程调用，不做跨线程加锁。
class AppLog {
public:
	using Clock = double (*)();
	static constexpr std::size_t capacity = 600;

	AppLog() = default;
	explicit AppLog(Clock clock) noexcept : clock_(clock) {}

	// 当前时间基点（秒）；工作区的时钟与 now_since_start() 一致，供控制器给页面日志打时间戳。
	double now() const;

	// 追加一行运行日志：VOC_LOG_FILE 非空时同步落盘，并保留最近 capacity 行。
	void append_log(std::string text, int level);
	// 审计行：level 3，带 [audit] 前缀；append_audit_once 每会话同 key 只写一次。
	void append_audit(std::string text);
	void append_audit_once(const std::string& key, std::string text);
	bool audit_recorded(const std::string& key) const;
	// UI 错误写运行日志（不弹 toast）。
	void log_ui(std::string text, int level = 0);

	std::deque<LogLine> log_lines;
    std::uint64_t revision = 0;
    void clear() { log_lines.clear(); ++revision; }

private:
	Clock clock_ = nullptr;
	std::vector<std::string> audit_keys_;
};

} // namespace voc
