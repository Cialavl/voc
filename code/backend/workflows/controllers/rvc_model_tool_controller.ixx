export module voc.workflows.controllers.rvc_model_tool;
import std;
import voc.workflows.app_log;
import voc.workflows.app_feedback;
import voc.foundation.paths;
import voc.foundation.text;

export namespace voc {

// RVC 模型工具（merge / extract-small / 模型信息 / 修改说明）后台运行状态
// （UI 直接读写 shown/lines 等展示字段，与旧 App::rvc_tool 字段类型/默认值一致）。
struct RvcToolState {
	bool running = false;
	std::string phase = "待命";
	float progress = 0.0f;
	float shown = 0.0f;
	bool done = false;
	bool failed = false;
	std::string error;
	std::string out_path;
	std::string summary;          // 产物摘要（权重数/version/sr/f0）
	double elapsed_seconds = 0.0;
	std::deque<LogLine> lines;

	bool active() const { return running; }
};

// 工作流后台任务控制器（所有权试点）：自有 runner 与 UI 可观察状态；日志、状态栏、轻提示只写入
// 构造时注入的 AppLog/AppFeedback，不回头访问 App。
//
// Runner 为策略类型，需提供：
//   using Options / Outcome / Progress / LogEntry;
//   static const char* tool_name(Kind);       // 与 RvcModelToolKind 对应的工具名
//   bool start(Options); void cancel(); bool busy() const;
//   std::vector<LogEntry> drain_lines();
//   bool take_progress(Progress&); bool take_outcome(Outcome&);
// 生产策略是 RvcModelToolRunnerAdapter（workflows_api.ixx，拥有 RvcModelToolRunner）；
// CLI 检查可注入假 Runner 验证完整状态机而不链接推理栈。
template <class Runner>
class BasicRvcModelToolController {
public:
	using Options = typename Runner::Options;
	using Outcome = typename Runner::Outcome;
	using Progress = typename Runner::Progress;
	using LogEntry = typename Runner::LogEntry;
	using Kind = std::remove_cvref_t<decltype(std::declval<Options>().kind)>;

	static constexpr std::size_t log_capacity = 400;

	BasicRvcModelToolController(AppLog& log, AppFeedback& feedback)
		: log_(log), feedback_(feedback) {}

	Runner runner;
	RvcToolState rvc_tool;

	bool rvc_tool_busy() const { return runner.busy(); }

	bool start_rvc_model_tool(Options options) {
		if (runner.busy()) {
			feedback_.toast("模型工具正在运行，请稍候");
			return false;
		}
		const std::string tool = Runner::tool_name(options.kind);
		const bool writes_model = options.kind != Kind::ShowInfo;
		if (options.model_a.empty() || !path_exists(options.model_a)) {
			feedback_.toast(tool + "：请选择模型 A（.pth）");
			return false;
		}
		if (options.kind == Kind::Merge && (options.model_b.empty() || !path_exists(options.model_b))) {
			feedback_.toast("模型融合：请选择模型 B（.pth）");
			return false;
		}
		if (writes_model && options.output.empty()) {
			feedback_.toast(tool + "：请选择输出 .pth 路径");
			return false;
		}
		if (writes_model && path_exists(options.output) && !options.force) {
			feedback_.toast("输出已存在：" + path_filename(options.output) + "（勾选「覆盖已存在文件」后再执行）");
			return false;
		}
		rvc_tool = RvcToolState{};
		rvc_tool.running = true;
		rvc_tool.phase = "准备";
		rvc_tool.progress = 0.02F;
		rvc_tool.out_path = writes_model ? options.output : options.model_a;
		log_.append_log("--- RVC " + tool + " 开始 ---", 1);
		log_.append_log("模型 A：" + options.model_a, 0);
		if (options.kind == Kind::Merge) {
			log_.append_log("模型 B：" + options.model_b, 0);
			char alpha[64];
			std::snprintf(alpha, sizeof(alpha), "alpha=%.3f", options.alpha);
			log_.append_log(alpha, 0);
		} else if (options.kind == Kind::ExtractSmall) {
			log_.append_log("目标：采样率=" + (options.sr.empty() ? "自动" : options.sr) +
								" · f0=" + (options.f0 < 0 ? "自动" : std::to_string(options.f0)) +
								" · version=" + (options.version.empty() ? "自动" : options.version),
							0);
		}
		if (writes_model)
			log_.append_log("输出：" + options.output, 0);
		log_.append_audit("RVC " + tool + "：A=" + path_filename(options.model_a) +
						  (options.kind == Kind::Merge ? " B=" + path_filename(options.model_b) : ""));
		if (!runner.start(std::move(options))) {
			rvc_tool.running = false;
			rvc_tool.failed = true;
			rvc_tool.error = "模型工具工作线程启动失败";
			feedback_.toast("模型工具工作线程启动失败");
			return false;
		}
		feedback_.set_status("RVC " + tool + "中 · " + path_filename(rvc_tool.out_path));
		return true;
	}

	void cancel_rvc_model_tool() {
		if (!rvc_tool.running)
			return;
		runner.cancel();
		rvc_tool.phase = "正在取消…（写盘阶段不可中断）";
		log_.append_log("已请求取消模型工具", 3);
	}

	void poll_rvc_model_tool() {
		for (const auto& line : runner.drain_lines()) {
			LogLine l;
			l.text = line.text;
			l.level = line.level;
			l.at = log_.now();
			rvc_tool.lines.push_back(std::move(l));
			while (rvc_tool.lines.size() > log_capacity)
				rvc_tool.lines.pop_front();
			if (line.level >= 3)
				log_.append_log(line.text, line.level);
		}
		if (Progress progress; runner.take_progress(progress)) {
			rvc_tool.progress = progress.fraction;
			rvc_tool.phase = progress.stage;
		}
		if (Outcome outcome; runner.take_outcome(outcome)) {
			rvc_tool.running = false;
			rvc_tool.elapsed_seconds = outcome.elapsed_seconds;
			if (outcome.cancelled) {
				rvc_tool.phase = "已取消";
				feedback_.toast("模型工具已取消");
				log_.append_log("模型工具已取消", 3);
				return;
			}
			if (!outcome.ok) {
				rvc_tool.failed = true;
				rvc_tool.error = outcome.error.empty() ? "未知错误" : outcome.error;
				rvc_tool.phase = "失败";
				rvc_tool.progress = 0.0F;
				feedback_.toast("模型工具失败：" + rvc_tool.error);
				log_.append_log("模型工具失败：" + rvc_tool.error, 4);
				return;
			}
			rvc_tool.done = true;
			rvc_tool.failed = false;
			rvc_tool.progress = 1.0F;
			rvc_tool.phase = "完成";
			rvc_tool.out_path = outcome.out_path;
			rvc_tool.summary = outcome.summary;
			char line[256];
			std::snprintf(line, sizeof(line), "RVC 模型工具完成 · %s · 用时 %s",
						  path_filename(outcome.out_path).c_str(), format_clock(outcome.elapsed_seconds).c_str());
			feedback_.toast(line);
			log_.append_log(line, 5);
			if (!outcome.summary.empty())
				log_.append_log(outcome.summary, 0);
		}
	}

private:
	AppLog& log_;
	AppFeedback& feedback_;
};

} // namespace voc
