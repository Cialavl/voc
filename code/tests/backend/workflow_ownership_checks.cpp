// CLI 所有权检查：AppLog / AppFeedback / RvcModelToolController 状态机。
// 仅链接 voc_workflow_policy；不依赖推理栈、模型权重或 GUI。
// 控制器用假 Runner 驱动，覆盖启动校验、日志/审计、取消、进度、成功/失败/取消终态与环形缓冲。
#include <cstdlib>

import std;
import voc.workflows.app_log;
import voc.workflows.app_feedback;
import voc.workflows.controllers.rvc_model_tool;
import voc.foundation.paths;

namespace {

using voc::AppFeedback;
using voc::AppLog;
using voc::BasicRvcModelToolController;
using voc::LogLine;

void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

void require_eq(const std::string& actual, std::string_view expected, std::string_view message) {
    if (actual != expected)
        throw std::runtime_error(std::string(message) + " (actual: " + actual + ", expected: " + std::string(expected) + ")");
}

void require_eq(int actual, int expected, std::string_view message) {
    if (actual != expected)
        throw std::runtime_error(std::string(message) + " (actual: " + std::to_string(actual) + ", expected: " + std::to_string(expected) + ")");
}

void require_near(float actual, float expected, float tolerance, std::string_view message) {
    if (!(std::abs(actual - expected) <= tolerance))
        throw std::runtime_error(std::string(message) + " (actual: " + std::to_string(actual) + ", expected: " + std::to_string(expected) + ")");
}

double fake_clock_value = 0.0;
double fake_clock() { return fake_clock_value; }

std::string utf8_path(const std::filesystem::path& value) {
    const auto text = value.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

struct TempDir {
    std::filesystem::path path;

    TempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / std::format("mkvoc-workflow-ownership-{}", stamp);
        std::error_code error;
        std::filesystem::create_directories(path, error);
        if (error) throw std::runtime_error("failed to create temp dir: " + error.message());
    }

    ~TempDir() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

std::string touch(const TempDir& dir, std::string_view name, std::string_view content = "x") {
    const auto file = dir.path / std::string(name);
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(out), "failed to create fixture " + utf8_path(file));
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    require(static_cast<bool>(out), "failed to write fixture " + utf8_path(file));
    return utf8_path(file);
}

std::string read_text(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return {};
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// —— AppLog ——

void test_app_log(const TempDir& dir) {
    // VOC_LOG_FILE 在首次 append_log 时读取一次（原 App::append_log 语义）；main 已提前设置。
    fake_clock_value = 12.5;
    AppLog file_log(&fake_clock);
    file_log.append_log("disk line 1", 0);
    file_log.append_log("disk line 2", 3);
    // std::ofstream 文本模式在 Windows 落盘为 CRLF（沿用旧 App::append_log 的写入方式）。
    require_eq(read_text(dir.path / "run.log"), "disk line 1\r\ndisk line 2\r\n",
               "VOC_LOG_FILE should append every log line synchronously");

    AppLog log(&fake_clock);
    require(log.log_lines.empty(), "fresh AppLog must start empty");
    require(!log.audit_recorded("missing"), "fresh AppLog must not record audit keys");
    fake_clock_value = 3.25;
    log.append_log("hello", 2);
    require(log.log_lines.size() == std::size_t{1}, "append_log should add one line");
    require_eq(log.log_lines.back().text, "hello", "append_log text");
    require_eq(log.log_lines.back().level, 2, "append_log level");
    require(log.log_lines.back().at == 3.25, "append_log timestamp must use injected clock");
    fake_clock_value = 4.5;
    require(log.now() == 4.5, "AppLog::now must expose the injected clock to controllers");

    for (int i = 0; i < 605; ++i) {
        fake_clock_value = static_cast<double>(i);
        log.append_log("line " + std::to_string(i), i % 6);
    }
    require(log.log_lines.size() == AppLog::capacity, "log_lines must stay capped at 600 lines");
    require_eq(log.log_lines.front().text, "line 5", "capacity overflow must drop the oldest lines");
    require_eq(log.log_lines.back().text, "line 604", "newest log line must be kept");
    require_eq(log.log_lines.back().level, 604 % 6, "newest log line level");
    require(log.log_lines.front().at == 5.0, "oldest retained line timestamp");

    AppLog audit(&fake_clock);
    fake_clock_value = 7.0;
    audit.append_audit("boot");
    require(audit.log_lines.size() == std::size_t{1}, "append_audit adds one line");
    require_eq(audit.log_lines.back().text, "[audit] boot", "append_audit prefix");
    require_eq(audit.log_lines.back().level, 3, "append_audit level");

    audit.append_audit_once("key.one", "first");
    audit.append_audit_once("key.one", "second");
    require(audit.log_lines.size() == std::size_t{2}, "append_audit_once must skip repeated keys");
    require(audit.audit_recorded("key.one"), "append_audit_once must record the key");
    audit.append_audit_once("key.two", "third");
    require(audit.log_lines.size() == std::size_t{3}, "append_audit_once must accept a new key");
    require_eq(audit.log_lines.back().text, "[audit] third", "append_audit_once text");
    require(audit.audit_recorded("key.two"), "second audit key must be recorded");
    require(!audit.audit_recorded("key.three"), "unknown audit key must not be reported");
    audit.log_lines.clear();
    audit.append_audit_once("key.one", "after clear");
    require(audit.log_lines.empty(), "clearing visible log_lines must not forget audit keys");
    require(audit.audit_recorded("key.one"), "audit key memory is per component, not per line buffer");

    audit.log_ui("ui default");
    require(audit.log_lines.size() == std::size_t{1}, "log_ui appends to the same buffer");
    require_eq(audit.log_lines.back().text, "ui default", "log_ui text");
    require_eq(audit.log_lines.back().level, 0, "log_ui default level");
    audit.log_ui("ui error", 4);
    require_eq(audit.log_lines.back().level, 4, "log_ui explicit level");

    AppLog default_clock_log;
    default_clock_log.append_log("auto stamped", 1);
    require(default_clock_log.log_lines.back().at >= 0.0, "default AppLog clock must be monotonic non-negative");
}

// —— AppFeedback ——

void test_app_feedback() {
    AppFeedback feedback;
    require_eq(feedback.status, "就绪", "AppFeedback default status");
    require(!feedback.has_pending_toast(), "fresh AppFeedback must not have a pending toast");
    require(feedback.take_toast().empty(), "take_toast on empty feedback");

    feedback.set_status("加载中");
    require_eq(feedback.status, "加载中", "set_status");
    require(!feedback.has_pending_toast(), "set_status must not create a toast");

    feedback.toast("完成提示");
    require(feedback.has_pending_toast(), "toast should enqueue a pending message");
    require_eq(feedback.status, "完成提示", "toast must mirror text into status");
    require_eq(feedback.take_toast(), "完成提示", "take_toast returns pending text once");
    require(!feedback.has_pending_toast(), "take_toast clears pending message");
    require(feedback.take_toast().empty(), "second take_toast must be empty");
    require_eq(feedback.status, "完成提示", "take_toast must not reset status");

    feedback.toast("first");
    feedback.toast("second");
    require_eq(feedback.take_toast(), "second", "new toast overwrites unconsumed toast");
    require(feedback.take_toast().empty(), "toast consumed");
    feedback.set_status("");
    require(feedback.status.empty(), "set_status accepts empty text");
}

// —— RvcModelToolController（假 Runner）——

enum class FakeToolKind { Merge, ExtractSmall, ShowInfo, ChangeInfo };

struct FakeOptions {
    FakeToolKind kind = FakeToolKind::Merge;
    std::string model_a;
    std::string model_b;
    std::string output;
    std::string info;
    std::string version;
    std::string sr;
    double alpha = 0.5;
    int f0 = -1;
    bool half = true;
    bool force = false;
};

struct FakeLogEntry {
    std::string text;
    int level = 0;
};

struct FakeProgress {
    float fraction = 0.0F;
    std::string stage;
};

struct FakeOutcome {
    bool ok = false;
    bool cancelled = false;
    std::string error;
    std::string out_path;
    double elapsed_seconds = 0.0;
    std::string summary;
};

const char* fake_tool_name(FakeToolKind kind) {
    switch (kind) {
    case FakeToolKind::Merge: return "模型融合";
    case FakeToolKind::ExtractSmall: return "提取小模型";
    case FakeToolKind::ShowInfo: return "查看模型信息";
    case FakeToolKind::ChangeInfo: return "修改模型说明";
    }
    return "模型工具";
}

struct FakeRunner {
    using Options = FakeOptions;
    using Outcome = FakeOutcome;
    using Progress = FakeProgress;
    using LogEntry = FakeLogEntry;

    static const char* tool_name(FakeToolKind kind) { return fake_tool_name(kind); }

    bool busy_flag = false;
    bool start_result = true;
    int start_calls = 0;
    int cancel_calls = 0;
    FakeOptions last_options;
    std::vector<FakeLogEntry> pending_lines;
    std::optional<FakeProgress> pending_progress;
    std::optional<FakeOutcome> pending_outcome;

    bool start(FakeOptions options) {
        ++start_calls;
        last_options = std::move(options);
        if (!start_result) return false;
        busy_flag = true;
        return true;
    }
    void cancel() { ++cancel_calls; }
    bool busy() const { return busy_flag; }
    std::vector<FakeLogEntry> drain_lines() {
        std::vector<FakeLogEntry> out;
        out.swap(pending_lines);
        return out;
    }
    bool take_progress(FakeProgress& out) {
        if (!pending_progress) return false;
        out = *pending_progress;
        pending_progress.reset();
        return true;
    }
    bool take_outcome(FakeOutcome& out) {
        if (!pending_outcome) return false;
        out = std::move(*pending_outcome);
        pending_outcome.reset();
        busy_flag = false;
        return true;
    }
};

using FakeController = BasicRvcModelToolController<FakeRunner>;

FakeOptions merge_request(const std::string& a, const std::string& b, const std::string& out) {
    FakeOptions options;
    options.kind = FakeToolKind::Merge;
    options.model_a = a;
    options.model_b = b;
    options.output = out;
    return options;
}

void reset_ui(AppLog& log, AppFeedback& feedback) {
    log.log_lines.clear();
    feedback.set_status("就绪");
    (void)feedback.take_toast();
}

void require_log(const AppLog& log, std::size_t index, std::string_view text, int level, std::string_view label) {
    require(index < log.log_lines.size(), std::string(label) + ": missing log line " + std::to_string(index));
    const LogLine& line = log.log_lines[index];
    if (line.text != text)
        throw std::runtime_error(std::string(label) + ": log[" + std::to_string(index) + "] actual: " + line.text + ", expected: " + std::string(text));
    require_eq(line.level, level, std::string(label) + ": log level at index " + std::to_string(index));
}

void test_controller_start_validation(const TempDir& dir) {
    const std::string a = touch(dir, "a.pth");
    const std::string b = touch(dir, "b.pth");
    const std::string existing = touch(dir, "existing.pth");
    const std::string out = utf8_path(dir.path / "out.pth");
    const std::string missing = utf8_path(dir.path / "missing.pth");

    AppLog log(&fake_clock);
    AppFeedback feedback;
    FakeController ctrl(log, feedback);

    auto expect_rejected = [&](FakeOptions options, std::string_view expected_toast, std::string_view label) {
        reset_ui(log, feedback);
        ctrl.runner.start_calls = 0;
        ctrl.runner.last_options = FakeOptions{};
        const bool started = ctrl.start_rvc_model_tool(std::move(options));
        require(!started, std::string(label) + ": start must be rejected");
        require_eq(ctrl.runner.start_calls, 0, std::string(label) + ": runner.start must not be called");
        require(ctrl.runner.last_options.model_a.empty(), std::string(label) + ": runner must not receive options");
        require(log.log_lines.empty(), std::string(label) + ": rejected start must not write logs");
        require(feedback.take_toast() == expected_toast, std::string(label) + ": toast text");
        require(feedback.status == expected_toast, std::string(label) + ": status mirrors toast");
        require(!ctrl.rvc_tool.running && !ctrl.rvc_tool.done && !ctrl.rvc_tool.failed, std::string(label) + ": state must remain idle");
        require_eq(ctrl.rvc_tool.phase, "待命", std::string(label) + ": idle phase");
    };

    ctrl.runner.busy_flag = true;
    expect_rejected(merge_request(a, b, out), "模型工具正在运行，请稍候", "busy");
    ctrl.runner.busy_flag = false;

    expect_rejected(merge_request("", b, out), "模型融合：请选择模型 A（.pth）", "empty model A");
    expect_rejected(merge_request(missing, b, out), "模型融合：请选择模型 A（.pth）", "missing model A");
    expect_rejected(merge_request(a, "", out), "模型融合：请选择模型 B（.pth）", "empty model B");
    expect_rejected(merge_request(a, missing, out), "模型融合：请选择模型 B（.pth）", "missing model B");
    expect_rejected(merge_request(a, b, ""), "模型融合：请选择输出 .pth 路径", "empty output");
    expect_rejected(merge_request(a, b, existing), "输出已存在：existing.pth（勾选「覆盖已存在文件」后再执行）", "existing output");

    FakeOptions extract;
    extract.kind = FakeToolKind::ExtractSmall;
    extract.model_a = a;
    extract.output = "";
    expect_rejected(extract, "提取小模型：请选择输出 .pth 路径", "extract empty output");

    FakeOptions change;
    change.kind = FakeToolKind::ChangeInfo;
    change.model_a = a;
    change.output = "";
    expect_rejected(change, "修改模型说明：请选择输出 .pth 路径", "change-info empty output");

    FakeOptions info;
    info.kind = FakeToolKind::ShowInfo;
    info.model_a = missing;
    expect_rejected(info, "查看模型信息：请选择模型 A（.pth）", "show-info missing model A");
}

void test_controller_start_success(const TempDir& dir) {
    const std::string a = touch(dir, "a.pth");
    const std::string b = touch(dir, "b.pth");
    const std::string existing = touch(dir, "existing.pth");
    const std::string out = utf8_path(dir.path / "out.pth");
    const std::string out_extract = utf8_path(dir.path / "out_extract.pth");
    const std::string out_change = utf8_path(dir.path / "out_change.pth");

    // 1) Merge：完整日志/审计/状态，无 toast，Runner 收到原始选项。
    {
        AppLog log(&fake_clock);
        AppFeedback feedback;
        FakeController ctrl(log, feedback);
        fake_clock_value = 20.0;
        FakeOptions options = merge_request(a, b, out);
        options.alpha = 0.25;
        require(ctrl.start_rvc_model_tool(options), "merge start should succeed");
        require_eq(ctrl.runner.start_calls, 1, "merge runner.start calls");
        require(ctrl.runner.last_options.kind == FakeToolKind::Merge, "runner should receive kind");
        require_eq(ctrl.runner.last_options.output, out, "runner should receive output");
        require(ctrl.runner.last_options.alpha == 0.25, "runner should receive alpha");
        require(ctrl.rvc_tool.running && !ctrl.rvc_tool.done && !ctrl.rvc_tool.failed, "merge state running");
        require_eq(ctrl.rvc_tool.phase, "准备", "merge phase");
        require_near(ctrl.rvc_tool.progress, 0.02F, 1e-6F, "merge initial progress");
        require_eq(ctrl.rvc_tool.out_path, out, "merge out_path");
        require(ctrl.rvc_tool.error.empty() && ctrl.rvc_tool.summary.empty(), "merge state starts clean");
        require(ctrl.rvc_tool.lines.empty(), "merge page log starts empty");
        require(ctrl.rvc_tool.elapsed_seconds == 0.0, "merge elapsed starts at zero");
        require(ctrl.rvc_tool.active(), "RvcToolState::active mirrors running");
        require(ctrl.rvc_tool_busy(), "busy reflects runner");
        require(log.log_lines.size() == std::size_t{6}, "merge start logs 6 lines");
        require_log(log, 0, "--- RVC 模型融合 开始 ---", 1, "merge");
        require_log(log, 1, "模型 A：" + a, 0, "merge");
        require_log(log, 2, "模型 B：" + b, 0, "merge");
        require_log(log, 3, "alpha=0.250", 0, "merge");
        require_log(log, 4, "输出：" + out, 0, "merge");
        require_log(log, 5, "[audit] RVC 模型融合：A=a.pth B=b.pth", 3, "merge");
        require_eq(feedback.status, "RVC 模型融合中 · out.pth", "merge status");
        require(feedback.take_toast().empty(), "merge success start must not toast");
    }

    // 2) ExtractSmall：自动参数文案、无模型 B 日志/审计；带参数文案。
    {
        AppLog log(&fake_clock);
        AppFeedback feedback;
        FakeController ctrl(log, feedback);
        FakeOptions options;
        options.kind = FakeToolKind::ExtractSmall;
        options.model_a = a;
        options.output = out_extract;
        require(ctrl.start_rvc_model_tool(options), "extract start should succeed");
        require(log.log_lines.size() == std::size_t{5}, "extract auto start logs 5 lines");
        require_log(log, 0, "--- RVC 提取小模型 开始 ---", 1, "extract auto");
        require_log(log, 1, "模型 A：" + a, 0, "extract auto");
        require_log(log, 2, "目标：采样率=自动 · f0=自动 · version=自动", 0, "extract auto");
        require_log(log, 3, "输出：" + out_extract, 0, "extract auto");
        require_log(log, 4, "[audit] RVC 提取小模型：A=a.pth", 3, "extract auto");
        require_eq(feedback.status, "RVC 提取小模型中 · out_extract.pth", "extract auto status");
        require(feedback.take_toast().empty(), "extract start must not toast");
    }
    {
        AppLog log(&fake_clock);
        AppFeedback feedback;
        FakeController ctrl(log, feedback);
        FakeOptions options;
        options.kind = FakeToolKind::ExtractSmall;
        options.model_a = a;
        options.output = out_extract;
        options.sr = "40k";
        options.f0 = 1;
        options.version = "v2";
        require(ctrl.start_rvc_model_tool(options), "extract explicit start should succeed");
        require_log(log, 2, "目标：采样率=40k · f0=1 · version=v2", 0, "extract explicit options");
        require_eq(feedback.status, "RVC 提取小模型中 · out_extract.pth", "extract explicit status");
    }

    // 3) ShowInfo：只读，不要求输出、不写模型；out_path 回落到模型 A。
    {
        AppLog log(&fake_clock);
        AppFeedback feedback;
        FakeController ctrl(log, feedback);
        FakeOptions options;
        options.kind = FakeToolKind::ShowInfo;
        options.model_a = a;
        require(ctrl.start_rvc_model_tool(options), "show-info start should succeed even without output");
        require(log.log_lines.size() == std::size_t{3}, "show-info start logs 3 lines");
        require_log(log, 0, "--- RVC 查看模型信息 开始 ---", 1, "show-info");
        require_log(log, 1, "模型 A：" + a, 0, "show-info");
        require_log(log, 2, "[audit] RVC 查看模型信息：A=a.pth", 3, "show-info");
        require_eq(ctrl.rvc_tool.out_path, a, "show-info out_path falls back to model A");
        require_eq(feedback.status, "RVC 查看模型信息中 · a.pth", "show-info status");
    }

    // 4) ChangeInfo：写入模型，要求输出并记录输出日志。
    {
        AppLog log(&fake_clock);
        AppFeedback feedback;
        FakeController ctrl(log, feedback);
        FakeOptions options;
        options.kind = FakeToolKind::ChangeInfo;
        options.model_a = a;
        options.output = out_change;
        require(ctrl.start_rvc_model_tool(options), "change-info start should succeed");
        require(log.log_lines.size() == std::size_t{4}, "change-info start logs 4 lines");
        require_log(log, 0, "--- RVC 修改模型说明 开始 ---", 1, "change-info");
        require_log(log, 1, "模型 A：" + a, 0, "change-info");
        require_log(log, 2, "输出：" + out_change, 0, "change-info");
        require_log(log, 3, "[audit] RVC 修改模型说明：A=a.pth", 3, "change-info");
        require_eq(ctrl.rvc_tool.out_path, out_change, "change-info out_path");
        require_eq(feedback.status, "RVC 修改模型说明中 · out_change.pth", "change-info status");
    }

    // 5) force=true 允许覆盖已存在输出；没有 force 的同路径校验已在拒绝用例覆盖。
    {
        AppLog log(&fake_clock);
        AppFeedback feedback;
        FakeController ctrl(log, feedback);
        FakeOptions options = merge_request(a, b, existing);
        options.force = true;
        require(ctrl.start_rvc_model_tool(options), "force should bypass existing-output rejection");
        require(ctrl.runner.last_options.force, "force flag should reach runner");
    }
}

void test_controller_start_failure(const TempDir& dir) {
    const std::string a = touch(dir, "a.pth");
    const std::string b = touch(dir, "b.pth");
    const std::string out = utf8_path(dir.path / "out_fail.pth");

    AppLog log(&fake_clock);
    AppFeedback feedback;
    FakeController ctrl(log, feedback);
    reset_ui(log, feedback);
    ctrl.runner.start_result = false;
    require(!ctrl.start_rvc_model_tool(merge_request(a, b, out)), "runner.start failure must fail start");
    require_eq(ctrl.runner.start_calls, 1, "runner.start was attempted");
    require(!ctrl.rvc_tool.running, "failed start must not stay running");
    require(ctrl.rvc_tool.failed && !ctrl.rvc_tool.done, "failed start flags");
    require_eq(ctrl.rvc_tool.error, "模型工具工作线程启动失败", "failed start error");
    require_eq(ctrl.rvc_tool.phase, "准备", "failed start keeps initial phase");
    require(!ctrl.rvc_tool_busy(), "failed start not busy");
    require_eq(feedback.take_toast(), "模型工具工作线程启动失败", "failed start toast");
    require_eq(feedback.status, "模型工具工作线程启动失败", "failed start status");
    require(log.log_lines.size() == std::size_t{6}, "failed start still logs start/audit lines before runner.start");
    require_log(log, 5, "[audit] RVC 模型融合：A=a.pth B=b.pth", 3, "failed start audit");
}

void test_controller_cancel(const TempDir& dir) {
    const std::string a = touch(dir, "a.pth");
    const std::string b = touch(dir, "b.pth");
    const std::string out = utf8_path(dir.path / "out_cancel.pth");

    // 未运行时取消是 no-op。
    {
        AppLog log(&fake_clock);
        AppFeedback feedback;
        FakeController ctrl(log, feedback);
        ctrl.cancel_rvc_model_tool();
        require_eq(ctrl.runner.cancel_calls, 0, "idle cancel must not call runner.cancel");
        require_eq(ctrl.rvc_tool.phase, "待命", "idle cancel keeps phase");
        require(log.log_lines.empty() && feedback.take_toast().empty(), "idle cancel has no side effects");
    }
    // 运行中取消：仅请求取消并更新阶段/日志，终态由 poll 的 outcome 决定。
    {
        AppLog log(&fake_clock);
        AppFeedback feedback;
        FakeController ctrl(log, feedback);
        require(ctrl.start_rvc_model_tool(merge_request(a, b, out)), "cancel fixture start");
        reset_ui(log, feedback);
        require(ctrl.rvc_tool_busy(), "fixture should be busy");
        ctrl.cancel_rvc_model_tool();
        require_eq(ctrl.runner.cancel_calls, 1, "cancel must call runner.cancel once");
        require_eq(ctrl.rvc_tool.phase, "正在取消…（写盘阶段不可中断）", "cancel phase text");
        require(ctrl.rvc_tool.running, "cancel request alone must not clear running");
        require(log.log_lines.size() == std::size_t{1}, "cancel writes one log line");
        require_log(log, 0, "已请求取消模型工具", 3, "cancel");
        require(feedback.take_toast().empty(), "cancel request must not toast");
        require_eq(feedback.status, "就绪", "cancel request must not change status");
        ctrl.cancel_rvc_model_tool();
        require_eq(ctrl.runner.cancel_calls, 2, "repeated cancel while still running forwards again");
    }
}

void test_controller_poll(const TempDir& dir) {
    const std::string a = touch(dir, "a.pth");
    const std::string b = touch(dir, "b.pth");
    const std::string out = utf8_path(dir.path / "out_poll.pth");
    const std::string out2 = utf8_path(dir.path / "out_poll2.pth");

    // 空闲 poll 无副作用。
    {
        AppLog log(&fake_clock);
        AppFeedback feedback;
        FakeController ctrl(log, feedback);
        fake_clock_value = 30.0;
        ctrl.poll_rvc_model_tool();
        require(log.log_lines.empty() && ctrl.rvc_tool.lines.empty(), "idle poll has no log side effects");
        require(ctrl.rvc_tool.phase == "待命" && feedback.take_toast().empty(), "idle poll keeps state");
    }

    AppLog log(&fake_clock);
    AppFeedback feedback;
    FakeController ctrl(log, feedback);
    require(ctrl.start_rvc_model_tool(merge_request(a, b, out)), "poll fixture start");
    reset_ui(log, feedback);

    // 1) 日志镜像：页面日志最多 400 行；level>=3 同步主日志；时间戳取 AppLog 时钟。
    for (int i = 0; i < 405; ++i) {
        int level = 0;
        if (i % 50 == 0) level = 4;
        else if (i % 17 == 0) level = 3;
        else if (i % 7 == 0) level = 5;
        else if (i % 3 == 0) level = 2;
        else if (i % 2 == 0) level = 1;
        ctrl.runner.pending_lines.push_back(FakeLogEntry{"runner line " + std::to_string(i), level});
    }
    fake_clock_value = 42.5;
    ctrl.poll_rvc_model_tool();
    require(ctrl.rvc_tool.lines.size() == FakeController::log_capacity, "page log must stay capped at 400 lines");
    require_eq(ctrl.rvc_tool.lines.front().text, "runner line 5", "oldest page log lines dropped");
    require_eq(ctrl.rvc_tool.lines.back().text, "runner line 404", "newest page log line kept");
    require(ctrl.rvc_tool.lines.front().at == 42.5 && ctrl.rvc_tool.lines.back().at == 42.5,
            "page log timestamps must use injected AppLog clock");
    std::vector<FakeLogEntry> expected_mirrors;
    for (int i = 0; i < 405; ++i) {
        const int level = (i % 50 == 0) ? 4 : (i % 17 == 0) ? 3 : (i % 7 == 0) ? 5 : (i % 3 == 0) ? 2 : (i % 2 == 0) ? 1 : 0;
        if (i >= 5) require_eq(ctrl.rvc_tool.lines[static_cast<std::size_t>(i - 5)].level, level, "page log preserves level");
        // 主日志镜像全部 drain 到的行（即使页面 400 行缓冲已淘汰最旧 5 行），与旧实现一致。
        if (level >= 3) expected_mirrors.push_back(FakeLogEntry{"runner line " + std::to_string(i), level});
    }
    require(log.log_lines.size() == expected_mirrors.size(), "only level>=3 runner lines mirror to main log");
    for (std::size_t i = 0; i < expected_mirrors.size(); ++i)
        require_log(log, i, expected_mirrors[i].text, expected_mirrors[i].level, "mirror");
    require(ctrl.runner.pending_lines.empty(), "drain_lines consumed the runner queue");

    // 2) 进度更新 stage/fraction；没有新进度时保持最后值。
    ctrl.runner.pending_progress = FakeProgress{0.6F, "读取权重"};
    ctrl.poll_rvc_model_tool();
    require_near(ctrl.rvc_tool.progress, 0.6F, 1e-6F, "progress fraction applied");
    require_eq(ctrl.rvc_tool.phase, "读取权重", "progress stage applied");
    ctrl.poll_rvc_model_tool();
    require_near(ctrl.rvc_tool.progress, 0.6F, 1e-6F, "progress retained without new events");
    require_eq(ctrl.rvc_tool.phase, "读取权重", "phase retained without new events");

    // 3) 成功终态：完成摘要、toast、主日志 level 5 + 摘要 level 0，且只消费一次。
    reset_ui(log, feedback);
    ctrl.runner.pending_outcome = FakeOutcome{true, false, {}, out, 65.0, "产物摘要"};
    fake_clock_value = 50.0;
    ctrl.poll_rvc_model_tool();
    require(!ctrl.rvc_tool.running && !ctrl.rvc_tool_busy(), "success clears running/busy");
    require(ctrl.rvc_tool.done && !ctrl.rvc_tool.failed, "success flags");
    require_near(ctrl.rvc_tool.progress, 1.0F, 1e-6F, "success progress");
    require_eq(ctrl.rvc_tool.phase, "完成", "success phase");
    require_eq(ctrl.rvc_tool.out_path, out, "success out_path");
    require_eq(ctrl.rvc_tool.summary, "产物摘要", "success summary");
    require(ctrl.rvc_tool.elapsed_seconds == 65.0, "success elapsed");
    require_eq(feedback.take_toast(), "RVC 模型工具完成 · out_poll.pth · 用时 1:05", "success toast");
    require_eq(feedback.status, "RVC 模型工具完成 · out_poll.pth · 用时 1:05", "success status mirrors toast");
    require(log.log_lines.size() == std::size_t{2}, "success writes completion + summary lines");
    require_log(log, 0, "RVC 模型工具完成 · out_poll.pth · 用时 1:05", 5, "success");
    require_log(log, 1, "产物摘要", 0, "success summary");
    require(log.log_lines.front().at == 50.0, "main log uses AppLog clock");
    ctrl.poll_rvc_model_tool();
    require(log.log_lines.size() == std::size_t{2} && feedback.take_toast().empty(), "outcome consumed exactly once");

    // 4) 成功但摘要为空：不追加摘要行。
    require(ctrl.start_rvc_model_tool(merge_request(a, b, out2)), "second fixture start");
    reset_ui(log, feedback);
    ctrl.runner.pending_outcome = FakeOutcome{true, false, {}, out2, 3.2, ""};
    ctrl.poll_rvc_model_tool();
    require(ctrl.rvc_tool.done && ctrl.rvc_tool.summary.empty(), "empty summary stored as empty");
    require(log.log_lines.size() == std::size_t{1}, "empty summary writes only completion line");
    require_log(log, 0, "RVC 模型工具完成 · out_poll2.pth · 用时 3s", 5, "success empty summary");
    require_eq(feedback.take_toast(), "RVC 模型工具完成 · out_poll2.pth · 用时 3s", "empty summary toast");

    // 5) 已取消终态：保持 running=false，toast + level 3 日志，不置 done/failed。
    require(ctrl.start_rvc_model_tool(merge_request(a, b, out)), "cancel outcome fixture start");
    reset_ui(log, feedback);
    ctrl.runner.pending_outcome = FakeOutcome{false, true, "已取消", "", 4.0, ""};
    ctrl.poll_rvc_model_tool();
    require(!ctrl.rvc_tool.running && !ctrl.rvc_tool.done && !ctrl.rvc_tool.failed, "cancelled outcome flags");
    require_eq(ctrl.rvc_tool.phase, "已取消", "cancelled phase");
    require(ctrl.rvc_tool.elapsed_seconds == 4.0, "cancelled elapsed");
    require_eq(feedback.take_toast(), "模型工具已取消", "cancelled toast");
    require(log.log_lines.size() == std::size_t{1}, "cancelled writes one log line");
    require_log(log, 0, "模型工具已取消", 3, "cancelled");
    require(!ctrl.rvc_tool_busy(), "cancelled outcome clears busy");

    // 6) 失败终态：保留错误文本，progress 归零，toast + level 4 日志。
    require(ctrl.start_rvc_model_tool(merge_request(a, b, out)), "failure outcome fixture start");
    reset_ui(log, feedback);
    ctrl.runner.pending_outcome = FakeOutcome{false, false, "boom", "", 2.5, ""};
    ctrl.poll_rvc_model_tool();
    require(!ctrl.rvc_tool.running && !ctrl.rvc_tool.done && ctrl.rvc_tool.failed, "failure outcome flags");
    require_eq(ctrl.rvc_tool.phase, "失败", "failure phase");
    require_eq(ctrl.rvc_tool.error, "boom", "failure error");
    require(ctrl.rvc_tool.progress == 0.0F, "failure resets progress");
    require(ctrl.rvc_tool.elapsed_seconds == 2.5, "failure elapsed");
    require_eq(feedback.take_toast(), "模型工具失败：boom", "failure toast");
    require(log.log_lines.size() == std::size_t{1}, "failure writes one log line");
    require_log(log, 0, "模型工具失败：boom", 4, "failure");

    // 7) 失败且错误为空：回退为「未知错误」。
    require(ctrl.start_rvc_model_tool(merge_request(a, b, out)), "empty error fixture start");
    reset_ui(log, feedback);
    ctrl.runner.pending_outcome = FakeOutcome{false, false, "", "", 1.0, ""};
    ctrl.poll_rvc_model_tool();
    require(ctrl.rvc_tool.failed && !ctrl.rvc_tool.done, "empty error failure flags");
    require_eq(ctrl.rvc_tool.error, "未知错误", "empty error fallback");
    require_eq(ctrl.rvc_tool.phase, "失败", "empty error phase");
    require_eq(feedback.take_toast(), "模型工具失败：未知错误", "empty error toast");
    require_log(log, 0, "模型工具失败：未知错误", 4, "empty error");
}

} // namespace

int main() {
    try {
        TempDir dir;
        const std::string log_path = utf8_path(dir.path / "run.log");
        require(_putenv_s("VOC_LOG_FILE", log_path.c_str()) == 0, "failed to set VOC_LOG_FILE for test process");

        test_app_log(dir);
        std::cout << "[OK] AppLog: VOC_LOG_FILE append, 600-line ring, audit prefix/dedup, log_ui, injected clock\n";
        test_app_feedback();
        std::cout << "[OK] AppFeedback: status, toast mirror, one-shot take_toast, overwrite\n";

        test_controller_start_validation(dir);
        std::cout << "[OK] RvcModelToolController: busy/model/output/force validation and rejection toasts\n";
        test_controller_start_success(dir);
        std::cout << "[OK] RvcModelToolController: merge/extract/show-info/change-info start logs, audit, status, force\n";
        test_controller_start_failure(dir);
        std::cout << "[OK] RvcModelToolController: runner.start failure reports failed state and toast\n";
        test_controller_cancel(dir);
        std::cout << "[OK] RvcModelToolController: cancel idle no-op and running request phase/log\n";
        test_controller_poll(dir);
        std::cout << "[OK] RvcModelToolController: page log ring/mirror, progress, success/failure/cancel outcomes\n";
        std::cout << "backend.workflow ownership checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return 1;
    }
}
