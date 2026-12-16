// ChildRegion 管理滚动，ListClipper 只提交可见日志和需要定位的末行。
import std;
import mkui;
import voc.workflows.app_log;
import voc.workflows.app_feedback;
import voc.gui.components;
import voc.gui.pages.system.logs.page;
import voc.gui.theme;

extern "C++" {
namespace voc::ui {

PageStatus LogPage::status() {
    const auto& p = pal();
    PageStatus s;
    int warnings = 0, errors = 0;
    for (const LogLine& line : log_->log_lines) {
        if (line.level == 4) ++errors;
        else if (line.level == 3) ++warnings;
    }
    s.dot = errors > 0 ? rgba(p.danger) : (warnings > 0 ? rgba(p.warning) : rgba(p.success));
    s.text = "运行日志 " + std::to_string(log_->log_lines.size()) + " 行 · 警告 " + std::to_string(warnings)
        + " · 错误 " + std::to_string(errors);
    return s;
}

using Mk::ui::operator""_id;
namespace {

using namespace Mk::wg2;

Color32 level_color(int level) {
	const Palette& p = pal();
	switch (level) {
	case 1: return rgba(p.accent);
	case 2: return rgba(p.text_muted);
	case 3: return rgba(p.warning);
	case 4: return rgba(p.danger);
	case 5: return rgba(p.success);
	default: return rgba(p.text_muted);
	}
}

bool log_matches(const LogLine& line, int filter) {
	if (filter < 0) return true;
	return line.level >= filter && line.level <= 4;
}

void copy_all(const AppLog& log) {
	std::string all;
	for (const auto& l : log.log_lines) {
		all += l.text;
		all += '\n';
	}
	setClipboard(all);   // mkui 的剪贴板封装
}

// 标题行工具按钮：淡底 + 细边（active = 强调色底，用于「自动滚动」开关态）
void style_toolbar_button(auto& button, float fs, bool active) {
	const Palette& p = pal();
	WidgetStyle style;
	style.rounding = fs * 0.45f;
	style.borderSize = 1.0f;
	style.padding = Vec2{fs * 0.95f, fs * 0.36f};
	style.background = active ? p.accent_soft : Vec4{p.hover.x, p.hover.y, p.hover.z, p.hover.w * 1.0f};
	style.hovered = active
		? Vec4{p.accent_soft.x, p.accent_soft.y, p.accent_soft.z, p.accent_soft.w * 1.6f}
		: Vec4{p.hover.x, p.hover.y, p.hover.z, p.hover.w * 1.9f};
	style.active = Vec4{p.hover.x, p.hover.y, p.hover.z, p.hover.w * 2.6f};
	style.border = active ? Vec4{p.accent.x, p.accent.y, p.accent.z, 0.55f} : p.border;
	style.text = active ? p.accent : p.text;
	apply_button_style(button, style, fs);
}

struct LogViewport {
	std::size_t count{};
	double last_time{};
	bool following{};
};

void draw_log_body(const AppLog& log, int level, bool auto_scroll, LogViewport& viewport) {
	const Palette& p = pal();
	Canvas dl = Canvas::window();
	const Rect area = metrics::screenContentRect();

	// 过滤后的可见日志（-1 全部 / 3 警告及以上 / 4 仅错误）
	std::vector<const LogLine*> shown;
	shown.reserve(log.log_lines.size());
	for (const LogLine& line : log.log_lines)
		if (log_matches(line, level)) shown.push_back(&line);

	// 空状态：日志区占满整页，居中给一句提示 + 一句引导
	if (shown.empty()) {
		viewport = {};
		if (log.log_lines.empty()) {
			empty_state(area, static_cast<int>(Icon::Terminal), "暂无日志", "运行或加载模型后，日志会实时显示在这里");
		} else {
			empty_state(area, static_cast<int>(Icon::Search), "当前筛选没有日志",
				"切换到「全部」查看完整输出");
		}
		return;
	}

	// 行高按界面字号算（FontScope 会切到更小的等宽字体，不能拿它当基准）
	const float fs = metrics::fontSize();
	const float line_h = fs * 1.77f;
	const float stamp_sz = fs * 0.78f;
	const float body_sz = fs * 0.84f;
	// 等宽字体：时间戳与正文都按等宽排版，路径/数字不会跳字宽
	FontScope mono(monoFont());
	const float stamp_w = metrics::textSizeAt(stamp_sz, "00:00").x;
	const float body_x = area.x + stamp_w + fs * 4.42f;
	const float body_w = std::max(0.0f, area.x + area.w - body_x);

	// 队列达到容量后新日志会替换首行，行数不再增长。
	const bool follow = auto_scroll && (!viewport.following ||
		viewport.count != shown.size() || viewport.last_time != shown.back()->at);
	viewport = {shown.size(), shown.back()->at, auto_scroll};

	constexpr std::string_view levels[]{"信息", "阶段", "进度", "警告", "错误", "成功"};
	const int count = static_cast<int>(shown.size());
	const float spacing = backend::Style().itemSpacing.y;
	const float height = std::max(1.f, line_h - spacing);
	ListClipper clipper;
	clipper.begin(count, height + spacing);
	if (follow) clipper.includeItem(count - 1);
	while (clipper.step()) {
		for (int row = clipper.displayStart(); row < clipper.displayEnd(); ++row) {
			const auto* line = shown[row];
			const float y = metrics::cursorScreenPos().y;
			const auto fg = level_color(line->level);
			if (row % 2 == 1) dl.rectFilled({area.x, y}, {area.x + area.w, y + line_h}, rgba(p.hover, .4f), fs * .2f);
			const auto level = levels[std::clamp(line->level, 0, 5)];
			Rect tag{area.x + stamp_w + fs * .8f, y + fs * .24f, fs * 2.68f, line_h - fs * .48f};
			dl.rectFilled(tl(tag), br(tag), mk::withAlpha(fg, .12f), fs * .25f);
			text_center(dl, tag, level, fg, fs * .76f);
			char stamp[24];
			const int total = static_cast<int>(line->at);
			std::snprintf(stamp, sizeof(stamp), "%02d:%02d", total / 60, total % 60);
			const std::string text = fit_text(line->text, body_w, body_sz);
			const Vec2 stamp_ts = metrics::textSizeAt(stamp_sz, stamp);
			const Vec2 body_ts = metrics::textSizeAt(body_sz, text);
			dl.text(Vec2{area.x, y + (line_h - stamp_ts.y) * 0.5f}, stamp, rgba(p.text_dim), stamp_sz);
			dl.text(Vec2{body_x, y + (line_h - body_ts.y) * 0.5f}, text, fg, body_sz);
			backend::Dummy({1.f, height});
			if (follow && row == count - 1) metrics::scrollHereY(1.f);
		}
	}
}

} // namespace

void LogPage::connect(AppLog& log, AppFeedback& feedback) {
	log_ = &log;
	auto& col = ui["logCol"_id];

	auto& head = col["logHead"_id];
	head["logTitle"_id].title = "运行日志";
	setStretch(head["logGrow"_id], 1.0f);

	auto& copy = head["logCopy"_id];
	copy.onClick([&log, &feedback] {
		copy_all(log);
		feedback.toast("日志已复制到剪贴板");
	});
	auto& clear = head["logClear"_id];
	clear.onClick([&log] { log.log_lines.clear(); });
	auto& autoScroll = head["logAuto"_id];
	autoScroll.onClick([this] { follow_ = !follow_; });

	// 级别筛选：全部 / 警告及以上 / 仅错误
	head["logAll"_id].onClick([this] { level_ = -1; });
	head["logWarn"_id].onClick([this] { level_ = 3; });
	head["logError"_id].onClick([this] { level_ = 4; });

	// 日志区：ChildRegion 原生描边 + 透明底，内边距统一；行内容由渲染回调自绘
	auto& body = col["logBody"_id];
	body.idname = "vocLogBody";
	body.border = true;
	body.flags = mk::winflags::NoBackground;
	body.body = [this, &log, viewport = LogViewport{}](const Vec2&) mutable { draw_log_body(log, level_, follow_, viewport); };
	setStretch(body, 1.0f);   // 日志区吃满剩余高度，标题行保持自然高
}

void LogPage::refresh() {
	auto& root = ui.root();
	const float fs = metrics::fontSize();

	style_card(root, fs);   // 字号 / 主题变化时同步卡片几何
	root["logCol"_id].spacing = fs * 0.55f;

	auto& head = root["logCol"_id]["logHead"_id];
	head.spacing = fs * 0.60f;
	int warnings = 0;
	int errors = 0;
	for (const LogLine& line : log_->log_lines) {
		if (line.level == 4) ++errors;
		if (line.level == 3 || line.level == 4) ++warnings;
	}
	// 副标题只放总行数；告警计数直接标在筛选按钮上，避免标题行被截断
	head["logTitle"_id].subtitle = std::to_string(log_->log_lines.size()) + " 行 · 实时输出";
	head["logAll"_id].label = "全部";
	head["logWarn"_id].label = warnings > 0 ? "警告+ " + std::to_string(warnings) : "警告+";
	head["logError"_id].label = errors > 0 ? "错误 " + std::to_string(errors) : "错误";
	head["logAuto"_id].label = follow_ ? "自动滚动" : "手动滚动";

	// 工具按钮统一轻量样式；筛选与「自动滚动」按当前态给出强调色反馈
	style_toolbar_button(head["logAll"_id], fs, level_ == -1);
	style_toolbar_button(head["logWarn"_id], fs, level_ == 3);
	style_toolbar_button(head["logError"_id], fs, level_ == 4);
	style_toolbar_button(head["logCopy"_id], fs, false);
	style_toolbar_button(head["logClear"_id], fs, false);
	style_toolbar_button(head["logAuto"_id], fs, follow_);

	auto& body = root["logCol"_id]["logBody"_id];
	body.padding = Vec2{fs * 1.0f, fs * 0.80f};
}

} // namespace voc::ui
} // extern "C++"
