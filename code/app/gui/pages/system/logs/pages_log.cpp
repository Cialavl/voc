#include "app/gui/pages/system/logs/page.h"
#include "app/gui/components/pages.h"

#include "app/gui/theme/theme.h"
#include "app/gui/components/widgets.h"

#include <imgui_mk/ui/wg2/font.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

// 运行日志页：mkui 控件树（Card + 行 + 按钮 + ChildRegion）
// 日志行是流式文本（时间戳 + 按级别着色 + 自动滚到底）：
//   - 按行用 mkui 画布（Canvas）手工排版（时间戳固定宽 + 正文同一行）；
//   - 滚动仍交给 ChildRegion 的原生子窗口：用 mkui 的 Spacer 占住内容高度，
//     需要跟随到底部时用 mkui::metrics::scrollHereY。
// 迁移前实现见 out/backup/ui-pre-mkui-20261115/pages_log.cpp

namespace voc::ui {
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
	return line.level >= filter;
}

void copy_all(const App& app) {
	std::string all;
	for (const auto& l : app.log_lines) {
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

// ChildRegion 渲染回调：日志行（流式排版，滚动由 ChildRegion 托管）。
// 画布绘制用屏幕坐标：area = 子窗口当前内容区（屏幕坐标）。
void draw_log_body(App& app, const Vec2& origin) {
	const Palette& p = pal();
	Canvas dl = Canvas::window();
	const Rect area = metrics::screenContentRect();
	static std::size_t last_count = 0;

	// 过滤后的可见日志（-1 全部 / 3 警告及以上 / 4 仅错误）
	std::vector<const LogLine*> shown;
	shown.reserve(app.log_lines.size());
	for (const LogLine& line : app.log_lines)
		if (log_matches(line, app.log_level_filter)) shown.push_back(&line);

	// 空状态：日志区占满整页，居中给一句提示 + 一句引导
	if (shown.empty()) {
		last_count = 0;
		if (app.log_lines.empty()) {
			empty_state(area, static_cast<int>(Icon::Terminal), "暂无日志", "运行或加载模型后，日志会实时显示在这里");
		} else {
			empty_state(area, static_cast<int>(Icon::Search), "当前筛选没有日志",
				"切换到「全部」查看完整输出");
		}
		return;
	}

	// 行高按界面字号算（FontScope 会切到更小的等宽字体，不能拿它当基准）
	const float fs = metrics::fontSize();
	const float line_h = fs * 1.42f;
	const float stamp_sz = fs * 0.78f;
	const float body_sz = fs * 0.84f;
	// 等宽字体：时间戳与正文都按等宽排版，路径/数字不会跳字宽
	FontScope mono(monoFont());
	const float stamp_w = metrics::textSizeAt(stamp_sz, "00:00").x;
	const float body_x = area.x + stamp_w + fs * 0.85f;
	const float body_w = std::max(0.0f, area.x + area.w - body_x);

	// 逐行手工排版：时间戳（暗色）+ 正文（按级别着色），两列在行内垂直居中
	float y = area.y;
	for (const LogLine* line : shown) {
		char stamp[24];
		const int total = static_cast<int>(line->at);
		std::snprintf(stamp, sizeof(stamp), "%02d:%02d", total / 60, total % 60);
		const std::string text = Mk::wg2::detail::ellipsize(line->text, body_w);
		const Vec2 stamp_ts = metrics::textSizeAt(stamp_sz, stamp);
		const Vec2 body_ts = metrics::textSizeAt(body_sz, text);
		dl.text(Vec2{area.x, y + (line_h - stamp_ts.y) * 0.5f}, stamp, rgba(p.text_dim), stamp_sz);
		dl.text(Vec2{body_x, y + (line_h - body_ts.y) * 0.5f}, text, level_color(line->level), body_sz);
		y += line_h;
	}

	// 画布绘制不推进子窗口光标：用 mkui 的 Spacer 占住内容高度，ChildRegion 才有可滚动内容。
	static Spacer<Id("logScrollSpace")> scroll_space;
	layout(scroll_space, Rect{origin.x, origin.y, std::max(1.0f, area.w),
		line_h * static_cast<float>(shown.size())});
	if (app.auto_scroll_log && last_count != shown.size()) metrics::scrollHereY(1.0f);
	last_count = shown.size();
}

} // namespace

LogPage::LogPage(App& a) : app(&a) {
	const float fs = metrics::fontSize();

	style_card(root, fs);   // 统一卡片样式（pages.h）：内外边距 / 圆角 / 底色
	auto& col = root.child;
	col.spacing = fs * 0.55f;

	auto& head = col.at<Id("logHead")>();
	head.spacing = fs * 0.60f;   // 标题与按钮、按钮之间留出清晰间距
	head.at<Id("logTitle")>().title = "运行日志";
	setStretch(head.at<Id("logGrow")>(), 1.0f);

	auto& copy = head.at<Id("logCopy")>();
	copy.label = "复制全部";
	copy.onClick = [&a] {
		copy_all(a);
		a.toast("日志已复制到剪贴板");
	};
	auto& clear = head.at<Id("logClear")>();
	clear.label = "清空";
	clear.onClick = [&a] { a.log_lines.clear(); };
	auto& autoScroll = head.at<Id("logAuto")>();
	autoScroll.label = "自动滚动";
	autoScroll.onClick = [&a] { a.auto_scroll_log = !a.auto_scroll_log; };

	// 级别筛选：全部 / 警告及以上 / 仅错误
	head.at<Id("logAll")>().label = "全部";
	head.at<Id("logAll")>().onClick = [&a] { a.log_level_filter = -1; };
	head.at<Id("logWarn")>().label = "警告+";
	head.at<Id("logWarn")>().onClick = [&a] { a.log_level_filter = 3; };
	head.at<Id("logError")>().label = "错误";
	head.at<Id("logError")>().onClick = [&a] { a.log_level_filter = 4; };

	// 日志区：ChildRegion 原生描边 + 透明底，内边距统一；行内容由渲染回调自绘
	auto& body = col.at<Id("logBody")>();
	body.idname = "vocLogBody";
	body.border = true;
	body.padding = Vec2{fs * 1.0f, fs * 0.80f};
	body.flags = mk::WinNoBackground;
	body.body = [&a](const Vec2& cp) { draw_log_body(a, cp); };
	setStretch(body, 1.0f);   // 日志区吃满剩余高度，标题行保持自然高
}

void LogPage::draw(const Rect& r) {
	if (!app) return;
	const float fs = metrics::fontSize();

	style_card(root, fs);   // 字号 / 主题变化时同步卡片几何
	root.child.spacing = fs * 0.55f;

	auto& head = root.child.at<Id("logHead")>();
	head.spacing = fs * 0.60f;
	int warnings = 0;
	int errors = 0;
	for (const LogLine& line : app->log_lines) {
		if (line.level >= 4) ++errors;
		if (line.level == 3) ++warnings;
	}
	// 副标题只放总行数；告警计数直接标在筛选按钮上，避免标题行被截断
	head.at<Id("logTitle")>().subtitle = std::to_string(app->log_lines.size()) + " 行 · 实时输出";
	head.at<Id("logAll")>().label = "全部";
	head.at<Id("logWarn")>().label = warnings > 0 ? "警告+ " + std::to_string(warnings) : "警告+";
	head.at<Id("logError")>().label = errors > 0 ? "错误 " + std::to_string(errors) : "错误";
	head.at<Id("logAuto")>().label = app->auto_scroll_log ? "自动滚动" : "手动滚动";

	// 工具按钮统一轻量样式；筛选与「自动滚动」按当前态给出强调色反馈
	style_toolbar_button(head.at<Id("logAll")>(), fs, app->log_level_filter == -1);
	style_toolbar_button(head.at<Id("logWarn")>(), fs, app->log_level_filter == 3);
	style_toolbar_button(head.at<Id("logError")>(), fs, app->log_level_filter == 4);
	style_toolbar_button(head.at<Id("logCopy")>(), fs, false);
	style_toolbar_button(head.at<Id("logClear")>(), fs, false);
	style_toolbar_button(head.at<Id("logAuto")>(), fs, app->auto_scroll_log);

	auto& body = root.child.at<Id("logBody")>();
	body.padding = Vec2{fs * 1.0f, fs * 0.80f};

	layout(root, r);
}

} // namespace voc::ui
