#include "ui/shell.h"

#include "core/fsutil.h"
#include "core/text.h"
#include "ui/dialog_service.h"
#include "ui/gsv_i18n.h"
#include "ui/native_theme.h"
#include "ui/theme.h"
#include "ui/widgets.h"

#include <imgui_mk/ui/wg2/canvas.h>
#include <imgui_mk/ui/wg2/style.h>
#include <imgui_mk/ui_context.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace voc::ui {
namespace {

struct NavItem {
	Icon icon;
	const char* label;
	int page;
	int view;           // -1 = 无子视图；>=0 = 页面内视图/页签索引
	const char* filter; // 非空 = 输出页的模块过滤（longcat / gsv / rvc）
};

struct NavGroup {
	const char* title;
	const NavItem* items;
	int count;
};

constexpr NavItem kLongcatNav[] = {
	{Icon::Wave, "声音克隆", 0, -1, nullptr},
	{Icon::Bolt, "音色工坊", 5, -1, nullptr},
	{Icon::Library, "音色库", 1, -1, nullptr},
	{Icon::History, "输出", 2, -1, "longcat"},
};

constexpr NavItem kGsvNav[] = {
	{Icon::Terminal, "语音合成", 8, 0, nullptr},
	{Icon::Bolt, "数据工具", 8, 1, nullptr},
	{Icon::Sparkle, "微调训练", 8, 2, nullptr},
	{Icon::History, "输出", 2, -1, "gsv"},
};

constexpr NavItem kRvcNav[] = {
	{Icon::Mic, "变声", 6, 0, nullptr},
	{Icon::Wave, "音源分离", 6, 2, nullptr},
	{Icon::Bolt, "模型工具", 6, 1, nullptr},
	{Icon::Sparkle, "训练", 7, -1, nullptr},
	{Icon::Play, "实时变声", 9, -1, nullptr},
	{Icon::Info, "常见问题", 6, 3, nullptr},
	{Icon::History, "输出", 2, -1, "rvc"},
};

constexpr NavItem kSystemNav[] = {
	{Icon::Terminal, "运行日志", 3, -1, nullptr},
	{Icon::Sliders, "设置", 4, -1, nullptr},
};

constexpr NavGroup kNavGroups[] = {
	{"龙猫", kLongcatNav, static_cast<int>(sizeof(kLongcatNav) / sizeof(kLongcatNav[0]))},
	{"GSV", kGsvNav, static_cast<int>(sizeof(kGsvNav) / sizeof(kGsvNav[0]))},
	{"RVC", kRvcNav, static_cast<int>(sizeof(kRvcNav) / sizeof(kRvcNav[0]))},
	{"系统", kSystemNav, static_cast<int>(sizeof(kSystemNav) / sizeof(kSystemNav[0]))},
};

bool nav_active(const App& a, const NavItem& nav) {
	const int page = a.page == 10 ? 5 : a.page;   // 旧 page10 兼容到音色工坊
	if (page != nav.page) return false;
	if (nav.view >= 0) {
		const int current = nav.page == 8 ? a.gsv_view_index : (nav.page == 6 ? a.rvc_tab_index : -1);
		if (current != nav.view) return false;
	}
	if (nav.filter != nullptr && a.results_filter != nav.filter) return false;
	return true;
}

void nav_click(App& a, const NavItem& nav) {
	a.page = nav.page;
	if (nav.view >= 0) {
		if (nav.page == 8) a.gsv_view_request = nav.view;
		else if (nav.page == 6) a.rvc_tab_request = nav.view;
	}
	if (nav.filter != nullptr) a.results_filter = nav.filter;
}

int results_count_for(const std::vector<ResultItem>& results, const char* filter) {
	if (filter == nullptr) return static_cast<int>(results.size());
	const std::string key = filter;
	int count = 0;
	for (const ResultItem& item : results) {
		if (item.module == key) ++count;
	}
	return count;
}

std::string current_crumb(const App& a) {
	if (a.page == 5 || a.page == 10) return "龙猫 › 音色工坊";
	for (const NavGroup& group : kNavGroups) {
		for (int i = 0; i < group.count; ++i) {
			const NavItem& nav = group.items[i];
			if (nav_active(a, nav)) return std::string(group.title) + " › " + nav.label;
		}
	}
	const char* fallback[] = {"声音克隆", "音色库", "输出", "运行日志", "设置", "音色工厂",
		"变声", "训练", "语音合成", "实时变声", "语音切片"};
	const int page = (a.page >= 0 && a.page < 11) ? a.page : 0;
	return fallback[page];
}

float nav_row_height() { return mk::metrics::fontSize() * 1.8f; }

// 载入 .txt 台词：截断到 12000 字节（旧编辑器缓冲上限），直接写 App::script（台词唯一来源）
void load_text_into_editor(App& app, const std::string& path) {
	if (path.empty()) return;
	std::string text = voc::read_text_file(path);
	if (text.size() > 12000) text.resize(12000);
	app.script = std::move(text);
	app.toast("已载入台词：" + voc::path_filename(path));
}

// ============ 文本排版（Canvas 版：逐字换行，行高 = 字号，与旧 TextWrapped 行距一致） ============

std::size_t utf8_step(unsigned char lead) {
	if ((lead & 0x80u) == 0) return 1;
	if ((lead & 0xE0u) == 0xC0u) return 2;
	if ((lead & 0xF0u) == 0xE0u) return 3;
	return 4;
}

// 从 start 起、宽度不超过 width 的一行结束位置（至少包含一个码点）
std::size_t wrapped_line_end(std::string_view s, std::size_t start, std::size_t limit, float width, float size) {
	float line_w = 0.0f;
	std::size_t best = start;
	for (std::size_t i = start; i < limit;) {
		const std::size_t next = std::min(limit, i + utf8_step(static_cast<unsigned char>(s[i])));
		const float w = mk::metrics::textSizeAt(size, s.substr(i, next - i)).x;
		if (i > start && line_w + w > width) break;
		line_w += w;
		best = next;
		i = next;
	}
	return best;
}

// 逐行绘制自动换行文本；返回实际占用高度
float text_wrapped_manual(Canvas& dl, float x, float top, float width, std::string_view s, Color32 color, float size) {
	float y = top;
	std::size_t pos = 0;
	while (pos < s.size()) {
		std::size_t line_end = s.find('\n', pos);
		if (line_end == std::string_view::npos) line_end = s.size();
		std::size_t line_start = pos;
		while (line_start < line_end) {
			const std::size_t line_stop = wrapped_line_end(s, line_start, line_end, width, size);
			text(dl, Vec2{x, y}, s.substr(line_start, line_stop - line_start), color, size);
			y += size;
			line_start = line_stop;
			while (line_start < line_end && s[line_start] == ' ') ++line_start;   // 行首不留空格
		}
		pos = line_end + 1;
	}
	return y - top;
}

// ============ 排版小工具（仅供本文件的自绘回调使用） ============

// 主题感知的淡底色：暗色主题是白罩、亮色主题是黑罩（同一套语义透明度，换肤不跑色）
Color32 soft_fill(float k) { return rgba(pal().hover, k); }

// 逐字加字距（ASCII 小标 / 分组标题用）：返回文本总显示宽
float text_tracked(Canvas& dl, Vec2 pos, std::string_view s, Color32 color, float size, float tracking) {
	float w = 0.0f;
	for (std::size_t i = 0; i < s.size();) {
		const std::size_t n = std::min(utf8_step(static_cast<unsigned char>(s[i])), s.size() - i);
		const std::string_view piece = s.substr(i, n);
		dl.text(pos, piece, color, size);
		const float pw = mk::metrics::textSizeAt(size, piece).x;
		pos.x += pw + tracking;
		w += pw + tracking;
		i += n;
	}
	return w > 0.0f ? w - tracking : 0.0f;
}

// 文本盒竖直居中到 cy（比用行高估算更准，中英数字混排时基线一致）
void text_vcentered(Canvas& dl, float x, float cy, std::string_view s, Color32 color, float size) {
	const Vec2 ts = mk::metrics::textSizeAt(size, s);
	dl.text(Vec2{x, cy - ts.y * 0.5f}, s, color, size);
}

// 顶栏图标按钮：圆角 hover 底 + 描边 + 手型 + tooltip（按下时用强调色提示）
bool header_icon_button(const char* id, const Rect& rect, Icon kind, const char* tooltip) {
	const Palette& p = pal();
	const float rad = rect.w * 0.30f;
	const mk::Hit hit = mk::hitTest(id, rect);
	Canvas dl = Canvas::window();
	if (hit.hovered || hit.active) {
		dl.rectFilled(tl(rect), br(rect), hit.active ? rgba(p.accent_soft) : soft_fill(1.5f), rad);
		dl.rect(tl(rect), br(rect), rgba(p.border, hit.active ? 1.3f : 0.9f), rad, 1.0f);
	}
	const Color32 fg = hit.active ? rgba(p.accent) : (hit.hovered ? rgba(p.text) : rgba(p.text_muted));
	icon(dl, kind, Vec2{rect.x + rect.w * 0.5f, rect.y + rect.h * 0.5f}, std::min(rect.w, rect.h) * 0.44f, fg);
	if (hit.hovered) {
		mk::setCursor(mk::Cursor::Hand);
		if (tooltip && *tooltip) mk::metrics::tooltip(tooltip);
	}
	return hit.pressed;
}

// ============ 顶栏绘制（ChildRegion.body 渲染回调：屏幕坐标） ============

void draw_header_body(App& a, const Rect& r) {
	const Palette& p = pal();
	Canvas dl = Canvas::window();
	const float fs = mk::metrics::fontSize();
	const float cy = r.y + r.h * 0.5f;

	// 顶栏统一间距 token：和状态栏/内容卡片用同一套内边距与分组间隔
	const float pad_x = fs * 1.30f;        // 左右安全边距
	const float icon_size = fs * 2.30f;    // 图标按钮点击区（正方形）
	const float icon_gap = fs * 0.85f;     // 两个图标按钮之间
	const float group_gap = fs * 1.25f;    // 左侧面包屑与右侧图标组之间
	const float brand_gap = fs * 0.85f;    // 品牌 logo 与文字之间
	const float tag_gap = fs * 0.70f;      // 中文名与英文小标之间

	// 底色 + 底部分隔线（比侧栏 / 状态栏的分隔更淡一档）
	dl.rectFilled(tl(r), br(r), rgba(p.panel));
	dl.line(Vec2{r.x, r.y + r.h - 1.0f}, Vec2{r.x + r.w, r.y + r.h - 1.0f}, rgba(p.border, 1.4f));

	// —— 左组：品牌（logo + 中文名 + 英文小标）——
	Rect logo{r.x + pad_x, cy - fs * 1.08f, fs * 2.16f, fs * 2.16f};
	dl.circleFilled(Vec2{logo.x + logo.w * 0.5f, cy}, fs * 2.05f, rgba(p.accent, 0.10f), 40);
	dl.rectFilled(tl(logo), br(logo), rgba(p.accent), fs * 0.58f);
	dl.multiColorRect(tl(logo), br(logo), rgba(Vec4{1.0f, 1.0f, 1.0f, 0.16f}), rgba(Vec4{0.0f, 0.0f, 0.0f, 0.18f}),
		rgba(Vec4{0.0f, 0.0f, 0.0f, 0.18f}), rgba(Vec4{1.0f, 1.0f, 1.0f, 0.16f}));
	icon(dl, Icon::Wave, Vec2{logo.x + logo.w * 0.5f, cy}, fs * 1.20f, mk::color(Vec4{1.0f, 1.0f, 1.0f, 0.97f}));

	const char* brand_text = "声匠";
	const char* brand_tag = "VOICE STUDIO";
	const float brand_sz = fs * 1.24f;
	const float tag_sz = fs * 0.58f;
	const Vec2 brand_ts = mk::metrics::textSizeAt(brand_sz, brand_text);
	const float brand_x = logo.x + logo.w + brand_gap;
	const float name_y = cy - brand_ts.y * 0.5f;
	text(dl, Vec2{brand_x, name_y}, brand_text, rgba(p.text), brand_sz);
	const float tag_x = brand_x + brand_ts.x + tag_gap;
	const float tag_y = name_y + brand_ts.y - tag_sz - fs * 0.02f;   // 底边对齐（中文字形略下坠）
	const float tag_w = text_tracked(dl, Vec2{tag_x, tag_y}, brand_tag, rgba(p.text_dim), tag_sz, fs * 0.055f);

	// —— 层级：品牌 │ 模块 › 页面（模块弱化、页面强调，跟随导航/子视图更新）——
	const std::string crumb = current_crumb(a);
	const std::string crumb_sep_text = " › ";   // 注意 '›' 是 3 字节 UTF-8，不能用固定 3 偏移
	const std::size_t crumb_sep = crumb.find(crumb_sep_text);
	const std::string crumb_module = crumb_sep == std::string::npos ? std::string() : crumb.substr(0, crumb_sep);
	const std::string crumb_page = crumb_sep == std::string::npos ? crumb
		: crumb.substr(crumb_sep + crumb_sep_text.size());
	const float crumb_sz = fs * 0.94f;
	const float module_sz = fs * 0.84f;
	const float chevron_sz = fs * 0.90f;
	const float bar_w = fs * 0.14f;
	const float bar_gap = fs * 0.55f;
	const float seg_gap = fs * 0.50f;
	const Vec2 module_ts = mk::metrics::textSizeAt(module_sz, crumb_module);
	const Vec2 page_ts = mk::metrics::textSizeAt(crumb_sz, crumb_page);
	const float chevron_w = fs * 0.80f;
	const float sep_x = tag_x + tag_w + fs * 1.45f;
	dl.line(Vec2{sep_x, cy - fs * 0.70f}, Vec2{sep_x, cy + fs * 0.70f}, rgba(p.border, 0.85f), 1.0f);

	const float crumb_x = sep_x + fs * 1.20f;

	// —— 右组：只保留主题 / 帮助两个图标按钮（引擎与模型状态不占用顶栏）——
	const float right_edge = r.x + r.w - pad_x;
	const Rect help{right_edge - icon_size, cy - icon_size * 0.5f, icon_size, icon_size};
	const Rect theme{help.x - icon_gap - icon_size, cy - icon_size * 0.5f, icon_size, icon_size};
	const float crumb_avail = std::max(0.0f, theme.x - group_gap - crumb_x);
	if (crumb_avail > bar_w + bar_gap) {
		float x = crumb_x;
		dl.rectFilled(Vec2{x, cy - fs * 0.30f}, Vec2{x + bar_w, cy + fs * 0.30f}, rgba(p.accent, 0.85f), bar_w * 0.5f);
		x += bar_w + bar_gap;
		if (!crumb_module.empty()) {
			text_vcentered(dl, x, cy, crumb_module, rgba(p.text_dim), module_sz);
			x += module_ts.x + seg_gap;
		}
		// 层级箭头用线段绘制（不依赖字体子集里的 › 字形）
		{
			const float arrow_x = x + fs * 0.18f;
			const float arrow_h = fs * 0.30f;
			const float arrow_w = fs * 0.24f;
			dl.line(Vec2{arrow_x, cy - arrow_h}, Vec2{arrow_x + arrow_w, cy}, rgba(p.text_dim), 1.4f);
			dl.line(Vec2{arrow_x + arrow_w, cy}, Vec2{arrow_x, cy + arrow_h}, rgba(p.text_dim), 1.4f);
		}
		x += chevron_w + seg_gap;
		const float page_space = std::max(0.0f, crumb_x + crumb_avail - x);
		if (page_space > fs * 2.0f) {
			const std::string shown = Mk::wg2::detail::ellipsize(crumb_page, page_space);
			text_vcentered(dl, x, cy, shown, rgba(p.text), crumb_sz);
		}
	}

	// 帮助 / 主题（图标按钮做成正方形点击区，间距一致）
	if (header_icon_button("##helpBtn", help, Icon::Info, "帮助 (F1)")) a.show_help = true;
	if (header_icon_button("##themeBtn", theme, a.cfg.light_theme ? Icon::Moon : Icon::Sun,
			a.cfg.light_theme ? "切换到暗夜主题" : "切换到晨光主题")) {
		a.cfg.light_theme = !a.cfg.light_theme;
		if (hooks().apply_theme) hooks().apply_theme(a.cfg.light_theme);
		a.save_settings();
	}

	// 原生标题栏跟随当前导航页（模块 › 页面），不再固定显示「音色克隆工作台」
	static std::string last_window_title;
	const std::string window_title = "声匠 · " + current_crumb(a);
	if (window_title != last_window_title) {
		set_native_window_title(window_title.c_str());
		last_window_title = window_title;
	}
}


void draw_sidebar_body(App& a, const Rect& r) {
	const Palette& p = pal();
	Canvas dl = Canvas::window();
	const float fs = mk::metrics::fontSize();

	dl.rectFilled(tl(r), br(r), rgba(p.panel));
	dl.line(Vec2{r.x + r.w - 1.0f, r.y}, Vec2{r.x + r.w - 1.0f, r.y + r.h}, rgba(p.border, 1.4f));

	const float item_h = nav_row_height();
	const float item_gap = fs * 0.06f;
	const float item_x = r.x + fs * 1.10f;   // 与顶栏/状态栏的左安全边距对齐
	const float item_w = r.w - fs * 2.20f;
	const float row_rad = fs * 0.55f;

	// 内容总高（分组标题 + 行 + 间距）；超出可视区时可滚动（滚轮 / 滚动条）
	constexpr int kGroupCount = static_cast<int>(sizeof(kNavGroups) / sizeof(kNavGroups[0]));
	float needed = fs * 1.0f;
	for (int gi = 0; gi < kGroupCount - 1; ++gi) {   // 最后一组（系统）固定在底部，不参与滚动区
		const NavGroup& group = kNavGroups[gi];
		needed += fs * 0.8f + static_cast<float>(group.count) * (item_h + item_gap) + fs * 0.15f;
	}

	// 底部引擎卡片：空间不足时隐藏（导航优先，保证所有入口可达）
	// 固定底部：系统组（运行日志 / 设置）始终可见；模块组过多时滚动
	const NavGroup& pinned = kNavGroups[kGroupCount - 1];
	const float pinned_h = fs * 0.8f + static_cast<float>(pinned.count) * (item_h + item_gap) + fs * 0.2f;
	const float pinned_top = r.y + r.h - pinned_h - fs * 0.25f;
	const Rect nav_view{r.x, r.y, r.w, std::max(fs * 4.0f, pinned_top - r.y)};

	static ScrollList nav_scroll;
	const Rect content = scroll_begin("##vocSidebarNav", nav_view, needed, nav_scroll, dl);

	float offset = fs * 0.8f;
	auto row_rect = [&](float height) {
		const Rect row{item_x, content.y + offset - nav_scroll.scroll, item_w, height};
		offset += height;
		return row;
	};

	auto draw_row = [&](int uid, const NavItem& nav, int badge, const Rect& row) {
		const mk::Hit hit = mk::hitTest(uid, "##nav", row);
		const bool active = nav_active(a, nav);

		if (active) {
			dl.rectFilled(tl(row), br(row), rgba(p.accent_soft), row_rad);
			// 左侧指示条：两端圆角的细胶囊
			const float bar_w = fs * 0.14f;
			dl.rectFilled(Vec2{row.x, row.y + fs * 0.50f}, Vec2{row.x + bar_w, row.y + row.h - fs * 0.50f},
				rgba(p.accent), bar_w * 0.5f);
		} else if (hit.hovered) {
			dl.rectFilled(tl(row), br(row), soft_fill(1.25f), row_rad);
		}

		const Color32 fg = active ? rgba(p.accent) : (hit.hovered ? rgba(p.text) : rgba(p.text_muted));
		icon(dl, nav.icon, Vec2{row.x + fs * 1.15f, row.y + row.h * 0.5f}, fs * 1.02f, fg);
		text_vcentered(dl, row.x + fs * 2.25f, row.y + row.h * 0.5f, nav.label, fg, fs * 0.92f);

		if (badge >= 0) {
			char buf[16];
			std::snprintf(buf, sizeof(buf), "%d", badge);
			const float b_sz = fs * 0.66f;
			const float b_h = fs * 1.24f;
			const float b_w = std::max(fs * 1.55f, chip_width(buf, b_sz));
			const Rect badge_rect{row.x + row.w - b_w - fs * 0.60f, row.y + (row.h - b_h) * 0.5f, b_w, b_h};
			chip(dl, badge_rect, buf, active ? rgba(p.accent) : rgba(p.text_dim),
				active ? rgba(p.accent, 0.14f) : soft_fill(1.35f), b_sz);
		}

		if (hit.hovered) mk::setCursor(mk::Cursor::Hand);
		if (hit.pressed) nav_click(a, nav);
	};

	auto badge_for = [&](const NavItem& nav) {
		if (nav.page == 1) return static_cast<int>(a.library.voices.size());       // 音色库
		if (nav.page == 5) return -1;                                              // 音色工坊：不显示旧工厂计数
		if (nav.page == 2) return results_count_for(a.results, nav.filter);       // 模块输出
		return -1;
	};

	// 分组标题：字距拉开 + 降低对比，和导航行文字区分层级
	auto section = [&](const char* label) {
		const Rect row = row_rect(fs * 0.8f);
		text_tracked(dl, Vec2{item_x + fs * 0.45f, row.y + fs * 0.12f}, label, rgba(p.text_dim), fs * 0.66f,
			fs * 0.075f);
	};

	auto item = [&](int uid, const NavItem& nav, int badge) {
		const Rect row = row_rect(item_h);
		offset += item_gap;
		if (!scroll_visible(nav_view, row)) return;
		draw_row(uid, nav, badge, row);
	};

	int nav_uid = 100;
	for (int group_index = 0; group_index < kGroupCount - 1; ++group_index) {
		const NavGroup& group = kNavGroups[group_index];
		if (group_index > 0) offset += fs * 0.15f;
		section(group.title);
		for (int i = 0; i < group.count; ++i) item(nav_uid++, group.items[i], badge_for(group.items[i]));
	}

	scroll_end(dl);

	// —— 底部固定「系统」组（不受滚动影响，设置始终可见）——
	// 先用面板色盖住滚动区边界处的半行内容，再画一条分隔线，层级更清晰
	const float pinned_cover_top = pinned_top - fs * 0.35f;
	dl.rectFilled(Vec2{r.x, pinned_cover_top}, Vec2{r.x + r.w, r.y + r.h}, rgba(p.panel));
	dl.line(Vec2{r.x + fs * 0.55f, pinned_cover_top}, Vec2{r.x + r.w - fs * 0.55f, pinned_cover_top},
		rgba(p.border, 0.75f), 1.0f);
	float pinned_y = pinned_top;
	text_tracked(dl, Vec2{item_x + fs * 0.45f, pinned_y + fs * 0.12f}, pinned.title, rgba(p.text_dim), fs * 0.66f,
		fs * 0.075f);
	pinned_y += fs * 0.8f;
	for (int i = 0; i < pinned.count; ++i) {
		const Rect row{item_x, pinned_y, item_w, item_h};
		draw_row(nav_uid++, pinned.items[i], -1, row);
		pinned_y += item_h + item_gap;
	}
}

// ============ 状态栏绘制（ChildRegion.body 渲染回调：屏幕坐标） ============

void draw_status_body(App& a, const Rect& r) {
	const Palette& p = pal();
	Canvas dl = Canvas::window();
	const float fs = mk::metrics::fontSize();
	const float cy = r.y + r.h * 0.5f;

	dl.rectFilled(tl(r), br(r), rgba(p.panel));
	dl.line(Vec2{r.x, r.y}, Vec2{r.x + r.w, r.y}, rgba(p.border, 1.3f));

	// 左侧：当前页面的相关状态（阶段 / 进度 / 错误），所有页面共用同一条状态栏
	struct BarState {
		Color32 dot = rgba(p.text_dim);
		bool busy = false;
		std::string text;
		float progress = -1.0f;
	};
	const auto first_line = [](const std::string& text) {
		const auto newline = text.find('\n');
		return newline == std::string::npos ? text : text.substr(0, newline);
	};
	BarState s{};
	switch (a.page) {
	case 0: {   // 龙猫 · 声音克隆（引擎加载 / 生成本体）
		if (a.run.active()) {
			s.busy = true;
			s.dot = rgba(p.accent);
			s.progress = std::clamp(a.run.shown, 0.0f, 1.0f);
			s.text = "生成中";
			if (a.run.chunks > 0) s.text += " · 第 " + std::to_string(a.run.chunk) + " / " + std::to_string(a.run.chunks) + " 段";
		} else if (a.engine.loading()) {
			s.busy = true;
			s.dot = rgba(p.accent);
			s.progress = std::clamp(a.engine.progress, 0.0f, 1.0f);
			s.text = "加载模型 · " + a.engine.stage_text;
		} else if (a.engine.failed()) {
			s.dot = rgba(p.danger);
			s.text = "模型加载失败";
			if (!a.engine.error.empty()) s.text += " · " + first_line(a.engine.error);
		} else if (a.engine.ready()) {
			s.dot = rgba(p.success);
			s.text = "模型就绪 · 填好台词后开始生成";
		} else {
			s.dot = rgba(p.warning);
			s.text = "就绪 · 先点「加载模型」";
		}
		break;
	}
	case 1: {   // 音色库（选择 / 试听）
		s.dot = rgba(p.success);
		s.text = "音色库 " + std::to_string(a.library.voices.size()) + " 个音色";
		if (const VoiceProfile* v = a.voice()) s.text += " · 已选 " + v->name;
		if (a.clip_playing) {
			s.busy = true;
			s.dot = rgba(p.accent);
			s.text = "试听中 · " + path_filename(a.clip_path);
		}
		break;
	}
	case 2: {   // 输出（当前模块过滤 / 试听）
		s.dot = rgba(p.success);
		s.text = "生成记录 " + std::to_string(a.results.size()) + " 条";
		if (!a.results_filter.empty()) s.text += " · 当前模块 " + a.results_filter;
		if (a.clip_playing) {
			s.busy = true;
			s.dot = rgba(p.accent);
			s.text = "试听中 · " + path_filename(a.clip_path);
		}
		break;
	}
	case 3: {   // 运行日志
		int warnings = 0, errors = 0;
		for (const LogLine& line : a.log_lines) {
			if (line.level >= 4) ++errors;
			else if (line.level == 3) ++warnings;
		}
		s.dot = errors > 0 ? rgba(p.danger) : (warnings > 0 ? rgba(p.warning) : rgba(p.success));
		s.text = "运行日志 " + std::to_string(a.log_lines.size()) + " 行 · 警告 " + std::to_string(warnings)
			+ " · 错误 " + std::to_string(errors);
		break;
	}
	case 4: {   // 设置
		s.dot = a.dirty_settings ? rgba(p.warning) : rgba(p.success);
		s.text = a.dirty_settings ? "设置已修改 · 自动保存中" : "设置已保存 · 修改后自动保存";
		break;
	}
	case 5:       // 龙猫 · 音色工坊（切片工作台）
	case 10: {    // 兼容旧 page10（语音切片）
		if (!a.slice_workbench_status.empty()) {
			s.text = a.slice_workbench_status;
			s.busy = a.slice_workbench_busy;
			s.progress = a.slice_workbench_progress;
			s.dot = a.slice_workbench_level >= 3 ? rgba(p.danger)
				: (a.slice_workbench_level == 2 ? rgba(p.warning)
				: (a.slice_workbench_level == 1 ? rgba(p.success) : rgba(p.text_dim)));
		} else {
			s.dot = rgba(p.warning);
			s.text = "音色工坊 · 选择 raw/<角色>/ 后点分析";
		}
		break;
	}
	case 6: {   // RVC（侧栏四个子页面）
		s.dot = rgba(p.text_dim);
		switch (a.rvc_tab_index) {
		case 0: {   // 变声
			const RvcState& rvc = a.rvc;
			if (rvc.active()) {
				s.busy = true;
				s.dot = rgba(p.accent);
				s.progress = std::clamp(rvc.shown, 0.0f, 1.0f);
				s.text = rvc.phase;
			} else if (rvc.failed) {
				s.dot = rgba(p.danger);
				s.text = "RVC 变声失败";
				if (!rvc.error.empty()) s.text += " · " + first_line(rvc.error);
			} else if (rvc.done) {
				s.dot = rgba(p.success);
				s.text = rvc.summary.empty() ? "RVC 变声完成" : rvc.summary;
			} else {
				s.text = "RVC 变声 · 选择输入与模型后开始";
			}
			break;
		}
		case 1: {   // 模型工具
			const RvcToolState& tool = a.rvc_tool;
			if (tool.active()) {
				s.busy = true;
				s.dot = rgba(p.accent);
				s.progress = std::clamp(tool.shown, 0.0f, 1.0f);
				s.text = "模型工具 · " + tool.phase;
			} else if (tool.failed) {
				s.dot = rgba(p.danger);
				s.text = "模型工具失败";
				if (!tool.error.empty()) s.text += " · " + first_line(tool.error);
			} else if (tool.done) {
				s.dot = rgba(p.success);
				s.text = tool.summary.empty() ? "模型工具完成" : tool.summary;
			} else {
				s.text = "模型工具 · 融合 / 提取小模型";
			}
			break;
		}
		case 2:
			if (a.rvc_sep_running) {
				s.busy = true;
				s.dot = rgba(p.accent);
				s.progress = std::clamp(a.rvc_sep_progress, 0.0f, 1.0f);
				s.text = a.rvc_sep_status.empty() ? "音源分离中" : a.rvc_sep_status;
			} else if (!a.rvc_sep_error.empty()) {
				s.dot = rgba(p.danger);
				s.text = "音源分离失败 · " + first_line(a.rvc_sep_error);
			} else if (!a.rvc_sep_status.empty()) {
				s.dot = rgba(p.success);
				s.text = a.rvc_sep_status;
			} else {
				s.text = "音源分离 · 选择输入后开始";
			}
			break;
		default:
			s.text = "常见问题 · RVC 使用与报错";
			break;
		}
		break;
	}
	case 7: {   // RVC 训练
		const RvcTrainState& train = a.rvc_train;
		if (train.active()) {
			s.busy = true;
			s.dot = rgba(p.accent);
			s.progress = std::clamp(train.shown, 0.0f, 1.0f);
			s.text = "训练中 · " + train.phase;
			if (train.epochs > 0) s.text += " · 第 " + std::to_string(train.epoch) + " / " + std::to_string(train.epochs) + " 轮";
		} else if (train.failed) {
			s.dot = rgba(p.danger);
			s.text = "训练失败";
			if (!train.error.empty()) s.text += " · " + first_line(train.error);
		} else if (train.done) {
			s.dot = rgba(p.success);
			s.text = "RVC 训练完成";
		} else {
			s.text = "RVC 训练 · 选择素材与底模后开始";
		}
		break;
	}
	case 8: {   // GSV（语音合成 / 数据工具 / 微调训练）
		if (a.gsv_view_index == 1) {
			s.text = "GSV 数据工具 · 音频切片 / UVR5 / 降噪 / 识别 / 标注 / 数据集准备";
		} else if (a.gsv_view_index == 2) {
			const bool active = a.gsv_training_active.load();
			s.busy = active;
			s.dot = active ? rgba(p.accent) : rgba(p.text_dim);
			s.text = active ? "GSV 微调训练 · 进行中" : "GSV 微调训练 · 待命";
		} else {
			const auto& g = a.gsv;
			if (g.active()) {
				s.busy = true;
				s.dot = rgba(p.accent);
				s.text = g.phase_text.empty() ? "正在合成" : g.phase_text;
				if (g.chunks > 0 && g.chunk > 0) s.text += " · 第 " + std::to_string(g.chunk) + " / " + std::to_string(g.chunks) + " 段";
				s.progress = std::clamp(g.shown, 0.0f, 1.0f);
			} else if (g.failed) {
				s.dot = rgba(p.danger);
				s.text = "合成失败";
				if (!g.error.empty()) s.text += " · " + first_line(g.error);
			} else if (g.done) {
				s.dot = rgba(p.success);
				char line[192];
				std::snprintf(line, sizeof(line), "合成完成 · %.1fs · 用时 %.1fs", g.audio_seconds, g.elapsed());
				s.text = line;
				s.progress = std::clamp(g.shown, 0.0f, 1.0f);
			} else {
				s.dot = g.loaded ? rgba(p.warning) : rgba(p.text_dim);
				s.text = g.loaded ? "GSV 就绪 · 填好文本后开始生成" : "GSV 待命 · 首次生成会自动加载模型";
			}
		}
		break;
	}
	case 9: {   // 实时变声
		const RealtimeState& rt = a.realtime;
		if (rt.running) {
			s.busy = true;
			s.dot = rgba(p.accent);
			s.text = rt.loading ? "实时变声加载中" : "实时变声运行中 · " + rt.phase;
		} else if (rt.failed) {
			s.dot = rgba(p.danger);
			s.text = "实时变声失败";
			if (!rt.error.empty()) s.text += " · " + first_line(rt.error);
		} else if (rt.ready) {
			s.dot = rgba(p.success);
			s.text = "实时变声就绪";
		} else {
			s.text = "实时变声 · 选择设备后开始";
		}
		break;
	}
	default:
		s.text = a.status;
		break;
	}
	if (s.text.empty()) s.text = a.status;
	if (s.busy) s.dot = rgba(p.accent);
	Color32 dot = s.dot;
	const bool busy = s.busy;
	const std::string left_text = s.text;
	const float progress = s.progress;
	const float text_x = r.x + fs * 1.80f;

	// 右侧信息：FPS / 音色与记录数 / 当前音色，用更淡的分隔符分段
	const VoiceProfile* v = a.voice();
	char fps[48];
	std::snprintf(fps, sizeof(fps), "%d FPS", static_cast<int>(mk::metrics::framerate()));
	char counts[128];
	std::snprintf(counts, sizeof(counts), "音色 %d · 记录 %d", static_cast<int>(a.library.voices.size()),
		static_cast<int>(a.results.size()));
	const std::string voice_name = v ? v->name : std::string("未选音色");
	const float info_sz = fs * 0.74f;
	const float gap = fs * 0.95f;
	const float right = r.x + r.w - fs * 1.30f;   // 与顶栏左右安全边距对齐

	auto divider = [&](float x) {
		dl.line(Vec2{x, cy - fs * 0.55f}, Vec2{x, cy + fs * 0.55f}, rgba(p.border, 0.70f), 1.0f);
	};
	auto draw_segment = [&](std::string_view s, Color32 color, float right_edge) {
		const Vec2 ts = mk::metrics::textSizeAt(info_sz, s);
		text(dl, Vec2{right_edge - ts.x, cy - ts.y * 0.5f}, s, color, info_sz);
		return right_edge - ts.x;
	};

	float cursor = right;
	cursor = draw_segment(voice_name, rgba(p.text_muted), cursor);
	cursor -= gap;
	divider(cursor);
	cursor -= gap;
	cursor = draw_segment(counts, rgba(p.text_dim), cursor);
	cursor -= gap;
	divider(cursor);
	cursor -= gap;
	cursor = draw_segment(fps, rgba(p.text_dim), cursor);

	// 左侧状态文本（GSV 合成页右侧可带进度条），按剩余宽度省略，不和右侧信息挤在一起
	float left_limit = cursor - gap;
	const bool indeterminate = busy && progress <= 0.0f;
	if ((progress >= 0.0f || indeterminate) && left_limit - text_x > fs * 26.0f) {
		const float bar_w = fs * 10.0f;
		const float bar_h = fs * 0.34f;
		const float bar_x = left_limit - bar_w;
		const Rect track{bar_x, cy - bar_h * 0.5f, bar_w, bar_h};
		dl.rectFilled(tl(track), br(track), soft_fill(1.2f), bar_h * 0.5f);
		if (indeterminate) {
			// 转写/对齐等没有细粒度百分比的阶段：显示循环滑动的忙碌条，避免出现一条空灰条。
			// 高亮段从轨道左侧外进入、从右侧外离开；两端都完全不可见后再循环，
			// 避免“到尾部还没消失就跳回头部”的突变。
			const float segment = bar_w * 0.24f;
			const float phase = std::fmod(mk::metrics::time() * 0.55f, 1.0f);
			const float fill_x = bar_x - segment + (bar_w + segment) * phase;
			const float fill_left = std::max(fill_x, bar_x);
			const float fill_right = std::min(fill_x + segment, bar_x + bar_w);
			if (fill_right > fill_left) {
				const Rect fill{fill_left, cy - bar_h * 0.5f, fill_right - fill_left, bar_h};
				dl.rectFilled(tl(fill), br(fill), rgba(p.accent), bar_h * 0.5f);
			}
		} else if (progress > 0.0f) {
			const Rect fill{bar_x, cy - bar_h * 0.5f, bar_w * std::clamp(progress, 0.0f, 1.0f), bar_h};
			dl.rectFilled(tl(fill), br(fill), rgba(p.accent), bar_h * 0.5f);
		}
		left_limit = bar_x - gap;
	}
	const float left_w = left_limit - text_x;
	if (left_w > fs * 2.0f) {
		const std::string shown = Mk::wg2::detail::ellipsize(left_text, left_w);
		text_vcentered(dl, text_x, cy, shown, rgba(p.text_muted), fs * 0.78f);
	}
}

} // namespace

// ============ 顶栏 ============

void HeaderWidget::setup(Mk::UiContext& ctx) {
	(void)ctx;
	// 组合控件的根：无外边距/间距，让 ChildRegion 恰好铺满给定矩形
	root.marginX = 0.0f;
	root.marginY = 0.0f;
	root.spacing = 0.0f;

	mk::ChildRegion<mk::Id("vocHeaderBody")>& body = root.at<mk::Id("vocHeaderBody")>();
	body.idname = "##vocHeaderBody";
	body.border = false;
	body.padding = Vec2{0.0f, 0.0f};
	body.flags = mk::WinNoScrollbar | mk::WinNoScrollWithMouse;
	body.body = [this](const Vec2&) { if (app) draw_header_body(*app, rect); };
}

mk::Size HeaderWidget::hint(const mk::Size& avail) const {
	return mk::Size{avail.w, mk::metrics::fontSize() * 3.7f};
}

// ============ 侧栏 ============

void SidebarWidget::setup(Mk::UiContext& ctx) {
	(void)ctx;
	root.marginX = 0.0f;
	root.marginY = 0.0f;
	root.spacing = 0.0f;

	mk::ChildRegion<mk::Id("vocSidebarBody")>& body = root.at<mk::Id("vocSidebarBody")>();
	body.idname = "##vocSidebarBody";
	body.border = false;
	body.padding = Vec2{0.0f, 0.0f};
	body.flags = mk::WinNoScrollbar | mk::WinNoScrollWithMouse;
	body.body = [this](const Vec2&) { if (app) draw_sidebar_body(*app, rect); };
}

mk::Size SidebarWidget::hint(const mk::Size& avail) const {
	return mk::Size{mk::metrics::fontSize() * 13.2f, avail.h};
}

// ============ 状态栏 ============

void StatusWidget::setup(Mk::UiContext& ctx) {
	(void)ctx;
	root.marginX = 0.0f;
	root.marginY = 0.0f;
	root.spacing = 0.0f;

	mk::ChildRegion<mk::Id("vocStatusBody")>& body = root.at<mk::Id("vocStatusBody")>();
	body.idname = "##vocStatusBody";
	body.border = false;
	body.padding = Vec2{0.0f, 0.0f};
	body.flags = mk::WinNoScrollbar | mk::WinNoScrollWithMouse;
	body.body = [this](const Vec2&) { if (app) draw_status_body(*app, rect); };
}

mk::Size StatusWidget::hint(const mk::Size& avail) const {
	return mk::Size{avail.w, mk::metrics::fontSize() * 2.15f};
}

// ============ 帮助弹窗 ============

void HelpModal::setup(Mk::UiContext& ctx) {
	(void)ctx;
	root.idname = "##vocHelp";   // 旧弹窗名带 ##：标题栏不显示文字
	// 不用 AlwaysAutoResize：否则会覆盖 SetNextWindowSize 的固定设计尺寸（34em × 23.5em）
	root.flags = mk::WinNoResize | mk::WinNoScrollbar;
}

void HelpModal::draw(const Rect& r) {
	if (!app) return;
	// 打开请求：页面/快捷键置位 show_help，这里转成控件的 open 请求位
	if (app->show_help) {
		root.open = true;
		app->show_help = false;
	}
	// 弹窗是 auto-fit 的：必须在 BeginPopupModal 之前给定尺寸/位置（mkui 的 setNextWindow*）。
	// 只在「本帧要打开弹窗」（root.open 请求帧）提交一次：尺寸/位置会随窗口记住，
	// 若每帧都提交，待处理的 next-window 数据会在弹窗收起的那一帧漏给同一帧后面创建的
	// ChildRegion（状态栏子窗口曾被裁成弹窗的 34em 宽，右半边信息完全不可见）。
	if (root.open) {
		const float fs = mk::metrics::fontSize();
		const Vec2 size{fs * 34.0f, fs * 23.5f};
		mk::setNextWindowSize(size, /*always=*/true);
		const Vec2 center = mk::mainViewportCenter();
		mk::setNextWindowPos(Vec2{center.x - size.x * 0.5f, center.y - size.y * 0.5f}, /*appearingOnly=*/true);
	}
	mk::layout(root, r);
}

mk::Size HelpContent::hint(const mk::Size& avail) const {
	(void)avail;
	const float fs = mk::metrics::fontSize();
	return mk::Size{fs * 34.0f, fs * 23.5f};
}

void HelpContent::draw(const Rect& r) {
	(void)r;
	// PopupModal 以流式上下文（drawFlow）绘制本控件：进入时光标位于弹窗内容区起点，
	// 以该屏幕坐标为整块内容的原点，标题/段落/分隔线/表格/按钮全部改用 Canvas 手工排版。
	const Palette& p = pal();
	const float fs = mk::metrics::fontSize();
	const Vec2 size{fs * 34.0f, fs * 23.5f};

	// 进入 flow 上下文时读内容起点：屏幕坐标给 Canvas 绘制，窗口局部坐标用来换算内容区大小
	// （弹窗带标题栏，内容区高度 = 窗口高 - 标题栏 - 上下内边距，不能直接按 size 推）。
	const Vec2 origin = mk::metrics::cursorScreenPos();
	const Vec2 cp = mk::metrics::cursorPos();
	const Vec2 pad = mk::metrics::windowPadding();
	const Vec2 gap = mk::metrics::itemSpacing();
	const float wrap_w = size.x - cp.x - pad.x;
	const float content_h = size.y - cp.y - pad.y;

	Canvas dl = Canvas::window();
	float y = origin.y;

	// 标题（旧实现为默认字体 ×1.12）
	text(dl, Vec2{origin.x, y}, "快捷键与使用提示", mk::color(p.text), fs * 1.12f);
	y += fs * 1.12f + gap.y;

	// 引导段落（行高 = 字号，与旧 TextWrapped 的行距一致）
	y += text_wrapped_manual(dl, origin.x, y, wrap_w,
		"推理引擎编译进本程序：先点「加载模型」（约 20 秒），之后每次生成直接复用；阶段、步进与日志实时回传。",
		mk::color(p.text_dim), fs) + gap.y;

	// 分隔线（颜色 = 边框色）
	y += gap.y;
	dl.line(Vec2{origin.x, y + 0.5f}, Vec2{origin.x + wrap_w, y + 0.5f}, mk::color(p.border));
	y += 1.0f + gap.y;
	y += gap.y;

	// 快捷键表：手工两列——key 列固定宽 fs*10.5，desc 列在剩余宽度内自动换行
	struct Row { const char* key; const char* desc; };
	const Row rows[] = {
		{"Ctrl + L", "加载 / 重新加载模型（加载完成后才能生成）"},
		{"Ctrl + Enter", "开始生成当前台词"},
		{"Ctrl + O", "打开 .txt 台词文件"},
		{"Ctrl + R", "重新扫描音色库与生成记录"},
		{"Ctrl + 1 … 4", "切换模块：龙猫 · 声音克隆 / GSV · 语音合成 / RVC · 变声 / 设置"},
		{"Esc", "取消正在进行的生成 / 模型加载"},
		{"F1", "打开本帮助"},
	};
	const float key_w = fs * 10.5f;
	const float desc_w = std::max(fs * 4.0f, wrap_w - key_w);
	const float cell_pad_y = fs * 0.11f;   // 旧表格 CellPadding.y 的等效值
	for (const Row& row : rows) {
		const float desc_h = text_wrapped_manual(dl, origin.x + key_w, y + cell_pad_y, desc_w,
			row.desc, mk::color(p.text_muted), fs);
		text(dl, Vec2{origin.x, y + cell_pad_y}, row.key, mk::color(p.accent), fs);
		y += std::max(fs * 1.85f, desc_h + cell_pad_y * 2.0f);
	}

	// 结尾说明
	y += gap.y;
	text_wrapped_manual(dl, origin.x, y, wrap_w,
		"流程：选音色 → 写台词 → 调参数 → 开始生成。首次生成会把 3.5B DiT 载入内存（约 15–20 秒），"
		"之后每次生成以采样步数为主要耗时；32 步 + APG 引导 4.0 是推荐参数。",
		mk::color(p.text_dim), fs);

	// 底部按钮：右下角（与旧的 SetCursorPos 定位等价）
	const float bw = fs * 7.2f;
	const float bh = fs * 2.3f;
	const Rect close_btn{origin.x + wrap_w - bw, origin.y + content_h - bh, bw, bh};
	if (button("##vocHelpClose", close_btn, "知道了", ButtonKind::Secondary)) mk::closePopup();
}

// ============ 内容区（页面宿主） ============

void PageHost::setup(Mk::UiContext& ctx) {
	// HelpModal 是 PageHost 的成员（不在根树的 children 元组里）：在这里显式初始化
	help.app = app;
	help.setup(ctx);
}

mk::Size PageHost::hint(const mk::Size& avail) const {
	return mk::Size{avail.w > 0.0f ? avail.w : 1000.0f, avail.h > 0.0f ? avail.h : 700.0f};
}

void PageHost::draw(const Rect& r) {
	if (!app) return;
	App& a = *app;

	dialogs().poll_files();
	a.poll();
	if (toasts) {
		if (std::string msg = a.take_toast(); !msg.empty()) toasts->toast(msg, 2.6f);
	}

	if (pages) {
		if (a.page == 5 || a.page == 10) {   // 音色工坊：语音切片工作台（音色工厂已并入）
			pages->slice.draw(r);
		} else {
			switch (a.page) {
			case 0: pages->studio.draw(r); break;
			case 1: pages->library.draw(r); break;
			case 2: pages->results.draw(r); break;
			case 3: pages->log.draw(r); break;
			case 4: pages->settings.draw(r); break;
			case 6: pages->rvc.draw(r); break;
			case 7: pages->train.draw(r); break;
			case 8: pages->gsv.draw(r); break;
			case 9: pages->realtime.draw(r); break;
			default: break;
			}
		}
	}
	help.draw(r);

	// 窗口布局周期保存（引擎关闭时窗口已销毁，只能提前存）
	{
		static std::chrono::steady_clock::time_point last_save = std::chrono::steady_clock::now();
		const auto now = std::chrono::steady_clock::now();
		if (std::chrono::duration<double>(now - last_save).count() > 3.0) {
			last_save = now;
			if (hooks().save_layout) hooks().save_layout();
		}
	}

	// 帧率上限（引擎主循环无节流；驱动关闭垂直同步时兜底，避免空转吃满 CPU）
	constexpr double kFrameBudget = 1.0 / 60.0;
	static std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
	const auto now = std::chrono::steady_clock::now();
	const double elapsed = std::chrono::duration<double>(now - last).count();
	if (elapsed < kFrameBudget) {
		std::this_thread::sleep_for(std::chrono::duration<double>(kFrameBudget - elapsed));
		last = std::chrono::steady_clock::now();
	} else {
		last = now;
	}
}

// ============ 组合 ============

Shell::Shell(App& app) : pages(app), app_(&app) {}

void Shell::setup(Mk::UiContext& ctx) {
	// 组合控件 setup(ctx) 由 setContent 的 setupTree 沿控件树调用（顶栏 / 侧栏 / 状态栏）；
	// 这里先注入它们引用的 App / 页面集合 / Toast 宿主，再配置外壳自身的几何。
	Column& column = root.at<mk::Id("vocColumn")>();
	column.marginX = 0.0f;
	column.marginY = 0.0f;
	column.spacing = 0.0f;

	root.marginX = 0.0f;
	root.marginY = 0.0f;

	HeaderWidget& header = column.at<mk::Id("vocHeader")>();
	header.app = app_;

	Body& body = column.at<mk::Id("vocBody")>();
	body.marginX = 0.0f;
	body.marginY = 0.0f;
	body.spacing = 0.0f;

	SidebarWidget& sidebar = body.at<mk::Id("vocSidebar")>();
	sidebar.app = app_;

	// 内容卡片：旧内容区是纯色矩形（无圆角/描边），底色 = 窗口底
	ContentCard& card = body.at<mk::Id("vocContentCard")>();
	card.marginX = 0.0f;
	card.marginY = 0.0f;
	card.rounding = 0.0f;
	card.border = false;
	card.background = mk::col(mk::Col::WindowBg);

	PageHost& host = card.child;
	host.app = app_;
	host.pages = &pages;
	host.toasts = &root.at<mk::Id("toasts")>();
	host.setup(ctx);   // PageHost 在 Card 的 child 里：Card 只有 child 成员，不在 setupTree 遍历范围

	StatusWidget& status = column.at<mk::Id("vocStatus")>();
	status.app = app_;

	// 每帧 tick：内容卡片内边距 = 旧 page_area(r, 1.15f, 0.9f) 的等效值（随字号同步）
	auto& tick = column.at<mk::Id("vocShellTick")>();
	tick.fn = [this] {
		const float fs = mk::metrics::fontSize();
		auto& contentCard = root.at<mk::Id("vocColumn"), mk::Id("vocBody"), mk::Id("vocContentCard")>();
		contentCard.paddingX = fs * 1.15f;
		contentCard.paddingY = fs * 0.9f;
	};

	mk::sizeOf(header).fixedHEm = 3.7f;
	mk::sizeOf(status).fixedHEm = 2.15f;
	mk::sizeOf(sidebar).fixedWEm = 13.2f;
	mk::setStretch(body, 1.0f);
	mk::setStretch(card, 1.0f);

	// —— 窗口级注册（原 main.cpp 的启动装配，收进控件树初始化阶段）——
	if (!ctx.window) return;
	Mk::window* window = ctx.window;
	App* app = app_;

	// 主题 / 字号钩子：页面不持有窗口，经这里改整窗皮肤与缩放
	Mk::EventBus* bus = ctx.bus;
	hooks().apply_theme = [window, bus](bool light) {
		set_palette_for(light);
		const mk::Theme theme = make_theme(light, window->fontSize());
		if (bus) bus->emit(Mk::ThemeChanged{theme});   // 框架换肤广播（组件按需订阅）
		window->setTheme(theme);
		apply_native_window_theme(light);   // 原生标题栏/边框跟随主题，避免白条
	};
	const float dpi = mk::dpiScale();
	hooks().apply_font_scale = [window, dpi](float scale) {
		window->rescale(kDesignFontSize * dpi * scale);
	};
	hooks().request_close = [window] { window->requestClose(); };
	const std::string layout_path = voc::path_join(voc::path_parent(app->cfg.settings_path()), "layout.txt");
	hooks().save_layout = [window, layout_path] { window->saveLayout(layout_path); };

	// 全局快捷键：Ctrl+L 加载 / Ctrl+Enter 生成 / Ctrl+O 打开台词 / Ctrl+R 重扫
	//              Ctrl+1…6 切页 / F1 帮助 / Esc 取消
	mk::addShortcut(*window, mk::Key::L, [app] {
		if (app->engine.loading()) app->cancel_run();
		else if (app->engine.ready()) app->reload_engine();
		else app->load_engine();
	}, true);
	mk::addShortcut(*window, mk::Key::Enter, [app] {
		if (!app->run.active() && !app->engine.loading()) app->start_run();
	}, true);
	mk::addShortcut(*window, mk::Key::O, [app] {
		voc::ui::dialogs().pick_text_file([app](const std::string& path) { load_text_into_editor(*app, path); });
	}, true);
	mk::addShortcut(*window, mk::Key::R, [app] {
		app->rescan_library();
		app->rescan_results();
		app->toast("音色库与生成记录已重新扫描");
	}, true);
	constexpr mk::Key kModuleKeys[] = {
		mk::Key::Digit1, mk::Key::Digit2, mk::Key::Digit3, mk::Key::Digit4,
	};
	for (int i = 0; i < 4; ++i) {
		mk::addShortcut(*window, kModuleKeys[i], [app, i] {
			// 1=龙猫·声音克隆 2=GSV·语音合成 3=RVC·变声 4=设置
			const int page = i == 1 ? 8 : (i == 2 ? 6 : (i == 3 ? 4 : 0));
			app->page = page;
			if (page == 8) app->gsv_view_request = 0;
			if (page == 6) app->rvc_tab_request = 0;
		}, true);
	}
	mk::addShortcut(*window, mk::Key::F1, [app] { app->show_help = true; });
	mk::addShortcut(*window, mk::Key::Escape, [app] { app->cancel_run(); });

	// 文件对话框：异步结果回投（窗口每帧轮询）
	window->watchFileDialog(voc::ui::dialogs().folder, [](std::string path) {
		if (!path.empty() && voc::ui::dialogs().on_folder) voc::ui::dialogs().on_folder(path);
	});
	window->watchFileDialog(voc::ui::dialogs().file_, [](std::string path) {
		if (!path.empty() && voc::ui::dialogs().on_file) voc::ui::dialogs().on_file(path);
	});

	// 系统文件拖入：.txt 直接载入台词
	window->onFilesDropped([app](std::vector<std::string> files) {
		for (const auto& file : files) {
			if (voc::path_extension(file) == ".txt") {
				load_text_into_editor(*app, file);
				break;
			}
		}
	});
}

} // namespace voc::ui
