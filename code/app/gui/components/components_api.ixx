export module voc.gui.components;
import std;
import mkui;
import voc.gui.desktop_state;
export import voc.audio.buffer.audio_clip;
export import voc.gui.theme;
export import voc.workflows;

export extern "C++" {

// 页面层：工作台 / 音色库 / 生成记录 / 运行日志 / 设置 / 音色工厂。
//
// 迁移约定（mkui 化）：
//   - 页面是持久化组合控件：持有 `root`（wg2 静态控件树）或自带 draw()，
//     由内容区每帧调用 layout()/draw()；
//   - 布局用 mkui 容器（VBox/HBox/Card/Overlay…），控件用 mkui 控件（Label/Button/SliderF…）；
//   - 自绘视觉（图标/波形/头像等）只允许出现在 mkui 的渲染回调（FnWidget/ChildRegion.body）里。

namespace voc::ui {

using Mk::wg2::Rect;
using Mk::wg2::Size;
using Mk::wg2::Policy;
namespace mk = Mk::wg2;

bool open_path(DesktopApp& app, const std::string& path);

// ============================================================================
// mkui(wg2) 通用小件
// ============================================================================

// 零高度「每帧回调」控件：布局上不占高度，draw() 每帧调用一次 fn。
// （当前 mkui 版本没有 mk::Update，这里按 StaticWidget 协议做最小实现替代。）
template<mk::FixedString Id, class F = std::function<void()>>
struct TickWidget {
	static constexpr auto id = Id;
	F fn;

	// hint 高度 0：VBox 不会给它留空间；宽度跟随容器，避免影响横向布局
	Size hint(const Size& avail) const { return Size{avail.w > 0.0f ? avail.w : 0.0f, 0.0f}; }
	Policy policy() const { return Policy{Policy::Expanding, Policy::Preferred}; }
	void draw(const Rect&) {
		if (fn) fn();
	}
	Mk::wg2::ChromeSlot chromeSlot{};
};

// MKUI 在首帧之前还没有有效字号。普通横排沿用主题间距，表单和操作条在 draw 中同步。
inline constexpr float kFormGapEm = 0.45f;

template<mk::FixedString Id, class... Buttons>
inline void style_action_row(mk::HBox<Id, Buttons...>& row, float fs) {
	row.spacing = fs * 0.50f;
	// Button 只对显式像素尺寸按布局矩形绘制和命中。用当前字号换算，宽度仍由 HBox 分配。
	std::apply([fs](auto&... buttons) {
		((mk::sizeOf(buttons).fixedH = fs * 1.8f, mk::sizeOf(buttons).prefW = fs * 6.0f), ...);
	}, row.children);
}

// 统一卡片样式：所有页面卡片共用一套内外边距/圆角/底色，避免逐页漂移。
template<class CardT>
inline void style_card(CardT& card, float fs, bool elevated = false) {
	card.marginX = 0.0f;
	card.marginY = 0.0f;
	card.paddingX = fs * (elevated ? 1.25f : 1.10f);
	card.paddingY = fs * (elevated ? 1.00f : 0.85f);
	card.rounding = fs * 0.60f;
	card.border = true;
	card.background = mk::ColorSlot::ChildBg;
}

// 节标题：主标题 + 灰色副标题（副标题为空时不占位）
template<mk::FixedString Id>
struct SectionTitle {
	static constexpr auto id = Id;

	std::string title;
	std::string subtitle;
	Vec4 subtitle_tint{-1.0f, 0.0f, 0.0f, 0.0f};   // x<0 = 默认灰（主题 text_dim）

	mk::Colored<mk::Id("t"), mk::Label<mk::Id("tLabel")>> title_;
	mk::Colored<mk::Id("s"), mk::Label<mk::Id("sLabel")>> subtitle_;

	Mk::wg2::ChromeSlot chromeSlot{};   // StaticWidget 协议要求（状态随控件对象生命周期）

	SectionTitle() = default;
	SectionTitle(std::string t, std::string s) : title(std::move(t)), subtitle(std::move(s)) {}

	Size hint(const Size& avail) const {
		const float fs = mk::metrics::fontSize();
		const float h = fs * 1.08f + (subtitle.empty() ? 0.0f : fs * 0.64f + 3.0f);
		return Size{avail.w > 0.0f ? avail.w : 240.0f, h};
	}
	Policy policy() const { return Policy{}; }

	void draw(const Rect& r) {
		const float fs = mk::metrics::fontSize();
		title_.color = pal().text;
		subtitle_.color = subtitle_tint.x < 0.0f ? pal().text_dim : subtitle_tint;
		title_.child.text = title;
		subtitle_.child.text = subtitle;
		mk::setVisible(subtitle_, !subtitle.empty());
		const float titleH = fs * 1.08f;
		const float subH = subtitle.empty() ? 0.0f : fs * 0.64f + 3.0f;
		const float y = r.y + (r.h - titleH - subH) * 0.5f;
		mk::layout(title_, Rect{r.x, y, r.w, titleH});
		if (!subtitle.empty()) mk::layout(subtitle_, Rect{r.x, y + titleH + 3.0f, r.w, subH});
	}
};

// 路径行：标题 + 值（省略号）+ 右侧按钮
template<mk::FixedString Id>
struct PathRow {
	static constexpr auto id = Id;

	std::string label;
	std::function<std::string()> valueFn;
	std::function<void()> onOpen;
	std::function<void()> onBrowse;
	std::string openLabel = "打开";
	bool showOpen = true;
	bool showBrowse = true;
	bool compact = false;   // 紧凑单行：标签 + 值同一行（设置页路径行用）；false = 两行排版

	mk::Label<mk::Id("pl")> label_;
	mk::EllipsisLabel<mk::Id("pv")> value_;
	mk::Button<mk::Id("po")> open_;
	mk::Button<mk::Id("pb")> browse_;

	PathRow() = default;
	mk::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	Size hint(const Size& avail) const {
		const float fs = mk::metrics::fontSize();
		return Size{avail.w > 0.0f ? avail.w : 320.0f, fs * (compact ? 2.6f : 3.6f)};
	}
	Policy policy() const { return Policy{Policy::Preferred, Policy::Minimum}; }

	void draw(const Rect& r) {
		const float fs = mk::metrics::fontSize();
		const float bw = fs * 4.6f, bh = std::min(r.h, fs * 1.8f), gap = fs * kFormGapEm;
		const float pad = compact && !label.empty() ? fs * 0.45f : 0.0f;

		label_.text = label;
		label_.textColor = mk::ColorSlot::TextDisabled;
		value_.valueFn = valueFn;
		open_.label = openLabel;
		open_.onClick = onOpen;
		browse_.label = "浏览";
		browse_.onClick = onBrowse;
		mk::setVisible(open_, showOpen);
		mk::setVisible(browse_, showBrowse);

		mk::sizeOf(open_).fixedW = mk::sizeOf(browse_).fixedW = bw;
		mk::sizeOf(open_).fixedH = mk::sizeOf(browse_).fixedH = bh;
		Rect browse{r.x + r.w - pad - bw, r.y + (r.h - bh) * 0.5f, bw, bh};
		Rect open{showBrowse ? browse.x - bw - gap : browse.x, browse.y, bw, bh};
		// 文本右边界 = 最左侧可见按钮（否则长路径会压到「打开」按钮下面）
		float textRight = showOpen ? open.x : (showBrowse ? browse.x : r.x + r.w - pad);
		if (compact) {
			// 单行：标签（灰）+ 值（省略号）
			const float lw = mk::metrics::textSize(label.c_str()).x;
			const float h = fs * 0.84f;
			const float y = r.y + (r.h - h) * 0.5f;
			mk::layout(label_, Rect{r.x + pad, y, lw, h});
			mk::layout(value_, Rect{r.x + pad + lw + gap, y,
				std::max(0.0f, textRight - r.x - pad - lw - gap * 2.0f), h});
		} else {
			const float h = mk::metrics::lineHeight();
			const float mid = r.y + r.h * 0.5f;
			const float width = std::max(0.0f, textRight - r.x - gap);
			Rect text{r.x, mid - h - fs * 0.10f, width, h};
			Rect value{r.x, mid + fs * 0.10f, width, h};
			mk::layout(label_, text);
			mk::layout(value_, value);
		}
		if (showOpen) mk::layout(open_, open);
		if (showBrowse) mk::layout(browse_, browse);
	}
};

// 信息行：左键右值（右对齐）
template<mk::FixedString Id>
struct InfoRow {
	static constexpr auto id = Id;

	std::string key;
	std::string value;

	mk::Label<mk::Id("ik")> key_;
	mk::Label<mk::Id("iv")> value_;

	InfoRow() = default;
	InfoRow(std::string k, std::string v) : key(std::move(k)), value(std::move(v)) {}
	mk::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	Size hint(const Size& avail) const {
		const float fs = mk::metrics::fontSize();
		return Size{avail.w > 0.0f ? avail.w : 200.0f, fs * 1.95f};
	}
	Policy policy() const { return Policy{}; }

	void draw(const Rect& r) {
		const float fs = mk::metrics::fontSize();
		key_.text = key;
		key_.textColor = mk::ColorSlot::TextDisabled;
		value_.text = value;
		value_.textColor.reset();
		const float h = fs * 0.78f;
		mk::layout(key_, Rect{r.x, r.y + (r.h - h) * 0.5f, r.w * 0.5f, h});
		const float vw = mk::metrics::textSize(value.c_str()).x;
		mk::layout(value_, Rect{r.x + r.w - vw, r.y + (r.h - h) * 0.5f, vw, h});
	}
};

// 样式化按钮：wg2 在样式作用域外计算 hint（用默认 FramePadding），若样式改了 padding，
// 按钮实际绘制会比 hint 更大、压住后面的控件。这里套样式的同时把尺寸固定成
// 「文字 + 2×padding」，让布局与绘制一致（未 setStretch 的按钮才锁宽）。
template<class W>
inline void apply_button_style(W&& w, const mk::WidgetStyle& style, float fs) {
	mk::styleOf(w) = style;
	if (!style.padding) return;
	mk::sizeOf(w).fixedH = fs + style.padding->y * 2.0f;
	if (mk::widgetChrome(w).stretch <= 0.0f) {
		if constexpr (requires { w.label; }) {
			const float tw = mk::metrics::textSize(w.label.c_str()).x;
			mk::sizeOf(w).fixedW = tw + style.padding->x * 2.0f;
		}
	}
}

// ============================================================================
// 设置页（mkui 控件树）
// ============================================================================

// 模型文件行（「模型管理」卡单列清单中的一行）：文件名（左）+ 状态/大小（右对齐）。
// 数据由页面每帧从缓存的 ModelStatus 填入；颜色 success / danger 由页面给出。
template<mk::FixedString Id>
struct ModelFileRow {
	static constexpr auto id = Id;

	std::string name;
	std::string status;            // 「已就绪 · 1.8 GB」/「缺失」
	Vec4 statusColor{0.6f, 0.6f, 0.6f, 1.0f};

	mk::Label<mk::Id("mfName")> name_;
	mk::Colored<mk::Id("mfState"), mk::Label<mk::Id("mfStateLabel")>> state_;

	Size hint(const Size& avail) const {
		const float fs = mk::metrics::fontSize();
		return Size{avail.w > 0.0f ? avail.w : 160.0f, fs * 1.15f};
	}
	Policy policy() const { return Policy{}; }

	void draw(const Rect& r) {
		const float fs = mk::metrics::fontSize();
		const float h = fs * 0.84f;
		const float y = r.y + (r.h - h) * 0.5f;
		name_.text = name;
		name_.textColor = mk::ColorSlot::TextDisabled;
		state_.child.text = status;
		state_.color = statusColor;
		// 状态右对齐：按实际字号量宽（Label 用默认字号绘制，别用 0.84fs 量），留 0.35em 余量防省略号
		const float stW = std::min(r.w * 0.71f, mk::metrics::textSizeAt(fs, status).x + fs * 0.35f);
		mk::layout(name_, Rect{r.x, y, std::max(0.0f, r.w - stW - fs * 0.6f), h});
		mk::layout(state_, Rect{r.x + r.w - stW, y, stW, h});
	}
	mk::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）
};

// ============================================================================
// 运行日志页（mkui 控件树 + ChildRegion 渲染回调）
// ============================================================================

// 页面集合由 shell/pages_all.h 组织。

// 应用钩子：由 main 注入（主题 / 字号 / 关闭），页面不持有窗口
struct AppHooks {
	std::function<void(bool light)> apply_theme;
	std::function<void(float scale)> apply_font_scale;
	std::function<void()> request_close;
	std::function<void()> save_settings;
	std::function<void()> save_layout;    // 窗口位置/尺寸（窗口存活时周期保存）
};
AppHooks& hooks();

} // namespace voc::ui

// 自绘组件库（mkui Canvas 版）：卡片 / 按钮 / 图标 / 徽章 / 波形 / 进度条 / 分段控件 / 滚动列表。
// 绘制全部经 Mk::wg2::Canvas（mkui 的画布封装），颜色来自 ui/theme.cpp 的语义色板。
// 应用层不再直接调用 ImGui。

namespace voc::ui {

namespace mk = Mk::wg2;
using mk::Canvas;
using mk::Color32;
using mk::Rect;
using mk::Vec2;
using mk::Vec4;

enum class Icon {
	None, Wave, Library, History, Terminal, Sliders, Sun, Moon, Play, Stop, Folder, Refresh,
	Plus, Trash, Sparkle, Check, ChevronDown, Bolt, Info, Copy, Close, Search, File, Clock, Mic, Dot,
};

enum class ButtonKind { Primary, Secondary, Ghost, Danger, Link };

// —— 几何 ——
Vec2 tl(const Rect& r);
Vec2 br(const Rect& r);
Rect inset(const Rect& r, float dx, float dy);
Rect inset(const Rect& r, float l, float t, float right, float bottom);
Rect cut_top(Rect& r, float h, float gap = 0.0f);
Rect cut_bottom(Rect& r, float h, float gap = 0.0f);
Rect cut_left(Rect& r, float w, float gap = 0.0f);
Rect cut_right(Rect& r, float w, float gap = 0.0f);
void split_columns(const Rect& r, float gap, std::initializer_list<float> weights, std::vector<Rect>& out);

// —— 颜色 ——
Color32 rgba(const Vec4& c, float alpha = 1.0f);
Color32 mix_color(Color32 a, Color32 b, float t);

// —— 文字 ——
float text_width(std::string_view s, float size = 0.0f);
void text(Canvas& dl, Vec2 pos, std::string_view s, Color32 color, float size = 0.0f);
void text_center(Canvas& dl, const Rect& r, std::string_view s, Color32 color, float size = 0.0f);
void text_right(Canvas& dl, const Rect& r, std::string_view s, Color32 color, float pad_right = 0.0f, float size = 0.0f);
void text_clipped(Canvas& dl, const Rect& r, std::string_view s, Color32 color, float size = 0.0f);
// 自动换行绘制：返回实际占用高度；max_lines 限制行数（超出省略）
float text_wrapped(Canvas& dl, const Rect& r, std::string_view s, Color32 color, float size = 0.0f, int max_lines = 0);

// —— 图标 ——
void icon(Canvas& dl, Icon kind, Vec2 center, float size, Color32 color);
void icon_left(Canvas& dl, Icon kind, const Rect& r, float pad, Color32 color);

// —— 容器 ——
void card(Canvas& dl, const Rect& r, bool elevated = false, float rounding = -1.0f);
void chip(Canvas& dl, Rect r, std::string_view text, Color32 fg, Color32 bg, float font_size = 0.0f);
float chip_width(std::string_view text, float font_size = 0.0f);
void avatar(Canvas& dl, const Rect& r, std::string_view name);
void progress_bar(Canvas& dl, const Rect& r, float t, Color32 fg, Color32 bg, bool animated = false);
void waveform(Canvas& dl, const Rect& r, const Peaks& peaks, Color32 color, float progress = -1.0f);

// —— 交互控件（内部走 mkui hitTest） ——
bool button(const char* id, const Rect& r, std::string_view label, ButtonKind kind,
	Icon icon_kind = Icon::None, bool enabled = true);
bool icon_button(const char* id, const Rect& r, Icon icon_kind, const char* tooltip, bool active = false);
bool segmented(const char* id, const Rect& r, const std::vector<std::string>& items, int& index);
bool link(const char* id, const Rect& r, std::string_view label);

// —— 滚动列表（自管滚动状态） ——
struct ScrollList {
	float scroll = 0.0f;
	float content_h = 0.0f;
	float view_h = 0.0f;
	bool overflow = false;
	// 滚动条拖拽状态（跨帧保持：调用方应把这个对象持久化，不要每帧重新构造）
	bool dragging = false;
	float drag_offset = 0.0f;   // 按下时鼠标相对滑块顶部的偏移
};

// 开始：滚轮 + 滚动条 + 裁剪区；返回可用内容区（已避开滚动条）
Rect scroll_begin(const char* id, const Rect& view, float content_h, ScrollList& st, Canvas& dl);
void scroll_end(Canvas& dl);
// 行矩形 / 是否在视口内
Rect scroll_row(const Rect& content, const ScrollList& st, float top_offset, float h);
bool scroll_visible(const Rect& view, const Rect& row);

// —— 复合块 ——
void section_title(const Rect& r, std::string_view title, std::string_view subtitle);

// —— 空状态占位：图标 + 标题 + 说明（供页面渲染回调使用） ——
void empty_state(const Rect& r, int icon_kind, const char* title, const char* subtitle);
void key_value(Canvas& dl, const Rect& r, std::string_view key, std::string_view value, Color32 key_color, Color32 value_color);

} // namespace voc::ui

}
