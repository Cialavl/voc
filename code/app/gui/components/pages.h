#pragma once
// 页面层：工作台 / 音色库 / 生成记录 / 运行日志 / 设置 / 音色工厂。
//
// 迁移约定（mkui 化）：
//   - 页面是持久化组合控件：持有 `root`（wg2 静态控件树）或自带 draw()，
//     由内容区每帧调用 layout()/draw()；
//   - 布局用 mkui 容器（VBox/HBox/Card/Overlay…），控件用 mkui 控件（Label/Button/SliderF…）；
//   - 自绘视觉（图标/波形/头像等）只允许出现在 mkui 的渲染回调（FnWidget/ChildRegion.body）里。
#include "lib/workflows/application.h"
#include "app/gui/theme/theme.h"

#include <imgui_mk/ui/wg2/wg2.h>

#include <functional>
#include <string>

namespace voc::ui {

using Mk::wg2::Rect;
using Mk::wg2::Size;
using Mk::wg2::Policy;
namespace mk = Mk::wg2;

bool open_path(App& app, const std::string& path);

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

// 统一卡片样式：所有页面卡片共用一套内外边距/圆角/底色，避免逐页漂移。
template<class CardT>
inline void style_card(CardT& card, float fs, bool elevated = false) {
	card.marginX = 0.0f;
	card.marginY = 0.0f;
	card.paddingX = fs * (elevated ? 1.25f : 1.10f);
	card.paddingY = fs * (elevated ? 1.00f : 0.85f);
	card.rounding = fs * 0.60f;
	card.border = true;
	card.background = mk::col(mk::Col::ChildBg);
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
		const float bw = fs * 4.6f, bh = fs * 2.0f, gap = fs * 0.35f;
		const float pad = fs * 0.75f;

		label_.text = label;
		label_.textColor = mk::Col::TextDisabled;
		value_.valueFn = valueFn;
		open_.label = openLabel;
		open_.onClick = onOpen;
		browse_.label = "浏览";
		browse_.onClick = onBrowse;
		mk::setVisible(open_, showOpen);
		mk::setVisible(browse_, showBrowse);

		Rect browse{r.x + r.w - pad - bw, r.y + (r.h - bh) * 0.5f, bw, bh};
		Rect open{browse.x - bw - gap, browse.y, bw, bh};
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
			Rect text{r.x + pad, r.y + fs * 0.42f, std::max(0.0f, textRight - r.x - pad - gap), fs * 1.4f};
			Rect value{r.x + pad, r.y + fs * 1.32f, std::max(0.0f, textRight - r.x - pad - gap), fs * 1.4f};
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
		key_.textColor = mk::Col::TextDisabled;
		value_.text = value;
		value_.textColor = -1;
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
		name_.textColor = mk::Col::TextDisabled;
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
