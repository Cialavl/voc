#pragma once
// 视觉主题：语义色板（自绘用）+ mkui 主题（ImGui 原生控件/弹窗/滚动条用）。
#include <imgui_mk/ui/wg2/core.h>
#include <imgui_mk/ui/wg2/style.h>
#include <imgui_mk/ui/wg2/canvas.h>

namespace voc::ui {

using Vec4 = Mk::wg2::Vec4;

struct Palette {
	Vec4 bg;          // 窗口底
	Vec4 panel;       // 侧栏 / 顶栏
	Vec4 card;        // 卡片
	Vec4 card_alt;    // 卡片内次级区域
	Vec4 hover;       // 悬停底色
	Vec4 border;      // 描边
	Vec4 text;
	Vec4 text_muted;
	Vec4 text_dim;
	Vec4 accent;
	Vec4 accent_soft;
	Vec4 success;
	Vec4 warning;
	Vec4 danger;
	Vec4 shadow;
};

Mk::wg2::WidgetStyle style_ghost(const Palette& p, float fs);
Mk::wg2::WidgetStyle style_secondary(const Palette& p, float fs);
Mk::wg2::WidgetStyle style_primary(const Palette& p, float fs);
Mk::wg2::WidgetStyle style_toggle(const Palette& p, float fs, bool active);

const Palette& pal();
bool is_light_theme();
void set_palette_for(bool light);

Mk::wg2::Theme make_theme(bool light, float font_size);

} // namespace voc::ui
