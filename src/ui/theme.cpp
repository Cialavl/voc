#include "ui/theme.h"

namespace voc::ui {
namespace {

Palette g_pal = [] {
	Palette p;
	p.bg = Vec4(0.055f, 0.062f, 0.078f, 1.00f);
	p.panel = Vec4(0.071f, 0.080f, 0.100f, 1.00f);
	p.card = Vec4(0.086f, 0.098f, 0.122f, 1.00f);
	p.card_alt = Vec4(0.106f, 0.120f, 0.149f, 1.00f);
	p.hover = Vec4(1.00f, 1.00f, 1.00f, 0.055f);
	p.border = Vec4(1.00f, 1.00f, 1.00f, 0.075f);
	p.text = Vec4(0.910f, 0.925f, 0.953f, 1.00f);
	p.text_muted = Vec4(0.580f, 0.620f, 0.702f, 1.00f);
	p.text_dim = Vec4(0.400f, 0.440f, 0.515f, 1.00f);
	p.accent = Vec4(0.560f, 0.450f, 0.985f, 1.00f);
	p.accent_soft = Vec4(0.560f, 0.450f, 0.985f, 0.160f);
	p.success = Vec4(0.235f, 0.780f, 0.545f, 1.00f);
	p.warning = Vec4(0.980f, 0.720f, 0.280f, 1.00f);
	p.danger = Vec4(0.955f, 0.380f, 0.420f, 1.00f);
	p.shadow = Vec4(0.0f, 0.0f, 0.0f, 0.35f);
	return p;
}();

void make_light() {
	Palette p;
	p.bg = Vec4(0.953f, 0.957f, 0.969f, 1.00f);
	p.panel = Vec4(1.000f, 1.000f, 1.000f, 1.00f);
	p.card = Vec4(1.000f, 1.000f, 1.000f, 1.00f);
	p.card_alt = Vec4(0.957f, 0.961f, 0.973f, 1.00f);
	p.hover = Vec4(0.100f, 0.120f, 0.180f, 0.055f);
	p.border = Vec4(0.090f, 0.110f, 0.160f, 0.105f);
	p.text = Vec4(0.105f, 0.118f, 0.152f, 1.00f);
	p.text_muted = Vec4(0.365f, 0.400f, 0.475f, 1.00f);
	p.text_dim = Vec4(0.540f, 0.575f, 0.635f, 1.00f);
	p.accent = Vec4(0.420f, 0.320f, 0.920f, 1.00f);
	p.accent_soft = Vec4(0.420f, 0.320f, 0.920f, 0.120f);
	p.success = Vec4(0.090f, 0.620f, 0.400f, 1.00f);
	p.warning = Vec4(0.850f, 0.560f, 0.080f, 1.00f);
	p.danger = Vec4(0.840f, 0.220f, 0.260f, 1.00f);
	p.shadow = Vec4(0.10f, 0.12f, 0.18f, 0.10f);
	g_pal = p;
}

void make_dark() {
	Palette p;
	p.bg = Vec4(0.055f, 0.062f, 0.078f, 1.00f);
	p.panel = Vec4(0.071f, 0.080f, 0.100f, 1.00f);
	p.card = Vec4(0.086f, 0.098f, 0.122f, 1.00f);
	p.card_alt = Vec4(0.106f, 0.120f, 0.149f, 1.00f);
	p.hover = Vec4(1.00f, 1.00f, 1.00f, 0.055f);
	p.border = Vec4(1.00f, 1.00f, 1.00f, 0.075f);
	p.text = Vec4(0.910f, 0.925f, 0.953f, 1.00f);
	p.text_muted = Vec4(0.580f, 0.620f, 0.702f, 1.00f);
	p.text_dim = Vec4(0.400f, 0.440f, 0.515f, 1.00f);
	p.accent = Vec4(0.560f, 0.450f, 0.985f, 1.00f);
	p.accent_soft = Vec4(0.560f, 0.450f, 0.985f, 0.160f);
	p.success = Vec4(0.235f, 0.780f, 0.545f, 1.00f);
	p.warning = Vec4(0.980f, 0.720f, 0.280f, 1.00f);
	p.danger = Vec4(0.955f, 0.380f, 0.420f, 1.00f);
	p.shadow = Vec4(0.0f, 0.0f, 0.0f, 0.35f);
	g_pal = p;
}

} // namespace

bool g_light = false;

const Palette& pal() { return g_pal; }
bool is_light_theme() { return g_light; }

void set_palette_for(bool light) {
	g_light = light;
	if (light) make_light();
	else make_dark();
}

Mk::wg2::Theme make_theme(bool light, float font_size) {
	Mk::wg2::Theme t = light ? Mk::wg2::Theme::light() : Mk::wg2::Theme::dark();
	const Palette& p = g_pal;
	t.fontSize = font_size;
	t.rounding = 10.0f;
	t.frameRounding = 8.0f;
	t.windowBg = p.bg;
	t.childBg = p.card;
	t.popupBg = p.panel;
	t.frameBg = light ? Vec4(0.93f, 0.935f, 0.950f, 1.0f) : Vec4(0.120f, 0.135f, 0.165f, 1.0f);
	t.frameBgHover = light ? Vec4(0.90f, 0.905f, 0.925f, 1.0f) : Vec4(0.150f, 0.166f, 0.200f, 1.0f);
	t.frameBgActive = light ? Vec4(0.87f, 0.875f, 0.900f, 1.0f) : Vec4(0.180f, 0.198f, 0.238f, 1.0f);
	t.text = p.text;
	t.textDisabled = p.text_dim;
	t.button = light ? Vec4(0.93f, 0.935f, 0.950f, 1.0f) : Vec4(0.135f, 0.150f, 0.180f, 1.0f);
	t.buttonHovered = light ? Vec4(0.89f, 0.895f, 0.915f, 1.0f) : Vec4(0.170f, 0.188f, 0.225f, 1.0f);
	t.buttonActive = light ? Vec4(0.85f, 0.855f, 0.880f, 1.0f) : Vec4(0.205f, 0.225f, 0.265f, 1.0f);
	t.header = light ? Vec4(0.92f, 0.925f, 0.945f, 1.0f) : Vec4(0.115f, 0.128f, 0.158f, 1.0f);
	t.headerHovered = light ? Vec4(0.88f, 0.890f, 0.915f, 1.0f) : Vec4(0.145f, 0.162f, 0.196f, 1.0f);
	t.headerActive = light ? Vec4(0.84f, 0.850f, 0.880f, 1.0f) : Vec4(0.175f, 0.195f, 0.232f, 1.0f);
	t.accent = p.accent;
	t.textLink = p.accent;   // TextLink 控件跟随强调色（mkui Theme.textLink）
	t.accentHover = Vec4(p.accent.x * 1.15f, p.accent.y * 1.12f, p.accent.z, 1.0f);
	t.accentActive = Vec4(p.accent.x * 0.85f, p.accent.y * 0.85f, p.accent.z * 0.95f, 1.0f);
	t.border = light ? Vec4(0.09f, 0.11f, 0.16f, 0.16f) : Vec4(1.0f, 1.0f, 1.0f, 0.10f);
	t.danger = p.danger;
	t.warning = p.warning;
	t.success = p.success;
	return t;
}

} // namespace voc::ui
