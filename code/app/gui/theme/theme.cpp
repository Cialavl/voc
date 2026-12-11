module voc.gui.application;
import std;
import mkui;
import voc.gui.theme;

extern "C++" {
namespace voc::ui {
namespace {

Vec4 ink(unsigned rgb, float alpha = 1.0f) {
    return {((rgb >> 16) & 255) / 255.f, ((rgb >> 8) & 255) / 255.f, (rgb & 255) / 255.f, alpha};
}

const Palette dark{
    .bg = ink(0x10191d), .panel = ink(0x162226), .card = ink(0x1c2a2f), .card_alt = ink(0x27383d),
    .hover = ink(0xb8dad6, .13f), .border = ink(0x92b6b2, .22f), .text = ink(0xf0f5f2),
    .text_muted = ink(0xbdccc9), .text_dim = ink(0x94aaa7), .accent = ink(0x6bdbc6),
    .accent_soft = ink(0x51ceb4, .15f), .success = ink(0x99d18d), .warning = ink(0xffc977),
    .danger = ink(0xfd9286), .shadow = ink(0x071310, .35f)
};
const Palette light{
    .bg = ink(0xeef2ef), .panel = ink(0xf8faf7), .card = ink(0xffffff), .card_alt = ink(0xe8f0ec),
    .hover = ink(0x146953, .10f), .border = ink(0x355e53, .20f), .text = ink(0x172a27),
    .text_muted = ink(0x3f5853), .text_dim = ink(0x536b64), .accent = ink(0x086c5b),
    .accent_soft = ink(0x087862, .11f), .success = ink(0x396b36), .warning = ink(0x865415),
    .danger = ink(0xac3935), .shadow = ink(0x132e24, .12f)
};
} // namespace

bool g_light = false;

const Palette& pal() { return g_light ? light : dark; }
bool is_light_theme() { return g_light; }

void set_palette_for(bool light) {
	g_light = light;
}

Mk::wg2::WidgetStyle style_secondary(const Palette& p, float fs) {
    Mk::wg2::WidgetStyle s;
    s.background = p.card_alt;
    s.hovered = p.hover;
    s.active = p.accent_soft;
    s.border = p.border;
    s.borderSize = 1.f;
    s.text = p.text;
    s.rounding = fs * .32f;
    return s;
}
Mk::wg2::WidgetStyle style_ghost(const Palette& p, float fs) {
    auto s = style_secondary(p, fs);
    s.background = s.border = ink(0, 0);
    s.borderSize = 0.f;
    s.text = p.text_muted;
    return s;
}
Mk::wg2::WidgetStyle style_primary(const Palette& p, float fs) {
    auto s = style_ghost(p, fs);
    s.background = p.accent;
    s.hovered = is_light_theme() ? ink(0x075e4f) : ink(0x8ce3d1);
    s.active = is_light_theme() ? ink(0x054a3e) : ink(0x5ec3b0);
    s.text = is_light_theme() ? ink(0xffffff) : ink(0x102d26);
    return s;
}
Mk::wg2::WidgetStyle style_toggle(const Palette& p, float fs, bool active) {
    auto s = style_secondary(p, fs);
    if (active) {
        s.background = s.hovered = p.accent_soft;
        s.text = s.border = p.accent;
    }
    return s;
}

Mk::wg2::Theme make_theme(bool light, float font_size) {
	Mk::wg2::Theme t = light ? Mk::wg2::Theme::light() : Mk::wg2::Theme::dark();
	const Palette& p = light ? voc::ui::light : dark;
	t.fontSize = font_size;
	t.rounding = font_size * .42f;
	t.frameRounding = font_size * .32f;
	t.windowBg = p.bg;
	t.childBg = p.card;
	t.popupBg = p.panel;
    t.frameBg = p.card_alt;
    t.frameBgHover = t.buttonHovered = light ? ink(0xd7e7df) : ink(0x33494c);
    t.frameBgActive = t.buttonActive = light ? ink(0xc5dbcf) : ink(0x415958);
    t.text = p.text;
    t.textDisabled = p.text_dim;
    t.button = p.card_alt;
    t.header = p.card_alt;
    t.headerHovered = t.frameBgHover;
    t.headerActive = t.frameBgActive;
	t.accent = p.accent;
	t.textLink = p.accent;   // TextLink 控件跟随强调色（mkui Theme.textLink）
	t.accentHover = Vec4(p.accent.x * 1.15f, p.accent.y * 1.12f, p.accent.z, 1.0f);
	t.accentActive = Vec4(p.accent.x * 0.85f, p.accent.y * 0.85f, p.accent.z * 0.95f, 1.0f);
	t.border = p.border;
	t.danger = p.danger;
	t.warning = p.warning;
	t.success = p.success;
	return t;
}

} // namespace voc::ui
} // extern "C++"
