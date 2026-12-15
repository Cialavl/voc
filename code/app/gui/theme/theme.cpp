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
    .bg = ink(0x0f111a), .panel = ink(0x151824), .card = ink(0x1b1f2d), .card_alt = ink(0x282d40),
    .hover = ink(0xbfc7ff, .13f), .border = ink(0x929ed2, .22f), .text = ink(0xf2f4ff),
    .text_muted = ink(0xc3c9e0), .text_dim = ink(0x99a4c2), .accent = ink(0xb2a1ff),
    .accent_soft = ink(0xa089fc, .15f), .success = ink(0x6bdbc6), .warning = ink(0xf7bf72),
    .danger = ink(0xff8f99), .shadow = ink(0x080915, .35f)
};
const Palette light{
    .bg = ink(0xf1f3fa), .panel = ink(0xfafbff), .card = ink(0xffffff), .card_alt = ink(0xe9edf8),
    .hover = ink(0x463dac, .10f), .border = ink(0x53669a, .20f), .text = ink(0x1c2038),
    .text_muted = ink(0x444c6a), .text_dim = ink(0x5a6688), .accent = ink(0x6145d4),
    .accent_soft = ink(0x6946f0, .11f), .success = ink(0x117263), .warning = ink(0x85540b),
    .danger = ink(0xb92d41), .shadow = ink(0x121339, .12f)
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
    s.hovered = is_light_theme() ? ink(0xdce1f5) : ink(0x353b53);
    s.active = p.accent_soft;
    s.border = p.border;
    s.borderSize = 1.f;
    s.text = p.text;
    s.rounding = fs * .43f;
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
    s.hovered = is_light_theme() ? ink(0x5135bb) : ink(0xc5b9ff);
    s.active = is_light_theme() ? ink(0x4125aa) : ink(0x9883eb);
    s.text = is_light_theme() ? ink(0xffffff) : ink(0x17132f);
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
	t.rounding = font_size * .65f;
	t.frameRounding = font_size * .4f;
	t.windowBg = p.bg;
	t.childBg = p.card;
	t.popupBg = p.panel;
    t.frameBg = p.card_alt;
    t.frameBgHover = t.buttonHovered = light ? ink(0xdce1f5) : ink(0x353b53);
    t.frameBgActive = t.buttonActive = light ? ink(0xcbd4f0) : ink(0x464d69);
    t.text = p.text;
    t.textDisabled = p.text_dim;
    t.button = p.card_alt;
    t.header = p.card_alt;
    t.headerHovered = t.frameBgHover;
    t.headerActive = t.frameBgActive;
    // MKUI 的选中页签用正文色绘字，底色需同时适配明暗主题。
    t.accent = light ? ink(0xa796ef) : ink(0x7055c4);
	t.textLink = p.accent;   // TextLink 控件跟随强调色（mkui Theme.textLink）
    t.accentHover = light ? ink(0xd8cffb) : ink(0x4a4072);
	t.accentActive = Vec4(p.accent.x * 0.85f, p.accent.y * 0.85f, p.accent.z * 0.95f, 1.0f);
	t.border = p.border;
	t.danger = p.danger;
	t.warning = p.warning;
	t.success = p.success;
	return t;
}

} // namespace voc::ui
} // extern "C++"
