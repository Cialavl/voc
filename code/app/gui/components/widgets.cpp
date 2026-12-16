import std;
import mkui;
import voc.gui.components;
import voc.gui.theme;

extern "C++" {
namespace voc::ui {
namespace {

constexpr float kPi = 3.14159265358979f;

float clamp01(float v) { return std::clamp(v, 0.0f, 1.0f); }

Vec2 center_of(const Rect& r) { return Vec2{r.x + r.w * 0.5f, r.y + r.h * 0.5f}; }

float default_font_size() { return mk::metrics::fontSize(); }

// Canvas 只提供矩形 / 圆 / 路径原语：三角形按凸路径填充（与原来的三角形绘制一致）。
void triangle_filled(Canvas& dl, const Vec2& a, const Vec2& b, const Vec2& c, Color32 color) {
	dl.pathClear();
	dl.pathLineTo(a);
	dl.pathLineTo(b);
	dl.pathLineTo(c);
	dl.pathFillConvex(color);
}

} // namespace

// ============ 几何 ============

Vec2 tl(const Rect& r) { return Vec2{r.x, r.y}; }
Vec2 br(const Rect& r) { return Vec2{r.x + r.w, r.y + r.h}; }

Rect inset(const Rect& r, float dx, float dy) { return inset(r, dx, dy, dx, dy); }

Rect inset(const Rect& r, float l, float t, float right, float bottom) {
	return Rect{r.x + l, r.y + t, std::max(0.0f, r.w - l - right), std::max(0.0f, r.h - t - bottom)};
}

Rect cut_top(Rect& r, float h, float gap) {
	const float take = std::min(h, r.h);
	Rect out{r.x, r.y, r.w, take};
	r.y += take + gap;
	r.h = std::max(0.0f, r.h - take - gap);
	return out;
}

Rect cut_bottom(Rect& r, float h, float gap) {
	const float take = std::min(h, r.h);
	Rect out{r.x, r.y + r.h - take, r.w, take};
	r.h = std::max(0.0f, r.h - take - gap);
	return out;
}

Rect cut_left(Rect& r, float w, float gap) {
	const float take = std::min(w, r.w);
	Rect out{r.x, r.y, take, r.h};
	r.x += take + gap;
	r.w = std::max(0.0f, r.w - take - gap);
	return out;
}

Rect cut_right(Rect& r, float w, float gap) {
	const float take = std::min(w, r.w);
	Rect out{r.x + r.w - take, r.y, take, r.h};
	r.w = std::max(0.0f, r.w - take - gap);
	return out;
}

void split_columns(const Rect& r, float gap, std::initializer_list<float> weights, std::vector<Rect>& out) {
	out.clear();
	float total = 0.0f;
	for (const float w : weights) total += std::max(0.0f, w);
	if (total <= 0.0f) return;
	const float usable = std::max(0.0f, r.w - gap * static_cast<float>(weights.size() - 1));
	float x = r.x;
	for (const float w : weights) {
		const float cw = usable * (std::max(0.0f, w) / total);
		out.push_back(Rect{x, r.y, cw, r.h});
		x += cw + gap;
	}
}

// ============ 颜色 ============

Color32 rgba(const Vec4& c, float alpha) { return mk::color(c, alpha); }

Color32 mix_color(Color32 a, Color32 b, float t) { return mk::mix(a, b, t); }

// ============ 文字 ============

float text_width(std::string_view s, float size) {
	const float fs = size > 0.0f ? size : default_font_size();
	if (s.empty()) return 0.0f;
	return mk::metrics::textSizeAt(fs, s).x;
}

// Canvas 还要用截断后的文本定位和绘制，按实际字号测量完整 UTF-8 前缀。
std::string fit_text(std::string_view text, float width, float size) {
	if (width <= 0.f) return {};
	if (text_width(text, size) <= width) return std::string(text);
	constexpr std::string_view suffix = "...";
	const float room = width - text_width(suffix, size);
	if (room < 0.f) return {};
	std::size_t begin = 0, end = text.size();
	while (begin < end) {
		auto cut = std::midpoint(begin, end);
		while (cut > begin && (static_cast<unsigned char>(text[cut]) & 0xc0) == 0x80) --cut;
		auto next = cut + 1;
		while (next < end && (static_cast<unsigned char>(text[next]) & 0xc0) == 0x80) ++next;
		if (text_width(text.substr(0, next), size) <= room) begin = next;
		else end = cut;
	}
	return std::string(text.substr(0, begin)).append(suffix);
}

void text(Canvas& dl, Vec2 pos, std::string_view s, Color32 color, float size) {
	if (s.empty()) return;
	const float fs = size > 0.0f ? size : default_font_size();
	dl.text(pos, s, color, fs);
}

void text_center(Canvas& dl, const Rect& r, std::string_view s, Color32 color, float size) {
	if (s.empty()) return;
	const float fs = size > 0.0f ? size : default_font_size();
	const Vec2 ts = mk::metrics::textSizeAt(fs, s);
	dl.text(Vec2{r.x + (r.w - ts.x) * 0.5f, r.y + (r.h - ts.y) * 0.5f}, s, color, fs);
}

void text_right(Canvas& dl, const Rect& r, std::string_view s, Color32 color, float pad_right, float size) {
	if (s.empty()) return;
	const float fs = size > 0.0f ? size : default_font_size();
	const Vec2 ts = mk::metrics::textSizeAt(fs, s);
	dl.text(Vec2{r.x + r.w - ts.x - pad_right, r.y + (r.h - ts.y) * 0.5f}, s, color, fs);
}

void text_clipped(Canvas& dl, const Rect& r, std::string_view s, Color32 color, float size) {
	if (s.empty() || r.w <= 0.0f) return;
	const float fs = size > 0.f ? size : default_font_size();
	const std::string shown = fit_text(s, r.w, fs);
	text(dl, Vec2{r.x, r.y + (r.h - fs) * 0.5f}, shown, color, size);
}

float text_wrapped(Canvas& dl, const Rect& r, std::string_view s, Color32 color, float size, int max_lines) {
	if (s.empty() || r.w <= 4.0f) return 0.0f;
	const float fs = size > 0.0f ? size : default_font_size();
	const float line_h = fs * 1.45f;
	// 最后一行在本行内省略，不能另起一行画省略号，或超出子窗可用高度。
	const int capacity = static_cast<int>(r.h / line_h);
	const int limit = max_lines > 0 ? std::min(max_lines, capacity) : capacity;
	int line = 0;
	while (!s.empty() && line < limit) {
		const Vec2 pos{r.x, r.y + line * line_h};
		++line;
		if (line == limit) {
			std::string last(s);
			std::replace(last.begin(), last.end(), '\n', ' ');
			dl.text(pos, fit_text(last, r.w, fs), color, fs);
			break;
		}
		float width = 0.f;
		std::size_t end = 0;
		while (end < s.size() && s[end] != '\n') {
			auto next = end + 1;
			while (next < s.size() && (static_cast<unsigned char>(s[next]) & 0xc0) == 0x80) ++next;
			width += mk::metrics::textSizeAt(fs, s.substr(end, next - end)).x;
			if (width > r.w && end != 0) break;
			end = next;
		}
		if (end) dl.text(pos, s.substr(0, end), color, fs);
		s.remove_prefix(end);
		if (s.starts_with('\n') || s.starts_with(' ')) s.remove_prefix(1);
	}
	return line * line_h;
}

// ============ 图标 ============

void icon(Canvas& dl, Icon kind, Vec2 c, float size, Color32 color) {
	const float s = size * 0.5f;
	const float th = std::max(1.4f, size * 0.085f);
	const float round = size * 0.11f;
	switch (kind) {
	case Icon::None: break;
	case Icon::Wave: {
		const float hs[5] = {0.36f, 0.66f, 1.0f, 0.58f, 0.32f};
		const float bw = size * 0.12f;
		for (int i = 0; i < 5; ++i) {
			const float x = c.x - size * 0.40f + static_cast<float>(i) * size * 0.20f;
			const float h = size * hs[i] * 0.5f;
			dl.rectFilled(Vec2{x - bw * 0.5f, c.y - h}, Vec2{x + bw * 0.5f, c.y + h}, color, bw * 0.5f);
		}
		break;
	}
	case Icon::Library: {
		const float bw = size * 0.14f;
		dl.rectFilled(Vec2{c.x - size * 0.40f, c.y - s * 0.72f}, Vec2{c.x - size * 0.40f + bw, c.y + s * 0.80f}, color, round);
		dl.rectFilled(Vec2{c.x - size * 0.16f, c.y - s * 0.92f}, Vec2{c.x - size * 0.16f + bw, c.y + s * 0.80f}, color, round);
		dl.rectFilled(Vec2{c.x + size * 0.10f, c.y - s * 0.52f}, Vec2{c.x + size * 0.10f + bw, c.y + s * 0.80f}, color, round);
		dl.line(Vec2{c.x - s * 0.52f, c.y + s * 0.86f}, Vec2{c.x + s * 0.46f, c.y + s * 0.86f}, color, th);
		break;
	}
	case Icon::History: {
		dl.pathClear();
		for (int i = 0; i <= 24; ++i) {
			const float a = -0.35f * kPi + (2.0f * kPi) * (static_cast<float>(i) / 24.0f) * 0.92f;
			dl.pathLineTo(Vec2{c.x + std::cos(a) * s * 0.78f, c.y + std::sin(a) * s * 0.78f});
		}
		dl.pathStroke(color, false, th);
		const float a0 = -0.35f * kPi;
		const Vec2 p0{c.x + std::cos(a0) * s * 0.78f, c.y + std::sin(a0) * s * 0.78f};
		triangle_filled(dl, Vec2{p0.x - th * 1.6f, p0.y - th * 1.9f}, Vec2{p0.x + th * 2.2f, p0.y - th * 0.2f},
			Vec2{p0.x - th * 1.2f, p0.y + th * 1.8f}, color);
		dl.line(c, Vec2{c.x, c.y - s * 0.42f}, color, th);
		dl.line(c, Vec2{c.x + s * 0.34f, c.y + s * 0.12f}, color, th);
		break;
	}
	case Icon::Terminal: {
		dl.rect(Vec2{c.x - s * 0.90f, c.y - s * 0.72f}, Vec2{c.x + s * 0.90f, c.y + s * 0.72f}, color, size * 0.16f, th);
		dl.line(Vec2{c.x - s * 0.50f, c.y - s * 0.22f}, Vec2{c.x - s * 0.20f, c.y + s * 0.05f}, color, th);
		dl.line(Vec2{c.x - s * 0.20f, c.y + s * 0.05f}, Vec2{c.x - s * 0.50f, c.y + s * 0.32f}, color, th);
		dl.line(Vec2{c.x + s * 0.02f, c.y + s * 0.38f}, Vec2{c.x + s * 0.50f, c.y + s * 0.38f}, color, th);
		break;
	}
	case Icon::Sliders: {
		const float rows[3] = {-0.52f, 0.0f, 0.52f};
		const float knobs[3] = {0.34f, -0.42f, 0.10f};
		for (int i = 0; i < 3; ++i) {
			const float y = c.y + s * rows[i];
			dl.line(Vec2{c.x - s * 0.86f, y}, Vec2{c.x + s * 0.86f, y}, color, th * 0.8f);
			dl.circleFilled(Vec2{c.x + s * knobs[i], y}, th * 1.75f, color);
		}
		break;
	}
	case Icon::Sun: {
		dl.circle(c, s * 0.36f, color, 0, th);
		for (int i = 0; i < 8; ++i) {
			const float a = kPi * 2.0f * static_cast<float>(i) / 8.0f;
			dl.line(Vec2{c.x + std::cos(a) * s * 0.60f, c.y + std::sin(a) * s * 0.60f},
				Vec2{c.x + std::cos(a) * s * 0.86f, c.y + std::sin(a) * s * 0.86f}, color, th);
		}
		break;
	}
	case Icon::Moon: {
		dl.pathClear();
		for (int i = 0; i <= 20; ++i) {
			const float a = 0.42f * kPi + (1.42f * kPi) * (static_cast<float>(i) / 20.0f);
			dl.pathLineTo(Vec2{c.x + std::cos(a) * s * 0.82f, c.y + std::sin(a) * s * 0.82f});
		}
		for (int i = 20; i >= 0; --i) {
			const float a = 0.42f * kPi + (1.42f * kPi) * (static_cast<float>(i) / 20.0f);
			dl.pathLineTo(Vec2{c.x + s * 0.30f + std::cos(a) * s * 0.58f, c.y + std::sin(a) * s * 0.62f});
		}
		dl.pathFillConvex(color);
		break;
	}
	case Icon::Play: {
		triangle_filled(dl, Vec2{c.x - s * 0.42f, c.y - s * 0.60f}, Vec2{c.x + s * 0.62f, c.y},
			Vec2{c.x - s * 0.42f, c.y + s * 0.60f}, color);
		break;
	}
	case Icon::Stop: {
		dl.rectFilled(Vec2{c.x - s * 0.50f, c.y - s * 0.50f}, Vec2{c.x + s * 0.50f, c.y + s * 0.50f}, color, round);
		break;
	}
	case Icon::Folder: {
		dl.rectFilled(Vec2{c.x - s * 0.86f, c.y - s * 0.52f}, Vec2{c.x - s * 0.30f, c.y - s * 0.30f}, color, round * 0.6f);
		dl.rectFilled(Vec2{c.x - s * 0.86f, c.y - s * 0.40f}, Vec2{c.x + s * 0.86f, c.y + s * 0.66f}, color, size * 0.10f);
		break;
	}
	case Icon::Refresh: {
		dl.pathClear();
		for (int i = 0; i <= 22; ++i) {
			const float a = -0.20f * kPi + 1.62f * kPi * (static_cast<float>(i) / 22.0f);
			dl.pathLineTo(Vec2{c.x + std::cos(a) * s * 0.74f, c.y + std::sin(a) * s * 0.74f});
		}
		dl.pathStroke(color, false, th);
		const float a1 = -0.20f * kPi;
		const Vec2 p1{c.x + std::cos(a1) * s * 0.74f, c.y + std::sin(a1) * s * 0.74f};
		triangle_filled(dl, Vec2{p1.x + th * 1.9f, p1.y - th * 0.6f}, Vec2{p1.x - th * 0.9f, p1.y - th * 1.9f},
			Vec2{p1.x - th * 0.3f, p1.y + th * 1.4f}, color);
		break;
	}
	case Icon::Plus: {
		dl.line(Vec2{c.x - s * 0.62f, c.y}, Vec2{c.x + s * 0.62f, c.y}, color, th);
		dl.line(Vec2{c.x, c.y - s * 0.62f}, Vec2{c.x, c.y + s * 0.62f}, color, th);
		break;
	}
	case Icon::Trash: {
		dl.line(Vec2{c.x - s * 0.70f, c.y - s * 0.52f}, Vec2{c.x + s * 0.70f, c.y - s * 0.52f}, color, th);
		dl.line(Vec2{c.x - s * 0.24f, c.y - s * 0.52f}, Vec2{c.x - s * 0.24f, c.y - s * 0.78f}, color, th);
		dl.line(Vec2{c.x - s * 0.24f, c.y - s * 0.78f}, Vec2{c.x + s * 0.24f, c.y - s * 0.78f}, color, th);
		dl.line(Vec2{c.x + s * 0.24f, c.y - s * 0.78f}, Vec2{c.x + s * 0.24f, c.y - s * 0.52f}, color, th);
		dl.rect(Vec2{c.x - s * 0.54f, c.y - s * 0.38f}, Vec2{c.x + s * 0.54f, c.y + s * 0.78f}, color, size * 0.08f, th);
		dl.line(Vec2{c.x - s * 0.18f, c.y - s * 0.14f}, Vec2{c.x - s * 0.14f, c.y + s * 0.52f}, color, th * 0.8f);
		dl.line(Vec2{c.x + s * 0.18f, c.y - s * 0.14f}, Vec2{c.x + s * 0.14f, c.y + s * 0.52f}, color, th * 0.8f);
		break;
	}
	case Icon::Sparkle: {
		const auto star = [&](Vec2 o, float r, float ratio) {
			dl.pathClear();
			dl.pathLineTo(Vec2{o.x, o.y - r});
			dl.pathLineTo(Vec2{o.x + r * ratio, o.y - r * ratio});
			dl.pathLineTo(Vec2{o.x + r, o.y});
			dl.pathLineTo(Vec2{o.x + r * ratio, o.y + r * ratio});
			dl.pathLineTo(Vec2{o.x, o.y + r});
			dl.pathLineTo(Vec2{o.x - r * ratio, o.y + r * ratio});
			dl.pathLineTo(Vec2{o.x - r, o.y});
			dl.pathLineTo(Vec2{o.x - r * ratio, o.y - r * ratio});
			dl.pathFillConvex(color);
		};
		star(Vec2{c.x - s * 0.10f, c.y - s * 0.12f}, s * 0.72f, 0.24f);
		star(Vec2{c.x + s * 0.52f, c.y - s * 0.58f}, s * 0.30f, 0.24f);
		break;
	}
	case Icon::Check: {
		dl.line(Vec2{c.x - s * 0.62f, c.y + s * 0.02f}, Vec2{c.x - s * 0.16f, c.y + s * 0.46f}, color, th);
		dl.line(Vec2{c.x - s * 0.16f, c.y + s * 0.46f}, Vec2{c.x + s * 0.64f, c.y - s * 0.46f}, color, th);
		break;
	}
	case Icon::ChevronDown: {
		dl.line(Vec2{c.x - s * 0.55f, c.y - s * 0.24f}, Vec2{c.x, c.y + s * 0.28f}, color, th);
		dl.line(Vec2{c.x + s * 0.55f, c.y - s * 0.24f}, Vec2{c.x, c.y + s * 0.28f}, color, th);
		break;
	}
	case Icon::Bolt: {
		dl.pathClear();
		dl.pathLineTo(Vec2{c.x + s * 0.18f, c.y - s * 0.86f});
		dl.pathLineTo(Vec2{c.x - s * 0.52f, c.y + s * 0.12f});
		dl.pathLineTo(Vec2{c.x - s * 0.06f, c.y + s * 0.12f});
		dl.pathLineTo(Vec2{c.x - s * 0.22f, c.y + s * 0.86f});
		dl.pathLineTo(Vec2{c.x + s * 0.56f, c.y - s * 0.14f});
		dl.pathLineTo(Vec2{c.x + s * 0.10f, c.y - s * 0.14f});
		dl.pathFillConvex(color);
		break;
	}
	case Icon::Info: {
		dl.circle(c, s * 0.86f, color, 0, th);
		dl.circleFilled(Vec2{c.x, c.y - s * 0.40f}, th * 0.9f, color);
		dl.line(Vec2{c.x, c.y - s * 0.10f}, Vec2{c.x, c.y + s * 0.46f}, color, th);
		break;
	}
	case Icon::Copy: {
		dl.rect(Vec2{c.x - s * 0.72f, c.y - s * 0.72f}, Vec2{c.x + s * 0.24f, c.y + s * 0.24f}, color, size * 0.10f, th);
		dl.rect(Vec2{c.x - s * 0.24f, c.y - s * 0.24f}, Vec2{c.x + s * 0.72f, c.y + s * 0.72f}, color, size * 0.10f, th);
		break;
	}
	case Icon::Close: {
		dl.line(Vec2{c.x - s * 0.52f, c.y - s * 0.52f}, Vec2{c.x + s * 0.52f, c.y + s * 0.52f}, color, th);
		dl.line(Vec2{c.x + s * 0.52f, c.y - s * 0.52f}, Vec2{c.x - s * 0.52f, c.y + s * 0.52f}, color, th);
		break;
	}
	case Icon::Search: {
		dl.circle(Vec2{c.x - s * 0.14f, c.y - s * 0.14f}, s * 0.56f, color, 0, th);
		dl.line(Vec2{c.x + s * 0.28f, c.y + s * 0.28f}, Vec2{c.x + s * 0.76f, c.y + s * 0.76f}, color, th);
		break;
	}
	case Icon::File: {
		dl.rect(Vec2{c.x - s * 0.58f, c.y - s * 0.82f}, Vec2{c.x + s * 0.58f, c.y + s * 0.82f}, color, size * 0.10f, th);
		dl.line(Vec2{c.x - s * 0.30f, c.y - s * 0.30f}, Vec2{c.x + s * 0.30f, c.y - s * 0.30f}, color, th * 0.8f);
		dl.line(Vec2{c.x - s * 0.30f, c.y + s * 0.02f}, Vec2{c.x + s * 0.30f, c.y + s * 0.02f}, color, th * 0.8f);
		dl.line(Vec2{c.x - s * 0.30f, c.y + s * 0.34f}, Vec2{c.x + s * 0.06f, c.y + s * 0.34f}, color, th * 0.8f);
		break;
	}
	case Icon::Clock: {
		dl.circle(c, s * 0.86f, color, 0, th);
		dl.line(c, Vec2{c.x, c.y - s * 0.46f}, color, th);
		dl.line(c, Vec2{c.x + s * 0.38f, c.y + s * 0.12f}, color, th);
		break;
	}
	case Icon::Mic: {
		dl.rectFilled(Vec2{c.x - s * 0.30f, c.y - s * 0.86f}, Vec2{c.x + s * 0.30f, c.y + s * 0.10f}, color, s * 0.30f);
		dl.pathClear();
		for (int i = 0; i <= 12; ++i) {
			const float a = kPi * (static_cast<float>(i) / 12.0f);
			dl.pathLineTo(Vec2{c.x + std::cos(a) * s * 0.62f, c.y + s * 0.12f + std::sin(a) * s * 0.52f});
		}
		dl.pathStroke(color, false, th);
		dl.line(Vec2{c.x, c.y + s * 0.64f}, Vec2{c.x, c.y + s * 0.92f}, color, th);
		break;
	}
	case Icon::Dot: {
		dl.circleFilled(c, s * 0.40f, color);
		break;
	}
	}
}

void icon_left(Canvas& dl, Icon kind, const Rect& r, float pad, Color32 color) {
	const float is = std::min(r.h * 0.55f, default_font_size() * 0.95f);
	icon(dl, kind, Vec2{r.x + pad + is * 0.5f, r.y + r.h * 0.5f}, is, color);
}

// ============ 容器 ============

void chip(Canvas& dl, Rect r, std::string_view text, Color32 fg, Color32 bg, float font_size) {
	const float fs = font_size > 0.0f ? font_size : default_font_size() * 0.72f;
	const float w = mk::metrics::textSizeAt(fs, text).x + fs * 1.1f;
	if (r.w <= 0.0f) r.w = w;
	const float h = r.h > 0.0f ? r.h : fs * 1.85f;
	const Vec2 a{r.x, r.y + (r.h > 0.0f ? (r.h - h) * 0.5f : 0.0f)};
	dl.rectFilled(a, Vec2{a.x + r.w, a.y + h}, bg, h * 0.5f);
	dl.text(Vec2{a.x + fs * 0.55f, a.y + (h - fs) * 0.5f}, text, fg, fs);
}

float chip_width(std::string_view text, float font_size) {
	const float fs = font_size > 0.0f ? font_size : default_font_size() * 0.72f;
	return mk::metrics::textSizeAt(fs, text).x + fs * 1.1f;
}

void avatar(Canvas& dl, const Rect& r, std::string_view name) {
	const Palette& p = pal();
	const Vec2 c = center_of(r);
	const float rad = std::min(r.w, r.h) * 0.5f;
	dl.circleFilled(c, rad, rgba(p.accent_soft), 40);
    dl.circle(c, rad - 1.f, rgba(p.accent, .55f), 40, 1.f);
	if (!name.empty()) {
		std::size_t len = 1;
		const unsigned char c0 = static_cast<unsigned char>(name[0]);
		if ((c0 & 0xE0) == 0xC0) len = 2;
		else if ((c0 & 0xF0) == 0xE0) len = 3;
		else if ((c0 & 0xF8) == 0xF0) len = 4;
		const std::string first = std::string(name.substr(0, len));
		const float fs = rad * 0.95f;
		const Vec2 ts = mk::metrics::textSizeAt(fs, first);
		dl.text(Vec2{c.x - ts.x * 0.5f, c.y - ts.y * 0.5f}, first, rgba(p.accent), fs);
	}
}

void progress_bar(Canvas& dl, const Rect& r, float t, Color32 fg, Color32 bg, bool animated) {
	t = clamp01(t);
	const float h = std::max(4.0f, r.h);
	const float rad = h * 0.5f;
	dl.rectFilled(tl(r), br(r), bg, rad);
	if (animated && t <= .001f) {
		const float x = r.x + r.w * .36f * (1.f + std::sin(static_cast<float>(mk::metrics::time()) * 3.f));
		dl.rectFilled({x, r.y}, {x + r.w * .28f, r.y + r.h}, fg, rad);
	} else if (t > 0.001f) {
		const float w = std::max(h, r.w * t);
		dl.rectFilled(tl(r), Vec2{r.x + w, r.y + r.h}, fg, rad);
		if (animated) {
			const float phase = mk::metrics::time() * 1.4f;
			const float band = h * 2.2f;
			const float x = r.x - band + std::fmod(phase * r.w * 0.55f + band, std::max(1.0f, r.w + band));
			const Color32 shine = mk::color(Vec4{1.0f, 1.0f, 1.0f, 0.14f});
			dl.pushClip(Rect{r.x, r.y, w, r.h});
			dl.rectFilled(Vec2{x, r.y}, Vec2{x + band * 0.35f, r.y + r.h}, shine, rad);
			dl.popClip();
		}
		dl.circleFilled(Vec2{r.x + w - rad, r.y + rad}, rad * 0.55f, mk::color(Vec4{1.0f, 1.0f, 1.0f, 0.85f}));
	}
}

void waveform(Canvas& dl, const Rect& r, const Peaks& peaks, Color32 color, float progress) {
	if (peaks.values.empty() || r.w <= 2.0f || r.h <= 2.0f) return;
	const int n = static_cast<int>(peaks.values.size());
	const float step = r.w / static_cast<float>(n);
	const float bar_w = std::max(1.4f, step * 0.55f);
	const float cy = r.y + r.h * 0.5f;
	const Color32 played = color;
	dl.pushClip(r);
	for (int i = 0; i < n; ++i) {
		const float v = std::clamp(peaks.values[static_cast<std::size_t>(i)], 0.0f, 1.0f);
		const float h = std::max(step * 0.35f, v * (r.h * 0.5f - 1.0f));
		const float x = r.x + (static_cast<float>(i) + 0.5f) * step;
		const bool passed = progress >= 0.0f && (static_cast<float>(i) / static_cast<float>(n)) <= progress;
		const Color32 col = progress < 0.0f ? color : (passed ? played : mk::withAlpha(color, 80.0f / 255.0f));
		dl.rectFilled(Vec2{x - bar_w * 0.5f, cy - h}, Vec2{x + bar_w * 0.5f, cy + h}, col, bar_w * 0.5f);
	}
	dl.popClip();
	if (progress >= 0.0f && progress <= 1.0f) {
		const float x = r.x + r.w * progress;
		dl.line(Vec2{x, r.y - 2.0f}, Vec2{x, r.y + r.h + 2.0f}, mk::color(Vec4{1.0f, 1.0f, 1.0f, 0.55f}), 1.2f);
	}
}

// ============ 交互 ============

bool segmented(const char* id, const Rect& r, const std::vector<std::string>& items, int& index) {
	const Palette& p = pal();
	Canvas dl = Canvas::window();
	const float h = r.h;
	dl.rectFilled(tl(r), br(r), rgba(p.panel), h * .24f);
	dl.rect(tl(r), br(r), rgba(p.border), h * .24f, 1.f);

	bool changed = false;
	if (items.empty()) return false;
	const float seg_w = r.w / static_cast<float>(items.size());
	const std::string base(id != nullptr ? id : "");
	for (int i = 0; i < static_cast<int>(items.size()); ++i) {
		const Rect seg{r.x + seg_w * static_cast<float>(i), r.y, seg_w, h};
		// 每段独立 id（原实现是 PushID(id) + PushID(i)，这里拼成唯一标签）
		const mk::Hit hit = mk::hitTest(base + "##seg" + std::to_string(i), seg);
		const bool pressed = hit.pressed;
		const bool hovered = hit.hovered;
		const bool selected = index == i;
		if (selected || hovered) {
			const Rect inner = inset(seg, h * .08f, h * .08f);
			dl.rectFilled(tl(inner), br(inner), rgba(selected ? p.accent_soft : p.hover), h * .18f);
		}
		const Color32 fg = selected ? rgba(p.accent) : (hovered ? rgba(p.text) : rgba(p.text_muted));
		text_center(dl, seg, items[static_cast<std::size_t>(i)], fg, default_font_size() * 0.92f);
		if (hovered) mk::setCursor(mk::Cursor::Hand);
		if (pressed && !selected) {
			index = i;
			changed = true;
		}
	}
	return changed;
}

// ============ 滚动列表 ============

Rect scroll_begin(const char* id, const Rect& view, float content_h, ScrollList& st, Canvas& dl) {
	const float fs = default_font_size();
	const Palette& p = pal();
	st.content_h = content_h;
	st.view_h = view.h;
	st.overflow = content_h > view.h + 0.5f;
	const float max_scroll = std::max(0.0f, content_h - view.h);

	Rect content = view;
	if (st.overflow) content.w = std::max(0.0f, view.w - fs * 0.55f);

	if (st.overflow) {
		const float track_w = fs * 0.28f;
		const float tx = view.x + view.w - track_w - fs * 0.1f;
		const float track_top = view.y + fs * 0.2f;
		const float track_h = std::max(1.0f, view.h - fs * 0.4f);
		const float ratio = view.h / content_h;
		const float thumb_h = std::max(fs * 1.2f, view.h * ratio);
		const float span = std::max(0.0f, track_h - thumb_h);
		const float thumb_y = track_top + (max_scroll > 0.0f ? st.scroll / max_scroll : 0.0f) * span;

		// 命中区比视觉宽：整条轨道一个 InvisibleButton，按点落在滑块内/外决定「拖滑块」或「跳到此处」
		const float hit_w = fs * 0.85f;
		const Rect track_hit{tx + track_w * 0.5f - hit_w * 0.5f, track_top, hit_w, track_h};
		const mk::Hit hit = mk::hitTest(std::string(id) + "##scrollbar", track_hit);
		const Vec2 mouse = mk::metrics::mousePos();
		const bool on_thumb = mouse.y >= thumb_y - fs * 0.1f && mouse.y <= thumb_y + thumb_h + fs * 0.1f;

		// 注意：ImGui 的 pressed 是「松开」语义，拖拽要用 IsMouseDown/IsMouseClicked
		const bool mouse_down = mk::metrics::mouseDown(0);
		if (!st.dragging && hit.hovered && mk::metrics::mouseClicked(0)) {
			st.dragging = true;
			if (on_thumb) st.drag_offset = mouse.y - thumb_y;
			else st.drag_offset = (mouse.y < thumb_y) ? 0.0f : thumb_h;
		}
		if (st.dragging) {
			if (mouse_down && span > 0.5f) {
				const float t = std::clamp((mouse.y - track_top - st.drag_offset) / span, 0.0f, 1.0f);
				st.scroll = t * max_scroll;
			}
			if (!mouse_down) st.dragging = false;
		}

		if (!st.dragging && mk::metrics::mouseHoveringRect(view) && mk::metrics::windowHovered()) {
			const float wheel = mk::metrics::mouseWheel();
			if (wheel != 0.0f) {
				st.scroll -= wheel * fs * 2.8f;
				mk::setCursor(mk::Cursor::Arrow);
			}
		}
		st.scroll = std::clamp(st.scroll, 0.0f, max_scroll);

		// 绘制（拖动/悬停时高亮）
		const float drawn_thumb_y = track_top + (max_scroll > 0.0f ? st.scroll / max_scroll : 0.0f) * span;
		const bool hover_thumb = mk::metrics::mouseHoveringRect(Rect{tx, drawn_thumb_y, track_w, thumb_h});
		// 不改鼠标样式（用户要求）：仅靠高亮反馈
		dl.rectFilled(Vec2{tx, track_top}, Vec2{tx + track_w, track_top + track_h},
			rgba(p.border, 0.9f), track_w * 0.5f);
		const Color32 thumb_col = st.dragging ? rgba(p.accent, 1.0f)
			: hover_thumb ? rgba(p.text_muted, 1.0f) : rgba(p.text_dim, 1.0f);
		dl.rectFilled(Vec2{tx, drawn_thumb_y}, Vec2{tx + track_w, drawn_thumb_y + thumb_h},
			thumb_col, track_w * 0.5f);
	}

	dl.pushClip(view);
	return content;
}

void scroll_end(Canvas& dl) { dl.popClip(); }

Rect scroll_row(const Rect& content, const ScrollList& st, float top_offset, float h) {
	return Rect{content.x, content.y - st.scroll + top_offset, content.w, h};
}

bool scroll_visible(const Rect& view, const Rect& row) {
	return row.y + row.h > view.y + 1.0f && row.y < view.y + view.h - 1.0f;
}

// ============ 复合 ============

void draw_heading(const Rect& r, std::string_view title, std::string_view subtitle, const Vec4& tint) {
	auto dl = Canvas::window();
	const auto& p = pal();
	const float fs = default_font_size();
	const float h = subtitle.empty() ? r.h : std::min(fs * 1.32f, r.h * .55f);
	const float dy = std::min(h * .41f, fs * .52f);
	dl.rectFilled({r.x, r.y + h * .5f - dy}, {r.x + fs * .16f, r.y + h * .5f + dy}, rgba(p.accent), fs * .08f);
	const Rect heading{r.x + fs * .57f, r.y, std::max(0.f, r.w - fs * .57f), h};
	text_clipped(dl, heading, title, rgba(p.text), fs * 1.04f);
	mk::reportLayoutPart("heading", heading, {
		.measured = text_extent(fs * 1.04f, title), .checkOverlap = true});
	if (!subtitle.empty())
		text_clipped(dl, {r.x, r.y + h, r.w, r.h - h}, subtitle, rgba(tint), fs * .84f);
}

void section_title(const Rect& r, std::string_view title, std::string_view subtitle) {
	Canvas dl = Canvas::window();
	const Palette& p = pal();
	const float fs = default_font_size();
	const float title_size = fs * 1.06f;
	const Vec2 ts = mk::metrics::textSizeAt(title_size, title);
	const float total_h = subtitle.empty() ? ts.y : ts.y + fs * 0.62f + 2.0f;
	const float y = r.y + (r.h - total_h) * 0.5f;
	dl.text(Vec2{r.x, y}, title, rgba(p.text), title_size);
	if (!subtitle.empty()) {
		const float sub_size = fs * 0.74f;
		dl.text(Vec2{r.x, y + ts.y + 2.0f}, subtitle, rgba(p.text_dim), sub_size);
	}
}

void key_value(Canvas& dl, const Rect& r, std::string_view key, std::string_view value, Color32 key_color, Color32 value_color) {
	const float fs = default_font_size() * 0.86f;
	const Vec2 ks = mk::metrics::textSizeAt(fs, key);
	dl.text(Vec2{r.x, r.y + (r.h - ks.y) * 0.5f}, key, key_color, fs);
	const Vec2 vs = mk::metrics::textSizeAt(fs, value);
	dl.text(Vec2{r.x + r.w - vs.x, r.y + (r.h - vs.y) * 0.5f}, value, value_color, fs);
}

// ============ 状态 ============

void empty_state(const Rect& r, int icon_kind, const char* title, const char* subtitle) {
	const Palette& p = pal();
	Canvas dl = Canvas::window();
	const float fs = default_font_size();
	const bool large = r.h > fs * 8.f;
	const Vec2 c{r.x + r.w * .5f, r.y + r.h * .5f - fs * 1.48f};
	dl.pushClip(r);
	if (large) {
		constexpr float bars[]{.48f, .96f, 1.57f, .86f, .46f, .77f, .38f, .23f};
		for (float sign : {-1.f, 1.f}) {
			float x = c.x + sign * fs * 2.66f;
			for (float height : bars) {
				const float d = fs * height * .5f;
				dl.rectFilled({x - fs * .09f, c.y - d}, {x + fs * .09f, c.y + d},
					rgba(p.accent, height * .3f), fs * .1f);
				x += sign * fs * .44f;
			}
		}
		dl.circleFilled(c, fs * 1.94f, rgba(p.accent_soft), 48);
		icon(dl, static_cast<Icon>(icon_kind), c, fs * 1.68f, rgba(p.accent));
	}
	const float y = large ? c.y + fs * 2.55f : r.y + r.h * .5f - fs * 1.2f;
	text_center(dl, {r.x, y, r.w, fs * 1.28f}, title, rgba(p.text), fs);
	if (subtitle && *subtitle)
		text_center(dl, {r.x, y + fs * 1.58f, r.w, fs}, subtitle, rgba(p.text_dim), fs * .83f);
	dl.popClip();
}

} // namespace voc::ui
} // extern "C++"
