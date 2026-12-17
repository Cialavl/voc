export module voc.gui.components;
import std;
import mkui;
export import voc.gui.destinations;
export import voc.gui.platform;
export import voc.audio.buffer.audio_clip;
export import voc.gui.theme;
export import voc.workflows.app_log;
import voc.workflows.app_feedback;

export extern "C++" {

namespace voc::ui {
using Mk::ui::operator""_id;

using Mk::wg2::Rect;
using Mk::wg2::Size;
using Mk::wg2::Policy;
namespace mk = Mk::wg2;

bool open_path(AppLog& log, AppFeedback& feedback, const std::string& path);

// ============================================================================
// mkui(wg2) 通用小件
// ============================================================================

// MKUI 在首帧之前还没有有效字号。普通横排沿用主题间距，表单和操作条在 draw 中同步。
inline constexpr float kFormGapEm = 0.45f;

inline void style_action_row(auto& row, float fs) {
	row.spacing = fs * 0.50f;
	// Button 只对显式像素尺寸按布局矩形绘制和命中。用当前字号换算，宽度仍由 HBox 分配。
	std::apply([fs](auto&... buttons) {
		const auto configure = [fs](auto& button) {
			auto size = mk::sizeOf(button);
			size.fixedH = fs * 1.8f;
			size.prefW = fs * 6.0f;
			mk::setSizeOverrides(button, size);
		};
		(configure(buttons), ...);
	}, row.children);
}

// 统一卡片样式：所有页面卡片共用一套内外边距/圆角/底色，避免逐页漂移。
template<class CardT>
inline void style_card(CardT& card, float fs, bool elevated = false) {
	card.marginX = 0.0f;
	card.marginY = 0.0f;
	card.paddingX = fs * (elevated ? 1.16f : .96f);
	card.paddingY = fs * (elevated ? .96f : .76f);
	card.rounding = fs * .73f;
	card.border = true;
	card.background = mk::ColorSlot::ChildBg;
}

// 先尝试完整详情，再压缩间距和波形，最后才收起次要信息。只提交选中的一档。
// 试算用波形下限，绘制时恢复首选高度并让波形优先收缩，操作行不参与让高。
enum class PreviewDensity { full, compact, minimal };

template<class Card, class Wave, class Configure>
void fit_preview(Card& card, const Rect& area, Wave& wave, float minWaveEm, float waveEm, Configure configure) {
	mk::LayoutCandidate plan;
	for (auto density : {PreviewDensity::full, PreviewDensity::compact, PreviewDensity::minimal}) {
		configure(plan, density);
		const bool full = density == PreviewDensity::full;
		plan.updateSizeOverrides(wave, [=](auto& size) {
			size.fixedHEm = full ? waveEm : minWaveEm;
			size.minHEm = minWaveEm;
			size.maxHEm = size.prefHEm = waveEm;
			size.shrinkPriority = 1;
		});
		if (density != PreviewDensity::minimal && plan.measureAtWidth(card, area.w).h > area.h) continue;
		if (!full) plan.updateSizeOverrides(wave, [](auto& size) { size.fixedHEm = -1.f; });
		plan.apply();
		return;
	}
}

inline Size text_extent(float fontSize, std::string_view text) {
	const auto pixels = mk::metrics::textSizeAt(fontSize, text);
	return {pixels.x, pixels.y};
}

// 文字和自绘图元使用屏幕坐标。嵌套滚动区的偏移由 MKUI 提供。
inline Rect screen_rect(const Rect& r) {
	const auto pos = mk::metrics::cursorScreenPos();
	const auto local = mk::metrics::cursorPos();
	return {r.x + pos.x - local.x, r.y + pos.y - local.y, r.w, r.h};
}

void draw_heading(const Rect& r, std::string_view title, std::string_view subtitle, const Vec4& tint);

struct SectionTitle {
	std::string title;
	std::string subtitle;
	Vec4 subtitle_tint{-1.0f, 0.0f, 0.0f, 0.0f};   // x<0 = 默认灰（主题 text_dim）

	Mk::wg2::ChromeSlot chromeSlot{};   // StaticWidget 协议要求（状态随控件对象生命周期）

	Size hint(const Size&) const {
		const float fs = mk::metrics::fontSize();
		const float heading = mk::metrics::textSizeAt(fs * 1.04f, title).x + fs * .57f;
		const float caption = subtitle.empty() ? 0.f : mk::metrics::textSizeAt(fs * .84f, subtitle).x;
		return {std::ceil(std::max(heading, caption)), fs * (subtitle.empty() ? 1.28f : 2.43f)};
	}
	Policy policy() const { return {}; }

	void draw(const Rect& r) {
		draw_heading(screen_rect(r), title, subtitle, subtitle_tint.x < 0.f ? pal().text_dim : subtitle_tint);
	}
};

namespace field_ui {
using namespace Mk::ui;

inline auto pathUI() {
    return card("path"_id).margin(0).child(
        row("content"_id).margin(0).children(
            label("caption"_id, ""),
            column("source"_id).margin(0).children(
                label("title"_id, ""), ellipsisLabel("value"_id)),
            button("open"_id, "打开"), button("browse"_id, "浏览")));
}

inline auto infoUI() {
    return row("info"_id).margin(0).children(
        ellipsisLabel("key"_id), label("value"_id, ""));
}

using Path = decltype(Mk::ui::part(pathUI()));
using Info = decltype(Mk::ui::part(infoUI()));

void configure(Path& root) {
    auto& content = root["content"_id];
    root.border = false;
    root.background = mk::ColorSlot::WindowBg;
    content["caption"_id].textColor = mk::ColorSlot::TextDisabled;
    content["source"_id]["title"_id].textColor = mk::ColorSlot::TextDisabled;
    mk::setStretch(content["source"_id], 1.f);
}

void configure(Info& root) {
    mk::setStretch(root["key"_id], 1.f);
}

} // namespace field_ui

// MKUI 普通下拉框借用 int*。在控件自己的绘制边界识别用户操作，
// 初始化、刷新候选项和外部修改配置不会触发写回。
template<mk::FixedString Id>
struct Choice : mk::Combo<Id> {
    int index = 0;
    std::function<void(int)> onChange;

    Choice() { this->current = &index; }

    void draw(const Rect& r) {
        auto* value = this->current.get();
        if (!value) return;
        const int previous = *value;
        mk::Combo<Id>::draw(r);
        if (*value != previous && onChange) onChange(*value);
    }
};

struct PathRow {
    std::string label;
    std::function<std::string()> valueFn;
    std::function<void()> onOpen;
    std::function<void()> onBrowse;
    std::string openLabel = "打开";
    bool showOpen = true, showBrowse = true, compact = false;
    // 临时表单由控件自己保存路径。若指定默认来源，只有用户覆盖时才保存本地值。
    std::optional<std::string> override_path;
    std::function<std::string()> defaultPath;

    std::string path() const {
        if (override_path) return *override_path;
        return defaultPath ? defaultPath() : std::string{};
    }

    void folder(DialogService& files, AppLog& log, AppFeedback& feedback,
                std::string title, bool allow_open = true) {
        label = std::move(title);
        showOpen = allow_open;
        if (allow_open) onOpen = [this, &log, &feedback] {
            const auto directory = path();
            if (!directory.empty()) open_path(log, feedback, directory);
        };
        onBrowse = [this, &files] {
            files.pick_folder([this](const std::string& picked) {
                if (!picked.empty()) override_path = picked;
            }, label.c_str());
        };
    }

    void file(DialogService& files, std::string title, std::string pattern) {
        label = std::move(title);
        showOpen = false;
        onBrowse = [this, &files, pattern = std::move(pattern)] {
            files.pick_file([this](const std::string& picked) {
                if (!picked.empty()) override_path = picked;
            }, label.c_str(), {{label, pattern}, {"所有文件", "*.*"}});
        };
    }

    field_ui::Path root{field_ui::pathUI()};
    mk::ChromeSlot chromeSlot{};

    decltype(auto) operator[](auto key) & { return root[key]; }

    PathRow() {
        field_ui::configure(root);
        auto& content = root["content"_id];
        content["open"_id].onClick([this] { if (onOpen) onOpen(); else override_path.reset(); });
        content["browse"_id].onClick([this] { if (onBrowse) onBrowse(); });
        content["source"_id]["value"_id].valueFn = [this] { return valueFn ? valueFn() : path(); };
    }

    Size hint(const Size& avail) const {
        return {avail.w, mk::metrics::fontSize() * (compact ? 2.6f : 3.6f)};
    }
    Policy policy() const { return {Policy::Preferred, Policy::Minimum}; }

    void draw(const Rect& bounds) {
        const float fs = mk::metrics::fontSize();
        root.rounding = fs * .4f;
        root.paddingX = fs * .48f;
        root.paddingY = fs * .28f;
        auto& content = root["content"_id];
        content.spacing = fs * kFormGapEm;
        auto& caption = content["caption"_id];
        auto& title = content["source"_id]["title"_id];
        auto& open = content["open"_id];
        auto& browse = content["browse"_id];
        content["source"_id].spacing = fs * .2f;
        caption.text = title.text = label;
        if (compact) {
            const float width = mk::metrics::textSize(label.c_str()).x + fs * .25f;
            mk::setSizeOverrides(caption, {.fixedW = std::min(width, bounds.w * .4f)});
        }
        const bool can_reset = !showOpen && defaultPath && override_path && !onOpen;
        open.label = can_reset ? "默认" : openLabel;
        mk::setVisible(caption, compact);
        mk::setVisible(title, !compact);
        mk::setVisible(open, showOpen || can_reset);
        mk::setVisible(browse, showBrowse);
        mk::setStyle(open, style_ghost(pal(), fs));
        mk::setStyle(browse, style_secondary(pal(), fs));
        mk::setFixedSize(open, fs * 4.6f, fs * 1.8f);
        mk::setFixedSize(browse, fs * 4.6f, fs * 1.8f);
        mk::layout(root, bounds);
    }
};

// 上一步的结果可随时更新。手动选过路径后，由用户决定何时恢复跟随。
struct SuggestedPath : PathRow {
    std::string suggestion;

    void follow(const std::string& value) {
        if (suggestion != value) suggestion = value;
        showOpen = override_path.has_value() && !suggestion.empty();
    }

    SuggestedPath() {
        defaultPath = [this] { return suggestion; };
        onOpen = [this] { override_path.reset(); };
    }
};

struct InfoRow {
    std::string key, value;
    field_ui::Info root{field_ui::infoUI()};
    mk::ChromeSlot chromeSlot{};

    InfoRow() { field_ui::configure(root); }
    Size hint(const Size& space) const { return {space.w, mk::metrics::fontSize() * 1.95f}; }
    Policy policy() const { return {}; }
    void draw(const Rect& bounds) {
        auto& caption = root["key"_id];
        caption.text = key;
        mk::setStyle(caption, mk::WidgetStyle{.text = pal().text_dim});
        root["value"_id].text = value;
        mk::layout(root, bounds);
    }
};

template<class W>
inline void set_text_color(W& widget, const Vec4& color) {
	auto style = mk::styleOf(widget);
	style.text = color;
	mk::setStyle(widget, std::move(style));
}

// 自定义内边距的按钮按文案定宽，伸展按钮沿用父容器分配的宽度。
template<class W>
inline void apply_button_style(W&& w, const mk::WidgetStyle& style, float fs) {
	mk::setStyle(w, style);
	if (!style.padding) return;
	auto size = mk::sizeOf(w);
	size.fixedH = fs + style.padding->y * 2.0f;
	if (mk::widgetChrome(w).stretch <= 0.0f) {
		if constexpr (requires { w.label; }) {
			const float tw = mk::metrics::textSize(w.label.c_str()).x;
			size.fixedW = tw + style.padding->x * 2.0f;
		}
	}
	mk::setSizeOverrides(w, size);
}

// ============================================================================
// 设置页（mkui 控件树）
// ============================================================================

struct ModelFileRow {
    std::string name, status;
    Vec4 statusColor{0.6f, 0.6f, 0.6f, 1.0f};
    field_ui::Info root{field_ui::infoUI()};
    mk::ChromeSlot chromeSlot{};

    ModelFileRow() { field_ui::configure(root); }
    Size hint(const Size& space) const { return {space.w, mk::metrics::fontSize() * 1.15f}; }
    Policy policy() const { return {}; }
    void draw(const Rect& bounds) {
        root["key"_id].text = name;
        set_text_color(root["key"_id], pal().text_dim);
        auto& state = root["value"_id];
        state.text = status;
        set_text_color(state, statusColor);
        mk::setSizeOverrides(state, {.maxW = bounds.w * .71f});
        mk::layout(root, bounds);
    }
};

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
// 由当前页面按需生成。状态栏和侧栏不保存业务对象。
struct PageStatus {
    Color32 dot = rgba(pal().text_dim);
    bool busy = false;
    std::string text;
    float progress = -1.f;
    std::optional<std::size_t> outputs;
};

struct Monitor {
    std::string_view title;
    std::string state;
    std::array<std::pair<std::string_view, std::string>, 4> facts;
    const std::deque<LogLine>* events = nullptr;
    const Destination* next = nullptr;
};

inline float animate_progress(mk::Motion& shown, float value) {
    const auto target = std::clamp(value, 0.f, 1.f);
    if (target < shown.value || target == 1.f) shown.snap(target);
    else shown.toward(target, 8.f, mk::metrics::deltaTime());
    return shown.value;
}

Color32 mix_color(Color32 a, Color32 b, float t);

// —— 文字 ——
float text_width(std::string_view s, float size = 0.0f);
std::string fit_text(std::string_view text, float width, float size = 0.f);
void text(Canvas& dl, Vec2 pos, std::string_view s, Color32 color, float size = 0.0f);
void text_center(Canvas& dl, const Rect& r, std::string_view s, Color32 color, float size = 0.0f);
void text_right(Canvas& dl, const Rect& r, std::string_view s, Color32 color, float pad_right = 0.0f, float size = 0.0f);
void text_clipped(Canvas& dl, const Rect& r, std::string_view s, Color32 color, float size = 0.0f);

// —— 图标 ——
void icon(Canvas& dl, Icon kind, Vec2 center, float size, Color32 color);
void icon_left(Canvas& dl, Icon kind, const Rect& r, float pad, Color32 color);

// —— 容器 ——
void chip(Canvas& dl, Rect r, std::string_view text, Color32 fg, Color32 bg, float font_size = 0.0f);
float chip_width(std::string_view text, float font_size = 0.0f);
void avatar(Canvas& dl, const Rect& r, std::string_view name);
void progress_bar(Canvas& dl, const Rect& r, float t, Color32 fg, Color32 bg, bool animated = false);
void waveform(Canvas& dl, const Rect& r, const Peaks& peaks, Color32 color, float progress = -1.0f);

// —— 交互控件（内部走 mkui hitTest） ——
bool segmented(const char* id, const Rect& r, const std::vector<std::string>& items, int& index);

// 自绘行保留头像和命中区域，滚动、裁剪和行定位交给 MKUI 的 ChildRegion。
template<class Draw>
void draw_visible_rows(const Rect& view, int count, float height, Draw draw) {
    using namespace Mk::wg2;
    const float body = std::max(1.f, height - backend::Style().itemSpacing.y);
    ListClipper clipper;
    clipper.begin(count, body + backend::Style().itemSpacing.y);
    while (clipper.step()) {
        for (int row = clipper.displayStart(); row < clipper.displayEnd(); ++row) {
            draw(row, Rect{view.x, metrics::cursorScreenPos().y, view.w, height});
            backend::Dummy({1.f, body});
        }
    }
}

// —— 复合块 ——
void section_title(const Rect& r, std::string_view title, std::string_view subtitle);

// —— 空状态占位：图标 + 标题 + 说明（供页面渲染回调使用） ——
void empty_state(const Rect& r, int icon_kind, const char* title, const char* subtitle);
void key_value(Canvas& dl, const Rect& r, std::string_view key, std::string_view value, Color32 key_color, Color32 value_color);

} // namespace voc::ui

}
