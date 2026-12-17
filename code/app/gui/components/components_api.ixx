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
	mk::Property<std::string, Mk::Dirty::Measure> title, subtitle;
	void bindProperties(auto link) { link(title, subtitle); }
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

inline auto pathUI(auto id, auto... actions) {
    return card(id).margin(0).child(
        row("content"_id).margin(0).children(
            label("caption"_id, ""),
            column("source"_id).margin(0).children(
                label("title"_id, ""), ellipsisLabel("value"_id)),
            std::move(actions)..., button("open"_id, "打开"), button("browse"_id, "浏览")));
}

template<bool Reset>
auto inputUI() {
    if constexpr (Reset) return pathUI("path"_id, button("reset"_id, "默认"));
    else return pathUI("path"_id);
}

inline auto infoUI(auto id) {
    return row(id).margin(0).children(ellipsisLabel("key"_id), label("value"_id, ""));
}

void caption(auto& row, std::string_view title, float height = 1.95f) {
    auto& key = row["key"_id];
    key.text = std::string(title);
    mk::setStretch(key, 1.f);
    mk::setSizeOverrides(key, {.fixedHEm = height});
}

auto& value(auto& row) { return row["content"_id]["source"_id]["value"_id]; }
auto& open(auto& row) { return row["content"_id]["open"_id]; }
auto& browse(auto& row) { return row["content"_id]["browse"_id]; }
auto& reset(auto& row) { return row["content"_id]["reset"_id]; }
auto& title(auto& row) { return row["content"_id]["source"_id]["title"_id].text; }

void compact(auto& row, bool single_line) {
    auto& content = row["content"_id];
    mk::setVisible(content["caption"_id], single_line);
    mk::setVisible(content["source"_id]["title"_id], !single_line);
    mk::setSizeOverrides(row, {.fixedHEm = single_line ? 2.6f : 3.6f});
}

// 配置项直接使用 Card 和子控件。标题只存在标题控件中，紧凑布局按需读取。
void configure(auto& row, std::string label, bool single_line = false) {
    auto& content = row["content"_id];
    auto& source = content["source"_id];
    auto& caption = content["caption"_id];
    row.border = false;
    row.background = mk::ColorSlot::WindowBg;
    row.paddingX = 6.f;
    row.paddingY = 3.f;
    source.spacing = 2.f;
    auto& heading = source["title"_id];
    heading.text = std::move(label);
    heading.textColor = caption.textColor = mk::ColorSlot::TextDisabled;
    caption.textFn = [&heading] { return heading.text.get(); };
    mk::setSizeOverrides(caption, {.maxWEm = 13.f});
    mk::setStretch(source, 1.f);
    const auto size = mk::SizeOverrides{.fixedWEm = 4.6f, .fixedHEm = 1.8f};
    mk::setSizeOverrides(open(row), size);
    mk::setSizeOverrides(browse(row), size);
    compact(row, single_line);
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

// 仅在需要附加任务或局部选择时使用。布局、命中和事件都由原生子树处理。
template<bool Reset = false>
struct PathField {
    decltype(Mk::ui::part(field_ui::inputUI<Reset>())) root{field_ui::inputUI<Reset>()};
    mk::ChromeSlot chromeSlot{};
    decltype(auto) operator[](auto key) & { return root[key]; }

    PathField() { field_ui::configure(root, {}); }
};

struct LocalPath : PathField<true> {
    std::optional<std::string> override_path;
    std::function<std::string()> defaultPath;

    std::string path() const {
        if (override_path) return *override_path;
        return defaultPath ? defaultPath() : std::string{};
    }

    LocalPath() {
        field_ui::value(root).valueFn = [this] { return path(); };
        auto& reset = field_ui::reset(root);
        mk::setSizeOverrides(reset, {.fixedWEm = 4.6f, .fixedHEm = 1.8f});
        mk::setVisibleFn(reset, [this] { return defaultPath && override_path.has_value(); });
        reset.onClick([this] { override_path.reset(); });
    }

    void allow_clear(std::string label = "清空") {
        auto& reset = field_ui::reset(root);
        reset.label = std::move(label);
        mk::setVisibleFn(reset, [this] { return override_path.has_value(); });
    }

    void folder(DialogService& files, AppLog& log, AppFeedback& feedback,
                std::string title, bool allow_open = true) {
        field_ui::title(root) = std::move(title);
        auto& open = field_ui::open(root);
        mk::setVisible(open, allow_open);
        if (allow_open) open.onClick([this, &log, &feedback] {
            const auto directory = path();
            if (!directory.empty()) open_path(log, feedback, directory);
        });
        field_ui::browse(root).onClick([this, &files] {
            files.pick_folder([this](const std::string& picked) {
                if (!picked.empty()) override_path = picked;
            }, field_ui::title(root).c_str());
        });
    }

    void file(DialogService& files, std::string title, std::string pattern) {
        field_ui::title(root) = std::move(title);
        mk::setVisible(field_ui::open(root), false);
        field_ui::browse(root).onClick([this, &files, pattern = std::move(pattern)] {
            const auto& label = field_ui::title(root).get();
            files.pick_file([this](const std::string& picked) {
                if (!picked.empty()) override_path = picked;
            }, label.c_str(), {{label, pattern}, {"所有文件", "*.*"}});
        });
    }
};

template<class W>
inline void set_text_color(W& widget, const Vec4& color) {
	auto style = mk::styleOf(widget);
	style.text = color;
	mk::setStyle(widget, std::move(style));
}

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

// —— 容器 ——
void chip(Canvas& dl, Rect r, std::string_view text, Color32 fg, Color32 bg, float font_size = 0.0f);
float chip_width(std::string_view text, float font_size = 0.0f);
void avatar(Canvas& dl, const Rect& r, std::string_view name);
void waveform(Canvas& dl, const Rect& r, const Peaks& peaks, Color32 color, float progress = -1.0f);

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

// —— 空状态占位：图标 + 标题 + 说明（供页面渲染回调使用） ——
void empty_state(const Rect& r, int icon_kind, const char* title, const char* subtitle);

} // namespace voc::ui

}
