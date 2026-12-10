#pragma once
// 自绘组件库（mkui Canvas 版）：卡片 / 按钮 / 图标 / 徽章 / 波形 / 进度条 / 分段控件 / 滚动列表。
// 绘制全部经 Mk::wg2::Canvas（mkui 的画布封装），颜色来自 ui/theme.cpp 的语义色板。
// 应用层不再直接调用 ImGui。
#include "lib/audio/buffer/audio_clip.h"

#include <imgui_mk/ui/wg2/wg2.h>
#include <imgui_mk/ui/wg2/canvas.h>

#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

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
