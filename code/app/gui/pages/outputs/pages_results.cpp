#include <windows.h>
#include <shellapi.h>

#include <cstdio>

// 生成记录页：mkui(wg2) 控件树实现。
// 迁移前实现见 out/backup/ui-pre-mkui-20261115/pages_results.cpp。
//
// 结构约定：
//   - 卡片 / 布局 / 按钮 / 信息行全部是 mkui 控件（持久化在 ResultsPage::root）；
//   - 结果行、预览头、元信息 chip、波形、试听进度行、空状态属于"自绘视觉"，放在 ChildRegion.body
//     渲染回调里，回调内部复用 ui/widgets.h 的绘制函数（与迁移前视觉一致）；
//   - 删除确认用 mkui ConfirmDialog（confirm 是页面成员，回调在构造时挂接一次）。
import std;
import mkui;
import voc.gui.desktop_state;
import voc.gui.components;
import voc.gui.pages.outputs.page_results;
import voc.gui.theme;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc::ui {
namespace {

using namespace Mk::wg2;

// ============ 布局常量（em：随字号缩放）============

constexpr float kNameRowH = 2.60f;      // 预览卡文件名行高
constexpr float kMetaRowH = 1.50f;      // 元信息 chip 行高
constexpr float kWaveRowH = 7.00f;      // 波形行高
constexpr float kPlayerRowH = 1.90f;    // 试听进度行高（与音色库页一致）
constexpr float kBarH = 0.64f;          // 进度条高度

// ============ 文本格式 ============

// 播放时间标签：00:03 / 00:09（与音色库详情卡保持一致）
std::string format_mmss(double seconds) {
	if (!(seconds > 0.0)) seconds = 0.0;
	const int total = static_cast<int>(seconds + 0.5);
	char buf[32];
	std::snprintf(buf, sizeof(buf), "%02d:%02d", total / 60, total % 60);
	return buf;
}

// ============ 按钮 / 进度条样式（与音色库页同款；每帧取主题色，换肤即时生效）============

void apply_secondary_style(auto& button, float fs) {
	const Palette& p = pal();
	const bool light = is_light_theme();
	WidgetStyle style;
	style.rounding = fs * 0.45f;
	style.borderSize = 1.0f;
	style.background = light ? Vec4(0.10f, 0.12f, 0.18f, 0.055f) : Vec4(1.0f, 1.0f, 1.0f, 0.045f);
	style.hovered = light ? Vec4(0.10f, 0.12f, 0.18f, 0.10f) : Vec4(1.0f, 1.0f, 1.0f, 0.10f);
	style.active = light ? Vec4(0.10f, 0.12f, 0.18f, 0.14f) : Vec4(1.0f, 1.0f, 1.0f, 0.14f);
	style.border = p.border;
	style.text = p.text;
	apply_button_style(button, style, fs);
}

void apply_primary_style(auto& button, float fs) {
	const Palette& p = pal();
	WidgetStyle style;
	style.rounding = fs * 0.45f;
	style.borderSize = 1.0f;
	style.background = p.accent;
	style.hovered = Vec4(std::min(1.0f, p.accent.x * 1.12f), std::min(1.0f, p.accent.y * 1.10f),
		std::min(1.0f, p.accent.z * 1.02f), 1.0f);
	style.active = Vec4(p.accent.x * 0.84f, p.accent.y * 0.84f, p.accent.z * 0.94f, 1.0f);
	style.border = Vec4(p.accent.x, p.accent.y, p.accent.z, 0.0f);
	style.text = Vec4(1.0f, 1.0f, 1.0f, 1.0f);
	apply_button_style(button, style, fs);
}

void apply_danger_style(auto& button, float fs) {
	const Palette& p = pal();
	WidgetStyle style;
	style.rounding = fs * 0.45f;
	style.borderSize = 1.0f;
	style.background = Vec4(p.danger.x, p.danger.y, p.danger.z, 0.10f);
	style.hovered = Vec4(p.danger.x, p.danger.y, p.danger.z, 0.18f);
	style.active = Vec4(p.danger.x, p.danger.y, p.danger.z, 0.26f);
	style.border = Vec4(p.danger.x, p.danger.y, p.danger.z, 0.35f);
	style.text = p.danger;
	apply_button_style(button, style, fs);
}

// 试听进度条：胶囊、轨道用卡片内次级底色（亮/暗主题都有一点层次）
void apply_progress_style(auto& bar, float fs) {
	const Palette& p = pal();
	WidgetStyle style;
	style.rounding = fs * kBarH * 0.5f;
	style.background = p.card_alt;
	styleOf(bar) = style;
}

// ============ 模块输出过滤 ============

// 输出目录按模块分开保存（out\longcat / out\gsv / out\rvc），ResultItem.module 由扫描时写入。
bool result_matches_filter(const std::string& filter, const ResultItem& item) {
	return filter.empty() || item.module == filter;
}

// 时长：WAV 扫描时已知；FLAC/MP3/M4A 在选中解码后才知道
float result_duration(const DesktopApp& app, const ResultItem& item) {
	if (item.seconds > 0.0f) return item.seconds;
	if (app.clip_path == item.path && app.clip.valid()) return app.clip.duration();
	return 0.0f;
}

// 采样率/声道信息：WAV 头或解码后的 clip
std::string result_audio_meta(const DesktopApp& app, const ResultItem& item) {
	const int rate = item.sample_rate > 0 ? item.sample_rate
		: (app.clip_path == item.path && app.clip.valid() ? app.clip.sample_rate : 0);
	const int channels = item.channels > 0 ? item.channels
		: (app.clip_path == item.path && app.clip.valid() ? app.clip.source_channels : 0);
	char buf[160];
	if (channels == 1) {
		std::snprintf(buf, sizeof(buf), "%s · %d Hz · 单声道", item.format.c_str(), rate);
	} else if (channels == 2) {
		std::snprintf(buf, sizeof(buf), "%s · %d Hz · 立体声", item.format.c_str(), rate);
	} else if (channels > 2) {
		std::snprintf(buf, sizeof(buf), "%s · %d Hz · %d 声道", item.format.c_str(), rate, channels);
	} else if (rate > 0) {
		std::snprintf(buf, sizeof(buf), "%s · %d Hz", item.format.c_str(), rate);
	} else {
		std::snprintf(buf, sizeof(buf), "%s · 采样率待解码", item.format.empty() ? "音频" : item.format.c_str());
	}
	return buf;
}

std::vector<const ResultItem*> filtered_results(const DesktopApp& app) {
	std::vector<const ResultItem*> out;
	for (const ResultItem& item : app.results) {
		if (result_matches_filter(app.results_filter, item)) out.push_back(&item);
	}
	return out;
}

const char* output_title(const std::string& filter) {
	if (filter == "longcat") return "龙猫 · 输出";
	if (filter == "gsv") return "GSV · 输出";
	if (filter == "rvc") return "RVC · 输出";
	return "生成记录";
}

const char* output_empty_hint(const std::string& filter) {
	if (filter == "longcat") return "到「龙猫 · 声音克隆」生成一次，结果会出现在这里";
	if (filter == "gsv") return "到「GSV · 语音合成」生成一次，结果会出现在这里";
	if (filter == "rvc") return "到「RVC · 变声」转换一次，结果会出现在这里";
	return "回到「声音克隆」输入台词后开始生成";
}

// ============ ChildRegion 渲染回调（自绘集中在这里）============

// 结果列表渲染回调（ChildRegion.body）：
// 行内容与迁移前一致（播放/停止图标 + 文件名 + 秒数/体积 + 时间），滚动复用
// widgets.h 的 ScrollList，滚动位置写回 app.result_scroll。
void draw_result_list(DesktopApp& app) {
	const Palette& p = pal();
	const float fs = metrics::fontSize();
	Canvas dl = Canvas::window();
	const Rect view = metrics::screenContentRect();

	const std::vector<const ResultItem*> visible = filtered_results(app);
	if (visible.empty()) {
		empty_state(view, static_cast<int>(Icon::History), "还没有生成记录", output_empty_hint(app.results_filter));
		return;
	}

	const float row_h = fs * 4.0f;
	const float total_h = row_h * static_cast<float>(visible.size());
	static ScrollList list;   // 持久化：滚动条拖拽状态跨帧保持
	list.scroll = app.result_scroll;
	const Rect content = scroll_begin("##vocResultList", view, total_h, list, dl);

	for (int i = 0; i < static_cast<int>(visible.size()); ++i) {
		const ResultItem& item = *visible[static_cast<std::size_t>(i)];
		Rect row = scroll_row(content, list, static_cast<float>(i) * row_h, row_h);
		if (!scroll_visible(view, row)) continue;
		row = inset(row, 0.0f, 1.0f, 0.0f, 1.0f);

		const mk::Hit hit = mk::hitTest(i, "##vocResultRow", row);
		const bool pressed = hit.pressed;
		const bool hovered = hit.hovered && mk::metrics::mouseHoveringRect(view);

		const bool selected = item.path == app.selected_result;
		const bool playing = app.clip_playing && app.clip_path == item.path;
		const float rounding = fs * 0.5f;
		if (selected) {
			dl.rectFilled(tl(row), br(row), rgba(p.accent_soft), rounding);
			dl.rectFilled(Vec2(row.x, row.y + fs * 0.6f),
				Vec2(row.x + fs * 0.18f, row.y + row.h - fs * 0.6f), rgba(p.accent), fs * 0.09f);
		} else if (hovered) {
			dl.rectFilled(tl(row), br(row), rgba(p.hover, 1.4f), rounding);
		}

		const Rect av{row.x + fs * 0.7f, row.y + (row.h - fs * 2.2f) * 0.5f, fs * 2.2f, fs * 2.2f};
		dl.rectFilled(tl(av), br(av), playing ? rgba(p.accent) : rgba(p.card_alt), fs * 0.5f);
		icon(dl, playing ? Icon::Stop : Icon::Play, Vec2(av.x + av.w * 0.5f, av.y + av.h * 0.5f), fs * 0.85f,
			playing ? mk::color(Vec4(1, 1, 1, 1)) : rgba(p.accent));

		Rect body = row;
		cut_left(body, fs * 3.5f);
		// 右侧留出时间戳宽度，长文件名不会压到日期上
		body = inset(body, 0.0f, fs * 0.6f, fs * 5.6f, fs * 0.6f);
		text_clipped(dl, Rect{body.x, body.y, body.w, body.h * 0.52f}, item.name, rgba(p.text), fs * 0.92f);
		char sub[192];
		const float seconds = result_duration(app, item);
		if (seconds > 0.0f) {
			std::snprintf(sub, sizeof(sub), "%s · %.1f 秒 · %s", item.format.c_str(), seconds,
				format_bytes(item.bytes).c_str());
		} else {
			std::snprintf(sub, sizeof(sub), "%s · %s · 选中后解码时长", item.format.c_str(),
				format_bytes(item.bytes).c_str());
		}
		text_clipped(dl, Rect{body.x, body.y + body.h * 0.48f, body.w, body.h * 0.52f}, sub,
			rgba(p.text_dim), fs * 0.76f);

		const std::string stamp = format_stamp(item.write_time, "%m-%d %H:%M");
		text_right(dl, row, stamp, rgba(p.text_dim), fs * 0.75f, fs * 0.75f);

		if (hovered) mk::setCursor(mk::Cursor::Hand);
		if (pressed) app.select_result(item.path);
	}
	scroll_end(dl);
	app.result_scroll = list.scroll;
}

// 预览头渲染回调：文件名（大一号，与音色库详情卡同一层级）
void draw_preview_head(DesktopApp& app) {
	const ResultItem* r = app.result();
	if (!r) return;
	const Palette& p = pal();
	const float fs = metrics::fontSize();
	Canvas dl = Canvas::window();
	const Rect box = metrics::screenContentRect();
	const float th = fs * 1.25f;
	text_clipped(dl, Rect{box.x, box.y + (box.h - th) * 0.5f, box.w, th}, r->name, rgba(p.text), fs * 1.12f);
}

// 元信息 chip 行渲染回调：时长 / 体积 / 创建时间
void draw_meta_chips(DesktopApp& app) {
	const ResultItem* r = app.result();
	if (!r) return;
	const Palette& p = pal();
	const float fs = metrics::fontSize();
	Canvas dl = Canvas::window();
	const Rect row = metrics::screenContentRect();

	char m0[32], m1[64], m2[64], m3[64];
	std::snprintf(m0, sizeof(m0), "%s", r->format.empty() ? "AUDIO" : r->format.c_str());
	const float seconds = result_duration(app, *r);
	if (seconds > 0.0f) std::snprintf(m1, sizeof(m1), "%.1f 秒", seconds);
	else std::snprintf(m1, sizeof(m1), "时长待解码");
	std::snprintf(m2, sizeof(m2), "%s", format_bytes(r->bytes).c_str());
	const std::string created = format_stamp(r->write_time, "%Y-%m-%d %H:%M");
	std::snprintf(m3, sizeof(m3), "%s", created.c_str());

	const float chip_h = fs * 1.40f;
	const float chip_font = fs * 0.74f;
	float x = row.x;
	auto push_chip = [&](const char* label, Color32 fg) {
		const float w = chip_width(label, chip_font);
		if (x + w > row.x + row.w) return;   // 卡片过窄时不再挤出右缘
		chip(dl, Rect{x, row.y + (row.h - chip_h) * 0.5f, w, chip_h}, label, fg, rgba(p.card_alt), chip_font);
		x += w + fs * 0.30f;
	};
	push_chip(m0, rgba(p.accent));
	push_chip(m1, rgba(p.text_muted));
	push_chip(m2, rgba(p.text_dim));
	push_chip(m3, rgba(p.text_dim));
}

// 波形渲染回调：app.clip_peaks（选中记录已加载时）+ 播放进度
void draw_wave(DesktopApp& app) {
	const ResultItem* r = app.result();
	if (!r) return;
	const Palette& p = pal();
	const float fs = metrics::fontSize();
	Canvas dl = Canvas::window();
	const Rect wave = metrics::screenContentRect();

	dl.rectFilled(tl(wave), br(wave), rgba(p.card_alt), fs * 0.55f);
	const bool playing = app.clip_playing && app.clip_path == r->path;
	const Peaks empty_peaks;
	waveform(dl, inset(wave, fs * 0.7f, fs * 0.7f), app.clip_path == r->path ? app.clip_peaks : empty_peaks,
		rgba(p.accent, playing ? 0.95f : 0.8f), playing ? playback_progress() : -1.0f);
}

// 预览空状态渲染回调
void draw_preview_empty(DesktopApp&) {
	empty_state(metrics::screenContentRect(), static_cast<int>(Icon::Wave), "选择一条记录", "查看波形、试听并管理生成结果");
}

} // namespace

ResultsPage::ResultsPage(DesktopApp& a) : app(&a) {
	const float fs = mk::metrics::fontSize();
	const int regionFlags = mk::WinNoBackground | mk::WinNoScrollbar | mk::WinNoScrollWithMouse;

	root.marginX = 0.0f;
	root.marginY = 0.0f;
	root.spacing = fs * 0.9f;
	mk::setStretch(root.at<mk::Id("resListCard")>(), 1.06f);
	mk::setStretch(root.at<mk::Id("resPreviewCard")>(), 1.0f);

	// —— 左：生成记录列表卡 ——
	{
		auto& card = root.at<mk::Id("resListCard")>();
		style_card(card, fs);

		auto& col = card.child;
		col.spacing = fs * 0.55f;

		auto& head = col.at<mk::Id("resListHead")>();
		head.spacing = fs * 0.35f;
		head.at<mk::Id("resListTitle")>().title = "生成记录";
		mk::setStretch(head.at<mk::Id("resListGrow")>(), 1.0f);

		auto& openDir = head.at<mk::Id("resOpenDir")>();
		openDir.label = "打开输出目录";
		openDir.onClick = [&a] {
			std::string dir = a.cfg.output_dir;
			if (!a.results_filter.empty()) dir = path_join(dir, a.results_filter);
			open_path(a, dir);
		};

		auto& refresh = head.at<mk::Id("resRefresh")>();
		refresh.label = "刷新列表";
		refresh.onClick = [&a] {
			a.rescan_results();
			a.toast("生成记录已刷新");
		};

		auto& body = col.at<mk::Id("resListBody")>();
		body.idname = "vocResultsList";
		body.border = false;
		body.padding = Vec2(0.0f, 0.0f);
		body.flags = regionFlags;
		mk::setStretch(body, 1.0f);
		body.body = [&a](const Vec2&) { draw_result_list(a); };
	}

	// —— 右：预览卡 ——
	{
		auto& card = root.at<mk::Id("resPreviewCard")>();
		style_card(card, fs);

		auto& col = card.child;
		col.spacing = fs * 0.55f;

		auto& empty = col.at<mk::Id("resPreviewEmpty")>();
		empty.idname = "vocResultEmpty";
		empty.border = false;
		empty.padding = Vec2(0.0f, 0.0f);
		empty.flags = regionFlags;
		mk::setStretch(empty, 1.0f);
		empty.body = [&a](const Vec2&) { draw_preview_empty(a); };

		auto& body = col.at<mk::Id("resPreviewBody")>();
		body.spacing = fs * 0.55f;

		// 文件名（自绘：大一号，与音色库详情卡同名号）
		auto& name = body.at<mk::Id("resName")>();
		name.idname = "vocResultName";
		name.border = false;
		name.padding = Vec2(0.0f, 0.0f);
		name.flags = regionFlags;
		mk::sizeOf(name).fixedHEm = kNameRowH;
		name.body = [&a](const Vec2&) { draw_preview_head(a); };

		auto& meta = body.at<mk::Id("resMeta")>();
		meta.idname = "vocResultMeta";
		meta.border = false;
		meta.padding = Vec2(0.0f, 0.0f);
		meta.flags = regionFlags;
		mk::sizeOf(meta).fixedHEm = kMetaRowH;
		meta.body = [&a](const Vec2&) { draw_meta_chips(a); };

		auto& wave = body.at<mk::Id("resWave")>();
		wave.idname = "vocResultWave";
		wave.border = false;
		wave.padding = Vec2(0.0f, 0.0f);
		wave.flags = regionFlags;
		mk::sizeOf(wave).fixedHEm = kWaveRowH;
		wave.body = [&a](const Vec2&) { draw_wave(a); };

		// 试听进度行：播放中 = 左「00:03」+ ProgressBar + 右「00:09」；未播放 = 时长 / 采样率信息行
		// margin 归零 → 进度行与上方波形同宽，左右时间贴齐卡片内容区
		auto& player = body.at<mk::Id("resPlayer")>();
		player.marginX = 0.0f;
		player.marginY = 0.0f;
		player.spacing = fs * 0.45f;
		mk::sizeOf(player).fixedHEm = kPlayerRowH;

		auto& played = player.at<mk::Id("resPlayed")>();
		played.textColor = mk::ColorSlot::TextDisabled;
		mk::sizeOf(played).fixedHEm = 1.0f;

		auto& total = player.at<mk::Id("resTotal")>();
		total.textColor = mk::ColorSlot::TextDisabled;
		mk::sizeOf(total).fixedHEm = 1.0f;

		auto& bar = player.at<mk::Id("resProgress")>();
		bar.fractionFn = [&a] { return playback_progress(); };
		mk::setStretch(bar, 1.0f);
		mk::sizeOf(bar).fixedHEm = kBarH;
		// 同音色库：细条放不下默认百分比文字，用空格顶掉（左右已有时间标签）
		bar.overlay = " ";

		auto& time = player.at<mk::Id("resTime")>();
		time.textColor = mk::ColorSlot::TextDisabled;
		mk::sizeOf(time).fixedHEm = 1.0f;

		auto& actions = body.at<mk::Id("resActions")>();
		actions.spacing = fs * 0.45f;

		auto& play = actions.at<mk::Id("resPlay")>();
		play.label = "播放";
		play.onClick = [this] {
			DesktopApp& a = *app;
			const ResultItem* r = a.result();
			if (!r) return;
			if (a.clip_playing && a.clip_path == r->path) {
				stop_playback();
				a.clip_playing = false;
				return;
			}
			std::string error;
			if (!a.start_result_playback(error)) a.toast(error);
		};

		auto& openFolder = actions.at<mk::Id("resOpenFolder")>();
		openFolder.label = "所在目录";
		openFolder.onClick = [&a] {
			open_path(a, a.cfg.output_dir);
		};

		auto& del = actions.at<mk::Id("resDelete")>();
		del.label = "删除";
		del.onClick = [this] {
			const ResultItem* r = app->result();
			if (!r) return;
			pending_delete = r->path;
			confirm.text = path_filename(pending_delete);
			confirm.open = true;
		};

		body.at<mk::Id("resEngine")>().key = "引擎";
		body.at<mk::Id("resEngine")>().value = "内置 · C++ / LibTorch";
		body.at<mk::Id("resRate")>().key = "采样率";
		body.at<mk::Id("resRate")>().value = "24000 Hz · 16 bit";
		body.at<mk::Id("resWhere")>().key = "保存位置";

		body.at<mk::Id("resPath")>().textColor = mk::ColorSlot::TextDisabled;

		mk::setStretch(body.at<mk::Id("resFill")>(), 1.0f);
	}

	// —— 删除确认框：mkui ConfirmDialog ——
	// 模态窗口标题 = idname；正文标题 = 提问，text = 待删除文件名（点「删除」时写入）
	confirm.idname = "删除生成结果";
	confirm.title = "确定删除这个音频文件吗？";
	confirm.okLabel = "删除";
	confirm.cancelLabel = "取消";
	confirm.onOk = [this] {
		if (pending_delete.empty()) return;
		const std::wstring w = utf8_to_wide(pending_delete);
        if (!DeleteFileW(w.c_str())) {
            app->toast("删除失败（Windows 错误 " + std::to_string(GetLastError()) + "）");
            pending_delete.clear();
            return;
        }
		if (app->clip_path == pending_delete) {
			stop_playback();
			app->clip_playing = false;
			app->clip.clear();
			app->clip_path.clear();
		}
		app->selected_result.clear();
		app->rescan_results();
		app->toast("已删除生成结果");
		pending_delete.clear();
	};
	confirm.onCancel = [this] { pending_delete.clear(); };
}

void ResultsPage::draw(const Rect& r) {
	if (!app) return;
	DesktopApp& a = *app;
	const float fs = mk::metrics::fontSize();
	const ResultItem* sel = a.result();
	const std::vector<const ResultItem*> visible = filtered_results(a);

	// —— 逐帧同步（字号 / 主题 / 选中项会变）；卡片内外边距统一走 style_card ——
	root.spacing = fs * 0.9f;

	auto& listCard = root.at<mk::Id("resListCard")>();
	style_card(listCard, fs);
	listCard.child.spacing = fs * 0.55f;
	auto& listHead = listCard.child.at<mk::Id("resListHead")>();
	listHead.spacing = fs * 0.35f;
	listHead.at<mk::Id("resListTitle")>().title = output_title(a.results_filter);
	// 副标题：文件数 + 总体积 + 格式（≤3 种时列出，避免标题行被撑开）
	std::uint64_t total_bytes = 0;
	std::set<std::string> formats;
	for (const ResultItem* item : visible) {
		total_bytes += item->bytes;
		if (!item->format.empty()) formats.insert(item->format);
	}
	std::string subtitle = std::to_string(visible.size()) + " 个文件";
	if (total_bytes > 0) subtitle += " · " + format_bytes(total_bytes);
	if (formats.size() == 1) {
		// 单一格式时补在副标题里；多格式不补（标题行宽度有限，会触发省略号截断）
		subtitle += " · ";
		bool first = true;
		for (const std::string& format : formats) {
			if (!first) subtitle += "/";
			subtitle += format;
			first = false;
		}
	}
	listHead.at<mk::Id("resListTitle")>().subtitle = subtitle;
	apply_secondary_style(listHead.at<mk::Id("resOpenDir")>(), fs);
	apply_secondary_style(listHead.at<mk::Id("resRefresh")>(), fs);

	auto& previewCard = root.at<mk::Id("resPreviewCard")>();
	style_card(previewCard, fs);
	auto& previewCol = previewCard.child;
	previewCol.spacing = fs * 0.55f;
	auto& previewBody = previewCol.at<mk::Id("resPreviewBody")>();
	previewBody.spacing = fs * 0.55f;

	// 两列宽度按 1.06 : 1.0 固定，避免长路径 / 长文件名把预览列撑宽
	const float usable = std::max(0.0f, r.w - root.spacing);
	const float listW = usable * (1.06f / 2.06f);
	mk::sizeOf(listCard).prefW = listW;
	mk::sizeOf(previewCard).prefW = usable - listW;

	// 预览显隐：有选中记录 → 预览内容；否则 → 空状态
	mk::setVisible(previewBody, sel != nullptr);
	mk::setVisible(previewCol.at<mk::Id("resPreviewEmpty")>(), sel == nullptr);

	// —— 试听进度行：播放中显示进度条 + 左右时间；未播放显示时长 / 采样率信息行 ——
	auto& player = previewBody.at<mk::Id("resPlayer")>();
	auto& played = player.at<mk::Id("resPlayed")>();
	auto& total = player.at<mk::Id("resTotal")>();
	auto& bar = player.at<mk::Id("resProgress")>();
	auto& time = player.at<mk::Id("resTime")>();
	const bool playing = sel && a.clip_playing && a.clip_path == sel->path;
	mk::setVisible(played, playing);
	mk::setVisible(bar, playing);
	mk::setVisible(total, playing);
	mk::setVisible(time, !playing);
	if (sel) {
		if (playing) {
			// 左右时间标签等宽，进度数字变化时进度条宽度不抖
			const float clock_w = std::max(mk::metrics::textSizeAt(fs, "88:88").x,
				mk::metrics::textSizeAt(fs, "00:00").x) + fs * 0.25f;
			mk::sizeOf(played).fixedW = clock_w;
			mk::sizeOf(total).fixedW = clock_w;
			const float seconds = result_duration(a, *sel);
			played.text = format_mmss(static_cast<double>(playback_progress()) * seconds);
			total.text = format_mmss(seconds);
			apply_progress_style(bar, fs);
		} else {
			char tc[192];
			const float seconds = result_duration(a, *sel);
			if (seconds > 0.0f) {
				std::snprintf(tc, sizeof(tc), "时长 %.1f 秒 · %s", seconds, result_audio_meta(a, *sel).c_str());
			} else {
				std::snprintf(tc, sizeof(tc), "时长待解码 · %s", result_audio_meta(a, *sel).c_str());
			}
			time.text = tc;
		}
	}

	// 动作按钮：主操作 / 次操作 / 危险操作，样式与音色库页一致
	auto& actions = previewBody.at<mk::Id("resActions")>();
	actions.spacing = fs * 0.45f;
	auto& play = actions.at<mk::Id("resPlay")>();
	auto& openFolder = actions.at<mk::Id("resOpenFolder")>();
	auto& del = actions.at<mk::Id("resDelete")>();
	play.label = playing ? "停止" : "播放";
	apply_primary_style(play, fs);
	apply_secondary_style(openFolder, fs);
	apply_danger_style(del, fs);

	previewBody.at<mk::Id("resWhere")>().value =
		sel ? path_filename(path_parent(sel->path)) : path_filename(a.cfg.output_dir);
	previewBody.at<mk::Id("resPath")>().text = sel ? sel->path : std::string();
	previewBody.at<mk::Id("resRate")>().value = sel ? result_audio_meta(a, *sel) : std::string("—");

	mk::layout(root, r);
	mk::layout(confirm, r);
}

} // namespace voc::ui
