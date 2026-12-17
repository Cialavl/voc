// 生成记录页：mkui(wg2) 控件树实现。
//
// 结构约定：
//   - 卡片 / 布局 / 按钮 / 信息行全部是 mkui 控件（持久化在 ResultsPage::root）；
//   - 结果行、预览头、元信息 chip、波形、试听进度行、空状态属于"自绘视觉"，放在 ChildRegion.body
//     渲染回调里，回调内部复用 components/widgets.cpp 的绘制函数；
//   - 删除确认用 mkui ConfirmDialog（confirm 是页面成员，在 configure 中登记回调）。
import std;
import mkui;
import voc.gui.components;
import voc.gui.pages.outputs.page_results;
import voc.gui.theme;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc::ui {

PageStatus ResultsPage::status() {
    const auto& p = pal();
    PageStatus s;
    s.dot = rgba(p.success);
    s.outputs = list().visible.size();
    s.text = "生成记录 " + std::to_string(list().visible.size()) + " 条";
    if (const auto* item = history.find(history.player.source()); item && shows(*item)) {
        s.busy = true;
        s.text = "试听中 · " + path_filename(item->path);
    }
    return s;
}

using Mk::ui::operator""_id;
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
	mk::setStyle(button, style_secondary(pal(), fs));
}

void apply_primary_style(auto& button, float fs) {
	mk::setStyle(button, style_primary(pal(), fs));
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
	mk::setStyle(button, style);
}

// 试听进度条：胶囊、轨道用卡片内次级底色（亮/暗主题都有一点层次）
void apply_progress_style(auto& bar, float fs) {
	const Palette& p = pal();
	WidgetStyle style;
	style.rounding = fs * kBarH * 0.5f;
	style.background = p.card_alt;
	setStyle(bar, style);
}

// 时长：WAV 扫描时已知；FLAC/MP3/M4A 在选中解码后才知道
float result_duration(const voc::OutputHistory& app, const ResultItem& item) {
	if (item.seconds > 0.0f) return item.seconds;
	if (app.player.wave_path() == item.path && app.player.clip().valid()) return app.player.clip().duration();
	return 0.0f;
}

// 采样率/声道信息：WAV 头或解码后的 clip
std::string result_audio_meta(const voc::OutputHistory& app, const ResultItem& item) {
	const int rate = item.sample_rate > 0 ? item.sample_rate
		: (app.player.wave_path() == item.path && app.player.clip().valid() ? app.player.clip().sample_rate : 0);
	const int channels = item.channels > 0 ? item.channels
		: (app.player.wave_path() == item.path && app.player.clip().valid() ? app.player.clip().source_channels : 0);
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
void draw_result_list(ResultsPage& page) {
    auto& app = page.history;
    auto& state = *page.current();
    const auto& visible = page.list().visible;
    const auto& filter = page.filter;
	const Palette& p = pal();
	const float fs = metrics::fontSize();
	Canvas dl = Canvas::window();
	const Rect view = metrics::screenContentRect();

	if (visible.empty()) {
		empty_state(view, static_cast<int>(Icon::History), "还没有生成记录", output_empty_hint(filter));
		return;
	}

	const float row_h = fs * 4.0f;
    // MKUI 在下一帧应用滚动请求，提交当帧仍读到原来的偏移。
    if (std::exchange(state.restore_scroll, false)) {
        backend::SetScrollY(state.scroll);
        requestFrame();
    } else if (backend::GetScrollMaxY() > 0.f) state.scroll = backend::GetScrollY();
    draw_visible_rows(view, static_cast<int>(visible.size()), row_h, [&](int i, Rect row) {
        const auto& item = app.results[visible[i]];
		row = inset(row, 0.0f, 1.0f, 0.0f, 1.0f);

        // hitTest 会移动光标，行高由裁剪器统一推进。
        const auto origin = metrics::cursorScreenPos();
		const mk::Hit hit = mk::hitTest(i, "##vocResultRow", row);
        backend::SetCursorScreenPos(origin);
		const bool pressed = hit.pressed;
		const bool hovered = hit.hovered && mk::metrics::mouseHoveringRect(view);

		const bool selected = item.path == state.selection;
		const bool playing = app.player.playing(item.path);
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
		if (pressed) {
			page.select(item.path);
		}
    });
}

// 预览头渲染回调：文件名（大一号，与音色库详情卡同一层级）
void draw_preview_head(ResultsPage& page) {
    const auto* r = page.selected();
	if (!r) return;
	const Palette& p = pal();
	const float fs = metrics::fontSize();
	Canvas dl = Canvas::window();
	const Rect box = metrics::screenContentRect();
	const float th = fs * 1.25f;
	const Rect name{box.x, box.y + (box.h - th) * .5f, box.w, th};
	text_clipped(dl, name, r->name, rgba(p.text), fs * 1.12f);
	reportLayoutPart("fileName", name, {.measured = text_extent(fs * 1.12f, r->name)});
}

// 元信息 chip 行渲染回调：时长 / 体积 / 创建时间
void draw_meta_chips(ResultsPage& page) {
    auto& app = page.history;
    const auto* r = page.selected();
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
	auto push_chip = [&](const char* id, const char* label, Color32 fg) {
		const float w = chip_width(label, chip_font);
		if (x + w > row.x + row.w) return;   // 卡片过窄时不再挤出右缘
		const Rect badge{x, row.y + (row.h - chip_h) * .5f, w, chip_h};
		chip(dl, badge, label, fg, rgba(p.card_alt), chip_font);
		reportLayoutPart(id, badge, {.checkOverlap = true});
		x += w + fs * 0.30f;
	};
	push_chip("format", m0, rgba(p.accent));
	push_chip("duration", m1, rgba(p.text_muted));
	push_chip("bytes", m2, rgba(p.text_dim));
	push_chip("date", m3, rgba(p.text_dim));
}

// 波形渲染回调：app.player.peaks()（选中记录已加载时）+ 播放进度
void draw_wave(ResultsPage& page) {
    auto& app = page.history;
    const auto* r = page.selected();
	if (!r) return;
	const Palette& p = pal();
	const float fs = metrics::fontSize();
	Canvas dl = Canvas::window();
	const Rect wave = metrics::screenContentRect();

	reportLayoutPart("waveform", wave);
	dl.rectFilled(tl(wave), br(wave), rgba(p.card_alt), fs * 0.55f);
	const bool playing = app.player.playing(r->path);
	const Peaks empty_peaks;
	waveform(dl, inset(wave, fs * 0.7f, fs * 0.7f), app.player.wave_path() == r->path ? app.player.peaks() : empty_peaks,
		rgba(p.accent, playing ? 0.95f : 0.8f), playing ? app.player.progress() : -1.0f);
}

// 预览空状态渲染回调
void draw_preview_empty(voc::OutputHistory&) {
	empty_state(metrics::screenContentRect(), static_cast<int>(Icon::Wave), "选择一条记录", "查看波形、试听并管理生成结果");
}

} // namespace


void ResultsPage::select(const std::string& path) {
    const auto* item = history.find(path);
    if (!item || !shows(*item)) return;
    list().lists[filter].selection = item->path;
    history.player.load_clip(item->path);
    history.settings.feedback.set_status("结果 · " + item->name);
}

void ResultsPage::sync_list(bool entering) {
	auto& a = history;
    auto& rows = list();
	auto& state = rows.lists[filter];
    const bool changed_filter = rows.listed_filter != filter;
    const bool changed = rows.revision != a.results_revision || changed_filter;
    if (changed) {
        rows.visible.clear();
        std::uint64_t total_bytes = 0;
        std::set<std::string> formats;
        for (std::size_t i = 0; i < a.results.size(); ++i) {
            const auto& item = a.results[i];
            if (!shows(item)) continue;
            rows.visible.push_back(i);
            total_bytes += item.bytes;
            if (!item.format.empty()) formats.insert(item.format);
        }
        auto subtitle = std::to_string(rows.visible.size()) + " 个文件";
        if (total_bytes) subtitle += " · " + format_bytes(total_bytes);
        if (formats.size() == 1) subtitle += " · " + *formats.begin();
        root["resListCard"_id]["resListCol"_id]["resListHead"_id]["resListTitle"_id].subtitle = std::move(subtitle);
        rows.revision = a.results_revision;
        rows.listed_filter = filter;
    }
    const bool switching = entering || changed_filter;
    if (!switching && !changed) return;
    if (switching) state.restore_scroll = true;
    root["resListCard"_id]["resListCol"_id]["resListBody"_id].idname = "vocResultsList/" + filter;
    if (rows.visible.empty()) {
        state = {};
        return;
    }
    const auto* saved = selected();
    if (!saved || !shows(*saved)) state.selection = a.results[rows.visible.front()].path;
    a.player.load_clip(state.selection);
}

void ResultsPage::init() {
	auto& a = history;
	const int regionFlags = mk::winflags::NoBackground | mk::winflags::NoScrollbar | mk::winflags::NoScrollWithMouse;

	root.marginX = 0.0f;
	root.marginY = 0.0f;
	mk::setStretch(root["resListCard"_id], 1.06f);
	mk::setStretch(root["resPreviewCard"_id], 1.0f);

	// —— 左：生成记录列表卡 ——
	{
		auto& card = root["resListCard"_id];

		auto& col = card["resListCol"_id];

		auto& head = col["resListHead"_id];
		head["resListTitle"_id].title = "生成记录";
		mk::setStretch(head["resListGrow"_id], 1.0f);

		auto& openDir = head["resOpenDir"_id];
		openDir.onClick([this, &a] {
			std::string dir = a.settings.cfg.output_dir;
			if (!filter.empty()) dir = path_join(dir, filter);
			open_path(a.settings.log, a.settings.feedback, dir);
		});

		auto& refresh = head["resRefresh"_id];
		refresh.onClick([&a] {
			a.rescan_results();
			a.settings.feedback.toast("生成记录已刷新");
		});

		auto& body = col["resListBody"_id];
		body.idname = "vocResultsList";
		body.border = false;
		body.padding = Vec2(0.0f, 0.0f);
		body.flags = mk::winflags::NoBackground;
		mk::setStretch(body, 1.0f);
		body.body = [this](const Vec2&) { draw_result_list(*this); };
	}

	// —— 右：预览卡 ——
	{
		auto& card = root["resPreviewCard"_id];

		auto& col = card["resPreviewCol"_id];

		auto& empty = col["resPreviewEmpty"_id];
		empty.idname = "vocResultEmpty";
		empty.border = false;
		empty.padding = Vec2(0.0f, 0.0f);
		empty.flags = regionFlags;
		mk::setStretch(empty, 1.0f);
		empty.body = [&a](const Vec2&) { draw_preview_empty(a); };

		auto& body = col["resPreviewBody"_id];

		// ChildRegion 已处理像素取整，绘制和诊断共用贴边的 screenContentRect。
		const Vec2 previewPadding(0.f, 0.f);
		// 文件名（自绘：大一号，与音色库详情卡同名号）
		auto& name = body["resName"_id];
		name.idname = "vocResultName";
		name.border = false;
		name.padding = previewPadding;
		name.flags = regionFlags;
		mk::setSizeOverrides(name, {.fixedHEm = kNameRowH});
		name.body = [this](const Vec2&) { draw_preview_head(*this); };

		auto& meta = body["resMeta"_id];
		meta.idname = "vocResultMeta";
		meta.border = false;
		meta.padding = previewPadding;
		meta.flags = regionFlags;
		mk::setSizeOverrides(meta, {.fixedHEm = kMetaRowH});
		meta.body = [this](const Vec2&) { draw_meta_chips(*this); };

		auto& wave = body["resWave"_id];
		wave.idname = "vocResultWave";
		wave.border = false;
		wave.padding = previewPadding;
		wave.flags = regionFlags;
		mk::setSizeOverrides(wave, {.fixedHEm = kWaveRowH});
		wave.body = [this](const Vec2&) { draw_wave(*this); };

		// 试听进度行：播放中 = 左「00:03」+ ProgressBar + 右「00:09」；未播放 = 时长 / 采样率信息行
		// margin 归零 → 进度行与上方波形同宽，左右时间贴齐卡片内容区
		auto& player = body["resPlayer"_id];
		player.marginX = 0.0f;
		player.marginY = 0.0f;
		mk::setSizeOverrides(player, {.fixedHEm = kPlayerRowH});

		auto& played = player["resPlayed"_id];
		played.textColor = mk::ColorSlot::TextDisabled;
		mk::setSizeOverrides(played, {.fixedHEm = 1.0f});

		auto& total = player["resTotal"_id];
		total.textColor = mk::ColorSlot::TextDisabled;
		mk::setSizeOverrides(total, {.fixedHEm = 1.0f});

		auto& bar = player["resProgress"_id];
		bar.fractionFn = [&a] { return a.player.progress(); };
		mk::setStretch(bar, 1.0f);
		mk::setSizeOverrides(bar, {.fixedHEm = kBarH});
		// 同音色库：细条放不下默认百分比文字，用空格顶掉（左右已有时间标签）
		bar.overlay = " ";

		auto& time = player["resTime"_id];
		time.textColor = mk::ColorSlot::TextDisabled;
		mk::setSizeOverrides(time, {.fixedHEm = 1.0f});

		auto& actions = body["resActions"_id];

		auto& play = actions["resPlay"_id];
		play.onClick([this] {
			voc::OutputHistory& a = history;
			const ResultItem* r = selected();
			if (!r || !shows(*r)) return;
			if (a.player.playing(r->path)) {
				a.player.stop();
				return;
			}
			std::string error;
			if (!a.player.play_result(*r, error)) a.settings.feedback.toast(error);
		});

		auto& openFolder = actions["resOpenFolder"_id];
		openFolder.onClick([this, &a] {
			if (const auto* item = selected(); item && shows(*item))
				open_path(a.settings.log, a.settings.feedback, path_parent(item->path));
		});

		auto& del = actions["resDelete"_id];
		del.onClick([this] {
			const ResultItem* r = selected();
			if (!r || !shows(*r)) return;
			confirm.path = r->path;
			confirm.text = path_filename(confirm.path);
			confirm.open = true;
		});

		field_ui::caption(body["resEngine"_id], "引擎");
		body["resEngine"_id]["value"_id].text = "内置 · C++ / LibTorch";
		field_ui::caption(body["resRate"_id], "采样率");
		body["resRate"_id]["value"_id].text = "24000 Hz · 16 bit";
		field_ui::caption(body["resWhere"_id], "保存位置");

		body["resPath"_id].textColor = mk::ColorSlot::TextDisabled;

		mk::setStretch(body["resFill"_id], 1.0f);
	}

	// —— 删除确认框：mkui ConfirmDialog ——
	// 模态窗口标题 = idname；正文标题 = 提问，text = 待删除文件名（点「删除」时写入）
	confirm.idname = "删除生成结果";
	confirm.title = "确定删除这个音频文件吗？";
	confirm.okLabel = "删除";
	confirm.cancelLabel = "取消";
	confirm.onOk = [this] {
		if (confirm.path.empty()) return;
        history.remove(std::exchange(confirm.path, {}));
	};
	confirm.onCancel = [this] { confirm.path.clear(); };
}

void ResultsPage::draw(const Rect& r) {
	voc::OutputHistory& a = history;
	// PageBook 的侧栏点击可在导航同步之前绘制新页面。
	sync_list(false);
	const float fs = mk::metrics::fontSize();
	const ResultItem* sel = selected();
	if (sel && !shows(*sel)) sel = nullptr;
	// —— 逐帧同步（字号 / 主题 / 选中项会变）；卡片内外边距统一走 style_card ——
	root.spacing = fs * 0.9f;

	auto& listCard = root["resListCard"_id];
	style_card(listCard, fs);
	listCard["resListCol"_id].spacing = fs * 0.55f;
	auto& listHead = listCard["resListCol"_id]["resListHead"_id];
	listHead.spacing = fs * 0.35f;
	listHead["resListTitle"_id].title = output_title(filter);
	apply_secondary_style(listHead["resOpenDir"_id], fs);
	apply_secondary_style(listHead["resRefresh"_id], fs);
	mk::setShrinkPriority(listHead["resListTitle"_id], 1);
	mk::setRequireFullText(listHead["resOpenDir"_id]);
	mk::setRequireFullText(listHead["resRefresh"_id]);

	auto& previewCard = root["resPreviewCard"_id];
	style_card(previewCard, fs);
	auto& previewCol = previewCard["resPreviewCol"_id];
	previewCol.spacing = fs * 0.55f;
	auto& previewBody = previewCol["resPreviewBody"_id];
	// 两栏的宽度预算与详情高度分别决策。紧凑模式先缩波形，保留操作行。
	const float header = mk::hintOf(listHead["resOpenDir"_id], {}).w
		+ mk::hintOf(listHead["resRefresh"_id], {}).w + fs * 8.f;
	const auto split = mk::responsiveSplit(r, listCard, previewCard, {
		.gap = fs * .8f, .firstFraction = .56f, .firstStackedFraction = .48f,
		.firstMinimum = {std::max(header, fs * 21.2f), fs * 6.f},
		.secondMinimum = {fs * 17.f, fs * 11.62f}});
	mk::setVisible(previewBody, sel != nullptr);
	mk::setVisible(previewCol["resPreviewEmpty"_id], sel == nullptr);

	// —— 试听进度行：播放中显示进度条 + 左右时间；未播放显示时长 / 采样率信息行 ——
	auto& player = previewBody["resPlayer"_id];
	auto& played = player["resPlayed"_id];
	auto& total = player["resTotal"_id];
	auto& bar = player["resProgress"_id];
	auto& time = player["resTime"_id];
	const bool playing = sel && a.player.playing(sel->path);
	mk::setVisible(played, playing);
	mk::setVisible(bar, playing);
	mk::setVisible(total, playing);
	mk::setVisible(time, !playing);
	if (sel) {
		if (playing) {
			// 左右时间标签等宽，进度数字变化时进度条宽度不抖
			const float clock_w = std::max(mk::metrics::textSizeAt(fs, "88:88").x,
				mk::metrics::textSizeAt(fs, "00:00").x) + fs * 0.25f;
			mk::setSizeOverrides(played, {.fixedW = clock_w, .fixedHEm = 1.0f});
			mk::setSizeOverrides(total, {.fixedW = clock_w, .fixedHEm = 1.0f});
			const float seconds = result_duration(a, *sel);
			played.text = format_mmss(static_cast<double>(a.player.progress()) * seconds);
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
	auto& actions = previewBody["resActions"_id];
	actions.spacing = fs * 0.45f;
	auto& play = actions["resPlay"_id];
	auto& openFolder = actions["resOpenFolder"_id];
	auto& del = actions["resDelete"_id];
	play.label = playing ? "停止" : "播放";
	apply_primary_style(play, fs);
	apply_secondary_style(openFolder, fs);
	apply_danger_style(del, fs);
	mk::setWarnOnCompression(play);
	mk::setWarnOnCompression(openFolder);
	mk::setWarnOnCompression(del);

	previewBody["resWhere"_id]["value"_id].text =
		sel ? path_filename(path_parent(sel->path)) : path_filename(a.settings.cfg.output_dir);
	previewBody["resPath"_id].text = sel ? sel->path : std::string();
	previewBody["resRate"_id]["value"_id].text = sel ? result_audio_meta(a, *sel) : std::string("—");

	if (list().visible.empty()) mk::layout(listCard, r);
	else {
		if (sel) {
			fit_preview(previewCard, split.second, previewBody["resWave"_id], 1.5f, kWaveRowH,
				[&](mk::LayoutCandidate& plan, PreviewDensity density) {
					const bool full = density == PreviewDensity::full;
					const bool info = density != PreviewDensity::minimal;
					plan.setVisible(previewBody["resEngine"_id], info);
					plan.setVisible(previewBody["resRate"_id], info);
					plan.setVisible(previewBody["resWhere"_id], info);
					// 紧凑档由填充项接收余量，避免三条信息行一起拉高。最小档不增加行间距。
					plan.setVisible(previewBody["resFill"_id], info);
					plan.setVisible(previewBody["resPath"_id], full);
					plan.setLength(previewBody.spacing, fs * (full ? .55f : .25f));
					const auto margins = [&](auto& box) {
						plan.setLength(box.marginX, full ? -1.f : 0.f);
						plan.setLength(box.marginY, full ? -1.f : 0.f);
					};
					margins(previewCol);
					margins(previewBody);
					margins(actions);
					plan.updateSizeOverrides(actions, [full](auto& size) { size.fixedHEm = full ? -1.f : 1.6f; });
				});
		}
		mk::layout(listCard, split.first);
		mk::layout(previewCard, split.second);
	}
	mk::layout(confirm, r);
}

} // namespace voc::ui
