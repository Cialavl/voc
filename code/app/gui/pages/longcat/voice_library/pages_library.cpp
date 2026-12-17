// 音色库页：mkui(wg2) 控件树实现。
//   - 结构（两张 Card / 标题行 / 搜索框 / 试听进度行 / 详情行）全部走 mkui 控件；
//   - 动态内容（角色 chips / 音色列表行 / 头像 / 波形 / 台词）只放在 ChildRegion.body 回调里自绘，
//     复用 components/widgets.cpp 的绘制函数；
//   - MKUI 的 ChildRegion 保留滚动位置。
import std;
import mkui;
import voc.audio.buffer.audio_clip;
import voc.gui.components;
import voc.gui.pages.longcat.voice_library.page_library;
import voc.gui.theme;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc::ui {

PageStatus LibraryPage::status() {
    const auto& p = pal();
    PageStatus s;
    s.dot = rgba(p.success);
    s.text = "音色库 " + std::to_string(catalog.library.voices.size()) + " 个音色";
    const auto* voice = catalog.voice();
    if (voice) s.text += " · 已选 " + voice->name;
    if (voice && catalog.player.playing(path_join(voice->dir, "source.wav"))) {
        s.busy = true;
        s.dot = rgba(p.accent);
        s.text = "试听中 · " + path_filename(catalog.player.source());
    }
    return s;
}

using Mk::ui::operator""_id;
namespace {

using namespace Mk::wg2;

// ============ 布局常量：搜索行 / chips 行 / 试听进度行同高，卡片内节奏一致 ============

constexpr float kVoiceRowH = 3.6f;
constexpr float kSearchRowH = 1.90f;    // em：搜索框行高
constexpr float kChipsRowH = 1.90f;     // em：角色筛选行高
constexpr float kPlayerRowH = 1.90f;    // em：试听进度行高
constexpr float kBarH = 0.64f;          // em：进度条高度（行内垂直居中）
constexpr float kInputPadY = (kSearchRowH - 1.0f) * 0.5f;   // 输入框内边距 y：行高 = 字号 + 2×padding

// ============ 数据筛选（沿用迁移前实现）============

bool contains_icase(const std::string& haystack, const std::string& needle) {
	if (needle.empty()) return true;
	auto it = std::search(haystack.begin(), haystack.end(), needle.begin(), needle.end(),
		[](char a, char b) { return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b)); });
	return it != haystack.end();
}

std::vector<std::string> characters(const VoiceLibrary& lib) {
	std::vector<std::string> out;
	for (const auto& v : lib.voices) {
		if (v.character.empty()) continue;
		if (std::find(out.begin(), out.end(), v.character) == out.end()) out.push_back(v.character);
	}
	return out;
}

std::vector<int> filtered_indices(const VoiceLibrary& library, const std::string& query, const std::string& filter) {
	std::vector<int> out;
	for (int i = 0; i < static_cast<int>(library.voices.size()); ++i) {
		const VoiceProfile& v = library.voices[static_cast<std::size_t>(i)];
		if (!filter.empty() && v.character != filter) continue;
		if (!query.empty()) {
			const bool hit = contains_icase(v.name, query) || contains_icase(v.source_text, query)
				|| contains_icase(v.from_text, query);
			if (!hit) continue;
		}
		out.push_back(i);
	}
	return out;
}

// ============ 文本格式 ============

// 播放时间标签：00:03 / 00:09（详情卡与生成记录页保持一致）
std::string format_mmss(double seconds) {
	if (!(seconds > 0.0)) seconds = 0.0;
	const int total = static_cast<int>(seconds + 0.5);
	char buf[32];
	std::snprintf(buf, sizeof(buf), "%02d:%02d", total / 60, total % 60);
	return buf;
}

// ============ 按钮 / 搜索框 / 进度条样式（每帧取主题色，换肤即时生效）============

void apply_secondary_style(auto& button, float fs) {
	apply_button_style(button, style_secondary(pal(), fs), fs);
}

void apply_primary_style(auto& button, float fs) {
	apply_button_style(button, style_primary(pal(), fs), fs);
}

// 搜索框：铺满整行、边框/圆角随主题；内边距把行高定到与 chips 行一致
void apply_search_style(auto& input, float fs) {
	const Palette& p = pal();
	WidgetStyle style;
	style.rounding = fs * 0.50f;
	style.borderSize = 1.0f;
	style.border = p.border;
	style.text = p.text;
	style.padding = Vec2(fs * 0.85f, fs * kInputPadY);
	setStyle(input, style);
	setSizeOverrides(input, {.fixedHEm = kSearchRowH});
}

// 试听进度条：胶囊、轨道用卡片内次级底色（亮/暗主题都有一点层次）
void apply_progress_style(auto& bar, float fs) {
	const Palette& p = pal();
	WidgetStyle style;
	style.rounding = fs * kBarH * 0.5f;
	style.background = p.card_alt;
	setStyle(bar, style);
}

// ============ ChildRegion 渲染回调（自绘集中在这里）============

void draw_chips(const std::vector<std::string>& chars, std::string& filter);
void draw_voice_list(voc::VoiceCatalog& app, std::span<const int> idx);
void draw_detail_empty(voc::VoiceCatalog& app);
void draw_detail_head(voc::VoiceCatalog& app);
void draw_detail_wave(voc::VoiceCatalog& app);
void draw_detail_text(voc::VoiceCatalog& app);

} // namespace

// ============ 构造：一次性搭好静态控件树 + 绑定回调 ============


void LibraryPage::init() {
	auto& a = catalog;
	const int regionFlags = mk::winflags::NoBackground | mk::winflags::NoScrollbar | mk::winflags::NoScrollWithMouse;

	// —— 外层两列：卡片样式统一走 style_card（内外边距 / 圆角 / 底色）——
	root.marginX = 0.0f;
	root.marginY = 0.0f;
	setStretch(root["libListCard"_id], 1.28f);
	setStretch(root["libDetailCard"_id], 1.0f);

	// —— 左：音色列表卡片 ——
	auto& listCard = root["libListCard"_id];

	auto& listCol = listCard["libCol"_id];

	auto& head = listCol["libHead"_id];
	head["libTitle"_id].title = "音色库";
	setStretch(head["libHeadGrow"_id], 1.0f);

	auto& rescan = head["libRescan"_id];
	rescan.onClick([&a] {
		a.rescan_library();
		a.settings.feedback.toast("音色库已重新扫描 · " + std::to_string(a.library.voices.size()) + " 个音色");
	});

	// 搜索行：去掉左侧「搜索」标签，输入框铺满卡片宽度（placeholder 自解释）
	// margin 归零 → 行内不再叠加 WindowPadding，输入框正好铺满卡片内容宽度与行高
	auto& searchRow = listCol["libSearchRow"_id];
	searchRow.marginX = 0.0f;
	searchRow.marginY = 0.0f;
	searchRow.spacing = 0.0f;
	setSizeOverrides(searchRow, {.fixedHEm = kSearchRowH});

	auto& search = listCol["libSearchRow"_id]["libSearch"_id];
	search.placeholder = "搜索音色 / 台词";
	setStretch(search, 1.0f);

	// 角色筛选 chips：角色列表是动态数据，无法编译期建模 → ChildRegion 里自绘（含命中）
	auto& chips = listCol["libChips"_id];
	chips.idname = "vocLibChips";
	chips.padding = Vec2(0.f, 0.f);
	chips.border = false;
	chips.flags = regionFlags;
	auto& choices = listCol["libList"_id];
    search.onChange = [&choices](const auto&) { choices.changed = true; };
    chips.body = [&chips, &choices](const Vec2&) {
        const auto before = chips.selected;
        draw_chips(chips.roles, chips.selected);
        if (before != chips.selected) choices.changed = true;
    };
	setSizeOverrides(chips, {.fixedHEm = kChipsRowH});

	// 音色列表：行是动态数据（头像 / 名称 / 状态 chip）→ ChildRegion 里自绘 + ListClipper 裁剪
	auto& list = listCol["libList"_id];
	list.idname = "vocLibList";
	list.padding = Vec2(0.f, 0.f);
	list.border = false;
    list.flags = mk::winflags::NoBackground;
    list.body = [&chips, &list, &a, &search](const Vec2&) {
        if (list.changed || list.revision != a.library_revision) {
            list.indices = filtered_indices(a.library, trim_copy(search.c_str()), chips.selected);
            if (list.revision == a.library_revision) mk::backend::SetScrollY(0.f);
            list.revision = a.library_revision;
            list.changed = false;
        }
        draw_voice_list(a, list.indices);
    };
	setStretch(list, 1.0f);
	setSizeOverrides(list, {.minHEm = kVoiceRowH});

	// —— 右：详情卡片 ——
	auto& detailCard = root["libDetailCard"_id];

	auto& detailCol = detailCard["libDetailCol"_id];

	// 空状态：未选中音色时占满详情区
	auto& empty = detailCol["libEmpty"_id];
	empty.idname = "vocLibEmpty";
	empty.padding = Vec2(0.0f, 0.0f);
	empty.border = false;
	empty.flags = regionFlags;
	empty.body = [&a](const Vec2&) { draw_detail_empty(a); };
	setStretch(empty, 1.0f);

	// 详情头：头像 + 名称 + 元信息（自绘）
	auto& headInfo = detailCol["libHeadInfo"_id];
	headInfo.idname = "vocLibHeadInfo";
	headInfo.padding = Vec2(0.0f, 0.0f);
	headInfo.border = false;
	headInfo.flags = regionFlags;
	headInfo.body = [&a](const Vec2&) { draw_detail_head(a); };
	setSizeOverrides(headInfo, {.fixedHEm = 3.4f});

	// 参考音波形（自绘）
	auto& wave = detailCol["libWave"_id];
	wave.idname = "vocLibWave";
	wave.padding = Vec2(0.f, 0.f);
	wave.border = false;
	wave.flags = regionFlags;
	wave.body = [&a](const Vec2&) { draw_detail_wave(a); };
	setSizeOverrides(wave, {.fixedHEm = 4.2f});

	// 试听进度行：播放中 = 左「00:03」+ ProgressBar + 右「00:09」；未播放 = 时长 / 采样率信息行
	// margin 归零 → 进度行与上方波形同宽，左右时间贴齐卡片内容区
	auto& player = detailCol["libPlayer"_id];
	player.marginX = 0.0f;
	player.marginY = 0.0f;
	setSizeOverrides(player, {.fixedHEm = kPlayerRowH});

	auto& played = player["libPlayed"_id];
	played.textColor = mk::ColorSlot::TextDisabled;
	setSizeOverrides(played, {.fixedHEm = 1.0f});

	auto& total = player["libTotal"_id];
	total.textColor = mk::ColorSlot::TextDisabled;
	setSizeOverrides(total, {.fixedHEm = 1.0f});

	auto& bar = player["libProgress"_id];
	bar.fractionFn = [&a] { return a.player.progress(); };
	setStretch(bar, 1.0f);
	setSizeOverrides(bar, {.fixedHEm = kBarH});
	// 细条（0.64em）放不下 ImGui 自带的百分比文字（上下会被裁掉）；左右已有「00:03 / 00:09」时间标签，
	// 用一个空格覆盖 overlay 把默认文字顶掉（不能传空串：mkui 把空串当 nullptr，反而画默认百分比）。
	bar.overlay = " ";

	auto& audioInfo = player["libAudioInfo"_id];
	audioInfo.textColor = mk::ColorSlot::TextDisabled;
	setSizeOverrides(audioInfo, {.fixedHEm = 1.0f});

	// 试听 / 设为当前音色
	auto& actions = detailCol["libActions"_id];
	setStretch(actions["libActionsGrow"_id], 1.0f);
	// 最小档收起台词后，波形达到上限时余量留在卡片底部。
	updateSizeOverrides(actions, [](auto& size) { size.fixedHEm = 1.6f; });

	auto& play = actions["libPlay"_id];
	play.onClick([&a] {
		const VoiceProfile* v = a.voice();
		if (!v) return;
		const std::string src = path_join(v->dir, "source.wav");
		const bool playing = a.player.playing(src);
		if (playing) {
			a.player.stop();
		} else if (!a.player.play(src, v->seconds)) {
			a.settings.feedback.toast("无法播放参考音频");
		}
	});

	auto& use = actions["libUse"_id];
	use.onClick([this, &a] {
		const VoiceProfile* v = a.voice();
		if (!v) return;
		a.select_voice(v->dir);
		onStudio();
		a.settings.feedback.toast("已设为当前音色 · " + v->name);
	});

	// 台词 / 来源（自绘，高度吃掉详情卡剩余空间）
	auto& detailText = detailCol["libText"_id];
	detailText.idname = "vocLibText";
	detailText.padding = Vec2(0.f, 0.f);
	detailText.border = false;
	detailText.flags = regionFlags;
	detailText.body = [&a](const Vec2&) { draw_detail_text(a); };
	setStretch(detailText, 1.0f);

	// 底部显示可省略的音色路径。打开目录的按钮常驻操作行。
	auto& bottom = detailCol["libBottom"_id];
	setStretch(bottom["libBottomGrow"_id], 1.0f);

	auto& dirTip = bottom["libDirTip"_id];
	dirTip["libDir"_id].valueFn = [&a] {
		const VoiceProfile* v = a.voice();
		return v ? v->dir : std::string();
	};

	auto& openDir = actions["libOpenDir"_id];
	openDir.onClick([&a] {
		const VoiceProfile* v = a.voice();
		if (!v) return;
		open_path(a.settings.log, a.settings.feedback, v->dir);
	});
	setShrinkPriority(bottom["libDirTip"_id], 1);
}

// ============ 每帧：同步状态 → 布局 ============

void LibraryPage::draw(const Rect& r) {
	voc::VoiceCatalog& a = catalog;
	const float fs = metrics::fontSize();
	// —— 逐帧同步：字号相关几何（字体缩放后跟随）；卡片内外边距统一走 style_card ——
	root.spacing = fs * 0.9f;

	auto& listCard = root["libListCard"_id];
	style_card(listCard, fs);

	auto& detailCard = root["libDetailCard"_id];
	style_card(detailCard, fs);
	const auto split = mk::responsiveSplit(r, listCard, detailCard, {
		.gap = fs * .8f, .firstFraction = .57f, .firstStackedFraction = .40f,
		.firstMinimum = {fs * 20.f, fs * 11.4f}, .secondMinimum = {fs * 18.2f, fs * 10.62f}});
	auto& listCol = listCard["libCol"_id];
	auto& head = listCol["libHead"_id];
	auto& detailCol = detailCard["libDetailCol"_id];
	auto& actions = detailCol["libActions"_id];
	head.spacing = fs * .45f;
	actions.marginX = actions.marginY = 0.f;
	actions.spacing = fs * .35f;
	detailCol["libBottom"_id].marginX = detailCol["libBottom"_id].marginY = 0.f;

	// —— 标题行：音色数量随扫描结果变化 ——
    auto& title = head["libTitle"_id];
    auto& filters = listCol["libChips"_id];
    auto& rows = listCol["libList"_id];
    if (rows.revision != a.library_revision) {
        filters.roles = characters(a.library);
        if (std::ranges::find(filters.roles, filters.selected) == filters.roles.end()) filters.selected.clear();
        const auto usable = std::ranges::count_if(a.library.voices, [](const auto& voice) { return voice.usable(); });
        rows.subtitle = std::format("{} 个音色 · 可用 {}", a.library.voices.size(), usable);
    }
    title.title = "音色库";
    title.subtitle = rows.subtitle;
	auto& rescan = head["libRescan"_id];
	apply_secondary_style(rescan, fs);
	setShrinkPriority(title, 1);
	setRequireFullText(rescan);

	apply_search_style(listCol["libSearchRow"_id]["libSearch"_id], fs);

	// —— 角色筛选行：库里有角色才显示 ——
	setVisible(listCol["libChips"_id], !filters.roles.empty());
	// 实测搜索、筛选和一行音色占用的空间。没有筛选项时不预留空行。
	const auto& listArea = a.library.voices.empty() ? r : split.first;
	LayoutCandidate listPlan;
	auto configureList = [&](bool dense) {
		listPlan.setLength(listCol.marginY, dense ? 0.f : -1.f);
		listPlan.setLength(head.marginY, dense ? 0.f : -1.f);
		listPlan.setLength(listCol.spacing, fs * (dense ? .25f : .55f));
	};
	configureList(false);
	if (listPlan.measureAtWidth(listCard, listArea.w).h > listArea.h) {
		configureList(true);
		if (listPlan.measureAtWidth(listCard, listArea.w).h > listArea.h) {
			title.title += " · " + rows.subtitle;
			title.subtitle.clear();
		}
	}
	listPlan.apply();

	// —— 右侧详情：有选中音色才显示详情区，否则显示空状态 ——
	const VoiceProfile* v = a.voice();
	const bool hasVoice = v != nullptr;
	setVisible(detailCol["libEmpty"_id], !hasVoice);
	setVisible(detailCol["libHeadInfo"_id], hasVoice);
	setVisible(detailCol["libWave"_id], hasVoice);
	setVisible(detailCol["libPlayer"_id], hasVoice);
	setVisible(detailCol["libActions"_id], hasVoice);
	setSizeOverrides(detailCol["libText"_id], {.minHEm = 4.4f});

	// 试听按钮：文案随播放状态切换；「设为当前音色」在音色不可用时禁用
	const std::string src = hasVoice ? path_join(v->dir, "source.wav") : std::string();
	const bool playing = hasVoice && a.player.playing(src);

	// —— 试听进度行：播放中显示进度条 + 左右时间；未播放显示时长 / 采样率信息行 ——
	auto& player = detailCol["libPlayer"_id];
	auto& played = player["libPlayed"_id];
	auto& total = player["libTotal"_id];
	auto& bar = player["libProgress"_id];
	auto& audioInfo = player["libAudioInfo"_id];
	setVisible(played, playing);
	setVisible(bar, playing);
	setVisible(total, playing);
	setVisible(audioInfo, !playing);
	if (hasVoice) {
		if (playing) {
			// 左右时间标签等宽，进度数字变化时进度条宽度不抖
			const float clock_w = std::max(mk::metrics::textSizeAt(fs, "88:88").x,
				mk::metrics::textSizeAt(fs, "00:00").x) + fs * 0.25f;
			setSizeOverrides(played, {.fixedW = clock_w, .fixedHEm = 1.0f});
			setSizeOverrides(total, {.fixedW = clock_w, .fixedHEm = 1.0f});
			played.text = format_mmss(static_cast<double>(a.player.progress()) * v->seconds);
			total.text = format_mmss(v->seconds);
			apply_progress_style(bar, fs);
		} else {
			char info[96];
			if (!v->has_audio) std::snprintf(info, sizeof(info), "缺少参考音频");
			else std::snprintf(info, sizeof(info), "时长 %.1f 秒 · 24 kHz 单声道", v->seconds);
			audioInfo.text = info;
		}
	}

	auto& play = detailCol["libActions"_id]["libPlay"_id];
	play.label = playing ? "停止试听" : "试听参考";
	apply_secondary_style(play, fs);

	auto& use = detailCol["libActions"_id]["libUse"_id];
	setEnabled(use, hasVoice && v->usable() && a.can_select_voice());
	apply_primary_style(use, fs);

	detailCol["libBottom"_id]["libDirTip"_id].text = hasVoice ? v->dir : std::string();
	auto& openDir = actions["libOpenDir"_id];
	apply_secondary_style(openDir, fs);
	// 目录按钮常驻，窄栏只缩短文案。路径与参考台词按高度分别收起。
	const float inset = hintOf(openDir, {}).w - metrics::textSize(openDir.label.get()).x;
	const float required = hintOf(play, {}).w + hintOf(use, {}).w + metrics::textSize("打开所在目录").x
		+ inset + 3 * actions.spacing + 2 * detailCard.paddingX;
	openDir.label = split.second.w >= required ? "打开所在目录" : "目录";
	setRequireFullText(openDir);
	setWarnOnCompression(play);
	setWarnOnCompression(use);

	if (a.library.voices.empty()) layout(listCard, r);
	else {
		fit_preview(detailCard, split.second, detailCol["libWave"_id], 1.6f, 4.2f,
			[&](LayoutCandidate& plan, PreviewDensity density) {
				const bool full = density == PreviewDensity::full;
				plan.setVisible(detailCol["libText"_id], hasVoice && density != PreviewDensity::minimal);
				plan.setVisible(detailCol["libBottom"_id], hasVoice && full);
				plan.setLength(detailCol.marginX, 0.f);
				plan.setLength(detailCol.marginY, full ? -1.f : 0.f);
				plan.setLength(detailCol.spacing, fs * (full ? .55f : .30f));
				plan.updateSizeOverrides(detailCol["libHeadInfo"_id], [full](auto& size) {
					size.fixedHEm = full ? 3.4f : 3.1f;
				});
			});
		layout(listCard, split.first);
		layout(detailCard, split.second);
	}
}

// ============ 角色筛选 chips（自绘 + 命中）============

namespace {

using namespace Mk::wg2;

void draw_chips(const std::vector<std::string>& chars, std::string& filter) {
	const Palette& p = pal();
	Canvas dl = Canvas::window();
	const float fs = metrics::fontSize();
	const Rect box = metrics::screenContentRect();

	const float chip_h = fs * 1.60f;
	const float chip_font = fs * 0.76f;
	float x = box.x;
	auto push_chip = [&](const std::string& label, int value) {
		const float w = chip_width(label, chip_font);   // chip() 的左右内边距已对称，直接取宽度
		if (x + w > box.x + box.w) return;
		const Rect chip_rect{x, box.y + (box.h - chip_h) * 0.5f, w, chip_h};
		reportLayoutPart("filter", chip_rect, {.hit = chip_rect, .measured = text_extent(chip_font, label),
			.requireFullText = true, .checkOverlap = true});
		const mk::Hit hit = mk::hitTest(value + 100, "##chip", chip_rect);
		const bool pressed = hit.pressed;
		const bool hovered = hit.hovered;

		const bool selected = value < 0 ? filter.empty() : filter == label;
		const float rounding = chip_rect.h * 0.5f;
		dl.rectFilled(tl(chip_rect), br(chip_rect), rgba(p.card_alt), rounding);
		if (selected) dl.rectFilled(tl(chip_rect), br(chip_rect), rgba(p.accent_soft), rounding);
		else if (hovered) dl.rectFilled(tl(chip_rect), br(chip_rect), rgba(p.hover, 2.2f), rounding);
		dl.rect(tl(chip_rect), br(chip_rect),
			selected ? rgba(p.accent, 0.60f) : (hovered ? rgba(p.border, 1.8f) : rgba(p.border, 1.1f)),
			rounding, 1.0f);
		text_center(dl, chip_rect, label, selected ? rgba(p.accent) : rgba(p.text_muted), chip_font);
		if (hovered) mk::setCursor(mk::Cursor::Hand);
		if (pressed) filter = selected || value < 0 ? std::string{} : label;
		x += w + fs * 0.40f;
	};

	if (std::ranges::find(chars, filter) == chars.end()) filter.clear();
	push_chip("全部", -1);
	for (int i = 0; i < std::ssize(chars) && i < 6; ++i) push_chip(chars[i], i);
}

// ============ 音色列表（自绘行 + ListClipper 裁剪）============

void draw_voice_list(voc::VoiceCatalog& app, std::span<const int> idx) {
	const Palette& p = pal();
	Canvas dl = Canvas::window();
	const float fs = metrics::fontSize();
	const Rect view = metrics::screenContentRect();

	const auto& library = app.library;
	if (idx.empty()) {
		if (library.voices.empty())
			empty_state(view, static_cast<int>(Icon::Mic), "音色库还是空的", "在「批量音色包」中导入素材，生成音色包");
		else
			empty_state(view, static_cast<int>(Icon::Mic), "没有匹配的音色", "换个关键词，或清除筛选条件");
		return;
	}

	const float row_h = fs * kVoiceRowH;
    draw_visible_rows(view, static_cast<int>(idx.size()), row_h, [&](int k, Rect row) {
        const VoiceProfile& v = library.voices[idx[k]];
		row = inset(row, 0.0f, 1.0f, 0.0f, 1.0f);

        // hitTest 会移动光标，行高由裁剪器统一推进。
        const auto origin = metrics::cursorScreenPos();
		const mk::Hit hit = mk::hitTest(k, "##voice", row);
        backend::SetCursorScreenPos(origin);
		const bool pressed = hit.pressed;
		const bool hovered = hit.hovered && mk::metrics::mouseHoveringRect(view);

		const bool selected = v.dir == app.settings.cfg.selected_voice;
		const float rounding = fs * 0.5f;
		if (selected) {
			dl.rectFilled(tl(row), br(row), rgba(p.accent_soft), rounding);
			dl.rectFilled(Vec2(row.x, row.y + fs * 0.55f), Vec2(row.x + fs * 0.18f, row.y + row.h - fs * 0.55f),
				rgba(p.accent), fs * 0.09f);
		} else if (hovered) {
			dl.rectFilled(tl(row), br(row), rgba(p.hover, 1.4f), rounding);
		}

		const Rect av{row.x + fs * 0.75f, row.y + (row.h - fs * 2.1f) * 0.5f, fs * 2.1f, fs * 2.1f};
		avatar(dl, av, v.character);

		Rect body = row;
		cut_left(body, fs * 3.45f);
		const char* state = v.usable() ? "可用" : !v.has_profile ? "缺 profile" :
			!v.profile_readable ? "音色损坏" : "缺台词";
		const float cw = chip_width(state, fs * 0.72f);
		body = inset(body, 0.0f, fs * 0.55f, cw + fs * 1.05f, fs * 0.55f);

		const Rect name{body.x, body.y, body.w, body.h * .5f};
		text_clipped(dl, name, v.name, rgba(p.text), fs * 0.95f);
		// 视口两端允许半行。完整行检查标题与状态徽章是否相交。
		const bool whole = row.y >= view.y && row.y + row.h <= view.y + view.h;
		if (whole) {
			reportLayoutPart("voiceRow", row, {.hit = row});
			reportLayoutPart("voiceName", name, {.measured = text_extent(fs * .95f, v.name), .checkOverlap = true});
		}
		char sub[160];
		if (v.scene.empty()) std::snprintf(sub, sizeof(sub), "%.1f 秒", v.seconds);
		else std::snprintf(sub, sizeof(sub), "%s · %.1f 秒", v.scene.c_str(), v.seconds);
		text_clipped(dl, Rect{body.x, body.y + body.h * 0.5f, body.w, body.h * 0.5f}, sub, rgba(p.text_dim), fs * 0.76f);

		const Rect badge{row.x + row.w - cw - fs * .55f, row.y + (row.h - fs * 1.32f) * .5f, cw, fs * 1.32f};
		if (whole) reportLayoutPart("voiceState", badge, {.measured = text_extent(fs * .72f, state),
			.requireFullText = true, .checkOverlap = true});
		chip(dl, badge, state,
			v.usable() ? rgba(p.success) : rgba(p.warning),
			v.usable() ? rgba(Vec4(p.success.x, p.success.y, p.success.z, 0.12f))
				: rgba(Vec4(p.warning.x, p.warning.y, p.warning.z, 0.12f)),
			fs * 0.72f);

		if (hovered) mk::setCursor(mk::Cursor::Hand);
		if (pressed && v.dir != app.settings.cfg.selected_voice) {
			if (!app.can_select_voice())
				app.settings.feedback.toast("当前任务结束后才能切换音色");
			else {
				app.select_voice(v.dir, true);
				app.settings.dirty_settings = true;
			}
		}
    });
}

// ============ 详情：空状态 ============

void draw_detail_empty(voc::VoiceCatalog&) {
	empty_state(metrics::screenContentRect(), static_cast<int>(Icon::Mic), "选择一个音色", "左侧列表点击任意音色查看详情");
}

// ============ 详情：头像 + 名称 + 元信息 ============

void draw_detail_head(voc::VoiceCatalog& app) {
	const Palette& p = pal();
	Canvas dl = Canvas::window();
	const float fs = metrics::fontSize();
	const VoiceProfile* v = app.voice();
	if (!v) return;

	Rect head = metrics::screenContentRect();
	const float avatar_size = fs * 3.0f;
	const Rect avatar_rect{head.x, head.y + (head.h - avatar_size) * 0.5f, avatar_size, avatar_size};
	avatar(dl, avatar_rect, v->character);
	cut_left(head, fs * 3.8f);

	text_clipped(dl, Rect{head.x, head.y + fs * 0.35f, head.w, fs * 1.35f}, v->name, rgba(p.text), fs * 1.15f);
	char meta[192];
	if (v->scene.empty())
		std::snprintf(meta, sizeof(meta), "%.1f 秒 · %s", v->seconds, v->usable() ? "可生成" : "不可用");
	else
		std::snprintf(meta, sizeof(meta), "%s · %.1f 秒 · %s", v->scene.c_str(), v->seconds,
			v->usable() ? "可生成" : "不可用");
	text_clipped(dl, Rect{head.x, head.y + fs * 1.85f, head.w, fs * 1.2f}, meta, rgba(p.text_dim), fs * 0.8f);
}

// ============ 详情：参考音波形 ============

void draw_detail_wave(voc::VoiceCatalog& app) {
	const Palette& p = pal();
	Canvas dl = Canvas::window();
	const float fs = metrics::fontSize();
	const VoiceProfile* v = app.voice();
	if (!v) return;

	const Rect box = metrics::screenContentRect();
	reportLayoutPart("waveform", box);
	dl.rectFilled(tl(box), br(box), rgba(p.card_alt), fs * 0.5f);

	const std::string src = path_join(v->dir, "source.wav");
	if (app.player.wave_path() != src) app.player.load_clip(src);   // 进入/切换音色时补齐参考音波形
	const bool playing = app.player.playing(src);
	static const Peaks kNoPeaks;
	const Peaks& peaks = (app.player.wave_path() == src) ? app.player.peaks() : kNoPeaks;
	waveform(dl, inset(box, fs * 0.6f, fs * 0.55f), peaks, rgba(p.accent, playing ? 0.95f : 0.75f),
		playing ? app.player.progress() : -1.0f);
	if (peaks.values.empty()) {
		text_center(dl, box, v->has_audio ? "无法解析参考音频" : "缺少 source.wav", rgba(p.text_dim), fs * 0.85f);
	}
}

// ============ 详情：参考台词 + 来源 ============

void draw_detail_text(voc::VoiceCatalog& app) {
	const Palette& p = pal();
	Canvas dl = Canvas::window();
	const float fs = metrics::fontSize();
	const VoiceProfile* v = app.voice();
	if (!v) return;

	Rect detail = metrics::screenContentRect();
	const Rect label_row = cut_top(detail, fs * 1.35f, fs * 0.25f);
	text(dl, Vec2(label_row.x, label_row.y + (label_row.h - fs * 0.82f) * 0.5f), "参考台词",
		rgba(p.text_muted), fs * 0.82f);

	// 台词按实际换行高度推进光标（不留大块空白，最多 6 行）
	const std::string_view source = v->source_text.empty() ? "（无 source.txt）" : std::string_view(v->source_text);
	const auto reference = metrics::wrapText(detail, source, fs * 0.88f, 6);
	dl.textWrapped(reference, rgba(p.text));
	reportLayoutPart("reference", {detail.x, detail.y, detail.w, reference.height}, {.requireUnclipped = true});
	detail.y += reference.height + fs * 0.9f;
	detail.h = std::max(0.0f, detail.h - reference.height - fs * 0.9f);

	// 来源信息：from.txt 每行一条（源 / 时间 / 情绪 / 场景）
	if (!v->from_text.empty() && detail.h > fs * 2.4f) {
		const Rect src_label = cut_top(detail, fs * 1.3f, fs * 0.15f);
		text(dl, Vec2(src_label.x, src_label.y + (src_label.h - fs * 0.78f) * 0.5f), "来源",
			rgba(p.text_muted), fs * 0.78f);
		const float line_h = fs * 1.35f;
		std::size_t start = 0;
		while (start <= v->from_text.size() && detail.h > fs * 1.2f) {
			const std::size_t nl = v->from_text.find('\n', start);
			const std::string line = v->from_text.substr(start, nl == std::string::npos ? std::string::npos : nl - start);
			start = (nl == std::string::npos) ? v->from_text.size() + 1 : nl + 1;
			if (line.empty()) continue;
			const Rect row = cut_top(detail, line_h, 0.0f);
			text_clipped(dl, row, line, rgba(p.text_dim), fs * 0.78f);
		}
	}
}

} // namespace

} // namespace voc::ui
