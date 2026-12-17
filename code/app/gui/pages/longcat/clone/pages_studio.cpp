// 台词编辑器处理文件导入和字数统计，合成任务只读取提交时的配置。
import std;
import mkui;
import voc.gui.components;
import voc.gui.pages.longcat.clone.page_studio;
import voc.gui.platform;
import voc.gui.theme;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc::ui {

PageStatus StudioPage::status() {
    const auto& p = pal();
    PageStatus s;
    const float previous = progress.value;
    animate_progress(progress, synthesis.run.progress);
    invalidate_progress(synthesis.engine.progress, previous);
    if (synthesis.run.active()) {
        s.busy = true;
        s.dot = rgba(p.accent);
        s.progress = std::clamp(progress.value, 0.0f, 1.0f);
        s.text = "生成中";
        if (synthesis.run.chunks > 0) s.text += " · 第 " + std::to_string(synthesis.run.chunk) + " / " + std::to_string(synthesis.run.chunks) + " 段";
    } else if (synthesis.engine.loading()) {
        s.busy = true;
        s.dot = rgba(p.accent);
        s.progress = std::clamp(synthesis.engine.progress, 0.0f, 1.0f);
        s.text = "加载模型 · " + synthesis.engine.stage_text;
    } else if (synthesis.engine.failed()) {
        s.dot = rgba(p.danger);
        s.text = "模型加载失败";
        if (!synthesis.engine.error.empty()) s.text += " · " + synthesis.engine.error.substr(0, synthesis.engine.error.find('\n'));
    } else if (synthesis.engine.ready()) {
        s.dot = rgba(p.success);
        s.text = "模型就绪 · 填好台词后开始生成";
    } else {
        s.dot = rgba(p.warning);
        s.text = synthesis.settings.models.longcat.issues.empty() ? "待加载 · Ctrl + L 加载模型" : "龙猫模型不可用 · 请检查模型与设备设置";
    }
    return s;
}

using Mk::ui::operator""_id;

using namespace Mk::wg2;   // 本 TU 内直接用 mkui 短名（Id / metrics / setStretch / ...）

namespace {

const char* kSampleScript =
	"那天在钟塔下听见的风声，至今还留在耳边。\n"
	"如果时间真的可以倒流，我想我们会选择再次相遇吧。";

// Combo 需要稳定生命周期的字符串表（AppConfig::encoder_label 返回静态字面量）
const char* const kEncoderItems[2] = {
	AppConfig::encoder_label(0),
	AppConfig::encoder_label(1),
};

// ============================ 回调（自绘） ============================

void preview_voice(voc::LongCat& app) {
    const auto* v = app.voices.voice();
    if (!v) return app.settings.feedback.toast("请先选择音色");
    auto& player = app.history.player;
    const auto src = path_join(v->dir, "source.wav");
    if (player.playing(src)) player.stop();
    else if (player.play(src, v->seconds)) app.settings.feedback.toast("试听 · " + v->name);
    else app.settings.feedback.toast("无法播放参考音频");
}

void click_recent(voc::LongCat& app, const ResultItem& item) {
    auto& output = app.history;
    if (output.player.playing(item.path)) return output.player.stop();
    std::string error;
    if (!output.player.play_result(item, error)) app.settings.feedback.toast(std::move(error));
}

void play_last(voc::LongCat& app) {
    auto& player = app.history.player;
    if (player.playing(app.run.out_path)) return player.stop();
    if (!app.run.out_path.empty()) player.play(app.run.out_path);
}

void open_output_dir(voc::LongCat& app) {
	open_path(app.settings.log, app.settings.feedback, path_join(app.settings.cfg.output_dir, "longcat"));
}

// 当前音色信息区：头像 + 名称 + chips + 参考台词/音频（自绘，ChildRegion.body 内调用）
void draw_voice_body(voc::LongCat& app) {
	const Palette& p = pal();
	Canvas dl = Canvas::window();
	const float fs = metrics::fontSize();
	const Vec2 cp = metrics::cursorScreenPos();
	const Vec2 avail = metrics::availRegion();

	const VoiceProfile* v = app.voices.voice();
	const float avatar_size = fs * 2.7f;
	avatar(dl, Rect{cp.x, cp.y, avatar_size, avatar_size}, v ? v->character : "?");

	const float text_x = cp.x + avatar_size + fs * .72f;
	const float text_w = std::max(fs * 2.0f, avail.x - avatar_size - fs * 0.9f);

	float y = cp.y + fs * 0.12f;
	if (v) {
		text(dl, Vec2(text_x, y + fs * 0.15f), "LongCat 3.5B · 参考音频", rgba(p.text), fs * 1.02f);
	} else {
		text(dl, Vec2(text_x, y + fs * 0.18f), "尚未选择音色", rgba(p.text_muted), fs * 1.05f);
	}
	y += fs * 1.5f;

	if (v) {
		float x = text_x;
		auto one_chip = [&](const char* id, const std::string& label, Color32 fg, Color32 bg) {
			if (label.empty()) return;
			const float font = fs * .72f;
			const auto shown = fit_text(label, text_x + text_w - x - font * 1.1f, font);
			if (shown.empty()) return;
			const float w = chip_width(shown, font);
			const Rect badge{x, y + fs * 0.1f, w, fs * 1.35f};
			chip(dl, badge, shown, fg, bg, font);
			reportLayoutPart(id, badge, {.measured = text_extent(font, label), .checkOverlap = true});
			x += w + fs * 0.35f;
		};
		one_chip("character", v->character, rgba(p.accent), rgba(p.accent_soft));
		one_chip("scene", v->scene, rgba(p.text_muted), rgba(Vec4(1.0f, 1.0f, 1.0f, 0.055f)));
		char dur[32];
		std::snprintf(dur, sizeof(dur), "%.1fs", v->seconds);
		one_chip("duration", dur, rgba(p.text_dim), rgba(Vec4(1.0f, 1.0f, 1.0f, 0.04f)));
		y += fs * 1.85f;

		const Rect source_row{text_x, y, text_w, fs * 1.35f};
		auto source = v->source_text.empty() ? "参考音频：" + path_join(v->dir, "source.wav")
		                                           : "参考台词 · " + v->source_text;
		std::replace(source.begin(), source.end(), '\n', ' ');
		text_clipped(dl, source_row, source, rgba(p.text_dim), fs * .82f);
		reportLayoutPart("source", source_row, {.measured = text_extent(fs * .82f, source),
			.requireUnclipped = true, .checkOverlap = true});
	}
}

// 最近生成列表：前 3 条自绘行，点击播放并选中（自绘，ChildRegion.body 内调用）
void draw_recent_body(voc::LongCat& app) {
	if (app.history.results.empty()) return;
	const Palette& p = pal();
	Canvas dl = Canvas::window();
	const float fs = metrics::fontSize();
	const Vec2 cp = metrics::cursorScreenPos();
	const Vec2 avail = metrics::availRegion();

    const float gap = fs * .3f;
    const int capacity = std::clamp(static_cast<int>((avail.y + gap) / (fs * 1.9f + gap)), 1, 3);
    std::array<const ResultItem*, 3> recent{};
    int rows = 0;
    for (const auto& item : app.history.results) {
        if (item.module != "longcat") continue;
        recent[rows++] = &item;
        if (rows == capacity) break;
    }
    if (!rows || avail.y < fs) return;
    const float row_h = std::min(fs * 3.f, (avail.y - gap * (rows - 1)) / rows);
    for (int i = 0; i < rows; ++i) {
        const ResultItem& r = *recent[i];
		Rect row{cp.x, cp.y + static_cast<float>(i) * (row_h + gap), avail.x, row_h};

		const Hit hit = hitTest(i, "##recent", row);
		const bool pressed = hit.pressed;
		const bool hovered = hit.hovered;

		if (hovered) dl.rectFilled(tl(row), br(row), rgba(p.hover, 1.4f), fs * 0.45f);

		const Rect play_r{row.x + fs * 0.25f, row.y + (row.h - fs * 2.2f) * 0.5f, fs * 2.2f, fs * 2.2f};
		icon(dl, Icon::Play, Vec2(play_r.x + play_r.w * 0.5f, play_r.y + play_r.h * 0.5f), fs * 0.95f,
			rgba(p.accent));

		Rect text_area = row;
		cut_left(text_area, fs * 3.2f);
		const Rect name_r = cut_top(text_area, row.h * 0.55f, 0.0f);
		text_clipped(dl, name_r, r.name, rgba(p.text), fs * 0.9f);

		char meta[160];
		if (r.seconds > 0.0f) {
			std::snprintf(meta, sizeof(meta), "%s · %.1f 秒 · %s", r.format.c_str(), r.seconds,
				format_bytes(r.bytes).c_str());
		} else {
			std::snprintf(meta, sizeof(meta), "%s · %s", r.format.c_str(), format_bytes(r.bytes).c_str());
		}
		text_clipped(dl, text_area, meta, rgba(p.text_dim), fs * 0.76f);

		if (hovered) setCursor(Cursor::Hand);
		if (pressed) click_recent(app, r);
	}
}

// 运行状态徽标：右上角 chip（自绘，ChildRegion.body 内调用）
void draw_state_chip(voc::LongCat& app) {
	const Palette& p = pal();
	Canvas dl = Canvas::window();
	const float fs = metrics::fontSize();
	const Vec2 cp = metrics::cursorScreenPos();
	const Vec2 avail = metrics::availRegion();

	const bool active = app.run.active();
	const bool loading = app.engine.loading();
	std::string text = "待命";
	Color32 fg = rgba(p.text_dim);
	if (active) {
		text = phase_title(app.run.phase);
		fg = rgba(p.accent);
	} else if (loading) {
		text = "加载中";
		fg = rgba(p.accent);
	} else if (app.run.phase == Phase::Done) {
		text = "已完成";
		fg = rgba(p.success);
	} else if (app.run.phase == Phase::Failed) {
		text = "失败";
		fg = rgba(p.danger);
	} else if (app.run.phase == Phase::Cancelled) {
		text = "已取消";
		fg = rgba(p.warning);
	} else if (app.engine.failed()) {
		text = "模型失败";
		fg = rgba(p.danger);
	}

	const float region_w = avail.x > 1.0f ? avail.x : chip_width(text, fs * 0.72f) + fs * 0.4f;
	const float region_h = avail.y > 1.0f ? avail.y : fs * 1.4f;
	const float h = std::min(fs * 1.4f, region_h);
	const float need = chip_width(text, fs * 0.72f) + fs * 0.4f;
	const float w = std::min(region_w, need);
	const float x = cp.x + std::max(0.0f, region_w - w);
	const float y = cp.y + std::max(0.0f, (region_h - h) * 0.5f);
	chip(dl, Rect{x, y, w, h}, text, fg, rgba(Vec4(1.0f, 1.0f, 1.0f, 0.05f)), fs * 0.72f);
}

// 模型状态行：状态点 + 标题（第一行）+ 模型包摘要（第二行）（自绘，ChildRegion.body 内调用）
void draw_model_info(voc::LongCat& app, const ModelStatus& scan) {
	const Palette& p = pal();
	Canvas dl = Canvas::window();
	const float fs = metrics::fontSize();
	const Vec2 cp = metrics::cursorScreenPos();
	const float avail_w = metrics::availRegion().x;

	const bool loading = app.engine.loading();
	const bool ready = app.engine.ready();
	const bool failed = app.engine.failed();
	const bool current = ready && app.engine_loaded_current();

	// 状态点颜色 / 标题：加载中 → 就绪 → 加载失败 → 已加载但配置变了 → 缺目录 / 缺文件 → 未加载
	Color32 dot = rgba(p.text_dim);
	Color32 title_color = rgba(p.text_muted);
	std::string title = "模型未加载";
	if (loading) {
		dot = rgba(p.accent);
		title = "正在加载模型";
		title_color = rgba(p.text);
	} else if (failed) {
		dot = rgba(p.danger);
		title = "模型加载失败";
		title_color = rgba(p.danger);
	} else if (current) {
		dot = rgba(p.success);
		title = "模型已就绪";
		title_color = rgba(p.text);
	} else if (ready) {
		dot = rgba(p.warning);
		title = "模型需重新加载";
		title_color = rgba(p.warning);
	} else if (scan.dir.empty()) {
        title = "正在扫描模型目录…";
        dot = rgba(p.accent);
    } else if (!scan.dir_exists) {
		dot = rgba(p.warning);
		title = "模型目录不存在";
		title_color = rgba(p.warning);
	} else if (!scan.ready) {
		dot = rgba(p.warning);
		title = (scan.package.empty() || !scan.package_ok) ? "模型包不可用" : "模型文件不完整";
		title_color = rgba(p.warning);
	}

	// 摘要：优先用扫描到的 dit 包名（尺寸不符时才补 LT/TL）；扫描不到时退回 voc::LongCat::model_summary()
	std::string summary;
	if (!scan.package.empty()) {
		summary = scan.package;
		if (!scan.package_ok && scan.lt > 0 && scan.tl > 0) {
			char buf[48];
			std::snprintf(buf, sizeof(buf), " · LT=%d TL=%d", scan.lt, scan.tl);
			summary += buf;
		}
	} else {
		summary = app.model_summary();
	}

	const float text_x = cp.x + fs * 0.72f;
	const float text_w = std::max(fs * 2.0f, avail_w - fs * 0.78f);
	dl.circleFilled(Vec2{cp.x + fs * 0.28f, cp.y + fs * 0.52f}, fs * 0.19f, dot, 12);
	text_clipped(dl, Rect{text_x, cp.y + fs * 0.02f, text_w, fs * 1.05f}, title, title_color, fs * 0.82f);
	text_clipped(dl, Rect{text_x, cp.y + fs * 1.05f, text_w, fs * 0.95f}, summary, rgba(p.text_dim), fs * 0.72f);
}

// 阶段条索引（与旧实现一致）
int stage_index(Phase ph) {
	switch (ph) {
	case Phase::Idle: return 0;
	case Phase::Starting:
	case Phase::Loading:
	case Phase::LoadingDit: return 0;
	case Phase::Encoding: return 1;
	case Phase::Sampling: return 2;
	case Phase::Decoding: return 3;
	case Phase::Saving: return 4;
	case Phase::Done: return 5;
	default: return 0;
	}
}

// 阶段指示条（自绘，ChildRegion.body 内调用）
void draw_stage_stepper(Canvas& dl, const Rect& r, int stage, bool running, float fs) {
	const Palette& p = pal();
	const char* labels[] = {"加载", "编码", "采样", "解码", "保存"};
	constexpr int n = 5;
	const float seg_w = r.w / static_cast<float>(n);
	const float cy = r.y + fs * 0.72f;
	dl.line(Vec2(r.x + seg_w * 0.5f, cy), Vec2(r.x + r.w - seg_w * 0.5f, cy),
		rgba(p.border, 1.5f), 1.1f);
	for (int i = 0; i < n; ++i) {
		const Vec2 c(r.x + seg_w * (static_cast<float>(i) + 0.5f), cy);
		const bool done = stage > i;
		const bool current = stage == i && running;
		if (done) {
			dl.circleFilled(c, fs * 0.20f, rgba(p.accent), 14);
		} else if (current) {
			dl.circleFilled(c, fs * 0.20f, rgba(p.accent), 14);
			const float pulse = 0.5f + 0.5f * std::sin(static_cast<float>(metrics::time()) * 6.0f);
			dl.circle(c, fs * 0.30f + pulse * fs * 0.14f, rgba(p.accent, 0.45f), 16, 1.2f);
		} else {
			dl.circle(c, fs * 0.20f, rgba(p.text_dim, 0.8f), 14, 1.4f);
		}
		text_center(dl, Rect{c.x - seg_w * 0.5f, cy + fs * 0.30f, seg_w, fs * 1.0f}, labels[i],
			current ? rgba(p.text) : (done ? rgba(p.text_muted) : rgba(p.text_dim)), fs * 0.72f);
	}
}

void draw_stage_body(voc::LongCat& app) {
	const float fs = metrics::fontSize();
	const Vec2 cp = metrics::cursorScreenPos();
	const Vec2 avail = metrics::availRegion();
	if (avail.x <= fs * 2.0f || avail.y < fs * 2.0f) return;
	const bool active = app.run.active();
	const bool loading = app.engine.loading();
	const int stage = active ? stage_index(app.run.phase) : 0;
	Canvas dl = Canvas::window();
	draw_stage_stepper(dl, Rect{cp.x, cp.y + fs * 0.1f, avail.x, std::min(avail.y, fs * 2.1f)},
		stage, active || loading, fs);
}

// 台词编辑器占位提示：编辑器为空且未聚焦时，在编辑器矩形内画一行灰字。
void draw_script_placeholder(const Vec2& origin) {
	const Palette& p = pal();
	const float fs = metrics::fontSize();
	// 与输入框内文本对齐：左右内边距 = 主题 FramePadding.x（0.38×字号），
	// 上下内边距由 frameHeight 反推（frameHeight = 字号 + 2×FramePadding.y）
	const float pad_x = fs * 0.38f;
	const float pad_y = (metrics::frameHeight() - fs) * 0.5f;
	Canvas dl = Canvas::window();
	text(dl, Vec2{origin.x + pad_x, origin.y + pad_y}, "在这里写下要朗读的台词……", rgba(p.text_dim), fs);
}

} // namespace

void studio_ui::VoicePicker::refresh(const LongCat& a) {
    const auto* v = a.voices.voice();
	if (revision != a.voices.library_revision || last_voice != a.settings.cfg.selected_voice) {
		revision = a.voices.library_revision;
		last_voice = a.settings.cfg.selected_voice;
		if (v && v->usable()) {
			std::erase(recent, v->dir);
			recent.insert(recent.begin(), v->dir);
			if (recent.size() > 5) recent.resize(5);
		}
		std::vector<std::string> names;
		paths.clear();
		index = -1;
		const auto add = [&](const VoiceProfile& entry, bool is_recent) {
			const bool current = entry.dir == a.settings.cfg.selected_voice;
			if (current) index = static_cast<int>(paths.size());
			paths.push_back(entry.dir);
			names.push_back((is_recent && !current ? "最近 · " : "") + entry.name + "##" + entry.dir);
		};
		for (const auto& path : recent)
			if (const auto* entry = a.voices.library.find(path); entry && entry->usable()) add(*entry, true);
		for (const auto& entry : a.voices.library.voices)
			if (entry.usable() && std::ranges::find(recent, entry.dir) == recent.end()) add(entry, false);
		items = std::move(names);
		query = std::array<char, 128>{};
	}
}

void studio_ui::ScriptEditor::open(const std::string& path, const std::string& original) {
    if (path.empty()) return;
    reader.submit([path, original](std::stop_token) {
        if (!path_exists(path) || is_directory(path)) throw std::runtime_error("无法打开台词文件");
        return Import{path_filename(path), original, read_text_file(path)};
    });
}

void studio_ui::ScriptEditor::receive(WorkspaceSettings& settings) {
    if (auto update = reader.poll()) {
        if (auto& file = update->first; file && settings.cfg.script == file->original) {
            settings.cfg.script = std::move(file->text);
            settings.dirty_settings = true;
            settings.feedback.toast("已载入台词：" + file->filename);
        } else if (update->second) settings.feedback.toast("读取台词文件失败");
        else settings.feedback.toast("台词已被编辑，保留当前内容");
    }
}

void StudioPage::init() {
	auto& a = synthesis;

	auto flat = [](auto& box) {
		box.marginX = 0.0f;
		box.marginY = 0.0f;
	};

	// —— 工作区与运行区——
	root.marginX = 0.0f;
	root.marginY = 0.0f;
	setStretch(root["studioLeft"_id], 1.f);

	// ================= 左列：当前音色 / 台词 / 最近生成 =================
	auto& left = root["studioLeft"_id];
	flat(left);

	// —— 台词脚本卡 ——
	auto& scriptCard = left["scriptCard"_id];
	setShrinkPriority(scriptCard, 1);
	setStretch(scriptCard, 1.0f);

	auto& scriptCol = scriptCard["scriptCol"_id];
	flat(scriptCol);

	auto& scriptHead = scriptCol["scriptHead"_id];
	flat(scriptHead);
	auto& scriptTitle = scriptHead["scriptTitle"_id];
	scriptTitle.title = "台词脚本";
	setSizeOverrides(scriptHead, {.fixedHEm = 1.8f});
	setStretch(scriptHead["scriptHeadGrow"_id], 1.0f);

	auto& openTxt = scriptHead["openTxt"_id];
	openTxt.onClick([this] {
		dialogs.pick_text_file([this](const std::string& path) { open_script(path); });
	});
	auto set_script = [&a](std::string_view value) {
		if (a.settings.cfg.script == value) return;
		a.settings.cfg.script = value;
		a.settings.dirty_settings = true;
	};
	scriptHead["sampleText"_id].onClick([set_script] { set_script(kSampleScript); });

	auto& editor = scriptCol["scriptEditInput"_id];
	editor.allowTab = true;
	editor.onChange = [&editor, set_script](auto value) { editor.summary.clear(); set_script(value); };
	setStretch(editor, 1.f);
	setStretch(scriptCol["fullScript"_id], 1.f);

	auto& scriptFoot = scriptCol["scriptFoot"_id];
	flat(scriptFoot);

	setStretch(scriptFoot["scriptFootGrow"_id], 1.0f);

	scriptFoot["copyScript"_id].onClick([&a] {
		setClipboard(a.settings.cfg.script);
		a.settings.feedback.toast("已复制全部台词");
	});
	auto& clear = scriptFoot["clearText"_id];
	clear.onClick([set_script] { set_script(""); });

	scriptFoot["pasteText"_id].onClick([&a, set_script] {
		const std::string clip = metrics::clipboard();
		if (clip.empty()) {
			a.settings.feedback.toast("剪贴板为空");
			return;
		}
		set_script(clip);
		a.settings.feedback.toast("已粘贴剪贴板文本");
	});

	// —— 当前音色卡 ——
	auto& voiceCard = left["voiceCard"_id];

	auto& voiceCol = voiceCard["voiceCol"_id];
	flat(voiceCol);

	auto& voiceHead = voiceCol["voiceHead"_id];
	flat(voiceHead);
	auto& picker = voiceHead["voicePicker"_id];
	picker.name = "##studioVoice";
	picker.selected = &picker.index;
    picker.onChange = [&a, &picker](int index) {
        const auto& path = picker.paths.at(index);
        if (!a.can_select_voice() || a.settings.cfg.selected_voice == path) return;
        a.voices.select_voice(path, true);
        a.settings.dirty_settings = true;
    };
	picker.placeholder = "搜索音色或角色";
	setStretch(picker, 1.0f);
	voiceHead["refreshVoices"_id].onClick([&a] { a.voices.rescan_library(); a.settings.feedback.toast("正在刷新音色库"); });

	voiceHead["previewVoice"_id].onClick([&a] { preview_voice(a); });

	auto& gotoLibrary = voiceHead["gotoLibrary"_id];
	gotoLibrary.onClick([this] { onLibrary(); });

	auto& voiceBody = voiceCol["voiceBody"_id];
	voiceBody.idname = "vocVoiceBody";
	voiceBody.border = false;
	voiceBody.padding = Vec2(0.0f, 0.0f);
	voiceBody.flags = mk::winflags::NoBackground | mk::winflags::NoScrollbar | mk::winflags::NoScrollWithMouse;
	voiceBody.body = [&a](const Vec2&) { draw_voice_body(a); };

	// —— 最近生成卡 ——
	auto& recentCard = left["recentCard"_id];

	auto& recentCol = recentCard["recentCol"_id];
	flat(recentCol);

	auto& recentHead = recentCol["recentHead"_id];
	flat(recentHead);
	recentHead["recentTitle"_id].title = "最近生成";
	setSizeOverrides(recentHead, {.fixedHEm = 1.7f});
	setStretch(recentHead["recentHeadGrow"_id], 1.0f);

	auto& allResults = recentHead["allResults"_id];
	allResults.label = "全部记录 →";
	allResults.onClick = [this] { onResults(); };

	auto& recentBody = recentCol["recentBody"_id];
	recentBody.idname = "vocRecentBody";
	recentBody.border = false;
	recentBody.padding = Vec2(0.0f, 0.0f);
	recentBody.flags = mk::winflags::NoBackground | mk::winflags::NoScrollbar | mk::winflags::NoScrollWithMouse;
	setStretch(recentBody, 1.0f);
	recentBody.body = [&a](const Vec2&) { draw_recent_body(a); };

	// ================= 右列：参数 / 输出 / 运行 =================
	auto& right = root["studioRight"_id];
	flat(right);

    auto& controls = right["studioControls"_id];
    controls["synthesisTab"_id].title = "合成参数";
    controls["outputTab"_id].title = "文件输出";
    setStretch(controls, 1.0f);
	// —— 生成参数卡 ——
	auto& paramsCard = right["studioControls"_id]["synthesisTab"_id]["parameterScroll"_id]["paramsCard"_id];

	auto& paramsCol = paramsCard["paramsCol"_id];
	flat(paramsCol);
	paramsCol["paramsTitle"_id].title = "生成参数";

	// 组间留白：固定高 Spacer（em 单位，字号缩放后自动跟随，不用每帧改）
	setSizeOverrides(paramsCol["paramsGapA"_id], {.fixedHEm = 0.22f});
	setSizeOverrides(paramsCol["paramsGapB"_id], {.fixedHEm = 0.22f});
	setSizeOverrides(paramsCol["paramsGapC"_id], {.fixedHEm = 0.22f});

	// 数值控件直接绑 cfg 字段（拖动即写入），format 决定显示串；
	// onChange 只在值实际变化时触发，用来标记配置待保存（取代每帧快照比较）。
	// 标签行：左标签（灰）+ 右数值（随 cfg 变化）
	auto& stepsHead = paramsCol["stepsHead"_id];
	stepsHead["stepsLabel"_id].textColor = mk::ColorSlot::TextDisabled;
	stepsHead["stepsValue"_id].textFn = [&a] { return std::to_string(a.settings.cfg.steps); };

	auto& steps = paramsCol["steps"_id];
	steps.name = "";
	steps.hideValue = true;
	steps.value = &a.settings.cfg.steps;
	steps.mn = 16;
	steps.mx = 48;
	steps.format = "%d";
	steps.onChange = [&a](const std::int32_t&) { a.settings.dirty_settings = true; };

	auto& guideHead = paramsCol["guideHead"_id];
	guideHead["guideLabel"_id].textColor = mk::ColorSlot::TextDisabled;
	guideHead["guideValue"_id].textFn = [&a] {
		char buf[16];
		std::snprintf(buf, sizeof(buf), "%.1f", static_cast<double>(a.settings.cfg.guidance));
		return std::string(buf);
	};

	auto& guidance = paramsCol["guidance"_id];
	guidance.name = "";
	guidance.hideValue = true;
	guidance.value = &a.settings.cfg.guidance;
	guidance.mn = 1.0f;
	guidance.mx = 8.0f;
	guidance.format = "%.1f";
	guidance.onChange = [&a](const float&) { a.settings.dirty_settings = true; };

	auto& methodHead = paramsCol["methodHead"_id];
	methodHead["methodLabel"_id].textColor = mk::ColorSlot::TextDisabled;
	methodHead["methodValue"_id].textFn = [&a] { return a.settings.cfg.method == 0 ? std::string("APG") : std::string("CFG"); };

	auto& methodRow = paramsCol["methodRow"_id];
	flat(methodRow);

	auto& methodApg = methodRow["methodApg"_id];
	methodApg.onClick([&a] {
		a.settings.cfg.method = 0;
		a.settings.dirty_settings = true;
	});
	setStretch(methodApg, 1.0f);

	auto& methodCfg = methodRow["methodCfg"_id];
	methodCfg.onClick([&a] {
		a.settings.cfg.method = 1;
		a.settings.dirty_settings = true;
	});
	setStretch(methodCfg, 1.0f);

	auto& encoderHead = paramsCol["encoderHead"_id];
	encoderHead["encoderLabel"_id].textColor = mk::ColorSlot::TextDisabled;
	encoderHead["encoderValue"_id].textFn = [&a] { return std::string(AppConfig::encoder_label(a.settings.cfg.encoder)); };

	auto& encoder = paramsCol["encoder"_id];
	encoder.name = "";
	encoder.current = &a.settings.cfg.encoder;
    encoder.onChange = [&a](int) {
        a.settings.dirty_settings = true;
        a.invalidate_engine("VAE 编码器已修改");
    };
	encoder.items = kEncoderItems;
	encoder.count = 2;
	setStretch(paramsCol["paramsFill"_id], 1.0f);

	// —— 输出文件卡 ——
	auto& outputCard = right["studioControls"_id]["outputTab"_id]["outputScroll"_id]["outputCard"_id];

	auto& outputCol = outputCard["outputCol"_id];
	flat(outputCol);
	outputCol["outputTitle"_id].title = "输出文件";

	// name 留空 = 无可见标签；frameWidthFor 对空标签不扣宽，输入框铺满卡片。
	auto& outName = outputCol["outName"_id];
	outName.name = "";

	auto& outPath = outputCol["outPath"_id];
	// 生成结果按模块写入 longcat 子目录（与输出页扫描路径一致）
	outPath.valueFn = [&a] { return path_join(a.settings.cfg.output_dir, "longcat"); };
	setStretch(outputCol["outputFill"_id], 1.0f);

	// —— 运行卡 ——
	auto& runCard = right["runCard"_id];

	auto& runCol = runCard["runCol"_id];
	flat(runCol);

	auto& runHead = runCol["runHead"_id];
	flat(runHead);
	runHead["runTitle"_id].title = "运行";
	setStretch(runHead["runHeadGrow"_id], 1.0f);

	auto& stateChip = runHead["runStateChip"_id];
	stateChip.idname = "vocRunStateChip";
	stateChip.border = false;
	stateChip.padding = Vec2(0.0f, 0.0f);
	stateChip.flags = mk::winflags::NoBackground | mk::winflags::NoScrollbar | mk::winflags::NoScrollWithMouse;
	setSizeOverrides(stateChip, {.fixedWEm = 5.4f});
	stateChip.body = [&a](const Vec2&) { draw_state_chip(a); };

	// 模型行：自绘状态点 + 两行摘要（draw_model_info），右侧「加载 / 重新加载」+ 就绪时「卸载」
	auto& modelRow = runCol["modelRow"_id];
	flat(modelRow);

	auto& modelInfo = modelRow["modelInfo"_id];
	modelInfo.idname = "vocModelInfo";
	modelInfo.border = false;
	modelInfo.padding = Vec2(0.0f, 0.0f);
	modelInfo.flags = mk::winflags::NoBackground | mk::winflags::NoScrollbar | mk::winflags::NoScrollWithMouse;
	setStretch(modelInfo, 1.0f);
	modelInfo.body = [this](const Vec2&) { draw_model_info(synthesis, synthesis.settings.models.longcat); };

	auto& modelLoad = modelRow["modelLoad"_id];
	setSizeOverrides(modelLoad, {.fixedWEm = 5.8f, .fixedHEm = 1.32f});   // 在 2em 高的模型行里垂直居中（按钮自然高 = 1.32em）
	modelLoad.onClick([this, &a] {
		if (a.engine.loading()) {
			a.cancel_run();
		} else if (a.engine.ready()) {
			a.reload_engine();
		} else if (!a.engine.failed() && !a.settings.models.longcat.issues.empty() && onModelSettings) {
			onModelSettings();
		} else {
			a.load_engine();
		}
	});

	// 卸载：仅引擎就绪且空闲时显示（逐帧 setVisible(a.can_unload())）
	auto& modelUnload = modelRow["modelUnload"_id];
	setSizeOverrides(modelUnload, {.fixedHEm = 1.32f});
	modelUnload.onClick([&a] { a.unload_engine(); });

	// 加载进度行：阶段文案（左）+ 百分比（右）；进度条 overlay 同步显示百分比
	auto& loadRow = runCol["loadRow"_id];
	flat(loadRow);
	setStretch(loadRow["loadGrow"_id], 1.0f);

	auto& loadBar = runCol["loadBar"_id];
	// 1.1em（> 1em）：ImGui 的 ProgressBar 自带百分比文字，条高 < 1em 会被上下裁掉
	setSizeOverrides(loadBar, {.fixedHEm = 1.1f});

	// 缺文件提示（TextWrapped）：model_status().issues 第一条；失败原因（TextWrapped）：engine.error
	runCol["modelIssue"_id].text = "";
	runCol["modelError"_id].text = "";

	auto& actionRow = runCol["runActionRow"_id];
	flat(actionRow);

	auto& startRun = actionRow["startRun"_id];
	startRun.onClick([this] {
		if (synthesis.can_run()) generate();
	});
	setStretch(startRun, 1.0f);

	auto& cancelRun = actionRow["cancelRun"_id];
	cancelRun.onClick([&a] { a.cancel_run(); });
	setStretch(cancelRun, 1.0f);

	auto& doneRow = runCol["doneRow"_id];
	flat(doneRow);

	auto& playLast = doneRow["playLast"_id];
	playLast.onClick([&a] { play_last(a); });
	setStretch(playLast, 1.0f);

	auto& openFolder = doneRow["openFolder"_id];
	openFolder.onClick([&a] { open_output_dir(a); });
	setStretch(openFolder, 1.0f);

	auto& phaseRow = runCol["runPhaseRow"_id];
	flat(phaseRow);
	setStretch(phaseRow["phaseGrow"_id], 1.0f);

	auto& runBar = runCol["runBar"_id];
	// 同上：1.1em 保证百分比文字完整
	setSizeOverrides(runBar, {.fixedHEm = 1.1f});

	runCol["failMsg"_id].text = "";

	auto& stageBody = runCol["stageBody"_id];
	stageBody.idname = "vocStageBody";
	stageBody.border = false;
	stageBody.padding = Vec2(0.0f, 0.0f);
	stageBody.flags = mk::winflags::NoBackground | mk::winflags::NoScrollbar | mk::winflags::NoScrollWithMouse;
	setStretch(stageBody, 1.0f);
	stageBody.body = [&a](const Vec2&) { draw_stage_body(a); };
}

// ============================ 绘制（逐帧同步 + 布局） ============================

void StudioPage::draw(const Rect& r) {
	voc::LongCat& a = synthesis;
	const float fs = metrics::fontSize();
	const Palette& p = pal();

	// —— 模型目录扫描缓存：磁盘 stat 较重，这里只在必要时刷新（不是每帧）——
	const ModelStatus& scan = a.settings.models.longcat;

	auto flat = [](auto& box) {
		box.marginX = 0.0f;
		box.marginY = 0.0f;
	};

	// —— 逐帧几何（字号缩放后全部跟随）——
	root.spacing = fs * .72f;
	auto& left = root["studioLeft"_id];
	left.spacing = fs * .72f;
	auto& right = root["studioRight"_id];
	right.spacing = fs * .72f;

	auto& scriptCard = left["scriptCard"_id];
	auto& voiceCard = left["voiceCard"_id];
	auto& recentCard = left["recentCard"_id];
	auto& paramsCard = right["studioControls"_id]["synthesisTab"_id]["parameterScroll"_id]["paramsCard"_id];
	auto& outputCard = right["studioControls"_id]["outputTab"_id]["outputScroll"_id]["outputCard"_id];
	auto& runCard = right["runCard"_id];

	// —— 六张卡片统一样式（pages.h 的 style_card：内外边距 / 圆角 / 底色一致）——
	style_card(scriptCard, fs);
	style_card(voiceCard, fs);
	style_card(recentCard, fs);
	style_card(paramsCard, fs);
	style_card(outputCard, fs);
	style_card(runCard, fs);

	auto& scriptCol = scriptCard["scriptCol"_id];
	auto& voiceCol = voiceCard["voiceCol"_id];
	auto& recentCol = recentCard["recentCol"_id];
	auto& paramsCol = paramsCard["paramsCol"_id];
	auto& outputCol = outputCard["outputCol"_id];
	auto& runCol = runCard["runCol"_id];

	scriptCol.spacing = fs * 0.5f;
	voiceCol.spacing = fs * 0.35f;
	recentCol.spacing = fs * 0.35f;
	paramsCol.spacing = fs * 0.28f;   // 标签行与控件收紧，组间留白由 paramsGap* 固定高 Spacer 给
	outputCol.spacing = fs * 0.32f;
	runCol.spacing = fs * 0.32f;

	auto& scriptHead = scriptCol["scriptHead"_id];
	scriptHead.spacing = fs * 0.4f;
	auto& scriptFoot = scriptCol["scriptFoot"_id];
	scriptFoot.spacing = fs * 0.35f;
	auto& voiceHead = voiceCol["voiceHead"_id];
	voiceHead.spacing = fs * 0.35f;
	auto& recentHead = recentCol["recentHead"_id];
	recentHead.spacing = fs * 0.4f;
	auto& methodRow = paramsCol["methodRow"_id];
	methodRow.spacing = fs * 0.4f;
	auto& runHead = runCol["runHead"_id];
	runHead.spacing = fs * 0.4f;
	auto& modelRow = runCol["modelRow"_id];
	modelRow.spacing = fs * 0.4f;
	auto& loadRow = runCol["loadRow"_id];
	loadRow.spacing = fs * 0.35f;
	auto& actionRow = runCol["runActionRow"_id];
	actionRow.spacing = fs * 0.4f;
	auto& doneRow = runCol["doneRow"_id];
	doneRow.spacing = fs * 0.4f;
	auto& phaseRow = runCol["runPhaseRow"_id];

    auto& controls = right["studioControls"_id];
    const bool compact = r.w < fs * 49.f;
    const float run_width = compact ? r.w : std::clamp(r.w * .40f, fs * 23.f, fs * 29.f);
    setSizeOverrides(right, {.fixedW = run_width});
    const float view_bar = compact ? fs * 2.7f : 0.f;
    const float body_em = (r.h - view_bar) / fs;
    // 头像、场景标签和参考台词共需 4.82em。卡片还要计入标题、间距和两侧内边距。
    setSizeOverrides(voiceCol["voiceBody"_id], {.fixedHEm = a.voices.voice() ? 4.85f : 2.7f});
    setSizeOverrides(voiceHead, {.fixedHEm = 1.9f});
    setSizeOverrides(scriptFoot, {.fixedHEm = 1.5f});
    setWarnOnCompression(scriptFoot["pasteText"_id]);
    setWarnOnCompression(scriptFoot["clearText"_id]);
    const float run_height = std::clamp((r.h - view_bar) * .42f, fs * 10.6f, fs * 14.f);
    setSizeOverrides(runCard, {.fixedH = run_height});
    controls.barHeight = fs * 2.2f;
    const auto scroll_height = std::max(fs * 3.f, r.h - view_bar - right.spacing - run_height - controls.barHeight - fs * .5f);
    auto fit = [&](auto& scroll) {
        scroll.height = scroll_height;
        scroll.border = false;
        scroll.padding = {0, 0};
    };
    fit(controls["synthesisTab"_id]["parameterScroll"_id]);
    fit(controls["outputTab"_id]["outputScroll"_id]);
    setSizeOverrides(paramsCard, {.fixedH = std::max(scroll_height, fs * 17.f)});
    setSizeOverrides(outputCard, {.fixedH = std::max(scroll_height, fs * 6.5f)});
    setVisible(paramsCol["paramsTitle"_id], false);
    setVisible(outputCol["outputTitle"_id], false);
	// 自绘区尺寸跟随字号
	auto& stateChip = runHead["runStateChip"_id];
	stateChip.height = fs * 1.7f;
	auto& modelInfo = modelRow["modelInfo"_id];
	modelInfo.height = fs * 2.0f;

	// 多行输入框容量固定。超出的台词由滚动区显示全文，保留原文供复制、合成和保存。
	auto& editor = scriptCol["scriptEditInput"_id];
	auto& script_preview = scriptCol["fullScript"_id];
	const auto& script = a.settings.cfg.script;
	const bool long_script = script.size() >= studio_ui::script_capacity;
	setVisible(editor, !long_script);
	setVisible(script_preview, long_script);
	script_preview.height = 4.f * fs;
	setVisible(scriptFoot["copyScript"_id], long_script);
	if (long_script) {
		auto& content = script_preview["scriptContent"_id].text;
		if (content.get() != script) content = script;
	} else if (script != editor.c_str()) {
		editor.setText(script);
        editor.summary.clear();
	}

    const int length = a.settings.models.longcat.lt;
    if (!long_script && (editor.summary.empty() || editor.model_length != length)) {
        const auto body = a.text_trimmed();
        editor.summary = std::format("{} 字 · 预计 {:.1f} 秒 · 约 {} 段", utf8_count(body),
                                     a.estimate_seconds(body), a.estimate_chunks(body));
        editor.model_length = length;
    }
    auto& scriptMeta = scriptFoot["scriptMeta"_id];
    scriptMeta.text = long_script ? "全文预览 · 只读" : editor.summary;
	set_text_color(scriptMeta, p.text_dim);

	setStyle(scriptHead["openTxt"_id], style_ghost(p, fs));
	setStyle(scriptHead["sampleText"_id], style_ghost(p, fs));
	setStyle(scriptFoot["copyScript"_id], style_ghost(p, fs));
	setStyle(scriptFoot["clearText"_id], style_ghost(p, fs));
	setStyle(scriptFoot["pasteText"_id], style_ghost(p, fs));

	// —— 当前音色 ——
	set_text_color(voiceHead["voiceHeadLabel"_id], p.text_muted);
	const VoiceProfile* v = a.voices.voice();
	const std::string voice_src = v ? path_join(v->dir, "source.wav") : std::string();
	const bool voice_playing = a.history.player.playing(voice_src);
	auto& preview = voiceHead["previewVoice"_id];
	preview.label = voice_playing ? "停止" : "试听";
	apply_button_style(preview, voice_playing ? style_toggle(p, fs, true) : style_ghost(p, fs), fs);
	auto& picker = voiceHead["voicePicker"_id];
	const bool can_switch = a.can_select_voice();
	picker.refresh(a);
	picker.placeholder = picker.items.empty() ? "暂无可用音色" : "搜索音色或角色";
	setEnabled(picker, can_switch && !picker.items.empty());
	setEnabled(preview, v && v->has_audio);
	setEnabled(voiceHead["refreshVoices"_id], can_switch);
	setEnabled(voiceHead["gotoLibrary"_id], can_switch);
	setVisible(voiceHead["refreshVoices"_id], (compact ? r.w : r.w * 0.55f) > fs * 23.0f);
	apply_button_style(voiceHead["refreshVoices"_id], style_secondary(p, fs), fs);
	apply_button_style(voiceHead["gotoLibrary"_id], style_secondary(p, fs), fs);

	// —— 最近生成 ——
	auto& recentBody = recentCol["recentBody"_id];
	auto& recentEmpty = recentCol["recentEmpty"_id];
	const bool has_results = std::ranges::any_of(a.history.results, [](const auto& r) { return r.module == "longcat"; });
	setVisible(recentBody, has_results);
	setVisible(recentEmpty, !has_results);
	set_text_color(recentEmpty, p.text_dim);

	// —— 生成参数 ——
	auto& methodApg = methodRow["methodApg"_id];
	auto& methodCfg = methodRow["methodCfg"_id];
	apply_button_style(methodApg, style_toggle(p, fs, a.settings.cfg.method == 0), fs);
	apply_button_style(methodCfg, style_toggle(p, fs, a.settings.cfg.method == 1), fs);
	setEnabled(paramsCol["encoder"_id], can_switch);

	auto& outName = outputCol["outName"_id];
	outName.sync(a);
	set_text_color(outputCol["outPath"_id], p.text_dim);

	// —— 运行：状态 / 模型 / 进度 / 按钮 / 提示（条件显隐全部在这里按帧设置）——
	const bool active = a.run.active();
	const bool loading = a.engine.loading();
	const bool engine_ready = a.engine.ready();
	const bool engine_failed = a.engine.failed();
	const bool done = !active && a.run.phase == Phase::Done;
	const bool run_failed = !active && a.run.phase == Phase::Failed;
	const bool idle = !active && !loading && !done && !run_failed;
	const bool model_current = engine_ready && a.engine_loaded_current();
	// 缺文件提示：未加载且未失败时展示（用扫描结果的 issues 第一条，加载中/已加载不提示）
	const std::string model_issue =
		(!loading && !engine_ready && !engine_failed && !scan.issues.empty()) ? scan.issues.front() : std::string();

	auto& modelLoad = modelRow["modelLoad"_id];
	if (loading) {
		modelLoad.label = "取消";
		apply_button_style(modelLoad, style_secondary(p, fs), fs);
	} else if (engine_ready) {
		modelLoad.label = "重新加载";
		apply_button_style(modelLoad, style_ghost(p, fs), fs);
	} else {
		modelLoad.label = model_issue.empty() ? "加载模型" : "模型设置";
		apply_button_style(modelLoad, style_secondary(p, fs), fs);
	}
	setEnabled(modelLoad, a.can_load() || loading || (!active && !model_issue.empty() && onModelSettings));

	// 卸载：引擎已加载且空闲时出现（ghost 按钮，不与主操作抢视觉）
	auto& modelUnload = modelRow["modelUnload"_id];
	setVisible(modelUnload, a.can_unload());
	apply_button_style(modelUnload, style_ghost(p, fs), fs);

	// 加载进度：阶段文案（左）+ 百分比（右）+ ProgressBar（overlay 同步百分比）
	auto& loadStage = loadRow["loadStage"_id];
	auto& loadPct = loadRow["loadPct"_id];
	auto& loadBar = runCol["loadBar"_id];
	setVisible(loadRow, loading);
	setVisible(loadBar, loading);
	if (loading) {
		char pct[16];
		std::snprintf(pct, sizeof(pct), "%d%%", static_cast<int>(a.engine.progress * 100.0f));
		loadStage.text = a.engine.stage_text;
		loadPct.text = pct;
		loadBar.overlay = pct;
		set_text_color(loadStage, p.text);
		set_text_color(loadPct, p.accent);
	}

	// 模型状态副文案：加载中（进度行）/ 失败（错误框）/ 缺文件（提示框）已有时不重复
	auto& modelSub = runCol["modelSub"_id];
	const bool show_model_sub = idle && !engine_failed && model_issue.empty();
	setVisible(modelSub, show_model_sub);
	if (show_model_sub) {
		if (engine_ready) {
			modelSub.text = model_current ? "已加载，可直接开始生成" : "配置已变化，点「重新加载」";
		} else {
			modelSub.text = "首次加载约 20 秒；之后生成直接复用";
		}
		set_text_color(modelSub, p.text_dim);
	}

	// 缺文件：model_status().issues 第一条（TextWrapped，长问题不被省略）
	auto& modelIssue = runCol["modelIssue"_id];
	setVisible(modelIssue, !model_issue.empty());
	if (!model_issue.empty()) {
		modelIssue.text = model_issue;
		set_text_color(modelIssue, p.warning);
	}

	// 加载失败：engine.error（TextWrapped 完整展示，多行错误不截断）
	auto& modelError = runCol["modelError"_id];
	setVisible(modelError, engine_failed);
	if (engine_failed) {
		modelError.text = a.engine.error.empty() ? "引擎返回错误，请查看运行日志。" : a.engine.error;
		set_text_color(modelError, p.danger);
	}

	auto& startRun = actionRow["startRun"_id];
	auto& cancelRun = actionRow["cancelRun"_id];
	setSizeOverrides(actionRow, {.fixedHEm = 2.08f});
	setSizeOverrides(startRun, {.fixedW = std::max(fs * 4.f, run_width - fs * 1.92f), .fixedH = fs * 2.08f});
	setSizeOverrides(cancelRun, mk::sizeOf(startRun));
	setVisible(startRun, !active);
	setVisible(cancelRun, active);
	setEnabled(startRun, a.can_run());
	apply_button_style(startRun, style_primary(p, fs), fs);
	apply_button_style(cancelRun, style_secondary(p, fs), fs);

	setVisible(doneRow, done);
	if (done) {
		auto& playLastBtn = doneRow["playLast"_id];
		playLastBtn.label = a.history.player.playing(a.run.out_path) ? "停止" : "播放";
		apply_button_style(playLastBtn, style_secondary(p, fs), fs);
		setStyle(doneRow["openFolder"_id], style_ghost(p, fs));
	}

	auto& doneLine = runCol["doneLine"_id];
	setVisible(doneLine, done);
	if (done) {
		const ResultItem* result = a.history.find(a.run.out_path);
		char line[192];
		std::snprintf(line, sizeof(line), "完成 · %.1f 秒音频 · 用时 %s",
			result ? result->seconds : 0.0f, format_clock(a.run.elapsed()).c_str());
		doneLine.text = line;
		set_text_color(doneLine, p.success);
	}

	auto& runBar = runCol["runBar"_id];
	auto& runInfo = runCol["runInfo"_id];
	setVisible(phaseRow, active);
	setVisible(runBar, active);
	setVisible(runInfo, active);
	if (active) {
		auto& runPhase = phaseRow["runPhase"_id];
		auto& runPct = phaseRow["runPct"_id];
		runPhase.text = phase_title(a.run.phase);
		set_text_color(runPhase, p.text);
		char pct[16];
		std::snprintf(pct, sizeof(pct), "%d%%", static_cast<int>(progress.value * 100.0f));
		runPct.text = pct;
		set_text_color(runPct, p.accent);
		// 多段时进度条上同步显示「第几段」，避免只看百分比不知道进行到哪段
		if (a.run.chunks > 1 && a.run.chunk > 0) {
			char overlay[48];
			std::snprintf(overlay, sizeof(overlay), "%d/%d · %s", a.run.chunk, a.run.chunks, pct);
			runBar.overlay = overlay;
		} else {
			runBar.overlay = pct;
		}

		// 运行信息：多段时显示「第 x / y 段 + 段内步进」，单段保持旧文案
		const std::string clock_used = format_clock(a.run.elapsed());
		const double eta = a.eta_seconds();
		const std::string clock_eta = eta > 0.0 ? format_clock(eta) : std::string();
		char line[256];
		if (a.run.chunks > 1) {
			if (a.run.step > 0) {
				if (!clock_eta.empty()) {
					std::snprintf(line, sizeof(line), "第 %d / %d 段 · 第 %d / %d 步 · 剩余约 %s · 已用 %s",
						a.run.chunk, a.run.chunks, a.run.step, a.run.steps, clock_eta.c_str(), clock_used.c_str());
				} else {
					std::snprintf(line, sizeof(line), "第 %d / %d 段 · 第 %d / %d 步 · 已用 %s",
						a.run.chunk, a.run.chunks, a.run.step, a.run.steps, clock_used.c_str());
				}
			} else {
				std::snprintf(line, sizeof(line), "已切成 %d 段（预计 %.0f 秒）· 已用 %s", a.run.chunks,
					a.run.total_seconds, clock_used.c_str());
			}
		} else if (a.run.steps > 0) {
			if (!clock_eta.empty()) {
				std::snprintf(line, sizeof(line), "第 %d / %d 步 · 剩余约 %s · 已用 %s", a.run.step, a.run.steps,
					clock_eta.c_str(), clock_used.c_str());
			} else {
				std::snprintf(line, sizeof(line), "第 %d / %d 步 · 已用 %s", a.run.step, a.run.steps,
					clock_used.c_str());
			}
		} else {
			std::snprintf(line, sizeof(line), "正在准备 · 已用 %s", clock_used.c_str());
		}
		runInfo.text = line;
		set_text_color(runInfo, p.text_muted);
	}

	auto& failTitle = runCol["failTitle"_id];
	auto& failMsg = runCol["failMsg"_id];
	setVisible(failTitle, run_failed);
	setVisible(failMsg, run_failed);
	if (run_failed) {
		set_text_color(failTitle, p.danger);
		failMsg.text = a.run.error.empty() ? "引擎返回错误，请查看运行日志。" : a.run.error;
		set_text_color(failMsg, p.text_muted);
	}

	auto& hintA = runCol["hintA"_id];
	auto& hintB = runCol["hintB"_id];
	const bool show_hints = idle && !engine_failed;
	setVisible(hintA, show_hints);
	setVisible(hintB, show_hints && model_issue.empty());
	if (show_hints) {
		if (!model_issue.empty()) {
			hintA.text = "在「模型设置」中选择完整的龙猫模型目录";
		} else if (engine_ready) {
			hintA.text = "写下台词后点击「开始生成」";
			hintB.text = "Ctrl + Enter 开始生成 · Ctrl + L 加载 / 重载模型";
		} else {
			hintA.text = "先点「加载模型」，再开始生成";
			hintB.text = "Ctrl + L 加载 / 重载模型 · Esc 取消加载";
		}
		set_text_color(hintA, p.text_muted);
		set_text_color(hintB, p.text_dim);
	}

	// 头部、台词和自绘区的尺寸均已更新。按真实列宽试排最近生成，优先保留编辑器。
	const float editorWidth = compact ? r.w : std::max(0.f, r.w - run_width - root.spacing);
	setFixedHeight(voiceCard, measureAtWidth(voiceCard, editorWidth).h);
	LayoutCandidate withRecent;
	withRecent.setVisible(recentCard, true);
	withRecent.setSizeOverrides(recentCard, {.fixedHEm = has_results
		? std::clamp(body_em * .22f, 5.6f, 8.2f) : 4.65f});
	if (withRecent.measureAtWidth(left, editorWidth).h <= r.h - view_bar) withRecent.apply();
	else setVisible(recentCard, false);

	// —— 布局（控件树一次性求解）——
    if (compact) {
        static const std::vector<std::string> views{"音色与台词", "运行与参数"};
        segmented("##studioView", {r.x, r.y, r.w, fs * 2.15f}, views, compact_view);
        const Rect content{r.x, r.y + view_bar, r.w, std::max(0.f, r.h - view_bar)};
        if (compact_view == 0) layout(left, content);
        else layout(right, content);
    } else layout(root, r);

	if ((!compact || compact_view == 0) && script.empty() && !hasFocus(editor)) {
		const auto& item = itemStateOf(editor);
		if (item.visible && !item.active) draw_script_placeholder({item.rect.x, item.rect.y});
	}

}

} // namespace voc::ui
