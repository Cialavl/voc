// 工作台页：mkui(wg2) 控件树实现。
//
// 约束（迁移约定）：
//   - 布局/控件全部走 mkui（HBox/VBox/Card/Spacer/Label/Button/SliderInt/SliderF/Combo/
//     ProgressBar/InputTextMultiline/InputTextString/TextLink/TextWrapped/ChildRegion），
//     不直接调用底层图形 API；
//   - 输入控件事件驱动：onChange 直接写 DesktopApp（台词 / 输出名）或标记 dirty，不再每帧快照比较；
//     外部对 DesktopApp 的改动（打开 / 示例 / 清空 / 粘贴 / 拖入 / 换音色）在 draw 开头同步进控件；
//   - 自绘（头像 / chips / 徽章 / 最近生成行 / 阶段条 / 模型状态行）只出现在 ChildRegion.body
//     渲染回调里，回调内复用 ui/widgets.h 的绘制函数；
//   - 控件对象长期存活在 root 里，状态由 wg2 按控件 ID 登记，不每帧临时构造。
//
import std;
import mkui;
import voc.gui.desktop_state;
import voc.gui.components;
import voc.gui.pages.longcat.clone.page_studio;
import voc.gui.platform;
import voc.gui.theme;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc::ui {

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

// 剪贴板读取：走 mkui 的 metrics::clipboard()。
// 仅用于按钮回调（逻辑），不参与布局/绘制。
std::string clipboard_text() {
	return metrics::clipboard();
}

template<class W>
void set_text_color(W& w, const Vec4& color) {
	styleOf(w).text = color;
}

// ============================ 回调（自绘） ============================

void preview_voice(DesktopApp& app) {
	const VoiceProfile* v = app.voice();
	const std::string src = v ? path_join(v->dir, "source.wav") : std::string();
	const bool playing = app.clip_playing && !src.empty() && app.clip_path == src;
	if (!v) {
		app.toast("请先选择音色");
		return;
	}
	if (playing) {
		stop_playback();
		app.clip_playing = false;
		return;
	}
	if (start_playback(src, v->seconds)) {
		app.clip_playing = true;
		app.clip_path = src;
		app.toast("试听 · " + v->name);
	} else {
		app.toast("无法播放参考音频");
	}
}

void click_recent(DesktopApp& app, const ResultItem& r) {
	if (app.clip_playing && app.clip_path == r.path) {
		stop_playback();
		app.clip_playing = false;
	} else if (start_playback(r.path, r.seconds)) {
		app.clip_playing = true;
		app.clip_path = r.path;
	}
	app.select_result(r.path);
}

void play_last(DesktopApp& app) {
	const ResultItem* r = app.result();
	if (app.clip_playing) {
		stop_playback();
		app.clip_playing = false;
		return;
	}
	if (!app.run.out_path.empty() && start_playback(app.run.out_path, r ? r->seconds : 0.0f)) {
		app.clip_playing = true;
		app.clip_path = app.run.out_path;
	}
}

void open_output_dir(DesktopApp& app) {
	open_path(app, path_join(app.cfg.output_dir, "longcat"));
}

// 当前音色信息区：头像 + 名称 + chips + 参考台词/音频（自绘，ChildRegion.body 内调用）
void draw_voice_body(DesktopApp& app) {
	const Palette& p = pal();
	Canvas dl = Canvas::window();
	const float fs = metrics::fontSize();
	const Vec2 cp = metrics::cursorScreenPos();
	const Vec2 avail = metrics::availRegion();

	const VoiceProfile* v = app.voice();
	const float avatar_size = fs * 2.7f;
	avatar(dl, Rect{cp.x, cp.y, avatar_size, avatar_size}, v ? v->character : "?");

	const float text_x = cp.x + avatar_size + fs * 0.9f;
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
		auto one_chip = [&](const std::string& label, Color32 fg, Color32 bg) {
			if (label.empty()) return;
			const float w = chip_width(label, fs * 0.72f);
			chip(dl, Rect{x, y + fs * 0.1f, w, fs * 1.35f}, label, fg, bg, fs * 0.72f);
			x += w + fs * 0.35f;
		};
		one_chip(v->character, rgba(p.accent), rgba(p.accent_soft));
		one_chip(v->scene, rgba(p.text_muted), rgba(Vec4(1.0f, 1.0f, 1.0f, 0.055f)));
		char dur[32];
		std::snprintf(dur, sizeof(dur), "%.1fs", v->seconds);
		one_chip(dur, rgba(p.text_dim), rgba(Vec4(1.0f, 1.0f, 1.0f, 0.04f)));
		y += fs * 1.85f;

		const Rect source_row{text_x, y, text_w, fs * 1.35f};
		if (!v->source_text.empty()) {
			text_clipped(dl, source_row, "参考台词 · " + v->source_text, rgba(p.text_dim), fs * 0.82f);
		} else {
			text_clipped(dl, source_row, "参考音频：" + path_join(v->dir, "source.wav"), rgba(p.text_dim), fs * 0.82f);
		}
	}
}

// 最近生成列表：前 3 条自绘行，点击播放并选中（自绘，ChildRegion.body 内调用）
void draw_recent_body(DesktopApp& app) {
	if (app.results.empty()) return;
	const Palette& p = pal();
	Canvas dl = Canvas::window();
	const float fs = metrics::fontSize();
	const Vec2 cp = metrics::cursorScreenPos();
	const Vec2 avail = metrics::availRegion();

    const float gap = fs * .3f;
    const int capacity = std::clamp(static_cast<int>((avail.y + gap) / (fs * 1.9f + gap)), 1, 3);
    std::array<const ResultItem*, 3> recent{};
    int rows = 0;
    for (const auto& item : app.results) {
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
void draw_state_chip(DesktopApp& app) {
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
void draw_model_info(DesktopApp& app, const ModelStatus& scan) {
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

	// 摘要：优先用扫描到的 dit 包名（尺寸不符时才补 LT/TL）；扫描不到时退回 DesktopApp::model_summary()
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

void draw_stage_body(DesktopApp& app) {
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
// 放在匿名命名空间（而不是 ScriptEditor 成员函数里）调用 widgets.h 的 text()：
// 成员函数作用域内的同名成员 ScriptEditor::text 会遮蔽自由函数，这里避开这条查找路径。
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

// ============================ 台词编辑器 ============================

ScriptEditor::ScriptEditor() {
	root.marginX = 0.0f;
	root.marginY = 0.0f;
	root.spacing = 0.0f;

	Field& field = root.at<Id("scriptEditInput")>();
	field.allowTab = true;
	field.onChange = [this](const std::string& text) {
		if (onChange) onChange(text);
	};
	setStretch(field, 1.0f);   // VBox 只有一个子项：吃满编辑器高度
}

void ScriptEditor::draw(const Rect& r) {
	// 占位提示用屏幕坐标绘制：进入时 drawWidget 已把光标定位到 r 原点，先记下再布局
	const Vec2 origin = metrics::cursorScreenPos();
	layout(root, r);

	Field& field = root.at<Id("scriptEditInput")>();
	if (field.c_str()[0] != '\0') return;   // 有文本时不画占位
	// 聚焦（编辑中）时不画占位，避免和输入光标 / 选中文本叠在一起
	if (hasFocus(field) || itemStateOf(field).active) return;

	// 占位提示交给匿名命名空间的 helper 画：成员函数作用域里的 ScriptEditor::text 会遮蔽自由函数 text()
	draw_script_placeholder(origin);
}

// ============================ 构造 ============================

StudioPage::StudioPage(DesktopApp& a) : app(&a) {
	const float fs = metrics::fontSize();
	DesktopApp* ap = &a;

	auto flat = [](auto& box) {
		box.marginX = 0.0f;
		box.marginY = 0.0f;
	};

	// —— 根：左右两列（setStretch 近似 2.4 : 1.0）——
	root.marginX = 0.0f;
	root.marginY = 0.0f;
	root.spacing = fs * 0.9f;
	setStretch(root.at<Id("studioLeft")>(), 1.65f);
	setStretch(root.at<Id("studioRight")>(), 1.0f);

	// ================= 左列：台词 / 当前音色 / 最近生成 =================
	auto& left = root.at<Id("studioLeft")>();
	flat(left);
	left.spacing = fs * 0.9f;

	// —— 台词脚本卡 ——
	auto& scriptCard = left.at<Id("scriptCard")>();
	style_card(scriptCard, fs);
	sizeOf(scriptCard).prefHEm = 10.0f;
	setStretch(scriptCard, 1.0f);

	auto& scriptCol = scriptCard.child;
	flat(scriptCol);
	scriptCol.spacing = fs * 0.5f;

	auto& scriptHead = scriptCol.at<Id("scriptHead")>();
	flat(scriptHead);
	scriptHead.spacing = fs * 0.4f;
	auto& scriptTitle = scriptHead.at<Id("scriptTitle")>();
	scriptTitle.title = "台词脚本";
	sizeOf(scriptHead).fixedHEm = 1.8f;
	setStretch(scriptHead.at<Id("scriptHeadGrow")>(), 1.0f);

	auto& openTxt = scriptHead.at<Id("openTxt")>();
	openTxt.label = "打开 .txt";
	openTxt.onClick = [&a] {
		dialogs().pick_text_file([&a](const std::string& path) { a.import_script(path); });
	};
	auto& sample = scriptHead.at<Id("sampleText")>();
	sample.label = "示例";
	sample.onClick = [&a] { a.script = kSampleScript; };

	// 多行编辑区：ScriptEditor = InputTextMultiline + 空文本占位提示；
	// onChange 直接回写 app.script（不再手工同步缓冲区），
	// 打开 / 示例 / 清空 / 粘贴 / 拖入等外部改动由 draw 开头的 setText 同步。
	auto& editor = scriptCol.at<Id("scriptEdit")>();
	editor.onChange = [&a](const std::string& text) { a.script = text; };
	setStretch(editor, 1.0f);

	auto& scriptFoot = scriptCol.at<Id("scriptFoot")>();
	flat(scriptFoot);
	scriptFoot.spacing = fs * 0.35f;
	scriptFoot.at<Id("scriptMeta")>().text = "";
	
	setStretch(scriptFoot.at<Id("scriptFootGrow")>(), 1.0f);

	auto& clear = scriptFoot.at<Id("clearText")>();
	clear.label = "清空";
	clear.onClick = [&a] { a.script.clear(); };

	auto& paste = scriptFoot.at<Id("pasteText")>();
	paste.label = "粘贴";
	paste.onClick = [&a] {
		const std::string clip = clipboard_text();
		if (clip.empty()) {
			a.toast("剪贴板为空");
			return;
		}
		a.script = clip;
		a.toast("已粘贴剪贴板文本");
	};

	// —— 当前音色卡 ——
	auto& voiceCard = left.at<Id("voiceCard")>();
	style_card(voiceCard, fs);
	sizeOf(voiceCard).fixedHEm = 8.6f;

	auto& voiceCol = voiceCard.child;
	flat(voiceCol);
	voiceCol.spacing = fs * 0.35f;

	auto& voiceHead = voiceCol.at<Id("voiceHead")>();
	flat(voiceHead);
	voiceHead.spacing = fs * 0.35f;
	voiceHead.at<Id("voiceHeadLabel")>().text = "当前音色";
	auto& picker = voiceHead.at<Id("voicePicker")>();
	picker.name = "##studioVoice";
	picker.selected = &voice_index;
	picker.placeholder = "搜索音色或角色";
	setStretch(picker, 1.0f);
	auto& refresh = voiceHead.at<Id("refreshVoices")>();
	refresh.label = "刷新";
	refresh.onClick = [&a] { a.rescan_library(); a.toast("正在刷新音色库"); };

	auto& preview = voiceHead.at<Id("previewVoice")>();
	preview.label = "试听";
	preview.onClick = [&a] { preview_voice(a); };

	auto& gotoLibrary = voiceHead.at<Id("gotoLibrary")>();
	gotoLibrary.label = "音色库";
	gotoLibrary.onClick = [&a] { a.page = 1; };

	auto& voiceBody = voiceCol.at<Id("voiceBody")>();
	voiceBody.idname = "vocVoiceBody";
	voiceBody.border = false;
	voiceBody.padding = Vec2(0.0f, 0.0f);
	voiceBody.flags = mk::WinNoBackground | mk::WinNoScrollbar | mk::WinNoScrollWithMouse;
	sizeOf(voiceBody).fixedHEm = 4.75f;
	voiceBody.body = [ap](const Vec2&) { draw_voice_body(*ap); };

	// —— 最近生成卡 ——
	auto& recentCard = left.at<Id("recentCard")>();
	style_card(recentCard, fs);
	sizeOf(recentCard).fixedHEm = 8.6f;

	auto& recentCol = recentCard.child;
	flat(recentCol);
	recentCol.spacing = fs * 0.35f;

	auto& recentHead = recentCol.at<Id("recentHead")>();
	flat(recentHead);
	recentHead.spacing = fs * 0.4f;
	recentHead.at<Id("recentTitle")>().title = "最近生成";
	sizeOf(recentHead).fixedHEm = 1.7f;
	setStretch(recentHead.at<Id("recentHeadGrow")>(), 1.0f);

	auto& allResults = recentHead.at<Id("allResults")>();
	allResults.label = "全部记录 →";
	allResults.onClick = [&a] { a.results_filter = "longcat"; a.page = 2; };

	auto& recentBody = recentCol.at<Id("recentBody")>();
	recentBody.idname = "vocRecentBody";
	recentBody.border = false;
	recentBody.padding = Vec2(0.0f, 0.0f);
	recentBody.flags = mk::WinNoBackground | mk::WinNoScrollbar | mk::WinNoScrollWithMouse;
	setStretch(recentBody, 1.0f);
	recentBody.body = [ap](const Vec2&) { draw_recent_body(*ap); };

	auto& recentEmpty = recentCol.at<Id("recentEmpty")>();
	recentEmpty.text = "还没有生成记录，写下台词后点击「开始生成」。";

	// ================= 右列：参数 / 输出 / 运行 =================
	auto& right = root.at<Id("studioRight")>();
	flat(right);
	right.spacing = fs * 0.9f;

    auto& controls = right.at<Id("studioControls")>();
    controls.at<Id("synthesisTab")>().title = "合成参数";
    controls.at<Id("outputTab")>().title = "文件输出";
    setStretch(controls, 1.0f);
	// —— 生成参数卡 ——
	auto& paramsCard = right.at<Id("studioControls"), Id("synthesisTab"), Id("parameterScroll"), Id("paramsCard")>();
	style_card(paramsCard, fs);

	auto& paramsCol = paramsCard.child;
	flat(paramsCol);
	paramsCol.spacing = fs * 0.28f;   // 标签行 → 控件收紧（组间留白由下面的 Spacer 给）
	paramsCol.at<Id("paramsTitle")>().title = "生成参数";

	// 组间留白：固定高 Spacer（em 单位，字号缩放后自动跟随，不用每帧改）
	sizeOf(paramsCol.at<Id("paramsGapA")>()).fixedHEm = 0.22f;
	sizeOf(paramsCol.at<Id("paramsGapB")>()).fixedHEm = 0.22f;
	sizeOf(paramsCol.at<Id("paramsGapC")>()).fixedHEm = 0.22f;

	// 数值控件直接绑 cfg 字段（拖动即写入），format 决定显示串；
	// onChange 只在值实际变化时触发，用来标记配置待保存（取代每帧快照比较）。
	// 标签行：左标签（灰）+ 右数值（随 cfg 变化）
	auto& stepsHead = paramsCol.at<Id("stepsHead")>();
	stepsHead.at<Id("stepsLabel")>().text = "采样步数";
	stepsHead.at<Id("stepsLabel")>().textColor = mk::ColorSlot::TextDisabled;
	stepsHead.at<Id("stepsValue")>().textFn = [&a] { return std::to_string(a.cfg.steps); };

	auto& steps = paramsCol.at<Id("steps")>();
	steps.name = "";
	steps.hideValue = true;
	steps.value = &a.cfg.steps;
	steps.mn = 16;
	steps.mx = 48;
	steps.format = "%d";
	steps.onChange = [&a](const std::int32_t&) { a.dirty_settings = true; };

	auto& guideHead = paramsCol.at<Id("guideHead")>();
	guideHead.at<Id("guideLabel")>().text = "引导强度";
	guideHead.at<Id("guideLabel")>().textColor = mk::ColorSlot::TextDisabled;
	guideHead.at<Id("guideValue")>().textFn = [&a] {
		char buf[16];
		std::snprintf(buf, sizeof(buf), "%.1f", static_cast<double>(a.cfg.guidance));
		return std::string(buf);
	};

	auto& guidance = paramsCol.at<Id("guidance")>();
	guidance.name = "";
	guidance.hideValue = true;
	guidance.value = &a.cfg.guidance;
	guidance.mn = 1.0f;
	guidance.mx = 8.0f;
	guidance.format = "%.1f";
	guidance.onChange = [&a](const float&) { a.dirty_settings = true; };

	auto& methodHead = paramsCol.at<Id("methodHead")>();
	methodHead.at<Id("methodLabel")>().text = "引导方式";
	methodHead.at<Id("methodLabel")>().textColor = mk::ColorSlot::TextDisabled;
	methodHead.at<Id("methodValue")>().textFn = [&a] { return a.cfg.method == 0 ? std::string("APG") : std::string("CFG"); };

	auto& methodRow = paramsCol.at<Id("methodRow")>();
	flat(methodRow);
	methodRow.spacing = fs * 0.4f;

	auto& methodApg = methodRow.at<Id("methodApg")>();
	methodApg.label = "APG 推荐";
	methodApg.onClick = [&a] {
		a.cfg.method = 0;
		a.dirty_settings = true;
	};
	setStretch(methodApg, 1.0f);

	auto& methodCfg = methodRow.at<Id("methodCfg")>();
	methodCfg.label = "CFG 经典";
	methodCfg.onClick = [&a] {
		a.cfg.method = 1;
		a.dirty_settings = true;
	};
	setStretch(methodCfg, 1.0f);

	auto& encoderHead = paramsCol.at<Id("encoderHead")>();
	encoderHead.at<Id("encoderLabel")>().text = "VAE 编码器";
	encoderHead.at<Id("encoderLabel")>().textColor = mk::ColorSlot::TextDisabled;
	encoderHead.at<Id("encoderValue")>().textFn = [&a] { return std::string(AppConfig::encoder_label(a.cfg.encoder)); };

	auto& encoder = paramsCol.at<Id("encoder")>();
	encoder.name = "";
	encoder.current = &encoder_index;
	encoder.items = kEncoderItems;
	encoder.count = 2;
	setStretch(paramsCol.at<Id("paramsFill")>(), 1.0f);

	// —— 输出文件卡 ——
	auto& outputCard = right.at<Id("studioControls"), Id("outputTab"), Id("outputScroll"), Id("outputCard")>();
	style_card(outputCard, fs);

	auto& outputCol = outputCard.child;
	flat(outputCol);
	outputCol.spacing = fs * 0.32f;
	outputCol.at<Id("outputTitle")>().title = "输出文件";

	// 输出文件名：InputTextString 走原生 CallbackResize，长度不再受限；onChange 直接写回 DesktopApp。
	// name 留空 = 无可见标签；frameWidthFor 对空标签不扣宽，输入框铺满卡片。
	auto& outName = outputCol.at<Id("outName")>();
	outName.name = "";
	outName.onChange = [&a](const std::string& text) { a.out_name = text; };

	auto& outPath = outputCol.at<Id("outPath")>();
	// 生成结果按模块写入 longcat 子目录（与输出页扫描路径一致）
	outPath.valueFn = [&a] { return path_join(a.cfg.output_dir, "longcat"); };
	setStretch(outputCol.at<Id("outputFill")>(), 1.0f);

	// —— 运行卡 ——
	auto& runCard = right.at<Id("runCard")>();
	style_card(runCard, fs);

	auto& runCol = runCard.child;
	flat(runCol);
	runCol.spacing = fs * 0.32f;

	auto& runHead = runCol.at<Id("runHead")>();
	flat(runHead);
	runHead.spacing = fs * 0.4f;
	runHead.at<Id("runTitle")>().title = "运行";
	setStretch(runHead.at<Id("runHeadGrow")>(), 1.0f);

	auto& stateChip = runHead.at<Id("runStateChip")>();
	stateChip.idname = "vocRunStateChip";
	stateChip.border = false;
	stateChip.padding = Vec2(0.0f, 0.0f);
	stateChip.flags = mk::WinNoBackground | mk::WinNoScrollbar | mk::WinNoScrollWithMouse;
	stateChip.height = fs * 1.7f;
	sizeOf(stateChip).fixedWEm = 5.4f;
	stateChip.body = [ap](const Vec2&) { draw_state_chip(*ap); };

	// 模型行：自绘状态点 + 两行摘要（draw_model_info），右侧「加载 / 重新加载」+ 就绪时「卸载」
	auto& modelRow = runCol.at<Id("modelRow")>();
	flat(modelRow);
	modelRow.spacing = fs * 0.4f;

	auto& modelInfo = modelRow.at<Id("modelInfo")>();
	modelInfo.idname = "vocModelInfo";
	modelInfo.border = false;
	modelInfo.padding = Vec2(0.0f, 0.0f);
	modelInfo.flags = mk::WinNoBackground | mk::WinNoScrollbar | mk::WinNoScrollWithMouse;
	modelInfo.height = fs * 2.0f;
	setStretch(modelInfo, 1.0f);
	modelInfo.body = [this](const Vec2&) { if (app) draw_model_info(*app, app->models.longcat); };

	auto& modelLoad = modelRow.at<Id("modelLoad")>();
	modelLoad.label = "加载模型";
	sizeOf(modelLoad).fixedWEm = 5.8f;
	sizeOf(modelLoad).fixedHEm = 1.32f;   // 在 2em 高的模型行里垂直居中（按钮自然高 = 1.32em）
	modelLoad.onClick = [&a] {
		if (a.engine.loading()) {
			a.cancel_run();
		} else if (a.engine.ready()) {
			a.reload_engine();
		} else {
			a.load_engine();
		}
	};

	// 卸载：仅引擎就绪且空闲时显示（逐帧 setVisible(a.can_unload())）
	auto& modelUnload = modelRow.at<Id("modelUnload")>();
	modelUnload.label = "卸载";
	sizeOf(modelUnload).fixedHEm = 1.32f;
	modelUnload.onClick = [&a] { a.unload_engine(); };

	// 加载进度行：阶段文案（左）+ 百分比（右）；进度条 overlay 同步显示百分比
	auto& loadRow = runCol.at<Id("loadRow")>();
	flat(loadRow);
	loadRow.spacing = fs * 0.35f;
	setStretch(loadRow.at<Id("loadGrow")>(), 1.0f);

	auto& loadBar = runCol.at<Id("loadBar")>();
	loadBar.fractionFn = [ap] { return ap->engine.progress; };
	// 1.1em（> 1em）：ImGui 的 ProgressBar 自带百分比文字，条高 < 1em 会被上下裁掉
	sizeOf(loadBar).fixedHEm = 1.1f;

	auto& modelSub = runCol.at<Id("modelSub")>();
	modelSub.text = "首次加载约 20 秒；之后生成直接复用";

	// 缺文件提示（TextWrapped）：model_status().issues 第一条；失败原因（TextWrapped）：engine.error
	runCol.at<Id("modelIssue")>().text = "";
	runCol.at<Id("modelError")>().text = "";

	auto& actionRow = runCol.at<Id("runActionRow")>();
	flat(actionRow);
	actionRow.spacing = fs * 0.4f;

	auto& startRun = actionRow.at<Id("startRun")>();
	startRun.label = "开始生成";
	startRun.onClick = [&a] {
		if (a.can_run()) a.start_run();
	};
	setStretch(startRun, 1.0f);

	auto& cancelRun = actionRow.at<Id("cancelRun")>();
	cancelRun.label = "取消生成";
	cancelRun.onClick = [&a] { a.cancel_run(); };
	setStretch(cancelRun, 1.0f);

	auto& doneRow = runCol.at<Id("doneRow")>();
	flat(doneRow);
	doneRow.spacing = fs * 0.4f;

	auto& playLast = doneRow.at<Id("playLast")>();
	playLast.label = "播放";
	playLast.onClick = [&a] { play_last(a); };
	setStretch(playLast, 1.0f);

	auto& openFolder = doneRow.at<Id("openFolder")>();
	openFolder.label = "打开目录";
	openFolder.onClick = [&a] { open_output_dir(a); };
	setStretch(openFolder, 1.0f);

	auto& phaseRow = runCol.at<Id("runPhaseRow")>();
	flat(phaseRow);
	setStretch(phaseRow.at<Id("phaseGrow")>(), 1.0f);

	auto& runBar = runCol.at<Id("runBar")>();
	runBar.fractionFn = [ap] { return ap->run.shown; };
	// 同上：1.1em 保证百分比文字完整
	sizeOf(runBar).fixedHEm = 1.1f;

	runCol.at<Id("runInfo")>().text = "";
	runCol.at<Id("doneLine")>().text = "";
	runCol.at<Id("failTitle")>().text = "生成失败";
	runCol.at<Id("failMsg")>().text = "";
	runCol.at<Id("hintA")>().text = "";
	runCol.at<Id("hintB")>().text = "";

	auto& stageBody = runCol.at<Id("stageBody")>();
	stageBody.idname = "vocStageBody";
	stageBody.border = false;
	stageBody.padding = Vec2(0.0f, 0.0f);
	stageBody.flags = mk::WinNoBackground | mk::WinNoScrollbar | mk::WinNoScrollWithMouse;
	setStretch(stageBody, 1.0f);
	stageBody.body = [ap](const Vec2&) { draw_stage_body(*ap); };
}

// ============================ 绘制（逐帧同步 + 布局） ============================

void StudioPage::draw(const Rect& r) {
	if (!app) return;
	DesktopApp& a = *app;
	const float fs = metrics::fontSize();
	const Palette& p = pal();

	// —— 模型目录扫描缓存：磁盘 stat 较重，这里只在必要时刷新（不是每帧）——
	const ModelStatus& scan = a.models.longcat;

	auto flat = [](auto& box) {
		box.marginX = 0.0f;
		box.marginY = 0.0f;
	};

	// —— 逐帧几何（字号缩放后全部跟随）——
	root.spacing = fs * 0.9f;
	auto& left = root.at<Id("studioLeft")>();
	left.spacing = fs * 0.9f;
	auto& right = root.at<Id("studioRight")>();
	right.spacing = fs * 0.9f;

	auto& scriptCard = left.at<Id("scriptCard")>();
	auto& voiceCard = left.at<Id("voiceCard")>();
	auto& recentCard = left.at<Id("recentCard")>();
	auto& paramsCard = right.at<Id("studioControls"), Id("synthesisTab"), Id("parameterScroll"), Id("paramsCard")>();
	auto& outputCard = right.at<Id("studioControls"), Id("outputTab"), Id("outputScroll"), Id("outputCard")>();
	auto& runCard = right.at<Id("runCard")>();

	// —— 六张卡片统一样式（pages.h 的 style_card：内外边距 / 圆角 / 底色一致）——
	style_card(scriptCard, fs);
	style_card(voiceCard, fs);
	style_card(recentCard, fs);
	style_card(paramsCard, fs);
	style_card(outputCard, fs);
	style_card(runCard, fs);

	auto& scriptCol = scriptCard.child;
	auto& voiceCol = voiceCard.child;
	auto& recentCol = recentCard.child;
	auto& paramsCol = paramsCard.child;
	auto& outputCol = outputCard.child;
	auto& runCol = runCard.child;

	scriptCol.spacing = fs * 0.5f;
	voiceCol.spacing = fs * 0.35f;
	recentCol.spacing = fs * 0.35f;
	paramsCol.spacing = fs * 0.28f;   // 标签行与控件收紧，组间留白由 paramsGap* 固定高 Spacer 给
	outputCol.spacing = fs * 0.32f;
	runCol.spacing = fs * 0.32f;

	auto& scriptHead = scriptCol.at<Id("scriptHead")>();
	scriptHead.spacing = fs * 0.4f;
	auto& scriptFoot = scriptCol.at<Id("scriptFoot")>();
	scriptFoot.spacing = fs * 0.35f;
	auto& voiceHead = voiceCol.at<Id("voiceHead")>();
	voiceHead.spacing = fs * 0.35f;
	auto& recentHead = recentCol.at<Id("recentHead")>();
	recentHead.spacing = fs * 0.4f;
	auto& methodRow = paramsCol.at<Id("methodRow")>();
	methodRow.spacing = fs * 0.4f;
	auto& runHead = runCol.at<Id("runHead")>();
	runHead.spacing = fs * 0.4f;
	auto& modelRow = runCol.at<Id("modelRow")>();
	modelRow.spacing = fs * 0.4f;
	auto& loadRow = runCol.at<Id("loadRow")>();
	loadRow.spacing = fs * 0.35f;
	auto& actionRow = runCol.at<Id("runActionRow")>();
	actionRow.spacing = fs * 0.4f;
	auto& doneRow = runCol.at<Id("doneRow")>();
	doneRow.spacing = fs * 0.4f;
	auto& phaseRow = runCol.at<Id("runPhaseRow")>();

    auto& controls = right.at<Id("studioControls")>();
    const bool compact = r.w < fs * 45.f;
    const float view_bar = compact ? fs * 2.7f : 0.f;
    const float body_em = (r.h - view_bar) / fs;
    sizeOf(voiceCard).fixedHEm = a.voice() ? 8.2f : 6.2f;
    sizeOf(recentCard).fixedHEm = a.results.empty() ? 4.8f : std::clamp(body_em * .22f, 5.6f, 8.2f);
    setVisible(recentCard, body_em > 20.5f);
    sizeOf(voiceHead).fixedHEm = 1.9f;
    sizeOf(scriptFoot).fixedHEm = 1.5f;
    const float run_height = std::clamp((r.h - view_bar) * .42f, fs * 10.f, fs * 18.f);
    sizeOf(runCard).fixedH = run_height;
    controls.barHeight = fs * 2.2f;
    const auto scroll_height = std::max(fs * 3.f, r.h - view_bar - right.spacing - run_height - controls.barHeight - fs * .5f);
    auto fit = [&](auto& scroll) {
        scroll.height = scroll_height;
        scroll.border = false;
        scroll.padding = {0, 0};
    };
    fit(controls.at<Id("synthesisTab"), Id("parameterScroll")>());
    fit(controls.at<Id("outputTab"), Id("outputScroll")>());
    sizeOf(paramsCard).fixedH = std::max(scroll_height, fs * 17.f);
    sizeOf(outputCard).fixedH = std::max(scroll_height, fs * 6.5f);
    setVisible(paramsCol.at<Id("paramsTitle")>(), false);
    setVisible(outputCol.at<Id("outputTitle")>(), false);
	// 自绘区尺寸跟随字号（voiceBody 高度用 sizeOf 的 4.75em 固定）
	auto& stateChip = runHead.at<Id("runStateChip")>();
	stateChip.height = fs * 1.7f;
	auto& modelInfo = modelRow.at<Id("modelInfo")>();
	modelInfo.height = fs * 2.0f;

	// —— 台词：DesktopApp 是唯一来源；打开 / 示例 / 清空 / 粘贴 / 拖入等外部改动在这里同步 ——
	// （用户输入由 editor.onChange 直接写回 app.script，不需要逐帧双向同步）
	auto& editor = scriptCol.at<Id("scriptEdit")>();
	if (a.script != editor.text()) editor.setText(a.script);

	const std::string body = a.text_trimmed();
	char meta[192];
	std::snprintf(meta, sizeof(meta), "%d 字 · 预计 %.1f 秒 · 约 %d 段",
		static_cast<int>(utf8_count(body)), a.estimate_seconds(body), a.estimate_chunks(body));
	auto& scriptMeta = scriptFoot.at<Id("scriptMeta")>();
	scriptMeta.text = meta;
	set_text_color(scriptMeta, p.text_dim);

	styleOf(scriptHead.at<Id("openTxt")>()) = style_ghost(p, fs);
	styleOf(scriptHead.at<Id("sampleText")>()) = style_ghost(p, fs);
	styleOf(scriptFoot.at<Id("clearText")>()) = style_ghost(p, fs);
	styleOf(scriptFoot.at<Id("pasteText")>()) = style_ghost(p, fs);

	// —— 当前音色 ——
	set_text_color(voiceHead.at<Id("voiceHeadLabel")>(), p.text_muted);
	const VoiceProfile* v = a.voice();
	const std::string voice_src = v ? path_join(v->dir, "source.wav") : std::string();
	const bool voice_playing = a.clip_playing && !voice_src.empty() && a.clip_path == voice_src;
	auto& preview = voiceHead.at<Id("previewVoice")>();
	preview.label = voice_playing ? "停止" : "试听";
	apply_button_style(preview, voice_playing ? style_toggle(p, fs, true) : style_ghost(p, fs), fs);
	auto& picker = voiceHead.at<Id("voicePicker")>();
	const bool can_switch = !a.runner.busy() && !a.engine.loading() && !a.run.active() && !a.factory.active();
	if (voice_revision != a.library_revision || last_voice != a.selected_voice) {
		voice_revision = a.library_revision;
		last_voice = a.selected_voice;
		if (v && v->usable()) {
			std::erase(recent_voices, v->dir);
			recent_voices.insert(recent_voices.begin(), v->dir);
			if (recent_voices.size() > 5) recent_voices.resize(5);
		}
		picker.items.clear();
		voice_dirs.clear();
		voice_index = -1;
		const auto add = [&](const VoiceProfile& entry, bool recent) {
			const bool current = entry.dir == a.selected_voice;
			if (current) voice_index = static_cast<int>(voice_dirs.size());
			voice_dirs.push_back(entry.dir);
			picker.items.push_back((recent && !current ? "最近 · " : "") + entry.name);
		};
		for (const auto& path : recent_voices)
			if (const auto* entry = a.library.find(path); entry && entry->usable()) add(*entry, true);
		for (const auto& entry : a.library.voices)
			if (entry.usable() && std::ranges::find(recent_voices, entry.dir) == recent_voices.end()) add(entry, false);
		picker.query[0] = 0;
	}
	const int voice_before = voice_index;
	picker.placeholder = picker.items.empty() ? "暂无可用音色" : "搜索音色或角色";
	setEnabled(picker, can_switch && !picker.items.empty());
	setEnabled(preview, v && v->has_audio);
	setEnabled(voiceHead.at<Id("refreshVoices")>(), can_switch);
	setEnabled(voiceHead.at<Id("gotoLibrary")>(), can_switch);
	setVisible(voiceHead.at<Id("refreshVoices")>(), (compact ? r.w : r.w * 0.55f) > fs * 23.0f);
	apply_button_style(voiceHead.at<Id("refreshVoices")>(), style_secondary(p, fs), fs);
	apply_button_style(voiceHead.at<Id("gotoLibrary")>(), style_secondary(p, fs), fs);

	// —— 最近生成 ——
	auto& recentBody = recentCol.at<Id("recentBody")>();
	auto& recentEmpty = recentCol.at<Id("recentEmpty")>();
	const bool has_results = std::ranges::any_of(a.results, [](const auto& r) { return r.module == "longcat"; });
	setVisible(recentBody, has_results);
	setVisible(recentEmpty, !has_results);
	set_text_color(recentEmpty, p.text_dim);

	// —— 生成参数 ——
	auto& methodApg = methodRow.at<Id("methodApg")>();
	auto& methodCfg = methodRow.at<Id("methodCfg")>();
	apply_button_style(methodApg, style_toggle(p, fs, a.cfg.method == 0), fs);
	apply_button_style(methodCfg, style_toggle(p, fs, a.cfg.method == 1), fs);
	// 编码器：先同步 shadow，布局后再判断用户是否真的改了下拉
	encoder_index = a.cfg.encoder;
	const int encoder_before = encoder_index;
	setEnabled(paramsCol.at<Id("encoder")>(), can_switch);

	// —— 输出文件：用户输入由 onChange 写回 app.out_name，换音色等外部改动在这里同步 ——
	auto& outName = outputCol.at<Id("outName")>();
	if (outName.text != a.out_name) outName.setText(a.out_name);
	set_text_color(outputCol.at<Id("outPath")>(), p.text_dim);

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

	auto& modelLoad = modelRow.at<Id("modelLoad")>();
	if (loading) {
		modelLoad.label = "取消";
		apply_button_style(modelLoad, style_secondary(p, fs), fs);
	} else if (engine_ready) {
		modelLoad.label = "重新加载";
		apply_button_style(modelLoad, style_ghost(p, fs), fs);
	} else {
		modelLoad.label = "加载模型";
		apply_button_style(modelLoad, style_secondary(p, fs), fs);
	}
	setEnabled(modelLoad, a.can_load() || loading);

	// 卸载：引擎已加载且空闲时出现（ghost 按钮，不与主操作抢视觉）
	auto& modelUnload = modelRow.at<Id("modelUnload")>();
	setVisible(modelUnload, a.can_unload());
	apply_button_style(modelUnload, style_ghost(p, fs), fs);

	// 加载进度：阶段文案（左）+ 百分比（右）+ ProgressBar（overlay 同步百分比）
	auto& loadStage = loadRow.at<Id("loadStage")>();
	auto& loadPct = loadRow.at<Id("loadPct")>();
	auto& loadBar = runCol.at<Id("loadBar")>();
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
	auto& modelSub = runCol.at<Id("modelSub")>();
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
	auto& modelIssue = runCol.at<Id("modelIssue")>();
	setVisible(modelIssue, !model_issue.empty());
	if (!model_issue.empty()) {
		modelIssue.text = model_issue;
		set_text_color(modelIssue, p.warning);
	}

	// 加载失败：engine.error（TextWrapped 完整展示，多行错误不截断）
	auto& modelError = runCol.at<Id("modelError")>();
	setVisible(modelError, engine_failed);
	if (engine_failed) {
		modelError.text = a.engine.error.empty() ? "引擎返回错误，请查看运行日志。" : a.engine.error;
		set_text_color(modelError, p.danger);
	}

	auto& startRun = actionRow.at<Id("startRun")>();
	auto& cancelRun = actionRow.at<Id("cancelRun")>();
	setVisible(startRun, !active);
	setVisible(cancelRun, active);
	setEnabled(startRun, a.can_run());
	apply_button_style(startRun, style_primary(p, fs), fs);
	apply_button_style(cancelRun, style_secondary(p, fs), fs);

	setVisible(doneRow, done);
	if (done) {
		auto& playLastBtn = doneRow.at<Id("playLast")>();
		playLastBtn.label = a.clip_playing ? "停止" : "播放";
		apply_button_style(playLastBtn, style_secondary(p, fs), fs);
		styleOf(doneRow.at<Id("openFolder")>()) = style_ghost(p, fs);
	}

	auto& doneLine = runCol.at<Id("doneLine")>();
	setVisible(doneLine, done);
	if (done) {
		const ResultItem* result = a.result();
		char line[192];
		std::snprintf(line, sizeof(line), "完成 · %.1f 秒音频 · 用时 %s",
			result ? result->seconds : 0.0f, format_clock(a.run.elapsed()).c_str());
		doneLine.text = line;
		set_text_color(doneLine, p.success);
	}

	auto& runBar = runCol.at<Id("runBar")>();
	auto& runInfo = runCol.at<Id("runInfo")>();
	setVisible(phaseRow, active);
	setVisible(runBar, active);
	setVisible(runInfo, active);
	if (active) {
		auto& runPhase = phaseRow.at<Id("runPhase")>();
		auto& runPct = phaseRow.at<Id("runPct")>();
		runPhase.text = phase_title(a.run.phase);
		set_text_color(runPhase, p.text);
		char pct[16];
		std::snprintf(pct, sizeof(pct), "%d%%", static_cast<int>(a.run.shown * 100.0f));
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

	auto& failTitle = runCol.at<Id("failTitle")>();
	auto& failMsg = runCol.at<Id("failMsg")>();
	setVisible(failTitle, run_failed);
	setVisible(failMsg, run_failed);
	if (run_failed) {
		set_text_color(failTitle, p.danger);
		failMsg.text = a.run.error.empty() ? "引擎返回错误，请查看运行日志。" : a.run.error;
		set_text_color(failMsg, p.text_muted);
	}

	auto& hintA = runCol.at<Id("hintA")>();
	auto& hintB = runCol.at<Id("hintB")>();
	const bool show_hints = idle && !engine_failed;
	setVisible(hintA, show_hints);
	setVisible(hintB, show_hints && model_issue.empty());
	if (show_hints) {
		if (!model_issue.empty()) {
			hintA.text = "修复后点「加载模型」重试";
		} else if (engine_ready) {
			hintA.text = "写下台词后点击「开始生成」";
			hintB.text = "Ctrl + Enter 开始生成 · Ctrl + L 加载 / 重载模型";
		} else {
			hintA.text = "先点上方「加载模型」，再开始生成";
			hintB.text = "Ctrl + L 加载 / 重载模型 · Esc 取消加载";
		}
		set_text_color(hintA, p.text_muted);
		set_text_color(hintB, p.text_dim);
	}

	// —— 布局（控件树一次性求解）——
    if (compact) {
        static const std::vector<std::string> views{"台词与音色", "参数与运行"};
        segmented("##studioView", {r.x, r.y, r.w, fs * 2.15f}, views, compact_view);
        const Rect content{r.x, r.y + view_bar, r.w, std::max(0.f, r.h - view_bar)};
        if (compact_view == 0) layout(left, content);
        else layout(right, content);
    } else layout(root, r);

	// 布局完成后再切换，避免正在绘制的下拉列表失效。
	if (voice_index != voice_before && voice_index >= 0 && voice_index < static_cast<int>(voice_dirs.size())) {
		const auto& dir = voice_dirs[static_cast<std::size_t>(voice_index)];
		if (can_switch && dir != a.selected_voice) {
			a.select_voice(dir, true);
			a.dirty_settings = true;
		}
		voice_index = voice_before;
	}
	// 编码器使用布局前的快照判断是否真正改动。
	// 台词 / 输出名已由各自 onChange 写回，不需要布局后再比较缓冲区。
	if (encoder_index != encoder_before) {
		a.cfg.encoder = encoder_index;
		a.invalidate_engine("VAE 编码器已修改");
	}
}

} // namespace voc::ui
