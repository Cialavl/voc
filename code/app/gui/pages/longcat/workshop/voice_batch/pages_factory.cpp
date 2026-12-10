#include "app/gui/pages/longcat/workshop/voice_batch/page_factory.h"

#include <windows.h>
#include <shellapi.h>

#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"
#include "app/gui/platform/dialog_service.h"
#include "app/gui/theme/theme.h"
#include "app/gui/components/widgets.h"

#include <algorithm>
#include <cstdio>
#include <string>

// 音色工厂页（精简版）：只保留「目录 + 切片预设 + 开始」。
// 切片参数（识别模型 / 置信度门槛 / VAD / 开关 / 引擎）统一在 设置 → 声音切片 页签里调。
//   左卡 ParamsCol —— 素材目录 / 输出音色库 / 三个预设按钮 / 说明与设置入口 / 操作按钮；
//   右卡 StatusCol —— 运行状态（副标题 = factory.phase）+ ProgressBar + 进度文本 + 汇总 + 日志。
// 迁移前的直绘实现见 out/backup/ui-pre-mkui-20261115/pages_factory.cpp

namespace voc::ui {

using namespace Mk::wg2;   // 本 TU 内直接用 mkui 短名（Id / metrics / setStretch / ...）

namespace {

Color32 level_color(int level) {
	const Palette& p = pal();
	switch (level) {
	case 1: return rgba(p.accent);
	case 3: return rgba(p.warning);
	case 4: return rgba(p.danger);
	case 5: return rgba(p.success);
	default: return rgba(p.text_muted);
	}
}

// 应用统一的轻量按钮样式：主题感知的淡底 + 细边（暗 / 亮主题都不跑色）
WidgetStyle soft_button_style(float fs, Vec4 fill, Color32 text) {
	const Palette& p = pal();
	WidgetStyle style;
	style.rounding = fs * 0.45f;
	style.borderSize = 1.0f;
	style.padding = Vec2{fs * 1.05f, fs * 0.40f};
	style.background = Vec4{fill.x, fill.y, fill.z, fill.w};
	style.hovered = Vec4{fill.x, fill.y, fill.z, fill.w * 1.9f + 0.02f};
	style.active = Vec4{fill.x, fill.y, fill.z, fill.w * 2.6f + 0.03f};
	style.border = p.border;
	style.text = mk::toVec4(text);
	return style;
}

// 路径行的「浏览」按钮：PathRow 把按钮槽固定成 4.6em × 2.0em，
// 这里把内边距设成正好填满该槽（2 个汉字 + 2×1.3em），与其它次级按钮同款。
WidgetStyle path_button_style(float fs) {
	const Palette& p = pal();
	WidgetStyle style;
	style.rounding = fs * 0.45f;
	style.borderSize = 1.0f;
	style.padding = Vec2{fs * 1.30f, fs * 0.50f};
	style.background = p.hover;
	style.hovered = Vec4{p.hover.x, p.hover.y, p.hover.z, p.hover.w * 1.9f};
	style.active = Vec4{p.hover.x, p.hover.y, p.hover.z, p.hover.w * 2.6f};
	style.border = p.border;
	style.text = p.text_muted;
	return style;
}

// 预设按钮：选中用强调色软底（与设置页一致）
WidgetStyle preset_button_style(float fs, bool active) {
	const Palette& p = pal();
	WidgetStyle s;
	s.rounding = fs * 0.45f;
	s.borderSize = 1.0f;
	s.background = active ? p.accent_soft : p.hover;
	s.hovered = active ? p.accent_soft : Vec4{p.hover.x, p.hover.y, p.hover.z, p.hover.w * 1.9f};
	s.active = active ? p.accent_soft : Vec4{p.hover.x, p.hover.y, p.hover.z, p.hover.w * 2.6f};
	s.border = active ? Vec4{p.accent.x, p.accent.y, p.accent.z, 0.55f} : p.border;
	s.text = active ? p.accent : p.text_muted;
	return s;
}

// ChildRegion 渲染回调：进度日志（只画放得下的最后若干行；旧实现同为底对齐截断）
void draw_factory_log(App& app, bool slice_mode) {
	const Palette& p = pal();
	const float fs = metrics::fontSize();
	Canvas dl = Canvas::window();
	const Rect area = metrics::screenContentRect();
	const float line_h = fs * 1.38f;
	const float text_sz = fs * 0.78f;

	const auto& lines = slice_mode ? app.slice.lines : app.factory.lines;
	if (lines.empty()) {
		{
			// 空状态：三步操作 + 产物结构，避免右侧大片空白
			static const char* kSliceSteps[] = {
				"三步完成切片：",
				"1. 选择原始素材目录（每个角色一个子文件夹：音频 + 同名 .txt 台词）",
				"2. 选择切片输出目录（默认 out\\output_audio\\longcat\\slices）",
				"3. 选择切片预设后点「开始切片」；运行中可随时取消",
				"",
				"产物结构：<输出目录>\\<角色>\\<切片名>\\source.wav + source.txt + from.txt",
				"说明：只切分音频，不生成音色包；需要音色包请到「龙猫 · 音色工厂」。",
			};
			static const char* kFactorySteps[] = {
				"三步生成音色包：",
				"1. 选择素材目录（每个角色一个子文件夹：音频 + 同名 .txt 台词）",
				"2. 选择输出音色库目录（默认 audio_text\\voices）",
				"3. 选择切片预设后点「开始生成」；运行中可随时取消",
				"",
				"产物结构：<音色库>\\<角色_情绪_场景>\\source.wav + source.txt + profile.pt + from.txt",
				"说明：ASR 对齐/切片 + 质量闸门后生成可克隆音色包；参数在「设置 → 声音切片」。",
			};
			const char* const* steps = slice_mode ? kSliceSteps : kFactorySteps;
			const std::size_t step_count = slice_mode ? std::size(kSliceSteps) : std::size(kFactorySteps);
			const float step_sz = fs * 0.82f;
			float y = area.y + fs * 0.9f;
			for (std::size_t i = 0; i < step_count; ++i) {
				const char* step = steps[i];
				if (step[0] == '\0') {
					y += line_h * 0.45f;
					continue;
				}
				const bool heading = i == 0;
				text(dl, Vec2{area.x + fs * 0.6f, y}, step,
					heading ? rgba(p.accent) : rgba(p.text_dim), heading ? fs * 0.90f : step_sz);
				y += line_h;
			}
			return;
		}
		const char* hint = "等待开始…";
		const float hint_sz = fs * 0.80f;
		const Vec2 ts = metrics::textSizeAt(hint_sz, hint);
		text(dl, Vec2{area.x + (area.w - ts.x) * 0.5f, area.y + (area.h - ts.y) * 0.5f},
			hint, rgba(p.text_dim), hint_sz);
		return;
	}

	const int max_lines = static_cast<int>(area.h / line_h);
	const int count = std::max(0, std::min<int>(max_lines, static_cast<int>(lines.size())));
	float y = area.y;
	for (int i = static_cast<int>(lines.size()) - count; i < static_cast<int>(lines.size()); ++i) {
		if (i < 0) continue;
		const auto& line = lines[static_cast<std::size_t>(i)];
		const std::string shown = Mk::wg2::detail::ellipsize(line.text, area.w);
		const Vec2 ts = metrics::textSizeAt(text_sz, shown);
		text(dl, Vec2{area.x, y + (line_h - ts.y) * 0.5f}, shown, level_color(line.level), text_sz);
		y += line_h;
	}
}

} // namespace

FactoryPage::FactoryPage(App& a, bool slice_mode_) : app(&a), slice_mode(slice_mode_) {
	const float fs = metrics::fontSize();

	// —— 外层两列：左 1.15 / 右 1.0（沿用旧实现 split_columns 的权重）——
	root.marginX = 0.0f;
	root.marginY = 0.0f;
	root.spacing = fs * 0.90f;
	setStretch(root.at<Id("factoryParamsCard")>(), 1.0f);

	// —— 左：目录 + 预设 + 操作 ——
	{
		auto& card = root.at<Id("factoryParamsCard")>();
		style_card(card, fs);
		auto& col = card.child;
		col.spacing = fs * 0.46f;

		auto& head = col.at<Id("factoryHead")>();
		head.title = slice_mode ? "语音切片" : "音色工厂";
		head.subtitle = slice_mode ? "把原始录音切分成一段段音频切片（不生成音色包）"
			: "从原始录音自动切分并生成音色包";

		sizeOf(col.at<Id("factoryRaw")>()).fixedHEm = 3.15f;
		sizeOf(col.at<Id("factoryVoices")>()).fixedHEm = 3.15f;

		auto& raw = col.at<Id("factoryRaw")>();
		raw.label = slice_mode ? "原始素材目录（每个角色一个子文件夹）" : "素材目录（每个角色一个子文件夹）";
		raw.valueFn = [&a, this] {
			const std::string& dir = slice_mode ? a.slice_input : a.cfg.raw_dir;
			return dir.empty() ? std::string("（未设置）") : dir;
		};
		raw.onBrowse = [&a, this] {
			dialogs().pick_folder([&a, this](const std::string& path) {
				if (path.empty()) return;
				if (slice_mode) a.slice_input = path;
				else a.cfg.raw_dir = path;
				a.toast(slice_mode ? "原始素材目录已更新" : "素材目录已更新");
			}, "选择素材目录");
		};
		raw.showOpen = false;

		auto& voices = col.at<Id("factoryVoices")>();
		voices.label = slice_mode ? "切片输出目录" : "输出音色库";
		voices.valueFn = [&a, this] {
			const std::string& dir = slice_mode ? a.slice_output : a.cfg.voices_dir;
			return dir.empty() ? std::string("（未设置）") : dir;
		};
		voices.onBrowse = [&a, this] {
			dialogs().pick_folder([&a, this](const std::string& path) {
				if (path.empty()) return;
				if (slice_mode) a.slice_output = path;
				else a.cfg.voices_dir = path;
				a.toast(slice_mode ? "切片输出目录已更新" : "输出音色库已更新");
			}, "选择输出目录");
		};
		voices.showOpen = false;

		// 切片预设（与 设置 → 声音切片 共用同一套参数）
		auto& presetRow = col.at<Id("factoryPresetRow")>();
		presetRow.spacing = fs * 0.5f;
		presetRow.at<Id("factoryPresetLabel")>().text = "切片预设";
		presetRow.at<Id("factoryPresetLabel")>().textColor = mk::Col::TextDisabled;
		setStretch(presetRow.at<Id("factoryPresetGrow")>(), 1.0f);
		auto apply = [&a](const char* preset) {
			AppConfig::apply_slice_preset(a.cfg, preset);
			a.dirty_settings = true;
			a.toast(std::string("切片预设：") + AppConfig::slice_preset_label(a.cfg.slice_preset));
		};
		presetRow.at<Id("factorySliceQuick")>().label = "快速";
		presetRow.at<Id("factorySliceQuick")>().onClick = [apply] { apply("quick"); };
		presetRow.at<Id("factorySliceStd")>().label = "标准";
		presetRow.at<Id("factorySliceStd")>().onClick = [apply] { apply("standard"); };
		presetRow.at<Id("factorySliceHigh")>().label = "高质量";
		presetRow.at<Id("factorySliceHigh")>().onClick = [apply] { apply("high"); };

		auto& presetHint = col.at<Id("factoryPresetHint")>();
		presetHint.textColor = mk::Col::TextDisabled;

		auto& link = col.at<Id("factoryParamsLink")>();
		link.text = slice_mode
			? "输出结构：<输出目录>\\<角色>\\<切片名>\\（source.wav / source.txt / from.txt）。"
			  "识别模型、置信度门槛、VAD 等参数在「设置 → 声音切片」里调整，预设可随时切换后重跑。"
			: "识别模型、置信度门槛、VAD 等参数在「设置 → 声音切片」里调整。";
		link.textColor = mk::Col::TextDisabled;

		setStretch(col.at<Id("factoryFill")>(), 1.0f);

		auto& actions = col.at<Id("factoryActions")>();
		actions.spacing = fs * 0.60f;
		auto& run = actions.at<Id("factoryRun")>();
		run.onClick = [&a, this] {
			if (slice_mode) a.start_slicing();
			else a.start_factory();
		};
		auto& cancel = actions.at<Id("factoryCancel")>();
		cancel.onClick = [&a, this] {
			if (slice_mode) a.cancel_slicing();
			else a.cancel_factory();
		};
		auto& open = actions.at<Id("factoryOpen")>();
		open.onClick = [&a, this] {
			if (slice_mode) open_path(a, a.slice_output);
			else open_path(a, a.cfg.voices_dir);
		};
	}

}

void FactoryPage::draw(const Rect& r) {
	if (!app) return;
	App& a = *app;
	const float fs = metrics::fontSize();
	const Palette& p = pal();
	FactoryState& st = slice_mode ? a.slice : a.factory;

	root.spacing = fs * 0.90f;
	auto& paramsCard = root.at<Id("factoryParamsCard")>();
	style_card(paramsCard, fs);
	auto& params = paramsCard.child;
	params.spacing = fs * 0.46f;
	params.at<Id("factoryPresetRow")>().spacing = fs * 0.50f;
	params.at<Id("factoryActions")>().spacing = fs * 0.60f;


	// —— 左：路径行按钮 / 预设高亮 / 操作按钮 ——
	{
		const WidgetStyle path_style = path_button_style(fs);
		mk::styleOf(params.at<Id("factoryRaw")>().browse_) = path_style;
		mk::styleOf(params.at<Id("factoryVoices")>().browse_) = path_style;

		auto& presetRow = params.at<Id("factoryPresetRow")>();
		apply_button_style(presetRow.at<Id("factorySliceQuick")>(),
			preset_button_style(fs, a.cfg.slice_preset == "quick"), fs);
		apply_button_style(presetRow.at<Id("factorySliceStd")>(),
			preset_button_style(fs, a.cfg.slice_preset == "standard"), fs);
		apply_button_style(presetRow.at<Id("factorySliceHigh")>(),
			preset_button_style(fs, a.cfg.slice_preset == "high"), fs);

		auto& presetHint = params.at<Id("factoryPresetHint")>();
		presetHint.text = std::string("当前：")
			+ (a.cfg.slice_preset == "custom" ? "自定义" : AppConfig::slice_preset_label(a.cfg.slice_preset))
			+ (slice_mode ? " · 只输出切片，不生成音色包" : " · 生成完整音色包（含 profile.pt）");
	}

	{
		auto& actions = params.at<Id("factoryActions")>();

		auto& run = actions.at<Id("factoryRun")>();
		run.label = st.running ? (slice_mode ? "切片中…" : "生成中…") : (slice_mode ? "开始切片" : "开始生成");
		setEnabled(run, !st.running);
		{
			WidgetStyle s;
			s.rounding = fs * 0.45f;
			s.borderSize = 1.0f;
			s.padding = Vec2{fs * 1.05f, fs * 0.40f};
			s.background = p.accent;
			s.hovered = Vec4{std::min(1.0f, p.accent.x * 1.12f), std::min(1.0f, p.accent.y * 1.10f), p.accent.z, 1.0f};
			s.active = p.accent_soft;
			s.border = Vec4{p.accent.x, p.accent.y, p.accent.z, 0.9f};
			s.text = Vec4{1.0f, 1.0f, 1.0f, 1.0f};
			apply_button_style(run, s, fs);
		}

		auto& cancel = actions.at<Id("factoryCancel")>();
		cancel.label = "取消";
		setEnabled(cancel, st.running);
		{
			WidgetStyle s;
			s.rounding = fs * 0.45f;
			s.borderSize = 1.0f;
			s.padding = Vec2{fs * 1.05f, fs * 0.40f};
			s.background = Vec4{p.danger.x, p.danger.y, p.danger.z, 0.12f};
			s.hovered = Vec4{p.danger.x, p.danger.y, p.danger.z, 0.22f};
			s.active = Vec4{p.danger.x, p.danger.y, p.danger.z, 0.30f};
			s.border = Vec4{p.danger.x, p.danger.y, p.danger.z, 0.42f};
			s.text = p.danger;
			apply_button_style(cancel, s, fs);
		}

		auto& open = actions.at<Id("factoryOpen")>();
		open.label = slice_mode ? "打开切片目录" : "打开音色库";
		apply_button_style(open, soft_button_style(fs, p.hover, rgba(p.text_muted)), fs);
	}

	layout(root, r);
}

} // namespace voc::ui
