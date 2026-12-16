// 批量制包使用工作台任务面板与状态栏，切片参数在设置中统一管理。
import std;
import mkui;
import voc.gui.page_models;
import voc.gui.components;
import voc.gui.pages.longcat.workshop.voice_batch.page_factory;
import voc.gui.platform;
import voc.gui.theme;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc::ui {
using Mk::ui::operator""_id;

using namespace Mk::wg2;   // 本 TU 内直接用 mkui 短名（Id / metrics / setStretch / ...）

namespace {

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

} // namespace

FactoryPage::FactoryPage() = default;
FactoryPage::~FactoryPage() = default;

void FactoryPage::configure() {
	auto& a = *model_;

	// —— 制包表单——
	setStretch(root["factoryParamsCard"_id], 1.0f);

	// —— 左：目录 + 预设 + 操作 ——
	{
		auto& card = root["factoryParamsCard"_id];
		auto& col = card["factoryParams"_id];

		auto& head = col["factoryHead"_id];
		head.title = "批量音色包";
		head.subtitle = "从原始录音自动切分并生成音色包";

		setSizeOverrides(col["factoryRaw"_id], {.fixedHEm = 3.15f});
		setSizeOverrides(col["factoryVoices"_id], {.fixedHEm = 3.15f});

		auto& raw = col["factoryRaw"_id];
		raw.label = "素材目录（每个角色一个子文件夹）";
		raw.valueFn = [&a] {
			const std::string& dir = a.cfg.raw_dir;
			return dir.empty() ? std::string("（未设置）") : dir;
		};
		raw.onBrowse = [&a] {
			a.files.pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.raw_dir = path;
				a.toast("素材目录已更新");
			}, "选择素材目录");
		};
		raw.showOpen = false;

		auto& voices = col["factoryVoices"_id];
		voices.label = "输出音色库";
		voices.valueFn = [&a] {
			const std::string& dir = a.cfg.voices_dir;
			return dir.empty() ? std::string("（未设置）") : dir;
		};
		voices.onBrowse = [&a] {
			a.files.pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.voices_dir = path;
				a.toast("输出音色库已更新");
			}, "选择输出目录");
		};
		voices.showOpen = false;

		// 切片预设（与 设置 → 声音切片 共用同一套参数）
		auto& presetRow = col["factoryPresetRow"_id];
		presetRow["factoryPresetLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		setStretch(presetRow["factoryPresetGrow"_id], 1.0f);
		auto apply = [&a](const char* preset) {
			AppConfig::apply_slice_preset(a.cfg, preset);
			a.dirty_settings = true;
			a.toast(std::string("切片预设：") + AppConfig::slice_preset_label(a.cfg.slice_preset));
		};
		presetRow["factorySliceQuick"_id].onClick([apply] { apply("quick"); });
		presetRow["factorySliceStd"_id].onClick([apply] { apply("standard"); });
		presetRow["factorySliceHigh"_id].onClick([apply] { apply("high"); });

		auto& presetHint = col["factoryPresetHint"_id];
		presetHint.textColor = mk::ColorSlot::TextDisabled;

		auto& link = col["factoryParamsLink"_id];
		link.textColor = mk::ColorSlot::TextDisabled;

		setStretch(col["factoryFill"_id], 1.0f);

		auto& actions = col["factoryActions"_id];
		actions["factoryRun"_id].onClick([&a] { a.start_factory(); });
		actions["factoryCancel"_id].onClick([&a] { a.cancel_factory(); });
		actions["factoryOpen"_id].onClick([&a] { open_path(a, a.cfg.voices_dir); });
	}
}

void FactoryPage::draw(const Rect& r) {
	if (!model_) return;
	FactoryModel& a = *model_;
	const float fs = metrics::fontSize();
	const Palette& p = pal();
	FactoryState& st = a.factory;

	root.spacing = fs * 0.90f;
	auto& paramsCard = root["factoryParamsCard"_id];
	style_card(paramsCard, fs);
	auto& params = paramsCard["factoryParams"_id];
	params.spacing = fs * 0.46f;
	params["factoryPresetRow"_id].spacing = fs * 0.50f;
	params["factoryActions"_id].spacing = fs * 0.60f;

	// —— 左：路径行按钮 / 预设高亮 / 操作按钮 ——
	{
		auto& presetRow = params["factoryPresetRow"_id];
		apply_button_style(presetRow["factorySliceQuick"_id],
			style_toggle(p, fs, a.cfg.slice_preset == "quick"), fs);
		apply_button_style(presetRow["factorySliceStd"_id],
			style_toggle(p, fs, a.cfg.slice_preset == "standard"), fs);
		apply_button_style(presetRow["factorySliceHigh"_id],
			style_toggle(p, fs, a.cfg.slice_preset == "high"), fs);

		auto& presetHint = params["factoryPresetHint"_id];
		presetHint.text = std::string("当前：")
			+ (a.cfg.slice_preset == "custom" ? "自定义" : AppConfig::slice_preset_label(a.cfg.slice_preset))
			+ " · 生成完整音色包（含 profile.pt）";
	}

	{
		auto& actions = params["factoryActions"_id];

		auto& run = actions["factoryRun"_id];
		run.label = st.running ? "生成中…" : "开始生成";
		setEnabled(run, !st.running);
		{
			auto s = style_primary(p, fs);
			s.padding = Vec2{fs * 1.05f, fs * .44f};
			apply_button_style(run, s, fs);
		}

		auto& cancel = actions["factoryCancel"_id];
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

		auto& open = actions["factoryOpen"_id];
		apply_button_style(open, soft_button_style(fs, p.hover, rgba(p.text_muted)), fs);
	}

	layout(root, r);
}

} // namespace voc::ui
