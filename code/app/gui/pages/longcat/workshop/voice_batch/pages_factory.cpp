// 批量制包使用工作台任务面板与状态栏，切片参数在设置中统一管理。
import std;
import mkui;
import voc.gui.components;
import voc.gui.pages.longcat.workshop.voice_batch.page_factory;
import voc.gui.platform;
import voc.gui.theme;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc::ui {

PageStatus FactoryPage::status() {
    const auto& p = pal();
    PageStatus s;
    const auto& task = batch_->factory;
    s.busy = task.active();
    s.dot = rgba(task.failed ? p.danger : p.text_dim);
    s.text = task.phase;
    if (task.total > 0) {
        s.progress = task.progress();
        s.text += std::format("   {}/{}   已生成 {} 个音色", task.done, task.total, task.voices);
    }
    return s;
}

Monitor FactoryPage::monitor() const {
    const auto& f = batch_->factory;
    return {"制包进度", f.phase, {{
        {"处理进度", std::format("{} / {}", f.done, f.total)},
        {"已生成", std::format("{} 个音色", f.voices)},
        {"失败", std::to_string(f.failed)}
    }}, &f.lines, &longcat_tools[1]};
}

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


void FactoryPage::connect(WorkspaceSettings& prefs, VoiceCatalog& voices, DialogService& dialogs) {
    batch_ = std::make_unique<VoiceBatch>(prefs, voices);
    auto& a = *batch_;
	auto& root = ui.root();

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
		field_ui::configure(raw, "素材目录（每个角色一个子文件夹）");
		field_ui::value(raw).valueFn = [&a] {
			const std::string& dir = a.settings.cfg.raw_dir;
			return dir.empty() ? std::string("（未设置）") : dir;
		};
		field_ui::browse(raw).onClick = [&dialogs, &a] {
			dialogs.pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				a.settings.cfg.raw_dir = path;
				a.settings.dirty_settings = true;
				a.settings.feedback.toast("素材目录已更新");
			}, "选择素材目录");
		};
		mk::setVisible(field_ui::open(raw), false);

		auto& voices = col["factoryVoices"_id];
		field_ui::configure(voices, "输出音色库");
		field_ui::value(voices).valueFn = [&a] {
			const std::string& dir = a.settings.cfg.voices_dir;
			return dir.empty() ? std::string("（未设置）") : dir;
		};
		field_ui::browse(voices).onClick = [&dialogs, &a] {
			dialogs.pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				a.settings.cfg.voices_dir = path;
				a.voices.rescan_library();
				a.settings.dirty_settings = true;
				a.settings.feedback.toast("输出音色库已更新");
			}, "选择输出目录");
		};
		mk::setVisible(field_ui::open(voices), false);

		// 切片预设（与 设置 → 声音切片 共用同一套参数）
		auto& presetRow = col["factoryPresetRow"_id];
		presetRow["factoryPresetLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		setStretch(presetRow["factoryPresetGrow"_id], 1.0f);
		auto apply = [&a](const char* preset) {
			AppConfig::apply_slice_preset(a.settings.cfg, preset);
			a.settings.dirty_settings = true;
			a.settings.feedback.toast(std::string("切片预设：") + AppConfig::slice_preset_label(a.settings.cfg.slice_preset));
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
		actions["factoryOpen"_id].onClick([&a] { open_path(a.settings.log, a.settings.feedback, a.settings.cfg.voices_dir); });
	}
}

void FactoryPage::refresh() {
    const auto& st = batch_->factory;
    const auto& config = batch_->settings.cfg;
	auto& root = ui.root();
	const float fs = metrics::fontSize();
	const Palette& p = pal();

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
		mk::setStyle(presetRow["factorySliceQuick"_id],
			style_toggle(p, fs, config.slice_preset == "quick"));
		mk::setStyle(presetRow["factorySliceStd"_id],
			style_toggle(p, fs, config.slice_preset == "standard"));
		mk::setStyle(presetRow["factorySliceHigh"_id],
			style_toggle(p, fs, config.slice_preset == "high"));

		auto& presetHint = params["factoryPresetHint"_id];
		presetHint.text = std::string("当前：")
			+ (config.slice_preset == "custom" ? "自定义" : AppConfig::slice_preset_label(config.slice_preset))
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
			mk::setStyle(run, s);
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
			mk::setStyle(cancel, s);
		}

		auto& open = actions["factoryOpen"_id];
		mk::setStyle(open, soft_button_style(fs, p.hover, rgba(p.text_muted)));
	}
}

} // namespace voc::ui
