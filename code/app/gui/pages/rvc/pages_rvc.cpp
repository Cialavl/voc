// RVC 变声页：左侧资源/参数，右侧运行状态与日志。
// 引擎在 backend/models/torch/rvc/common（合并自 rvc_cpp），转换在 DesktopApp::start_rvc() 的后台线程里跑。
// 页面只做：路径选择 / 参数滑条 / 按钮事件 / 状态展示。
module voc.gui.pages.rvc.page_rvc;
import std;
import mkui;
import voc.gui.desktop_state;
import voc.audio.buffer.audio_clip;
import voc.gui.components;
import voc.gui.platform;
import voc.gui.theme;

import voc.foundation.paths;
import voc.foundation.text;

extern "C++" {
namespace voc::ui {

using namespace Mk::wg2;

namespace rvc_page {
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

}
using rvc_page::path_button_style;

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

template<class W>
void set_text_color(W& w, const Vec4& color) {
	styleOf(w).text = color;
}

// ChildRegion 渲染回调：RVC 运行日志（与音色工厂页同款：只画放得下的最后若干行）
void draw_rvc_log(DesktopApp& app) {
	const Palette& p = pal();
	const float fs = metrics::fontSize();
	Canvas dl = Canvas::window();
	const Rect area = metrics::screenContentRect();
	const float line_h = fs * 1.38f;
	const float text_sz = fs * 0.78f;

	// 日志面板同时展示「转换」与「模型工具」两路日志（各自线程产出，按采集顺序拼接）。
	std::vector<const LogLine*> merged;
	merged.reserve(app.rvc.lines.size() + app.rvc_tool.lines.size());
	for (const auto& line : app.rvc.lines) merged.push_back(&line);
	for (const auto& line : app.rvc_tool.lines) merged.push_back(&line);
	if (merged.empty()) {
		const char* hint = "选择输入音频/目录与 RVC 模型后点击「开始转换」；模型工具在「模型工具」页签";
		const float hint_sz = fs * 0.80f;
		const Vec2 ts = metrics::textSizeAt(hint_sz, hint);
		text(dl, Vec2{area.x + (area.w - ts.x) * 0.5f, area.y + (area.h - ts.y) * 0.5f},
			hint, rgba(p.text_dim), hint_sz);
		return;
	}

	const int max_lines = static_cast<int>(area.h / line_h);
	const int count = std::max(0, std::min<int>(max_lines, static_cast<int>(merged.size())));
	float y = area.y;
	for (int i = static_cast<int>(merged.size()) - count; i < static_cast<int>(merged.size()); ++i) {
		if (i < 0) continue;
		const LogLine& line = *merged[static_cast<std::size_t>(i)];
		const std::string shown = Mk::wg2::detail::ellipsize(line.text, area.w);
		const Vec2 ts = metrics::textSizeAt(text_sz, shown);
		text(dl, Vec2{area.x, y + (line_h - ts.y) * 0.5f}, shown, level_color(line.level), text_sz);
		y += line_h;
	}
}

} // namespace

RvcPage::RvcPage(DesktopApp& a) : app(&a) {
	device_index = a.cfg.rvc_device;
	batch_mode_ = !a.rvc_inputs.empty() || is_directory(a.rvc_input);

	// —— 外层两列：左参数 / 右状态（1.25 : 1.0）——
	root.marginX = 0.0f;
	root.marginY = 0.0f;
	setStretch(root.at<Id("rvcParamsCard")>(), 1.0f);

	// ============================ 左：输入 / 资源 / 参数 ============================
	{
		auto& card = root.at<Id("rvcParamsCard")>();
		// —— 左卡切换由侧栏导航驱动（转换 / 模型工具 / 音源分离 / 常见问题）——
		auto& tabs = card.child.at<Id("rvcParamsCol")>();
		// 页面切换容器只负责显隐，内边距留给外层卡片与滚动区。
		card.child.marginX = card.child.marginY = 0.0f;
		tabs.marginX = tabs.marginY = 0.0f;
		setup_faq(tabs.at<Id("rvcTabFaq"), Id("rvcFaqWrap"), Id("rvcFaqScroll"), Id("rvcFaqText")>());
		// 冒烟/截图钩子：VOC_RVC_START_TAB=1..3 启动时切到对应侧栏页面
		if (const char* start_tab = std::getenv("VOC_RVC_START_TAB"); start_tab != nullptr) {
			const std::string value(start_tab);
			if (value == "tools" || value == "1") a.rvc_tab_index = 1;
			if (value == "separate" || value == "2") a.rvc_tab_index = 2;
			if (value == "faq" || value == "3") a.rvc_tab_index = 3;
		}
		setup_separation(tabs.at<Id("rvcTabSep"), Id("rvcSepWrap"), Id("rvcSepScroll"), Id("rvcSepCol")>());
		setup_conversion(tabs.at<Id("rvcTabConvert"), Id("rvcConvertTabWrap"), Id("rvcConvertScroll"), Id("rvcConvertCol")>());
		setup_model_tools(tabs.at<Id("rvcTabTools"), Id("rvcToolTabWrap"), Id("rvcToolScroll"), Id("rvcToolCol")>());
	}

	// 结果操作条：试听 / 打开输出目录（固定在参数卡底部；状态在窗口底部状态栏）
	{
		auto& doneRow = root.at<Id("rvcParamsCard")>().child.at<Id("rvcDoneRow")>();
		doneRow.at<Id("rvcPlay")>().label = "试听结果";
		doneRow.at<Id("rvcPlay")>().onClick = [&a] {
			if (a.rvc.out_path.empty() || !path_exists(a.rvc.out_path)) {
				a.toast("还没有可试听的结果");
				return;
			}
			if (start_playback(a.rvc.out_path)) {
				a.clip_playing = true;
				a.toast("试听 · RVC 结果");
			} else {
				a.toast("无法播放结果文件");
			}
		};
		doneRow.at<Id("rvcOpenDir")>().label = "打开输出目录";
		doneRow.at<Id("rvcOpenDir")>().onClick = [&a] { open_path(a, path_parent(a.rvc.out_path)); };
		setVisible(doneRow, false);
	}
}

void RvcPage::draw(const Rect& r) {
	if (!app) return;
	DesktopApp& a = *app;
	device_index = a.cfg.rvc_device;
	const float fs = metrics::fontSize();
	const Palette& p = pal();

	root.spacing = fs * 0.90f;
	auto& paramsCard = root.at<Id("rvcParamsCard")>();
	style_card(paramsCard, fs);
	paramsCard.child.spacing = fs * kFormGapEm;

	// —— 左卡内容：由侧栏导航切换（转换 / 模型工具 / 音源分离 / 常见问题），页面内不再重复页签 ——
	auto& params = paramsCard.child.at<Id("rvcParamsCol")>();
	auto& tabs = params;
	if (a.rvc_tab_request >= 0) {
		a.rvc_tab_index = std::clamp(a.rvc_tab_request, 0, 3);
		a.rvc_tab_request = -1;
	}
	a.rvc_tab_index = std::clamp(a.rvc_tab_index, 0, 3);
	setVisible(tabs.at<Id("rvcTabConvert")>(), a.rvc_tab_index == 0);
	setVisible(tabs.at<Id("rvcTabTools")>(), a.rvc_tab_index == 1);
	setVisible(tabs.at<Id("rvcTabSep")>(), a.rvc_tab_index == 2);
	setVisible(tabs.at<Id("rvcTabFaq")>(), a.rvc_tab_index == 3);
	{
		const float scroll_h = std::max(220.0f, r.h - fs * 5.0f);
		const auto setup_scroll = [&](auto& scroll) {
			scroll.height = scroll_h;
			scroll.border = false;
			scroll.padding = Mk::wg2::Vec2{fs * 0.10f, fs * 0.10f};
			scroll.spacing = fs * 0.42f;
		};
		setup_scroll(tabs.at<Id("rvcTabConvert"), Id("rvcConvertTabWrap"), Id("rvcConvertScroll")>());
		setup_scroll(tabs.at<Id("rvcTabTools"), Id("rvcToolTabWrap"), Id("rvcToolScroll")>());
		setup_scroll(tabs.at<Id("rvcTabSep"), Id("rvcSepWrap"), Id("rvcSepScroll")>());
		setup_scroll(tabs.at<Id("rvcTabFaq"), Id("rvcFaqWrap"), Id("rvcFaqScroll")>());
	}
	draw_separation(tabs.at<Id("rvcTabSep"), Id("rvcSepWrap"), Id("rvcSepScroll"), Id("rvcSepCol")>(), fs);
	auto& cvt = tabs.at<Id("rvcTabConvert"), Id("rvcConvertTabWrap"), Id("rvcConvertScroll"),
		Id("rvcConvertCol")>();
	cvt.marginX = cvt.spacing = fs * kFormGapEm;

	if (catalog_root_ != a.cfg.rvc_root || catalog_model_ != a.cfg.rvc_model) refresh_inference_models();
	poll_inference_models();
    if (!scanning_catalog_ && catalog_index_ != applied_catalog_index_ && !a.rvc_runner.busy()) {
		a.rvc_runner.unload_model();
		a.cfg.rvc_model = catalog_paths_[catalog_index_];
		a.cfg.rvc_index.clear();
		a.dirty_settings = true;
		catalog_model_ = a.cfg.rvc_model;
		applied_catalog_index_ = catalog_index_;
	}
	auto& model_menu = cvt.at<Id("rvcModelMenu")>();
	model_menu.spacing = fs * kFormGapEm;
	setEnabled(model_menu, !a.rvc_runner.busy());
	setEnabled(model_menu.at<Id("rvcModelUnload")>(), !a.cfg.rvc_model.empty());
	apply_button_style(model_menu.at<Id("rvcModelRefresh")>(), style_secondary(p, fs), fs);
	apply_button_style(model_menu.at<Id("rvcModelUnload")>(), style_secondary(p, fs), fs);
	auto& mode = cvt.at<Id("rvcConvertMode")>();
	style_action_row(mode, fs);
	setEnabled(mode, !a.rvc.running && !dialogs().busy());
	apply_button_style(mode.at<Id("rvcSingleMode")>(), batch_mode_ ? style_secondary(p, fs) : style_primary(p, fs), fs);
	apply_button_style(mode.at<Id("rvcBatchMode")>(), batch_mode_ ? style_primary(p, fs) : style_secondary(p, fs), fs);
	cvt.at<Id("rvcInput")>().label = batch_mode_ ? "输入音频（可多选）" : "输入音频";
	setEnabled(cvt.at<Id("rvcInput")>(), !a.rvc.running);
	setVisible(cvt.at<Id("rvcRecursive")>(), batch_mode_);
	setVisible(cvt.at<Id("rvcOverwrite")>(), batch_mode_);
	setVisible(cvt.at<Id("rvcPickDir")>(), batch_mode_);

	// 路径行按钮样式
	{
		const WidgetStyle path_style = path_button_style(fs);
		mk::styleOf(cvt.at<Id("rvcInput")>().browse_) = path_style;
		mk::styleOf(cvt.at<Id("rvcRoot")>().browse_) = path_style;
		mk::styleOf(cvt.at<Id("rvcModel")>().browse_) = path_style;
		mk::styleOf(cvt.at<Id("rvcIndex")>().browse_) = path_style;
		sizeOf(cvt.at<Id("rvcInput")>()).fixedHEm = 3.15f;
		sizeOf(cvt.at<Id("rvcRoot")>()).fixedHEm = 3.15f;
		sizeOf(cvt.at<Id("rvcModel")>()).fixedHEm = 3.15f;
		sizeOf(cvt.at<Id("rvcIndex")>()).fixedHEm = 3.15f;
		// 批量选项：运行中禁用（避免和进行中的批次参数不一致）
		setEnabled(cvt.at<Id("rvcRecursive")>(), !a.rvc.running);
		setEnabled(cvt.at<Id("rvcOverwrite")>(), !a.rvc.running);
		setEnabled(cvt.at<Id("rvcPickDir")>(), !a.rvc.running);
		apply_button_style(cvt.at<Id("rvcPickDir")>(), style_secondary(p, fs), fs);
		auto& batch_output = cvt.at<Id("rvcBatchOutput")>();
		setVisible(batch_output, batch_mode_);
		auto& batch_path = batch_output.at<Id("rvcBatchOutputPath")>();
		if (batch_path.text != a.cfg.rvc_batch_output_dir) batch_path.setText(a.cfg.rvc_batch_output_dir);
		setEnabled(batch_path, !a.rvc.running);
		auto& batch_browse = batch_output.at<Id("rvcBatchOutputBrowse")>();
		setEnabled(batch_browse, !a.rvc.running);
		apply_button_style(batch_browse, style_secondary(p, fs), fs);
	}

	// 操作按钮
	{
		auto& actions = cvt.at<Id("rvcActions")>();
		auto& run = actions.at<Id("rvcRun")>();
		run.label = a.rvc.running ? "转换中…" : "开始转换";
		setEnabled(run, !speakers_loading_ && !a.rvc.running && a.rvc_can_run());
		apply_button_style(run, style_primary(p, fs), fs);

		auto& cancel = actions.at<Id("rvcCancel")>();
		cancel.label = "取消";
		setEnabled(cancel, a.rvc.running);
		apply_button_style(cancel, style_secondary(p, fs), fs);

		auto& open = actions.at<Id("rvcOpenOut")>();
		open.label = "输出目录";
		apply_button_style(open, soft_button_style(fs, p.hover, rgba(p.text_muted)), fs);
	}

	// —— 模型工具页签：控件显隐/使能 + 输入框回填（路径可编辑，header 里是阴影值）——
	{
		auto& tools = tabs.at<Id("rvcTabTools"), Id("rvcToolTabWrap"), Id("rvcToolScroll"),
			Id("rvcToolCol")>();
		tools.marginX = fs * kFormGapEm;
		tools.spacing = fs * 0.75f;
		auto& merge_group = tools.at<Id("rvcMergeGroup")>();
		auto& extract_group = tools.at<Id("rvcExtractGroup")>();
		auto& info_group = tools.at<Id("rvcInfoGroup")>();
		merge_group.child.spacing = extract_group.child.spacing = info_group.child.spacing = fs * kFormGapEm;
		auto& tool_a = merge_group.child.at<Id("rvcToolA")>();
		mk::styleOf(tool_a.browse_) = path_button_style(fs);
		auto& tool_b = merge_group.child.at<Id("rvcToolB")>();
		mk::styleOf(tool_b.browse_) = path_button_style(fs);
		auto& extract_model = extract_group.child.at<Id("rvcToolExtractModel")>();
		mk::styleOf(extract_model.browse_) = path_button_style(fs);
		sizeOf(tool_a).fixedHEm = 3.15f;
		sizeOf(tool_b).fixedHEm = 3.15f;
		sizeOf(extract_model).fixedHEm = 3.15f;

		auto& merge_out = merge_group.child.at<Id("rvcToolMergeOut")>();
		if (merge_out.text != tool_merge_out_) merge_out.setText(tool_merge_out_);
		auto& extract_out = extract_group.child.at<Id("rvcToolExtractOut")>();
		if (extract_out.text != tool_extract_out_) extract_out.setText(tool_extract_out_);
		auto& info_out = info_group.child.at<Id("rvcToolInfoOut")>();
		if (info_out.text != tool_info_out_) info_out.setText(tool_info_out_);
		auto& merge_info = merge_group.child.at<Id("rvcToolMergeInfo")>();
		if (merge_info.text != tool_merge_info_) merge_info.setText(tool_merge_info_);
		auto& extract_info = extract_group.child.at<Id("rvcToolExtractInfo")>();
		if (extract_info.text != tool_extract_info_) extract_info.setText(tool_extract_info_);

		const bool tool_busy = a.rvc_tool.running;
		auto& tool_actions_row = tools.at<Id("rvcToolActions")>();
		auto& merge_run = tool_actions_row.at<Id("rvcToolMergeRun")>();
		setEnabled(merge_run, !tool_busy && !tool_model_a_.empty() && !tool_model_b_.empty()
			&& !tool_merge_out_.empty());
		apply_button_style(merge_run, style_primary(p, fs), fs);
		auto& extract_run = tool_actions_row.at<Id("rvcToolExtractRun")>();
		const std::string& extract_source =
			tool_extract_model_.empty() ? tool_model_a_ : tool_extract_model_;
		setEnabled(extract_run, !tool_busy && !extract_source.empty() && !tool_extract_out_.empty());
		apply_button_style(extract_run, style_secondary(p, fs), fs);
		auto& tool_cancel = tool_actions_row.at<Id("rvcToolCancel")>();
		setEnabled(tool_cancel, tool_busy);
		apply_button_style(tool_cancel, style_secondary(p, fs), fs);
		setEnabled(merge_group.child.at<Id("rvcToolForce")>(), !tool_busy);
		setEnabled(extract_group.child.at<Id("rvcToolExtractNoHalf")>(), !tool_busy);
		setEnabled(merge_group.child.at<Id("rvcToolMergeSr")>(), !tool_busy);
		setEnabled(merge_group.child.at<Id("rvcToolMergeF0")>(), !tool_busy);
		setEnabled(merge_group.child.at<Id("rvcToolMergeVersion")>(), !tool_busy);
		setEnabled(merge_group.child.at<Id("rvcToolMergeInfo")>(), !tool_busy);
		setEnabled(extract_group.child.at<Id("rvcToolExtractInfo")>(), !tool_busy);
		auto& info_actions = info_group.child.at<Id("rvcToolInfoActions")>();
		auto& show_info = info_actions.at<Id("rvcToolShowInfo")>();
		auto& change_info = info_actions.at<Id("rvcToolChangeInfo")>();
		setEnabled(show_info, !tool_busy && !tool_model_a_.empty());
		setEnabled(change_info, !tool_busy && !tool_model_a_.empty());
		apply_button_style(show_info, style_secondary(p, fs), fs);
		apply_button_style(change_info, style_secondary(p, fs), fs);
	}

	// 结果操作条：试听 / 打开输出目录（固定在参数卡底部；状态在窗口底部状态栏）
	auto& doneRow = paramsCard.child.at<Id("rvcDoneRow")>();
	doneRow.spacing = fs * 0.50f;
	const bool has_result = (a.rvc.done || a.rvc.batch_ok > 0) && !a.rvc.out_path.empty()
		&& path_exists(a.rvc.out_path);
	setVisible(doneRow, has_result);
	if (has_result) {
		setEnabled(doneRow.at<Id("rvcPlay")>(), true);
		apply_button_style(doneRow.at<Id("rvcPlay")>(), style_secondary(p, fs), fs);
		apply_button_style(doneRow.at<Id("rvcOpenDir")>(), style_ghost(p, fs), fs);
	}

	// —— 固定底部操作条（随侧栏子页面切换含义）——
	{
		auto& footer = paramsCard.child.at<Id("rvcFooter")>();
		style_action_row(footer, fs);
		const bool faq = a.rvc_tab_index == 3;
		setVisible(footer, !faq);
		auto& primary = footer.at<Id("rvcFooterPrimary")>();
		auto& secondary = footer.at<Id("rvcFooterSecondary")>();
		auto& cancel = footer.at<Id("rvcFooterCancel")>();
		if (a.rvc_tab_index == 0) {
			primary.label = a.rvc.running ? "转换中…" : "开始转换";
			setEnabled(primary, !speakers_loading_ && !a.rvc.running && a.rvc_can_run());
			primary.onClick = [&a] { a.start_rvc(); };
			secondary.label = "输出目录";
			setEnabled(secondary, true);
			secondary.onClick = [&a] { open_path(a, a.cfg.output_dir); };
			cancel.label = "取消";
			setEnabled(cancel, a.rvc.running);
			cancel.onClick = [&a] { a.cancel_rvc(); };
			setVisible(cvt.at<Id("rvcActions")>(), false);
		} else if (a.rvc_tab_index == 1) {
			auto& tools = tabs.at<Id("rvcTabTools"), Id("rvcToolTabWrap"), Id("rvcToolScroll"), Id("rvcToolCol")>();
			auto& tool_actions = tools.at<Id("rvcToolActions")>();
			auto& merge = tool_actions.at<Id("rvcToolMergeRun")>();
			auto& extract = tool_actions.at<Id("rvcToolExtractRun")>();
			auto& tool_cancel = tool_actions.at<Id("rvcToolCancel")>();
			primary.label = "融合";
			setEnabled(primary, !a.rvc_tool.running && !tool_model_a_.empty() && !tool_model_b_.empty() && !tool_merge_out_.empty());
			primary.onClick = merge.onClick;
			secondary.label = "提取小模型";
			const std::string& extract_source = tool_extract_model_.empty() ? tool_model_a_ : tool_extract_model_;
			setEnabled(secondary, !a.rvc_tool.running && !extract_source.empty() && !tool_extract_out_.empty());
			secondary.onClick = extract.onClick;
			cancel.label = "取消";
			setEnabled(cancel, a.rvc_tool.running);
			cancel.onClick = tool_cancel.onClick;
			setVisible(tool_actions, false);
		} else {
			const bool sep_busy = a.rvc_separation.snapshot().running;
			primary.label = sep_busy ? "分离中…" : "开始分离";
			setEnabled(primary, !sep_busy);
			primary.onClick = [this] { start_separation(); };
			secondary.label = "输出目录";
			setEnabled(secondary, true);
			secondary.onClick = [this] { open_path(*app, path_parent(separation_primary_)); };
			cancel.label = "停止分离";
			setEnabled(cancel, sep_busy);
			cancel.onClick = [&a] { a.rvc_separation.cancel(); };
			setVisible(tabs.at<Id("rvcTabSep"), Id("rvcSepWrap"), Id("rvcSepScroll"), Id("rvcSepCol")>().at<Id("rvcSepActions")>(), false);
		}
		apply_button_style(primary, style_primary(p, fs), fs);
		apply_button_style(secondary, style_secondary(p, fs), fs);
		apply_button_style(cancel, style_secondary(p, fs), fs);
	}

	// 模型切换只提交读取请求。工作线程返回当前模型的说话人信息。
	if (a.cfg.rvc_model != speakers_model_path_) {
		speakers_model_path_ = a.cfg.rvc_model;
		speakers_.clear();
		speaker_items_.clear();
		speaker_item_ptrs_.clear();
		speaker_count_ = 0;
		speakers_error_.clear();
		speaker_index = 0;
		speakers_loading_ = !speakers_model_path_.empty();
		a.request_rvc_speakers(speakers_model_path_);
	}
	if (auto update = a.poll_rvc_speakers()) {
		speakers_loading_ = false;
		if (*update) {
			speaker_count_ = (*update)->speaker_count;
			speakers_ = std::move((*update)->speakers);
			for (const auto& entry : speakers_) {
				speaker_items_.push_back(entry.name + "（id " + std::to_string(entry.id) + "）");
			}
		} else {
			speakers_error_ = update->error();
		}
		for (const auto& item : speaker_items_) speaker_item_ptrs_.push_back(item.c_str());
		if (!speakers_.empty()) {
			int found = -1;
			for (std::size_t i = 0; i < speakers_.size(); ++i) {
				if (speakers_[i].id == a.cfg.rvc_sid) found = static_cast<int>(i);
			}
			speaker_index = found >= 0 ? found : 0;
			a.cfg.rvc_sid = speakers_[static_cast<std::size_t>(speaker_index)].id;
		} else if (speaker_count_ > 0) {
			a.cfg.rvc_sid = std::clamp(a.cfg.rvc_sid, 0, speaker_count_ - 1);
		}
	}

	// —— 说话人控件可见性 / sid 范围 ——
	{
		const bool has_speakers = !speakers_.empty();
		auto& sidHead = cvt.at<Id("rvcSidHead")>();
		auto& sidW = cvt.at<Id("rvcSid")>();
		auto& speakerHead = cvt.at<Id("rvcSpeakerHead")>();
		auto& speakerW = cvt.at<Id("rvcSpeaker")>();
		setVisible(sidHead, !has_speakers);
		setVisible(sidW, !has_speakers);
		setVisible(speakerHead, has_speakers);
		setVisible(speakerW, has_speakers);
		if (has_speakers) {
			speakerW.items = speaker_item_ptrs_.data();
			speakerW.count = static_cast<int>(speaker_item_ptrs_.size());
			if (speaker_index < 0 || speaker_index >= std::max(1, speakerW.count)) speaker_index = 0;
			a.cfg.rvc_sid = speakers_[static_cast<std::size_t>(speaker_index)].id;
			setEnabled(speakerW, !a.rvc.running);
			speakerHead.at<Id("rvcSpeakerValue")>().text =
				"id " + std::to_string(a.cfg.rvc_sid) + " / " + std::to_string(speaker_count_);
		} else {
			const int max_sid = speaker_count_ > 0 ? speaker_count_ - 1 : 2333;
			sidW.mn = 0;
			sidW.mx = max_sid;
			a.cfg.rvc_sid = std::clamp(a.cfg.rvc_sid, 0, max_sid);
			setEnabled(sidW, !speakers_loading_ && !a.rvc.running);
		}
	}

	// —— 半精度三态（持久化 cfg.rvc_use_fp16；实际决策在 runner/lib 内按官方 GPU 规则并打 [audit]）——
	{
		auto& half = cvt.at<Id("rvcHalfMode")>();
		const bool cuda_selected = device_index == 1 || device_index == 2;
		setEnabled(half, cuda_selected && !a.rvc.running);
		set_text_color(half, cuda_selected ? p.text : p.text_dim);
		voc::set_rvc_fp16_preference(cuda_selected && half_mode_index_ == 1);
	}

	// —— 推理进阶：种子 / CUDA 卡号 / 切段覆盖 / 编码器探测（CUDA-only 项在 CPU 下置灰；运行中禁用）——
	{
		auto& adv = cvt.at<Id("rvcAdvanced")>().at<Id("rvcAdvancedCol")>();
		adv.spacing = fs * kFormGapEm;
		auto& seed_row = adv.at<Id("rvcSeedRow")>();
		auto& cuda_row = adv.at<Id("rvcCudaIndexRow")>();
		auto& x_row1 = adv.at<Id("rvcXSegRow1")>();
		auto& x_row2 = adv.at<Id("rvcXSegRow2")>();
		auto& probe_row = adv.at<Id("rvcProbeRow")>();
		const bool idle = !a.rvc.running;
		const bool cuda = device_index == 1 || device_index == 2;
		const bool select_adapter = device_index == 1 || device_index == 3;
		setEnabled(seed_row.at<Id("rvcSeed")>(), idle);
		setEnabled(cuda_row.at<Id("rvcCudaIndex")>(), idle && select_adapter);
		cuda_row.at<Id("rvcCudaIndexLabel")>().text = device_index == 3 ? "DirectML 适配器" : "CUDA 卡号";
		set_text_color(cuda_row.at<Id("rvcCudaIndexLabel")>(), select_adapter ? p.text : p.text_dim);
		setEnabled(x_row1.at<Id("rvcXPad")>(), idle && cuda);
		setEnabled(x_row1.at<Id("rvcXQuery")>(), idle && cuda);
		setEnabled(x_row2.at<Id("rvcXCenter")>(), idle && cuda);
		setEnabled(x_row2.at<Id("rvcXMax")>(), idle && cuda);
		apply_button_style(probe_row.at<Id("rvcProbeFormats")>(), soft_button_style(fs, p.hover, rgba(p.text_muted)), fs);
		setEnabled(probe_row.at<Id("rvcProbeFormats")>(), idle);
	}

	// —— 提示文案（模型信息/半精度说明）——
	{
		auto& hint = cvt.at<Id("rvcHint")>();
		if (speakers_loading_) {
			hint.text = "正在读取模型说话人信息…";
			setVisible(hint, true);
		} else if (!speakers_error_.empty()) {
			hint.text = "读取模型说话人信息失败（仍可运行）：" + speakers_error_;
			set_text_color(hint, p.warning);
		} else if (!speakers_.empty()) {
			hint.text = "该模型声明了 " + std::to_string(speakers_.size()) + " 个说话人（speaker_info）；"
				+ "CUDA 时可勾选半精度 fp16（默认 fp32）。";
			set_text_color(hint, p.text_dim);
		} else if (device_index == 3) {
			hint.text = "DirectML 使用 FP32，模型需配套的 ONNX 资产。";
			set_text_color(hint, p.text_dim);
		} else if (device_index == 1 || device_index == 2) {
			hint.text = "半精度 fp16 三态：auto = 按官方 get_device_dtype_sm 规则自动（显存/算力门槛），"
				"on = 强制、off = 强制 fp32；切段分档默认按显存自动（进阶区可显式覆盖 x_pad/x_query/x_center/x_max）。";
			set_text_color(hint, p.text_dim);
		} else {
			hint.text = "需要 RVC 整合包的 assets（HuBERT + RMVPE）与 .pth 模型；默认 fp32。"
				"CUDA 时可勾选半精度降低显存（需 GPU 构建）。";
			set_text_color(hint, p.text_dim);
		}
	}

	// —— 布局 ——
	layout(root, r);

	// —— Combo → cfg（Combo 无 onChange，用 shadow 比较）——
	if (f0_index != applied_f0_index_) {
		a.cfg.rvc_f0_method = std::clamp(f0_index, 0, 2);
		applied_f0_index_ = f0_index;
		a.dirty_settings = true;
	}
	if (device_index != a.cfg.rvc_device) {
		a.cfg.rvc_device = device_index;
		a.dirty_settings = true;
	}
	if (format_index != applied_format_index_) {
		a.cfg.rvc_output_format = std::clamp(format_index, 0, 5);
		applied_format_index_ = format_index;
		a.dirty_settings = true;
	}
	if (half_mode_index_ != applied_half_mode_index_) {
		const std::string value = half_mode_index_ == 1 ? "on" : (half_mode_index_ == 2 ? "off" : "auto");
		if (a.cfg.rvc_use_fp16 != value) {
			a.cfg.rvc_use_fp16 = value;
			a.dirty_settings = true;
			a.toast(value == "auto" ? "RVC fp16：auto（官方 GPU 规则自动判定；CPU 恒 fp32）"
				: value == "on" ? "RVC fp16：on（强制；CPU/不支持时由 runner 回退并审计）"
				: "RVC fp16：off（强制 fp32）");
		}
		applied_half_mode_index_ = half_mode_index_;
	}
}

} // namespace voc::ui
} // extern "C++"
