// RVC 变声页：左侧资源/参数，右侧运行状态与日志。
// 引擎在 backend/models/torch/rvc/common（合并自 rvc_cpp），转换在 voc::RvcConversion::start_rvc() 的后台线程里跑。
// 页面只做：路径选择 / 参数滑条 / 按钮事件 / 状态展示。
module voc.gui.pages.rvc.page_rvc;
import std;
import mkui;
import voc.audio.buffer.audio_clip;
import voc.gui.components;
import voc.gui.platform;
import voc.gui.theme;

import voc.foundation.paths;
import voc.foundation.text;

extern "C++" {
namespace voc::ui {
using Mk::ui::operator""_id;

using namespace Mk::wg2;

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


void RvcPage::load_defaults() {
	auto& a = *service_;
	device_index = applied_device_ = a.settings.cfg.rvc_device;
	batch_mode_ = !a.rvc_inputs.empty() || is_directory(a.rvc_input);

	// —— 外层两列：左参数 / 右状态（1.25 : 1.0）——
	f0_index = std::clamp(a.settings.cfg.rvc_f0_method, 0, 2);
	applied_f0_index_ = f0_index;
	half_mode_index_ = a.settings.cfg.rvc_use_fp16 == "on" ? 1 : (a.settings.cfg.rvc_use_fp16 == "off" ? 2 : 0);
	applied_half_mode_index_ = half_mode_index_;
	format_index = std::clamp(a.settings.cfg.rvc_output_format, 0, 5);
	applied_format_index_ = format_index;
	separation_models_ = service_->settings.cfg.gsv_uvr.empty() ? std::string{} : path_join(service_->settings.cfg.gsv_uvr, "roformer");
	if (!is_directory(separation_models_))
		separation_models_ = path_join(AppConfig::auto_gsv_uvr(), "roformer");
	if (!is_directory(separation_models_))
		separation_models_ = path_join(service_->settings.cfg.rvc_root, "assets/pymss_weights");
	separation_primary_ = path_join(path_join(service_->settings.cfg.output_dir, "rvc"), "separation");
    refresh_inference_models();
    faq_->submit([root = a.settings.cfg.rvc_root](std::stop_token) { return faq_text(root); });
}

void RvcPage::connect(RvcConversion& service, DialogService& files) {
    service_ = &service;
    files_ = &files;
    ready_ = ui.events().on<WorkspaceReady>([this](const auto&) { load_defaults(); });
    active_ = ui.events().on<ActivePage>([this](const auto& page) {
        if (page.destination == destination) refresh();
    });
    auto& a = *service_;
    ui.root().marginX = 0.0f;
	ui.root().marginY = 0.0f;
	setStretch(ui["rvcParamsCard"_id], 1.0f);

	// ============================ 左：输入 / 资源 / 参数 ============================
	{
		auto& card = ui["rvcParamsCard"_id];
		// —— 左卡切换由顶部导航驱动（转换 / 模型工具 / 音源分离 / 常见问题）——
		auto& tabs = card["rvcParamsBody"_id]["rvcParamsCol"_id];
        auto grow = [](auto& tab, auto& wrap) {
            setStretch(tab, 1.f);
            setStretch(wrap, 1.f);
        };
        grow(tabs["rvcTabConvert"_id], ui.find("rvcConvertTabWrap"_id));
        grow(tabs["rvcTabTools"_id], ui.find("rvcToolTabWrap"_id));
        grow(tabs["rvcTabSep"_id], ui.find("rvcSepWrap"_id));
        grow(tabs["rvcTabFaq"_id], ui.find("rvcFaqWrap"_id));
		// 页面切换容器只负责显隐，内边距留给外层卡片与滚动区。
		card["rvcParamsBody"_id].marginX = card["rvcParamsBody"_id].marginY = 0.0f;
		tabs.marginX = tabs.marginY = 0.0f;
		setup_separation();
		setup_conversion();
		setup_model_tools();
	}

	// 结果操作条：试听 / 打开输出目录（固定在参数卡底部；状态在窗口底部状态栏）
	{
		auto& doneRow = ui["rvcParamsCard"_id]["rvcParamsBody"_id]["rvcDoneRow"_id];
		doneRow["rvcPlay"_id].onClick([&a] {
			if (a.rvc.out_path.empty() || !path_exists(a.rvc.out_path)) {
				a.settings.feedback.toast("还没有可试听的结果");
				return;
			}
			if (a.history.player.play(a.rvc.out_path)) {
				a.settings.feedback.toast("试听 · RVC 结果");
			} else {
				a.settings.feedback.toast("无法播放结果文件");
			}
		});
		doneRow["rvcOpenDir"_id].onClick([&a] { open_path(a.settings.log, a.settings.feedback, path_parent(a.rvc.out_path)); });
		setVisible(doneRow, false);
	}
}

void RvcPage::refresh() {
    if (auto result = faq_->poll(); result && result->first)
        ui.find("rvcFaqText"_id).text = std::move(*result->first);
	voc::RvcConversion& a = *service_;

	// —— Combo → cfg（Combo 无 onChange，用 shadow 比较）——
	if (f0_index != applied_f0_index_) {
		a.settings.cfg.rvc_f0_method = std::clamp(f0_index, 0, 2);
		applied_f0_index_ = f0_index;
		a.settings.dirty_settings = true;
	}
	if (device_index != applied_device_) {
		a.settings.cfg.rvc_device = device_index;
		a.settings.dirty_settings = true;
	}
	if (format_index != applied_format_index_) {
		a.settings.cfg.rvc_output_format = std::clamp(format_index, 0, 5);
		applied_format_index_ = format_index;
		a.settings.dirty_settings = true;
	}
	if (half_mode_index_ != applied_half_mode_index_) {
		const std::string value = half_mode_index_ == 1 ? "on" : (half_mode_index_ == 2 ? "off" : "auto");
		if (a.settings.cfg.rvc_use_fp16 != value) {
			a.settings.cfg.rvc_use_fp16 = value;
			a.settings.dirty_settings = true;
			a.settings.feedback.toast(value == "auto" ? "RVC fp16：auto（官方 GPU 规则自动判定；CPU 恒 fp32）"
				: value == "on" ? "RVC fp16：on（强制；CPU/不支持时由 runner 回退并审计）"
				: "RVC fp16：off（强制 fp32）");
		}
		applied_half_mode_index_ = half_mode_index_;
	}
	device_index = applied_device_ = a.settings.cfg.rvc_device;
	const float fs = metrics::fontSize();
	const Palette& p = pal();

	ui.root().spacing = fs * 0.90f;
	auto& paramsCard = ui["rvcParamsCard"_id];
	style_card(paramsCard, fs);
	auto& body = paramsCard["rvcParamsBody"_id];
	body.spacing = fs * kFormGapEm;

	// —— 左卡内容：由顶部导航切换（转换 / 模型工具 / 音源分离 / 常见问题），页面内不再重复页签 ——
	auto& tabs = body["rvcParamsCol"_id];
	setVisible(tabs["rvcTabConvert"_id], tab_index == 0);
	setVisible(tabs["rvcTabTools"_id], tab_index == 1);
	setVisible(tabs["rvcTabSep"_id], tab_index == 2);
	setVisible(tabs["rvcTabFaq"_id], tab_index == 3);
	setVisible(body["rvcActions"_id], tab_index == 0);
	setVisible(body["rvcToolActions"_id], tab_index == 1);
	setVisible(body["rvcSepActions"_id], tab_index == 2);
	{
		setStretch(tabs, 1.f);
		const auto setup_scroll = [&](auto& scroll) {
			scroll.height = fs * 3.f;
            setStretch(scroll, 1.f);
			scroll.border = false;
			scroll.padding = Mk::wg2::Vec2{fs * 0.10f, fs * 0.10f};
			scroll.spacing = fs * 0.42f;
		};
		setup_scroll(tabs["rvcTabConvert"_id]["rvcConvertTabWrap"_id]["rvcConvertScroll"_id]);
		setup_scroll(tabs["rvcTabTools"_id]["rvcToolTabWrap"_id]["rvcToolScroll"_id]);
		setup_scroll(tabs["rvcTabSep"_id]["rvcSepWrap"_id]["rvcSepScroll"_id]);
		setup_scroll(tabs["rvcTabFaq"_id]["rvcFaqWrap"_id]["rvcFaqScroll"_id]);
	}
	draw_separation(fs);
	auto& cvt = tabs["rvcTabConvert"_id]["rvcConvertTabWrap"_id]["rvcConvertScroll"_id]["rvcConvertCol"_id];
	cvt.marginX = cvt.spacing = fs * kFormGapEm;

	if (catalog_root_ != a.settings.cfg.rvc_root || catalog_model_ != a.settings.cfg.rvc_model) refresh_inference_models();
	poll_inference_models();
    if (!scanning_catalog_ && catalog_index_ != applied_catalog_index_ && !a.rvc_runner.busy()) {
		a.rvc_runner.unload_model();
		a.settings.cfg.rvc_model = catalog_paths_[catalog_index_];
		a.settings.cfg.rvc_index.clear();
		a.settings.dirty_settings = true;
		catalog_model_ = a.settings.cfg.rvc_model;
		applied_catalog_index_ = catalog_index_;
	}
	auto& model_menu = cvt["rvcModelMenu"_id];
	model_menu.spacing = fs * kFormGapEm;
	setEnabled(model_menu, !a.rvc_runner.busy());
	setEnabled(model_menu["rvcModelUnload"_id], !a.settings.cfg.rvc_model.empty());
	apply_button_style(model_menu["rvcModelRefresh"_id], style_secondary(p, fs), fs);
	apply_button_style(model_menu["rvcModelUnload"_id], style_secondary(p, fs), fs);
	auto& mode = cvt["rvcConvertMode"_id];
	style_action_row(mode, fs);
	setEnabled(mode, !a.rvc.running && !files_->busy());
	apply_button_style(mode["rvcSingleMode"_id], batch_mode_ ? style_secondary(p, fs) : style_primary(p, fs), fs);
	apply_button_style(mode["rvcBatchMode"_id], batch_mode_ ? style_primary(p, fs) : style_secondary(p, fs), fs);
	cvt["rvcInput"_id].label = batch_mode_ ? "输入音频（可多选）" : "输入音频";
	setEnabled(cvt["rvcInput"_id], !a.rvc.running);
	setVisible(cvt["rvcRecursive"_id], batch_mode_);
	setVisible(cvt["rvcOverwrite"_id], batch_mode_);
	setVisible(cvt["rvcPickDir"_id], batch_mode_);

	// 路径与输入选项
	{
		setSizeOverrides(cvt["rvcInput"_id], {.fixedHEm = 3.15f});
		setSizeOverrides(cvt["rvcRoot"_id], {.fixedHEm = 3.15f});
		setSizeOverrides(cvt["rvcModel"_id], {.fixedHEm = 3.15f});
		setSizeOverrides(cvt["rvcIndex"_id], {.fixedHEm = 3.15f});
		// 批量选项：运行中禁用（避免和进行中的批次参数不一致）
		setEnabled(cvt["rvcRecursive"_id], !a.rvc.running);
		setEnabled(cvt["rvcOverwrite"_id], !a.rvc.running);
		setEnabled(cvt["rvcPickDir"_id], !a.rvc.running);
		apply_button_style(cvt["rvcPickDir"_id], style_secondary(p, fs), fs);
		auto& batch_output = cvt["rvcBatchOutput"_id];
		setVisible(batch_output, batch_mode_);
		auto& batch_path = batch_output["rvcBatchOutputPath"_id];
		if (batch_path.text != a.settings.cfg.rvc_batch_output_dir) batch_path.setText(a.settings.cfg.rvc_batch_output_dir);
		setEnabled(batch_path, !a.rvc.running);
		auto& batch_browse = batch_output["rvcBatchOutputBrowse"_id];
		setEnabled(batch_browse, !a.rvc.running);
		apply_button_style(batch_browse, style_secondary(p, fs), fs);
	}

	// 操作按钮
	{
		auto& actions = body["rvcActions"_id];
		style_action_row(actions, fs);
		auto& run = actions["rvcRun"_id];
		run.label = a.rvc.running ? "转换中…" : "开始转换";
		setEnabled(run, !speakers_loading_ && !a.rvc.running && a.available());
		apply_button_style(run, style_primary(p, fs), fs);

		auto& cancel = actions["rvcCancel"_id];
		cancel.label = "取消";
		setEnabled(cancel, a.rvc.running);
		apply_button_style(cancel, style_secondary(p, fs), fs);

		auto& open = actions["rvcOpenOut"_id];
		open.label = "输出目录";
		apply_button_style(open, style_secondary(p, fs), fs);
	}

	// —— 模型工具页签：控件显隐/使能 + 输入框回填（路径可编辑，header 里是阴影值）——
	{
		auto& tools = tabs["rvcTabTools"_id]["rvcToolTabWrap"_id]["rvcToolScroll"_id]["rvcToolCol"_id];
		tools.marginX = fs * kFormGapEm;
		tools.spacing = fs * 0.75f;
		auto& merge_group = tools["rvcMergeGroup"_id];
		auto& merge = merge_group["rvcMergeToolBody"_id];
		auto& extract_group = tools["rvcExtractGroup"_id];
		auto& extract = extract_group["rvcExtractToolBody"_id];
		auto& info_group = tools["rvcInfoGroup"_id];
		auto& info = info_group["rvcInfoToolBody"_id];
		merge.spacing = extract.spacing = info.spacing = fs * kFormGapEm;
		auto& tool_a = merge["rvcToolA"_id];
		auto& tool_b = merge["rvcToolB"_id];
		auto& extract_model = extract["rvcToolExtractModel"_id];
		setSizeOverrides(tool_a, {.fixedHEm = 3.15f});
		setSizeOverrides(tool_b, {.fixedHEm = 3.15f});
		setSizeOverrides(extract_model, {.fixedHEm = 3.15f});

		auto& merge_out = merge["rvcToolMergeOut"_id];
		if (merge_out.text != tool_merge_out_) merge_out.setText(tool_merge_out_);
		auto& extract_out = extract["rvcToolExtractOut"_id];
		if (extract_out.text != tool_extract_out_) extract_out.setText(tool_extract_out_);
		auto& info_out = info["rvcToolInfoOut"_id];
		if (info_out.text != tool_info_out_) info_out.setText(tool_info_out_);
		auto& merge_info = merge["rvcToolMergeInfo"_id];
		if (merge_info.text != tool_merge_info_) merge_info.setText(tool_merge_info_);
		auto& extract_info = extract["rvcToolExtractInfo"_id];
		if (extract_info.text != tool_extract_info_) extract_info.setText(tool_extract_info_);

		const bool tool_busy = a.tools.rvc_tool.running;
		auto& tool_actions_row = body["rvcToolActions"_id];
		style_action_row(tool_actions_row, fs);
		auto& merge_run = tool_actions_row["rvcToolMergeRun"_id];
		setEnabled(merge_run, !tool_busy && !tool_model_a_.empty() && !tool_model_b_.empty()
			&& !tool_merge_out_.empty());
		apply_button_style(merge_run, style_primary(p, fs), fs);
		auto& extract_run = tool_actions_row["rvcToolExtractRun"_id];
		const std::string& extract_source =
			tool_extract_model_.empty() ? tool_model_a_ : tool_extract_model_;
		setEnabled(extract_run, !tool_busy && !extract_source.empty() && !tool_extract_out_.empty());
		apply_button_style(extract_run, style_secondary(p, fs), fs);
		auto& tool_cancel = tool_actions_row["rvcToolCancel"_id];
		setEnabled(tool_cancel, tool_busy);
		apply_button_style(tool_cancel, style_secondary(p, fs), fs);
		setEnabled(merge["rvcToolForce"_id], !tool_busy);
		setEnabled(extract["rvcToolExtractNoHalf"_id], !tool_busy);
		setEnabled(merge["rvcToolMergeSr"_id], !tool_busy);
		setEnabled(merge["rvcToolMergeF0"_id], !tool_busy);
		setEnabled(merge["rvcToolMergeVersion"_id], !tool_busy);
		setEnabled(merge["rvcToolMergeInfo"_id], !tool_busy);
		setEnabled(extract["rvcToolExtractInfo"_id], !tool_busy);
		auto& info_actions = info["rvcToolInfoActions"_id];
		auto& show_info = info_actions["rvcToolShowInfo"_id];
		auto& change_info = info_actions["rvcToolChangeInfo"_id];
		setEnabled(show_info, !tool_busy && !tool_model_a_.empty());
		setEnabled(change_info, !tool_busy && !tool_model_a_.empty());
		apply_button_style(show_info, style_secondary(p, fs), fs);
		apply_button_style(change_info, style_secondary(p, fs), fs);
	}

	// 结果操作条：试听 / 打开输出目录（固定在参数卡底部；状态在窗口底部状态栏）
	auto& doneRow = body["rvcDoneRow"_id];
	doneRow.spacing = fs * 0.50f;
	const bool has_result = (a.rvc.done || a.rvc.batch_ok > 0) && !a.rvc.out_path.empty();
	setVisible(doneRow, has_result);
	if (has_result) {
		setEnabled(doneRow["rvcPlay"_id], true);
		apply_button_style(doneRow["rvcPlay"_id], style_secondary(p, fs), fs);
		apply_button_style(doneRow["rvcOpenDir"_id], style_ghost(p, fs), fs);
	}

	// 模型切换只提交读取请求。工作线程返回当前模型的说话人信息。
	if (a.settings.cfg.rvc_model != speakers_model_path_) {
		speakers_model_path_ = a.settings.cfg.rvc_model;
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
				if (speakers_[i].id == a.settings.cfg.rvc_sid) found = static_cast<int>(i);
			}
			speaker_index = found >= 0 ? found : 0;
			a.settings.cfg.rvc_sid = speakers_[static_cast<std::size_t>(speaker_index)].id;
		} else if (speaker_count_ > 0) {
			a.settings.cfg.rvc_sid = std::clamp(a.settings.cfg.rvc_sid, 0, speaker_count_ - 1);
		}
	}

	// —— 说话人控件可见性 / sid 范围 ——
	{
		const bool has_speakers = !speakers_.empty();
		auto& sidHead = cvt["rvcSidHead"_id];
		auto& sidW = cvt["rvcSid"_id];
		auto& speakerHead = cvt["rvcSpeakerHead"_id];
		auto& speakerW = cvt["rvcSpeaker"_id];
		setVisible(sidHead, !has_speakers);
		setVisible(sidW, !has_speakers);
		setVisible(speakerHead, has_speakers);
		setVisible(speakerW, has_speakers);
		if (has_speakers) {
			speakerW.items = speaker_item_ptrs_.data();
			speakerW.count = static_cast<int>(speaker_item_ptrs_.size());
			if (speaker_index < 0 || speaker_index >= speakerW.count.get()) speaker_index = 0;
			a.settings.cfg.rvc_sid = speakers_[static_cast<std::size_t>(speaker_index)].id;
			setEnabled(speakerW, !a.rvc.running);
			speakerHead["rvcSpeakerValue"_id].text =
				"id " + std::to_string(a.settings.cfg.rvc_sid) + " / " + std::to_string(speaker_count_);
		} else {
			const int max_sid = speaker_count_ > 0 ? speaker_count_ - 1 : 2333;
			sidW.mn = 0;
			sidW.mx = max_sid;
			a.settings.cfg.rvc_sid = std::clamp(a.settings.cfg.rvc_sid, 0, max_sid);
			setEnabled(sidW, !speakers_loading_ && !a.rvc.running);
		}
	}

	// —— 半精度三态（持久化 cfg.rvc_use_fp16；请求直接携带该值，实际决策在服务/lib 内按官方 GPU 规则并打 [audit]）——
	{
		auto& half = cvt["rvcHalfMode"_id];
		const bool cuda_selected = device_index == 1 || device_index == 2;
		setEnabled(half, cuda_selected && !a.rvc.running);
		set_text_color(half, cuda_selected ? p.text : p.text_dim);
	}

	// —— 推理进阶：种子 / CUDA 卡号 / 切段覆盖 / 编码器探测（CUDA-only 项在 CPU 下置灰；运行中禁用）——
	{
		auto& adv = cvt["rvcAdvanced"_id]["rvcAdvancedCol"_id];
		adv.spacing = fs * kFormGapEm;
		auto& seed_row = adv["rvcSeedRow"_id];
		auto& cuda_row = adv["rvcCudaIndexRow"_id];
		auto& x_row1 = adv["rvcXSegRow1"_id];
		auto& x_row2 = adv["rvcXSegRow2"_id];
		auto& probe_row = adv["rvcProbeRow"_id];
		const bool idle = !a.rvc.running;
		const bool cuda = device_index == 1 || device_index == 2;
		const bool select_adapter = device_index == 1 || device_index == 3;
		setEnabled(seed_row["rvcSeed"_id], idle);
		setEnabled(cuda_row["rvcCudaIndex"_id], idle && select_adapter);
		cuda_row["rvcCudaIndexLabel"_id].text = device_index == 3 ? "DirectML 适配器" : "CUDA 卡号";
		set_text_color(cuda_row["rvcCudaIndexLabel"_id], select_adapter ? p.text : p.text_dim);
		setEnabled(x_row1["rvcXPad"_id], idle && cuda);
		setEnabled(x_row1["rvcXQuery"_id], idle && cuda);
		setEnabled(x_row2["rvcXCenter"_id], idle && cuda);
		setEnabled(x_row2["rvcXMax"_id], idle && cuda);
		apply_button_style(probe_row["rvcProbeFormats"_id], soft_button_style(fs, p.hover, rgba(p.text_muted)), fs);
		setEnabled(probe_row["rvcProbeFormats"_id], idle);
	}

	// —— 提示文案（模型信息/半精度说明）——
	{
		auto& hint = cvt["rvcHint"_id];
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

}

} // namespace voc::ui
} // extern "C++"
