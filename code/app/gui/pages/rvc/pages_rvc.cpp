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

PageStatus RvcPage::status() {
    const auto& p = pal();
    PageStatus s;
    s.dot = rgba(p.text_dim);
    switch (tab_index) {
    case 0: {   // 变声
        const RvcState& rvc = conversion().rvc;
        if (rvc.active()) {
            s.busy = true;
            s.dot = rgba(p.accent);
            s.progress = animate_progress(ui.find("rvcTabConvert"_id).progress, rvc.progress);
            s.text = rvc.phase;
        } else if (rvc.failed) {
            s.dot = rgba(p.danger);
            s.text = "RVC 变声失败";
            if (!rvc.error.empty()) s.text += " · " + rvc.error.substr(0, rvc.error.find('\n'));
        } else if (rvc.done) {
            s.dot = rgba(p.success);
            s.text = rvc.summary.empty() ? "RVC 变声完成" : rvc.summary;
        } else {
            s.text = "RVC 变声 · 选择输入与模型后开始";
        }
        break;
    }
    case 1: {   // 模型工具
        const RvcToolState& tool = tools().rvc_tool;
        if (tool.active()) {
            s.busy = true;
            s.dot = rgba(p.accent);
            s.progress = animate_progress(ui.find("rvcTabTools"_id).progress, tool.progress);
            s.text = "模型工具 · " + tool.phase;
        } else if (tool.failed) {
            s.dot = rgba(p.danger);
            s.text = "模型工具失败";
            if (!tool.error.empty()) s.text += " · " + tool.error.substr(0, tool.error.find('\n'));
        } else if (tool.done) {
            s.dot = rgba(p.success);
            s.text = tool.summary.empty() ? "模型工具完成" : tool.summary;
        } else {
            s.text = "模型工具 · 融合 / 提取小模型";
        }
        break;
    }
    case 2: {
        const auto separation = ui.find("rvcTabSep"_id).job.snapshot();
        // R16：状态自带任务身份。空闲时标注「上次任务」，避免切换模型/目录后把旧结果当成当前选择。
        const std::string source = separation.source.empty()
            ? std::string()
            : separation.running
                ? " · " + separation.source
                : std::format(" · 上次任务 {}（第 {} 次）", separation.source, separation.generation);
        if (separation.running) {
            s.busy = true;
            s.dot = rgba(p.accent);
            s.progress = separation.progress;
            s.text = (separation.message.empty() ? std::string("音源分离中") : separation.message) + source;
        } else if (!separation.error.empty()) {
            s.dot = rgba(p.danger);
            s.text = "音源分离失败" + source + " · " + separation.error.substr(0, separation.error.find('\n'));
        } else if (!separation.message.empty()) {
            s.dot = rgba(p.success);
            s.text = separation.message + source;
        } else {
            s.text = "音源分离 · 选择输入后开始";
        }
        break;
    }
    default:
        s.text = "常见问题 · RVC 使用与报错";
        break;
    }
    return s;
}

Monitor RvcPage::monitor() const {
    if (tab_index == 3) return {};
    const auto& cfg = prefs.cfg;
    if (tab_index == 1) {
        const auto& t = tools().rvc_tool;
        return {"模型处理", t.phase, {{
            {"耗时", std::format("{:.2f} 秒", t.elapsed_seconds)},
            {"状态", t.running ? "运行中" : t.done ? "已完成" : t.failed ? "失败" : "未开始"},
            {"产物", t.out_path.empty() ? "暂无" : "已写入"}
        }}, &t.lines, &rvc_tools[0]};
    }
    if (tab_index == 2) {
        auto task = ui.find("rvcTabSep"_id).job.snapshot();
        // R16：展示任务身份（来源 + 代次）；本任务输出数来自状态，不再拿全局结果数充数。
        const std::string source = task.source.empty()
            ? std::string("暂无")
            : task.running
                ? task.source
                : std::format("上次任务 · {}（第 {} 次）", task.source, task.generation);
        return {"音源分离", !task.error.empty() ? task.error : task.message.empty() ? "待命" : task.message, {{
            {"进度", std::format("{:.0f}%", task.progress * 100.f)},
            {"任务", task.running ? "运行中" : "空闲"},
            {"来源", source},
            {"本任务输出", std::to_string(task.outputs)}
        }}, &prefs.log.log_lines, &rvc_output};
    }
    {
        const auto& v = conversion().rvc;
        return {"文件变声", v.phase, {{
            {"变调", std::format("{:+} 半音", cfg.rvc_pitch)},
            {"音频时长", std::format("{:.1f} 秒", v.audio_seconds)},
            {"耗时", std::format("{:.2f} 秒", v.elapsed_seconds)}
        }}, &v.lines, &rvc_output};
    }
}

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


void RvcPage::init() {
    auto& card = ui["rvcParamsCard"_id];
    setStretch(card, 1.f);
    auto& body = card["rvcParamsBody"_id];
    auto tab = [this](auto& panel, int index) {
        setStretch(panel, 1.f);
        setVisibleFn(panel, [this, index] { return tab_index == index; });
    };
    auto& convert = body["rvcTabConvert"_id];
    tab(convert, 0);
    tab(body["rvcTabTools"_id], 1);
    tab(body["rvcTabSep"_id], 2);
    tab(body["rvcTabFaq"_id], 3);
    convert.init();
    body["rvcTabTools"_id].init();
    body["rvcTabSep"_id].init();
    ready = ui.events().on<WorkspaceReady>([&convert](const auto&) { convert.load_defaults(); });
}

void RvcPage::refresh() {
    const float fs = metrics::fontSize();
    auto& card = ui["rvcParamsCard"_id];
    style_card(card, fs);
    auto& body = card["rvcParamsBody"_id];
    auto configure = [fs](auto& wrap, auto key) {
        setStretch(wrap, 1.f);
        auto& scroll = wrap[key];
        scroll.height = fs * 3.f;
        setStretch(scroll, 1.f);
        scroll.border = false;
        scroll.padding = Vec2{fs * .1f, fs * .1f};
        scroll.spacing = fs * .42f;
    };
    if (tab_index == 0) {
        auto& panel = body["rvcTabConvert"_id];
        configure(panel.root["rvcConvertTabWrap"_id], "rvcConvertScroll"_id);
        panel.refresh(fs);
    } else if (tab_index == 1) {
        auto& panel = body["rvcTabTools"_id];
        configure(panel.root["rvcToolTabWrap"_id], "rvcToolScroll"_id);
        panel.refresh(fs);
    } else if (tab_index == 2) {
        auto& panel = body["rvcTabSep"_id];
        configure(panel.root["rvcSepWrap"_id], "rvcSepScroll"_id);
        panel.refresh(fs);
    } else {
        auto& faq = body["rvcTabFaq"_id];
        configure(faq.root, "rvcFaqScroll"_id);
        faq.refresh();
    }
}

void ConversionPanel::load_defaults() {
    const auto& mode = conversion.settings.cfg.rvc_use_fp16;
    form()["rvcHalfMode"_id].index =
        mode == "on" ? 1 : mode == "off" ? 2 : 0;
}

void ConversionPanel::refresh(float fs) {
    auto& a = conversion;
    const auto& p = pal();
    const int device_index = a.settings.cfg.rvc_device;
    auto& body = root;
    body.spacing = fs * kFormGapEm;
    auto& cvt = form();
    const bool batch_mode = input().batch_mode;
    auto& speaker = cvt["rvcSpeaker"_id];
    speaker.refresh(a.settings.cfg);
    auto& picker = cvt["rvcModelMenu"_id]["rvcModelPreset"_id];
    picker.refresh(a);
	cvt.marginX = cvt.spacing = fs * kFormGapEm;

	auto& model_menu = cvt["rvcModelMenu"_id];
	model_menu.spacing = fs * kFormGapEm;
	setEnabled(model_menu, !a.rvc_runner.busy());
    setEnabled(picker, !picker.scanning);
	setEnabled(model_menu["rvcModelUnload"_id], !a.settings.cfg.rvc_model.empty());
	apply_button_style(model_menu["rvcModelRefresh"_id], style_secondary(p, fs), fs);
	apply_button_style(model_menu["rvcModelUnload"_id], style_secondary(p, fs), fs);
	auto& mode = cvt["rvcConvertMode"_id];
	style_action_row(mode, fs);
	setEnabled(mode, !a.rvc.running && !files.busy());
	apply_button_style(mode["rvcSingleMode"_id], batch_mode ? style_secondary(p, fs) : style_primary(p, fs), fs);
	apply_button_style(mode["rvcBatchMode"_id], batch_mode ? style_primary(p, fs) : style_secondary(p, fs), fs);
	cvt["rvcInput"_id].label = batch_mode ? "输入音频（可多选）" : "输入音频";
	setEnabled(cvt["rvcInput"_id], !a.rvc.running);
    setEnabled(cvt["rvcRoot"_id], !a.rvc.running);
    setEnabled(cvt["rvcModel"_id], !a.rvc.running);
    setEnabled(cvt["rvcIndex"_id], !a.rvc.running);
    cvt["rvcIndex"_id].showOpen = !a.settings.cfg.rvc_index.empty();
	setVisible(cvt["rvcRecursive"_id], batch_mode);
	setVisible(cvt["rvcOverwrite"_id], batch_mode);
	setVisible(cvt["rvcPickDir"_id], batch_mode);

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
		setVisible(batch_output, batch_mode);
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
		setEnabled(run, !speaker.loading && !a.rvc.running && a.available(input().active()));
		apply_button_style(run, style_primary(p, fs), fs);

		auto& cancel = actions["rvcCancel"_id];
		cancel.label = "取消";
		setEnabled(cancel, a.rvc.running);
		apply_button_style(cancel, style_secondary(p, fs), fs);

		auto& open = actions["rvcOpenOut"_id];
		open.label = "输出目录";
		apply_button_style(open, style_secondary(p, fs), fs);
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

	// —— 说话人控件可见性 / sid 范围 ——
	{
		const bool has_speakers = !speaker.ids.empty();
		auto& sidHead = cvt["rvcSidHead"_id];
		auto& sidW = cvt["rvcSid"_id];
		auto& speakerHead = cvt["rvcSpeakerHead"_id];
		auto& speakerW = cvt["rvcSpeaker"_id];
		setVisible(sidHead, !has_speakers);
		setVisible(sidW, !has_speakers);
		setVisible(speakerHead, has_speakers);
		setVisible(speakerW, has_speakers);
		if (has_speakers) {
			setEnabled(speakerW, !a.rvc.running);
			speakerHead["rvcSpeakerValue"_id].text =
				"id " + std::to_string(a.settings.cfg.rvc_sid) + " / " + std::to_string(speaker.count);
		} else {
			const int max_sid = speaker.count > 0 ? speaker.count - 1 : 2333;
			sidW.mn = 0;
			sidW.mx = max_sid;
			if (!speaker.loading) a.settings.cfg.rvc_sid = std::clamp(a.settings.cfg.rvc_sid, 0, max_sid);
			setEnabled(sidW, !speaker.loading && !a.rvc.running);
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
		if (speaker.loading) {
			hint.text = "正在读取模型说话人信息…";
			setVisible(hint, true);
		} else if (!speaker.error.empty()) {
			hint.text = "读取模型说话人信息失败（仍可运行）：" + speaker.error;
			set_text_color(hint, p.warning);
		} else if (!speaker.ids.empty()) {
			hint.text = "该模型声明了 " + std::to_string(speaker.ids.size()) + " 个说话人（speaker_info）；"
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
