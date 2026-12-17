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
import voc.inference.service.rvc.model_tools;


import voc.foundation.paths;
import voc.foundation.text;

extern "C++" {
namespace voc::ui {
using Mk::ui::operator""_id;

using namespace Mk::wg2;

namespace {
// 模型工具下拉（索引 ↔ 值；0 索引是「自动」）
const char* const kToolSrItems[4] = {"自动（按权重推断）", "32000 Hz", "40000 Hz", "48000 Hz"};
const int kToolSrValues[4] = {0, 32000, 40000, 48000};
const char* const kToolF0Items[3] = {"自动（按 NSF 结构推断）", "f0 = 0", "f0 = 1"};
const int kToolF0Values[3] = {-1, 0, 1};
const char* const kToolVersionItems[3] = {"自动（按权重/元数据）", "v1", "v2"};

std::string tool_sr_option(int index) {
	const int value = (index >= 0 && index < 4) ? kToolSrValues[index] : 0;
	return value == 0 ? std::string{} : std::to_string(value);
}
int tool_f0_value(int index) { return (index >= 0 && index < 3) ? kToolF0Values[index] : -1; }
std::string tool_version_option(int index) {
	if (index == 1) return "v1";
	if (index == 2) return "v2";
	return {};
}

using ExtractLogOptions = ModelToolsPanel::ExtractLogOptions;
std::optional<ExtractLogOptions> extract_options_from_log(const std::string& checkpoint) {
	const auto log = to_path(checkpoint).parent_path() / "train.log";
	std::ifstream stream(log, std::ios::binary);
	if (!stream) return std::nullopt;
	static const std::regex sample_rate(R"log(["']sample_rate["']\s*:\s*["']?(32k|40k|48k|32000|40000|48000)["']?\s*[,}])log");
	static const std::regex pitch(R"log(["']if_f0["']\s*:\s*["']?(0|1|True|False|true|false)["']?\s*[,}])log");
	static const std::regex version(R"log(["']version["']\s*:\s*["'](v1|v2)["']\s*[,}])log");
	for (int line_number = 0; line_number < 16; ++line_number) {
		std::string line;
		if (!std::getline(stream, line)) break;
		std::smatch sr_match;
		std::smatch f0_match;
		std::smatch version_match;
		if (!std::regex_search(line, sr_match, sample_rate) || !std::regex_search(line, f0_match, pitch)) continue;
		const auto sr = sr_match[1].str();
		const auto uses_f0 = f0_match[1].str();
		const bool v2 = std::regex_search(line, version_match, version) && version_match[1] == "v2";
		return ExtractLogOptions{sr.starts_with("32") ? 1 : sr.starts_with("40") ? 2 : 3,
			uses_f0 == "0" || uses_f0 == "False" || uses_f0 == "false" ? 1 : 2, v2 ? 2 : 1};
	}
	return std::nullopt;
}

// 模型工具的产物是推理权重，默认与 RVC 默认加载目录一致（<rvc_root>/models）。
std::string default_tool_output(const std::string& output_dir, const std::string& model_path,
	const std::string& suffix) {
	std::string stem = path_stem(model_path);
	if (stem.empty()) stem = "model";
	const std::string dir = output_dir.empty() ? std::string{"."} : output_dir;
	return path_join(dir, stem + suffix + ".pth");
}

}

void ModelToolsPanel::init() {
	auto& tools = form();
	auto& merge_group = tools["rvcMergeGroup"_id];
	auto& merge_body = merge_group["rvcMergeToolBody"_id];
	auto& extract_group = tools["rvcExtractGroup"_id];
	auto& extract_body = extract_group["rvcExtractToolBody"_id];
	auto& info_group = tools["rvcInfoGroup"_id];
	auto& info_body = info_group["rvcInfoToolBody"_id];
	const auto min_row = [](auto& control) { setSizeOverrides(control, {.minHEm = 2.0f}); };
	min_row(merge_body["rvcToolAlpha"_id]);
	min_row(merge_body["rvcToolMergeSr"_id]);
	min_row(merge_body["rvcToolMergeF0"_id]);
	min_row(merge_body["rvcToolMergeVersion"_id]);
	min_row(merge_body["rvcToolMergeInfo"_id]);
	min_row(merge_body["rvcToolMergeOut"_id]);
	min_row(merge_body["rvcToolForce"_id]);
	min_row(extract_body["rvcToolSr"_id]);
	min_row(extract_body["rvcToolF0"_id]);
	min_row(extract_body["rvcToolVersion"_id]);
	min_row(extract_body["rvcToolExtractInfo"_id]);
	min_row(extract_body["rvcToolExtractOut"_id]);
	min_row(extract_body["rvcToolExtractNoHalf"_id]);
	min_row(info_body["rvcToolInfo"_id]);
	min_row(info_body["rvcToolInfoOut"_id]);
	merge_group.title = "融合模型";
	extract_group.title = "提取小模型";
	info_group.title = "模型信息";
	merge_group.defaultOpen = true;
	extract_group.defaultOpen = true;
	info_group.defaultOpen = false;
	auto& title = tools["rvcToolTitle"_id];
	title.title = "RVC 模型工具";
	setStretch(tools["rvcToolFill"_id], 1.0f);
	auto& extract_model = extract_body["rvcToolExtractModel"_id];
	const auto select_extract_source = [this](const std::string& path) {
		auto& output = extract_form()["rvcToolExtractOut"_id];
		if (output.text.get().empty()) output.setText(default_tool_output(settings.cfg.rvc_model_output_dir(), path, "_small"));
        reading = true;
        hints->submit([path](std::stop_token) { return extract_options_from_log(path); });
	};

	auto& tool_a = merge_body["rvcToolA"_id];
	field_ui::title(tool_a) = "模型 A（融合 / 提取 / 模型信息，.pth）";
	field_ui::value(tool_a).valueFn = [&tool_a] { return tool_a.override_path.value_or("（未选择）"); };
	mk::setVisible(field_ui::open(tool_a), false);
	field_ui::browse(tool_a).onClick = [this, select_extract_source] {
		files.pick_file(
			[this, select_extract_source](const std::string& path) {
				if (path.empty()) return;
				if (path_extension(path) != ".pth") {
					settings.feedback.toast("请选择 .pth 模型");
					return;
				}
				merge_form()["rvcToolA"_id].override_path = path;
				if (!extract_form()["rvcToolExtractModel"_id].override_path) select_extract_source(path);
				if (merge_form()["rvcToolMergeOut"_id].text.get().empty())
					merge_form()["rvcToolMergeOut"_id].setText(default_tool_output(settings.cfg.rvc_model_output_dir(), path, "_merged"));
				if (extract_form()["rvcToolExtractOut"_id].text.get().empty())
					extract_form()["rvcToolExtractOut"_id].setText(default_tool_output(settings.cfg.rvc_model_output_dir(), path, "_small"));
				if (info_form()["rvcToolInfoOut"_id].text.get().empty())
					info_form()["rvcToolInfoOut"_id].setText(default_tool_output(settings.cfg.rvc_model_output_dir(), path, "_info"));
				settings.feedback.toast("模型 A 已选择");
			},
			"选择模型 A（.pth）", {{"RVC 模型", "*.pth"}, {"所有文件", "*.*"}});
	};

	auto& tool_b = merge_body["rvcToolB"_id];
	field_ui::title(tool_b) = "模型 B（融合输入，可选，.pth）";
	field_ui::value(tool_b).valueFn = [&tool_b] { return tool_b.override_path.value_or("（未选择）"); };
	mk::setVisible(field_ui::open(tool_b), false);
	field_ui::browse(tool_b).onClick = [this] {
		files.pick_file(
			[this](const std::string& path) {
				if (path.empty()) return;
				if (path_extension(path) != ".pth") {
					settings.feedback.toast("请选择 .pth 模型");
					return;
				}
				merge_form()["rvcToolB"_id].override_path = path;
				if (merge_form()["rvcToolMergeOut"_id].text.get().empty())
					merge_form()["rvcToolMergeOut"_id].setText(default_tool_output(settings.cfg.rvc_model_output_dir(), path, "_merged"));
				settings.feedback.toast("模型 B 已选择");
			},
			"选择模型 B（.pth）", {{"RVC 模型", "*.pth"}, {"所有文件", "*.*"}});
	};

	auto& alpha_head = merge_body["rvcToolAlphaHead"_id];
	alpha_head["rvcToolAlphaLabel"_id].textColor = mk::ColorSlot::TextDisabled;
	alpha_head["rvcToolAlphaValue"_id].textFn = [this] {
		char buf[16];
		std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(tool_alpha_));
		return std::string(buf);
	};
	auto& alpha = merge_body["rvcToolAlpha"_id];
	alpha.name = "";
	alpha.hideValue = true;
	alpha.value = &tool_alpha_;
	alpha.mn = 0.0f;
	alpha.mx = 1.0f;
	alpha.format = "%.2f";

	// merge 完整参数（官方 process_ckpt.merge / webui.py:2677-2720）：sr / f0 / version / info
	{
		auto& label = merge_body["rvcToolMergeSrHead"_id]["rvcToolMergeSrLabel"_id];
		label.textColor = mk::ColorSlot::TextDisabled;
		auto& combo = merge_body["rvcToolMergeSr"_id];
		combo.name = "";
		combo.current = &tool_merge_sr_index_;
		combo.items = kToolSrItems;
		combo.count = 4;
	}
	{
		auto& label = merge_body["rvcToolMergeF0Head"_id]["rvcToolMergeF0Label"_id];
		label.textColor = mk::ColorSlot::TextDisabled;
		auto& combo = merge_body["rvcToolMergeF0"_id];
		combo.name = "";
		combo.current = &tool_merge_f0_index_;
		combo.items = kToolF0Items;
		combo.count = 3;
	}
	{
		auto& label = merge_body["rvcToolMergeVersionHead"_id]["rvcToolMergeVersionLabel"_id];
		label.textColor = mk::ColorSlot::TextDisabled;
		auto& combo = merge_body["rvcToolMergeVersion"_id];
		combo.name = "";
		combo.current = &tool_merge_version_index_;
		combo.items = kToolVersionItems;
		combo.count = 3;
	}
	{
		auto& label = merge_body["rvcToolMergeInfoLabel"_id];
		label.textColor = mk::ColorSlot::TextDisabled;
		auto& info_edit = merge_body["rvcToolMergeInfo"_id];
		info_edit.name = "";
		info_edit.placeholder = "例如：alpha 0.5 融合模型";

	}

	auto& merge_out_label = merge_body["rvcToolMergeOutLabel"_id];
	merge_out_label.textColor = mk::ColorSlot::TextDisabled;
	auto& merge_out = merge_body["rvcToolMergeOut"_id];
	merge_out.name = "";
	merge_out.placeholder = "融合输出 .pth 路径";


	auto& force = merge_body["rvcToolForce"_id];
	force.name = "覆盖已存在文件（默认拒绝，与 CLI 一致）";
	force.checked = &tool_force_;

	extract_model.defaultPath = [&tool_a] { return tool_a.path(); };
	field_ui::title(extract_model) = "提取源模型（.pth；默认同模型 A）";
	field_ui::value(extract_model).valueFn = [this] {
		const auto value = extract_form()["rvcToolExtractModel"_id].path();
		return value.empty() ? std::string("（未选择）") : value;
	};
	mk::setVisible(field_ui::open(extract_model), false);
	field_ui::reset(extract_model).onClick = [&extract_model, select_extract_source] {
		extract_model.override_path.reset();
		if (const auto path = extract_model.path(); !path.empty()) select_extract_source(path);
	};
	field_ui::browse(extract_model).onClick = [this, select_extract_source] {
		files.pick_file(
			[this, select_extract_source](const std::string& path) {
				if (path.empty()) return;
				if (path_extension(path) != ".pth") {
					settings.feedback.toast("请选择 .pth 模型");
					return;
				}
				extract_form()["rvcToolExtractModel"_id].override_path = path;
				select_extract_source(path);
                settings.feedback.toast("提取源模型已选择");
			},
			"选择提取源模型（.pth）", {{"RVC 模型", "*.pth"}, {"所有文件", "*.*"}});
	};

	auto& sr_head = extract_body["rvcToolSrHead"_id];
	sr_head["rvcToolSrLabel"_id].textColor = mk::ColorSlot::TextDisabled;
	auto& sr = extract_body["rvcToolSr"_id];
	sr.name = "";
	sr.current = &tool_sr_index_;
	sr.items = kToolSrItems;
	sr.count = 4;

	auto& f0_head = extract_body["rvcToolF0Head"_id];
	f0_head["rvcToolF0Label"_id].textColor = mk::ColorSlot::TextDisabled;
	auto& f0 = extract_body["rvcToolF0"_id];
	f0.name = "";
	f0.current = &tool_f0_index_;
	f0.items = kToolF0Items;
	f0.count = 3;

	auto& version_head = extract_body["rvcToolVersionHead"_id];
	version_head["rvcToolVersionLabel"_id].textColor = mk::ColorSlot::TextDisabled;
	auto& version = extract_body["rvcToolVersion"_id];
	version.name = "";
	version.current = &tool_version_index_;
	version.items = kToolVersionItems;
	version.count = 3;

	// extract-small 的 info / no-half（官方 process_ckpt.extract_small_model）
	{
		auto& label = extract_body["rvcToolExtractInfoLabel"_id];
		label.textColor = mk::ColorSlot::TextDisabled;
		auto& info_edit = extract_body["rvcToolExtractInfo"_id];
		info_edit.name = "";
		info_edit.placeholder = "从训练检查点提取的模型";

		auto& no_half = extract_body["rvcToolExtractNoHalf"_id];
		no_half.name = "保留 fp32 权重（调试用，默认 half）";
		no_half.checked = &tool_extract_no_half_;
	}

	auto& extract_out_label = extract_body["rvcToolExtractOutLabel"_id];
	extract_out_label.textColor = mk::ColorSlot::TextDisabled;
	auto& extract_out = extract_body["rvcToolExtractOut"_id];
	extract_out.name = "";
	extract_out.placeholder = "提取输出 .pth 路径";


	auto& tool_hint = tools["rvcToolHint"_id];
	tool_hint.text = "融合：weight = alpha × A + (1-alpha) × B（half 存储，config 取 A）。"
		"提取：默认 half、info 用官方中文文案。两者都在后台线程执行，进度/日志见右侧；"
		"默认输出到 RVC 模型目录（models，优先加载），可直接改写输出路径；"
		"输出已存在时默认拒绝（勾选「覆盖已存在文件」才覆盖）。";
	tool_hint.textColor = mk::ColorSlot::TextDisabled;

	auto& tool_actions = ui["rvcToolActions"_id];
	tool_actions["rvcToolMergeRun"_id].onClick([this] {
		RvcModelToolOptions options;
		options.kind = RvcModelToolKind::Merge;
		options.model_a = merge_form()["rvcToolA"_id].path();
		options.model_b = merge_form()["rvcToolB"_id].path();
		options.output = merge_form()["rvcToolMergeOut"_id].text.get();
		options.alpha = static_cast<double>(tool_alpha_);
		// 官方 process_ckpt.merge 的完整参数（sr / f0 / version / info；空 = 自动推断）
		options.sr = tool_sr_option(tool_merge_sr_index_);
		options.f0 = tool_f0_value(tool_merge_f0_index_);
		options.version = tool_version_option(tool_merge_version_index_);
		options.info = merge_form()["rvcToolMergeInfo"_id].text.get();
		options.force = tool_force_;
		controller->start_rvc_model_tool(std::move(options));
	});
	tool_actions["rvcToolExtractRun"_id].onClick([this] {
		RvcModelToolOptions options;
		options.kind = RvcModelToolKind::ExtractSmall;
		options.model_a = extract_form()["rvcToolExtractModel"_id].path();
		options.output = extract_form()["rvcToolExtractOut"_id].text.get();
		options.version = tool_version_option(tool_version_index_);
		options.sr = tool_sr_option(tool_sr_index_);
		options.f0 = tool_f0_value(tool_f0_index_);
		options.info = extract_form()["rvcToolExtractInfo"_id].text.get();   // 空 = 官方默认「从训练检查点提取的模型」
		options.half = !tool_extract_no_half_;   // 官方固定 half；no-half 仅调试
		options.force = tool_force_;
		controller->start_rvc_model_tool(std::move(options));
	});
	tool_actions["rvcToolCancel"_id].onClick([this] { controller->cancel_rvc_model_tool(); });

	auto& description = info_body["rvcToolInfo"_id];
	description.placeholder = "新的模型说明";

	auto& info_out = info_body["rvcToolInfoOut"_id];
	info_out.placeholder = "输出 .pth 路径";

	auto& info_actions = info_body["rvcToolInfoActions"_id];
	info_actions["rvcToolShowInfo"_id].onClick([this] {
		RvcModelToolOptions options;
		options.kind = RvcModelToolKind::ShowInfo;
		options.model_a = merge_form()["rvcToolA"_id].path();
		controller->start_rvc_model_tool(std::move(options));
	});
	info_actions["rvcToolChangeInfo"_id].onClick([this] {
		RvcModelToolOptions options;
		options.kind = RvcModelToolKind::ChangeInfo;
		options.model_a = merge_form()["rvcToolA"_id].path();
		options.output = info_form()["rvcToolInfoOut"_id].text.get();
		options.info = info_form()["rvcToolInfo"_id].text.get();
		options.force = tool_force_;
		controller->start_rvc_model_tool(std::move(options));
	});
}

void ModelToolsPanel::refresh(float fs) {
    const auto& p = pal();
    auto& body = ui.root();
    body.spacing = fs * kFormGapEm;
    if (reading) {
        if (auto update = hints->poll()) {
            reading = false;
            if (update->first && *update->first) {
                const auto& value = **update->first;
                tool_sr_index_ = value.sample_rate_index;
                tool_f0_index_ = value.f0_index;
                tool_version_index_ = value.version_index;
                settings.feedback.toast("已从 train.log 填入提取参数");
            }
        }
    }
    {
		auto& tools = form();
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

		const bool tool_busy = controller->rvc_tool.running;
        setEnabled(tool_a, !tool_busy);
        setEnabled(tool_b, !tool_busy);
        setEnabled(extract_model, !tool_busy);
		auto& tool_actions_row = body["rvcToolActions"_id];
		style_action_row(tool_actions_row, fs);
		auto& merge_run = tool_actions_row["rvcToolMergeRun"_id];
		setEnabled(merge_run, !tool_busy && !tool_a.path().empty() && !tool_b.path().empty()
			&& !merge["rvcToolMergeOut"_id].text.get().empty());
		mk::setStyle(merge_run, style_primary(p, fs));
		auto& extract_run = tool_actions_row["rvcToolExtractRun"_id];
		const auto extract_source = extract_model.path();
		setEnabled(extract["rvcToolSr"_id], !reading && !tool_busy);
        setEnabled(extract["rvcToolF0"_id], !reading && !tool_busy);
        setEnabled(extract["rvcToolVersion"_id], !reading && !tool_busy);
        setEnabled(extract_run, !reading && !tool_busy && !extract_source.empty() && !extract["rvcToolExtractOut"_id].text.get().empty());
		mk::setStyle(extract_run, style_secondary(p, fs));
		auto& tool_cancel = tool_actions_row["rvcToolCancel"_id];
		setEnabled(tool_cancel, tool_busy);
		mk::setStyle(tool_cancel, style_secondary(p, fs));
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
		setEnabled(show_info, !tool_busy && !tool_a.path().empty());
		setEnabled(change_info, !tool_busy && !tool_a.path().empty());
		mk::setStyle(show_info, style_secondary(p, fs));
		mk::setStyle(change_info, style_secondary(p, fs));
	}

}

} // namespace voc::ui
} // extern "C++"
