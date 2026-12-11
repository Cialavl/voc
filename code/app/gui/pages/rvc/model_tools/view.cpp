module;
#include <cctype>
#include <cstdio>
#include <cstdlib>

// RVC 变声页：左侧资源/参数，右侧运行状态与日志。
// 引擎在 backend/inference/models/rvc/common（合并自 rvc_cpp），转换在 DesktopApp::start_rvc() 的后台线程里跑。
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

struct ExtractLogOptions {
	int sample_rate_index;
	int f0_index;
	int version_index;
};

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

std::string default_tool_output(const std::string& output_dir, const std::string& model_path,
	const std::string& suffix) {
	std::string stem = path_stem(model_path);
	if (stem.empty()) stem = "model";
	const std::string dir = output_dir.empty() ? std::string{"."} : output_dir;
	return path_join(dir, stem + suffix + ".pth");
}

}

void RvcPage::setup_model_tools(ToolCol& tools, float fs) {
	auto& a = *app;
	tools.spacing = fs * 0.75f;
	auto& merge_group = tools.at<Id("rvcMergeGroup")>();
	auto& extract_group = tools.at<Id("rvcExtractGroup")>();
	auto& info_group = tools.at<Id("rvcInfoGroup")>();
	const auto min_row = [](auto& control) { sizeOf(control).minHEm = 2.0f; };
	min_row(merge_group.child.at<Id("rvcToolAlpha")>());
	min_row(merge_group.child.at<Id("rvcToolMergeSr")>());
	min_row(merge_group.child.at<Id("rvcToolMergeF0")>());
	min_row(merge_group.child.at<Id("rvcToolMergeVersion")>());
	min_row(merge_group.child.at<Id("rvcToolMergeInfo")>());
	min_row(merge_group.child.at<Id("rvcToolMergeOut")>());
	min_row(merge_group.child.at<Id("rvcToolForce")>());
	min_row(extract_group.child.at<Id("rvcToolSr")>());
	min_row(extract_group.child.at<Id("rvcToolF0")>());
	min_row(extract_group.child.at<Id("rvcToolVersion")>());
	min_row(extract_group.child.at<Id("rvcToolExtractInfo")>());
	min_row(extract_group.child.at<Id("rvcToolExtractOut")>());
	min_row(extract_group.child.at<Id("rvcToolExtractNoHalf")>());
	min_row(info_group.child.at<Id("rvcToolInfo")>());
	min_row(info_group.child.at<Id("rvcToolInfoOut")>());
	merge_group.title = "融合模型";
	extract_group.title = "提取小模型";
	info_group.title = "模型信息";
	merge_group.defaultOpen = true;
	extract_group.defaultOpen = true;
	info_group.defaultOpen = false;
	auto& title = tools.at<Id("rvcToolTitle")>();
	title.title = "RVC 模型工具";
	setStretch(tools.at<Id("rvcToolFill")>(), 1.0f);
	const auto select_extract_source = [this, &a](const std::string& path) {
		tool_extract_model_ = path;
		if (tool_extract_out_.empty())
			tool_extract_out_ = default_tool_output(a.cfg.output_dir, path, "_small");
		const auto hints = extract_options_from_log(path);
		if (hints) {
			tool_sr_index_ = hints->sample_rate_index;
			tool_f0_index_ = hints->f0_index;
			tool_version_index_ = hints->version_index;
			a.toast("已从 train.log 填入提取参数");
		}
		return hints.has_value();
	};

	auto& tool_a = merge_group.child.at<Id("rvcToolA")>();
	tool_a.label = "模型 A（融合 / 提取 / 模型信息，.pth）";
	tool_a.valueFn = [this] {
		return tool_model_a_.empty() ? std::string("（未选择）") : tool_model_a_;
	};
	tool_a.showOpen = false;
	tool_a.onBrowse = [this, &a, select_extract_source] {
		dialogs().pick_file(
			[this, &a, select_extract_source](const std::string& path) {
				if (path.empty()) return;
				if (path_extension(path) != ".pth") {
					a.toast("请选择 .pth 模型");
					return;
				}
				tool_model_a_ = path;
				const bool filled = tool_extract_model_.empty() && select_extract_source(path);
				if (tool_merge_out_.empty())
					tool_merge_out_ = default_tool_output(a.cfg.output_dir, path, "_merged");
				if (tool_extract_out_.empty())
					tool_extract_out_ = default_tool_output(a.cfg.output_dir, path, "_small");
				if (tool_info_out_.empty())
					tool_info_out_ = default_tool_output(a.cfg.output_dir, path, "_info");
				if (!filled) a.toast("模型 A 已选择");
			},
			"选择模型 A（.pth）", {{"RVC 模型", "*.pth"}, {"所有文件", "*.*"}});
	};

	auto& tool_b = merge_group.child.at<Id("rvcToolB")>();
	tool_b.label = "模型 B（融合输入，可选，.pth）";
	tool_b.valueFn = [this] {
		return tool_model_b_.empty() ? std::string("（未选择）") : tool_model_b_;
	};
	tool_b.showOpen = false;
	tool_b.onBrowse = [this, &a] {
		dialogs().pick_file(
			[this, &a](const std::string& path) {
				if (path.empty()) return;
				if (path_extension(path) != ".pth") {
					a.toast("请选择 .pth 模型");
					return;
				}
				tool_model_b_ = path;
				if (tool_merge_out_.empty())
					tool_merge_out_ = default_tool_output(a.cfg.output_dir, path, "_merged");
				a.toast("模型 B 已选择");
			},
			"选择模型 B（.pth）", {{"RVC 模型", "*.pth"}, {"所有文件", "*.*"}});
	};

	auto& alpha_head = merge_group.child.at<Id("rvcToolAlphaHead")>();
	alpha_head.at<Id("rvcToolAlphaLabel")>().text = "融合比例 alpha（A 的权重）";
	alpha_head.at<Id("rvcToolAlphaLabel")>().textColor = mk::ColorSlot::TextDisabled;
	alpha_head.at<Id("rvcToolAlphaValue")>().textFn = [this] {
		char buf[16];
		std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(tool_alpha_));
		return std::string(buf);
	};
	auto& alpha = merge_group.child.at<Id("rvcToolAlpha")>();
	alpha.name = "";
	alpha.hideValue = true;
	alpha.value = &tool_alpha_;
	alpha.mn = 0.0f;
	alpha.mx = 1.0f;
	alpha.format = "%.2f";

	// merge 完整参数（官方 process_ckpt.merge / webui.py:2677-2720）：sr / f0 / version / info
	{
		auto& label = merge_group.child.at<Id("rvcToolMergeSrHead")>().at<Id("rvcToolMergeSrLabel")>();
		label.text = "融合目标采样率";
		label.textColor = mk::ColorSlot::TextDisabled;
		auto& combo = merge_group.child.at<Id("rvcToolMergeSr")>();
		combo.name = "";
		combo.current = &tool_merge_sr_index_;
		combo.items = kToolSrItems;
		combo.count = 4;
	}
	{
		auto& label = merge_group.child.at<Id("rvcToolMergeF0Head")>().at<Id("rvcToolMergeF0Label")>();
		label.text = "融合 f0 结构";
		label.textColor = mk::ColorSlot::TextDisabled;
		auto& combo = merge_group.child.at<Id("rvcToolMergeF0")>();
		combo.name = "";
		combo.current = &tool_merge_f0_index_;
		combo.items = kToolF0Items;
		combo.count = 3;
	}
	{
		auto& label = merge_group.child.at<Id("rvcToolMergeVersionHead")>().at<Id("rvcToolMergeVersionLabel")>();
		label.text = "融合版本";
		label.textColor = mk::ColorSlot::TextDisabled;
		auto& combo = merge_group.child.at<Id("rvcToolMergeVersion")>();
		combo.name = "";
		combo.current = &tool_merge_version_index_;
		combo.items = kToolVersionItems;
		combo.count = 3;
	}
	{
		auto& label = merge_group.child.at<Id("rvcToolMergeInfoLabel")>();
		label.text = "融合模型说明 info（写入产物；可空 = 沿用默认文案）";
		label.textColor = mk::ColorSlot::TextDisabled;
		auto& info_edit = merge_group.child.at<Id("rvcToolMergeInfo")>();
		info_edit.name = "";
		info_edit.placeholder = "例如：alpha 0.5 融合模型";
		info_edit.onChange = [this](const std::string& text) { tool_merge_info_ = text; };
	}

	auto& merge_out_label = merge_group.child.at<Id("rvcToolMergeOutLabel")>();
	merge_out_label.text = "融合输出（.pth，可直接编辑路径）";
	merge_out_label.textColor = mk::ColorSlot::TextDisabled;
	auto& merge_out = merge_group.child.at<Id("rvcToolMergeOut")>();
	merge_out.name = "";
	merge_out.placeholder = "融合输出 .pth 路径";
	merge_out.onChange = [this](const std::string& text) { tool_merge_out_ = text; };

	auto& force = merge_group.child.at<Id("rvcToolForce")>();
	force.name = "覆盖已存在文件（默认拒绝，与 CLI 一致）";
	force.checked = &tool_force_;

	auto& extract_model = extract_group.child.at<Id("rvcToolExtractModel")>();
	extract_model.label = "提取源模型（.pth；默认同模型 A）";
	extract_model.valueFn = [this] {
		const std::string& value =
			tool_extract_model_.empty() ? tool_model_a_ : tool_extract_model_;
		return value.empty() ? std::string("（未选择）") : value;
	};
	extract_model.showOpen = false;
	extract_model.onBrowse = [&a, select_extract_source] {
		dialogs().pick_file(
			[&a, select_extract_source](const std::string& path) {
				if (path.empty()) return;
				if (path_extension(path) != ".pth") {
					a.toast("请选择 .pth 模型");
					return;
				}
				if (!select_extract_source(path)) a.toast("提取源模型已选择");
			},
			"选择提取源模型（.pth）", {{"RVC 模型", "*.pth"}, {"所有文件", "*.*"}});
	};

	auto& sr_head = extract_group.child.at<Id("rvcToolSrHead")>();
	sr_head.at<Id("rvcToolSrLabel")>().text = "目标采样率";
	sr_head.at<Id("rvcToolSrLabel")>().textColor = mk::ColorSlot::TextDisabled;
	auto& sr = extract_group.child.at<Id("rvcToolSr")>();
	sr.name = "";
	sr.current = &tool_sr_index_;
	sr.items = kToolSrItems;
	sr.count = 4;

	auto& f0_head = extract_group.child.at<Id("rvcToolF0Head")>();
	f0_head.at<Id("rvcToolF0Label")>().text = "f0 结构";
	f0_head.at<Id("rvcToolF0Label")>().textColor = mk::ColorSlot::TextDisabled;
	auto& f0 = extract_group.child.at<Id("rvcToolF0")>();
	f0.name = "";
	f0.current = &tool_f0_index_;
	f0.items = kToolF0Items;
	f0.count = 3;

	auto& version_head = extract_group.child.at<Id("rvcToolVersionHead")>();
	version_head.at<Id("rvcToolVersionLabel")>().text = "版本";
	version_head.at<Id("rvcToolVersionLabel")>().textColor = mk::ColorSlot::TextDisabled;
	auto& version = extract_group.child.at<Id("rvcToolVersion")>();
	version.name = "";
	version.current = &tool_version_index_;
	version.items = kToolVersionItems;
	version.count = 3;

	// extract-small 的 info / no-half（官方 process_ckpt.extract_small_model）
	{
		auto& label = extract_group.child.at<Id("rvcToolExtractInfoLabel")>();
		label.text = "提取模型说明 info（空 = 官方默认文案）";
		label.textColor = mk::ColorSlot::TextDisabled;
		auto& info_edit = extract_group.child.at<Id("rvcToolExtractInfo")>();
		info_edit.name = "";
		info_edit.placeholder = "从训练检查点提取的模型";
		info_edit.onChange = [this](const std::string& text) { tool_extract_info_ = text; };
		auto& no_half = extract_group.child.at<Id("rvcToolExtractNoHalf")>();
		no_half.name = "保留 fp32 权重（调试用，默认 half）";
		no_half.checked = &tool_extract_no_half_;
	}

	auto& extract_out_label = extract_group.child.at<Id("rvcToolExtractOutLabel")>();
	extract_out_label.text = "提取输出（.pth，可直接编辑路径）";
	extract_out_label.textColor = mk::ColorSlot::TextDisabled;
	auto& extract_out = extract_group.child.at<Id("rvcToolExtractOut")>();
	extract_out.name = "";
	extract_out.placeholder = "提取输出 .pth 路径";
	extract_out.onChange = [this](const std::string& text) { tool_extract_out_ = text; };

	auto& tool_hint = tools.at<Id("rvcToolHint")>();
	tool_hint.text = "融合：weight = alpha × A + (1-alpha) × B（half 存储，config 取 A）。"
		"提取：默认 half、info 用官方中文文案。两者都在后台线程执行，进度/日志见右侧；"
		"输出已存在时默认拒绝（勾选「覆盖已存在文件」才覆盖）。";
	tool_hint.textColor = mk::ColorSlot::TextDisabled;

	auto& tool_actions = tools.at<Id("rvcToolActions")>();
	tool_actions.spacing = fs * 0.50f;
	tool_actions.at<Id("rvcToolMergeRun")>().label = "执行融合（merge）";
	tool_actions.at<Id("rvcToolMergeRun")>().onClick = [this, &a] {
		RvcModelToolOptions options;
		options.kind = RvcModelToolKind::Merge;
		options.model_a = tool_model_a_;
		options.model_b = tool_model_b_;
		options.output = tool_merge_out_;
		options.alpha = static_cast<double>(tool_alpha_);
		// 官方 process_ckpt.merge 的完整参数（sr / f0 / version / info；空 = 自动推断）
		options.sr = tool_sr_option(tool_merge_sr_index_);
		options.f0 = tool_f0_value(tool_merge_f0_index_);
		options.version = tool_version_option(tool_merge_version_index_);
		options.info = tool_merge_info_;
		options.force = tool_force_;
		a.start_rvc_model_tool(std::move(options));
	};
	tool_actions.at<Id("rvcToolExtractRun")>().label = "提取小模型（extract-small）";
	tool_actions.at<Id("rvcToolExtractRun")>().onClick = [this, &a] {
		RvcModelToolOptions options;
		options.kind = RvcModelToolKind::ExtractSmall;
		options.model_a =
			tool_extract_model_.empty() ? tool_model_a_ : tool_extract_model_;
		options.output = tool_extract_out_;
		options.version = tool_version_option(tool_version_index_);
		options.sr = tool_sr_option(tool_sr_index_);
		options.f0 = tool_f0_value(tool_f0_index_);
		options.info = tool_extract_info_;   // 空 = 官方默认「从训练检查点提取的模型」
		options.half = !tool_extract_no_half_;   // 官方固定 half；no-half 仅调试
		options.force = tool_force_;
		a.start_rvc_model_tool(std::move(options));
	};
	tool_actions.at<Id("rvcToolCancel")>().label = "取消";
	tool_actions.at<Id("rvcToolCancel")>().onClick = [&a] { a.cancel_rvc_model_tool(); };

	auto& description = info_group.child.at<Id("rvcToolInfo")>();
	description.placeholder = "新的模型说明";
	description.onChange = [this](const std::string& text) { tool_info_ = text; };
	auto& info_out = info_group.child.at<Id("rvcToolInfoOut")>();
	info_out.placeholder = "输出 .pth 路径";
	info_out.onChange = [this](const std::string& text) { tool_info_out_ = text; };
	auto& info_actions = info_group.child.at<Id("rvcToolInfoActions")>();
	info_actions.spacing = fs * 0.50f;
	info_actions.at<Id("rvcToolShowInfo")>().label = "查看模型信息";
	info_actions.at<Id("rvcToolShowInfo")>().onClick = [this, &a] {
		RvcModelToolOptions options;
		options.kind = RvcModelToolKind::ShowInfo;
		options.model_a = tool_model_a_;
		a.start_rvc_model_tool(std::move(options));
	};
	info_actions.at<Id("rvcToolChangeInfo")>().label = "保存模型说明";
	info_actions.at<Id("rvcToolChangeInfo")>().onClick = [this, &a] {
		RvcModelToolOptions options;
		options.kind = RvcModelToolKind::ChangeInfo;
		options.model_a = tool_model_a_;
		options.output = tool_info_out_;
		if (options.output.empty())
			options.output = path_join(path_join(a.cfg.rvc_root, "assets/weights"), path_filename(tool_model_a_));
		options.info = tool_info_;
		options.force = tool_force_ || tool_info_out_.empty();
		a.start_rvc_model_tool(std::move(options));
	};
}

} // namespace voc::ui
} // extern "C++"
