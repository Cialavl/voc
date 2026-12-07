#include "ui/page_rvc.h"
#include "rvc_faq.hpp"

#include "core/audio_clip.h"
#include "core/fsutil.h"
#include "core/text.h"
#include "rvc/pipeline/separation.hpp"
#include "ui/dialog_service.h"
#include "ui/theme.h"
#include "ui/widgets.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <filesystem>
#include <fstream>
#include <optional>
#include <regex>
#include <string>
#include <vector>

// RVC 变声页：左侧资源/参数，右侧运行状态与日志。
// 引擎在 lib/rvc（合并自 rvc_cpp），转换在 App::start_rvc() 的后台线程里跑。
// 页面只做：路径选择 / 参数滑条 / 按钮事件 / 状态展示。

namespace voc::ui {

using namespace Mk::wg2;

namespace {

// 重采样下拉：索引 0..4 ↔ 目标采样率（0 = 保持模型采样率）
const char* const kDeviceItems[] = {"CPU", "CUDA", "自动", "DirectML"};
// 推理输入支持的文件（非 WAV 由 lib/rvc 的 Media Foundation 解码；扩展名仅用于文件对话框过滤，
// 真正的容器/编解码支持由 MF 决定，错误会以可读文本回到日志）。
const char* const kInputFilters = "音频 (*.wav;*.wave;*.flac;*.mp3;*.m4a;*.aac;*.wma;*.mp4)";
const char* const kInputPatterns = "*.wav;*.wave;*.flac;*.mp3;*.m4a;*.aac;*.wma;*.mp4";
bool is_supported_input_ext(const std::string& path) {
	std::string ext = path_extension(path);
	for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return ext == ".wav" || ext == ".wave" || ext == ".flac" || ext == ".mp3" || ext == ".m4a" ||
		   ext == ".aac" || ext == ".wma" || ext == ".mp4";
}
// f0 提取方法（与官方 WebUI 的 rmvpe/pm/fcpe 对应；fcpe 用 torchfcpe 导出图 assets/fcpe/fcpe.pt）
const char* const kF0Items[3] = {"rmvpe（默认，稳定）", "pm（Praat AC）", "fcpe（torchfcpe）"};
// 输出格式（0=WAV16 默认，与旧行为一致；非 WAV 走 Media Foundation 编码）
const char* const kFormatItems[6] = {"WAV 16-bit（默认）", "WAV 24-bit", "WAV 32-bit float",
									 "FLAC（无损）", "MP3（有损）", "M4A / AAC（有损）"};
// 半精度三态（对齐官方 get_device_dtype_sm 规则；持久化 rvc_use_fp16 字符串）
const char* const kHalfItems[3] = {"auto（官方规则自动）", "on（强制 fp16）", "off（强制 fp32）"};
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

WidgetStyle style_ghost(const Palette& p, float fs) {
	WidgetStyle s;
	s.background = Vec4(0.0f, 0.0f, 0.0f, 0.0f);
	s.hovered = p.hover;
	s.active = Vec4(1.0f, 1.0f, 1.0f, 0.10f);
	s.border = Vec4(0.0f, 0.0f, 0.0f, 0.0f);
	s.borderSize = 0.0f;
	s.text = p.text_muted;
	s.rounding = fs * 0.42f;
	return s;
}

WidgetStyle style_secondary(const Palette& p, float fs) {
	WidgetStyle s;
	s.background = p.card_alt;
	s.hovered = Vec4(1.0f, 1.0f, 1.0f, 0.10f);
	s.active = Vec4(1.0f, 1.0f, 1.0f, 0.13f);
	s.border = p.border;
	s.borderSize = 1.0f;
	s.text = p.text_muted;
	s.rounding = fs * 0.42f;
	return s;
}

WidgetStyle style_primary(const Palette& p, float fs) {
	WidgetStyle s;
	s.background = p.accent;
	s.hovered = Vec4(std::min(1.0f, p.accent.x * 1.12f), std::min(1.0f, p.accent.y * 1.12f),
		std::min(1.0f, p.accent.z * 1.12f), p.accent.w);
	s.active = Vec4(p.accent.x * 0.88f, p.accent.y * 0.88f, p.accent.z * 0.92f, p.accent.w);
	s.border = Vec4(0.0f, 0.0f, 0.0f, 0.0f);
	s.borderSize = 0.0f;
	s.text = Vec4(1.0f, 1.0f, 1.0f, 0.97f);
	s.rounding = fs * 0.45f;
	return s;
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

template<class W>
void set_text_color(W& w, const Vec4& color) {
	styleOf(w).text = color;
}

// ChildRegion 渲染回调：RVC 运行日志（与音色工厂页同款：只画放得下的最后若干行）
void draw_rvc_log(App& app) {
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

RvcPage::RvcPage(App& a) : app(&a) {
	const float fs = metrics::fontSize();
	const Palette& p = pal();

	device_index = a.cfg.rvc_device;
	batch_mode_ = !a.rvc_inputs.empty() || is_directory(a.rvc_input);

	// —— 外层两列：左参数 / 右状态（1.25 : 1.0）——
	root.marginX = 0.0f;
	root.marginY = 0.0f;
	root.spacing = fs * 0.90f;
	setStretch(root.at<Id("rvcParamsCard")>(), 1.0f);

	// ============================ 左：输入 / 资源 / 参数 ============================
	{
		auto& card = root.at<Id("rvcParamsCard")>();
		style_card(card, fs);
		// —— 左卡切换由侧栏导航驱动（转换 / 模型工具 / 音源分离 / 常见问题）——
		auto& tabs = card.child.at<Id("rvcParamsCol")>();
		auto faq = read_text_file(path_join(a.cfg.rvc_root, "docs/cn/faq.md"));
		if (faq.empty()) faq = bundled_rvc_faq;
		faq = std::regex_replace(faq, std::regex(R"(<br\s*/?>)"), "");
		faq = std::regex_replace(faq, std::regex(R"((^|\n)##\s+)"), "$1");
		tabs.at<Id("rvcTabFaq"), Id("rvcFaqWrap"), Id("rvcFaqScroll"), Id("rvcFaqText")>().text = std::move(faq);
		// 冒烟/截图钩子：VOC_RVC_START_TAB=1..3 启动时切到对应侧栏页面
		if (const char* start_tab = std::getenv("VOC_RVC_START_TAB"); start_tab != nullptr) {
			const std::string value(start_tab);
			if (value == "tools" || value == "1") a.rvc_tab_index = 1;
			if (value == "separate" || value == "2") a.rvc_tab_index = 2;
			if (value == "faq" || value == "3") a.rvc_tab_index = 3;
		}
		setup_separation(tabs.at<Id("rvcTabSep"), Id("rvcSepWrap"), Id("rvcSepScroll"), Id("rvcSepCol")>());
		auto& col = tabs.at<Id("rvcTabConvert"), Id("rvcConvertTabWrap"), Id("rvcConvertScroll"),
			Id("rvcConvertCol")>();
		col.spacing = fs * 0.42f;
		auto flat = [](auto& box) {
			box.marginX = 0.0f;
			box.marginY = 0.0f;
			box.spacing = 0.0f;
		};
		(void)flat;

		auto& head = col.at<Id("rvcParamsTitle")>();
		head.title = "RVC 变声";
		head.subtitle = "用 RVC 模型把任意音频转成目标音色（进程内推理，无需 Python）";
		sizeOf(col.at<Id("rvcHeadGap")>()).fixedHEm = 0.35f;
		auto& model_menu = col.at<Id("rvcModelMenu")>();
		// 显式给下拉行高度：Combo 的 Preferred/Minimum 策略在 125%/150% 缩放下
		// 可能把内容压进下一行（模型路径标签被遮住）。
		sizeOf(model_menu).fixedHEm = 2.65f;
		sizeOf(model_menu.at<Id("rvcModelPreset")>()).fixedHEm = 2.65f;
		setStretch(model_menu.at<Id("rvcModelPreset")>(), 1.0f);
		model_menu.at<Id("rvcModelPreset")>().current = &catalog_index_;
		model_menu.at<Id("rvcModelRefresh")>().label = "刷新音色";
		model_menu.at<Id("rvcModelRefresh")>().onClick = [this] { refresh_inference_models(); };
		model_menu.at<Id("rvcModelUnload")>().label = "卸载音色";
		model_menu.at<Id("rvcModelUnload")>().onClick = [this, &a] {
			if (!a.rvc_runner.unload_model()) return;
			a.cfg.rvc_model.clear();
			a.cfg.rvc_index.clear();
			a.dirty_settings = true;
			refresh_inference_models();
		};
		refresh_inference_models();

		auto& mode = col.at<Id("rvcConvertMode")>();
		auto& single = mode.at<Id("rvcSingleMode")>();
		single.label = "单次推理";
		single.onClick = [this] { switch_conversion_mode(false); };
		auto& batch = mode.at<Id("rvcBatchMode")>();
		batch.label = "批量推理";
		batch.onClick = [this] { switch_conversion_mode(true); };

		auto& input = col.at<Id("rvcInput")>();
		input.valueFn = [&a] {
			if (!a.rvc_inputs.empty()) return "已选择 " + std::to_string(a.rvc_inputs.size()) + " 个音频";
			return a.rvc_input.empty() ? std::string("（未选择）") : a.rvc_input;
		};
		input.showOpen = false;
		input.onBrowse = [this, &a] {
			if (!batch_mode_) {
				dialogs().pick_file([&a](const std::string& path) {
					if (!is_supported_input_ext(path)) return;
					a.rvc_input = path;
					a.rvc_inputs.clear();
				}, "选择输入音频", {{kInputFilters, kInputPatterns}});
				return;
			}
			dialogs().pick_files([&a](std::vector<std::string> paths) {
				if (paths.empty()) return;
				if (!std::ranges::all_of(paths, is_supported_input_ext)) {
					a.toast("RVC 输入支持 wav/flac/mp3/m4a/aac/wma 等（其它格式可先用工具转换）");
					return;
				}
				a.rvc_input.clear();
				a.rvc_inputs = std::move(paths);
			}, "选择一个或多个输入音频", {{kInputFilters, kInputPatterns}});
		};

		// —— 目录批量：递归 / 覆盖已存在 / 选择输入目录（task-32）——
		auto& recursive = col.at<Id("rvcRecursive")>();
		recursive.name = "递归子目录（输入为目录时）";
		recursive.checked = &a.rvc_batch_recursive;
		auto& overwrite = col.at<Id("rvcOverwrite")>();
		overwrite.name = "覆盖已生成文件（批量）";
		overwrite.checked = &a.rvc_batch_overwrite;
		auto& pick_dir = col.at<Id("rvcPickDir")>();
		pick_dir.label = "选择输入目录（批量转换）";
		pick_dir.onClick = [&a] {
			dialogs().pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				a.rvc_input = path;
				a.rvc_inputs.clear();
				a.toast("输入目录已选择（批量转换）");
			}, "选择输入目录");
		};
		auto& batch_output = col.at<Id("rvcBatchOutput")>();
		batch_output.spacing = fs * 0.35f;
		auto& batch_path = batch_output.at<Id("rvcBatchOutputPath")>();
		batch_path.placeholder = "批量输出目录（留空使用通用目录）";
		setStretch(batch_path, 1.0f);
		batch_path.onChange = [&a](const std::string& path) {
			a.cfg.rvc_batch_output_dir = path;
			a.dirty_settings = true;
		};
		auto& batch_browse = batch_output.at<Id("rvcBatchOutputBrowse")>();
		batch_browse.label = "选择输出目录";
		batch_browse.onClick = [&a] {
			dialogs().pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.rvc_batch_output_dir = path;
				a.dirty_settings = true;
			}, "选择批量输出目录");
		};

		auto& root_row = col.at<Id("rvcRoot")>();
		root_row.label = "RVC 包根目录（含 assets/hubert_base、assets/rmvpe）";
		root_row.valueFn = [&a] { return a.cfg.rvc_root.empty() ? std::string("（未设置）") : a.cfg.rvc_root; };
		root_row.showOpen = false;
		root_row.onBrowse = [&a] {
			dialogs().pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.rvc_root = path;
				a.dirty_settings = true;
				a.toast("RVC 根目录已更新");
			}, "选择 RVC 包根目录");
		};

		auto& model = col.at<Id("rvcModel")>();
		model.label = "RVC 模型（.pth）";
		model.valueFn = [&a] { return a.cfg.rvc_model.empty() ? std::string("（未设置）") : a.cfg.rvc_model; };
		model.showOpen = false;
		model.onBrowse = [&a] {
			dialogs().pick_file([&a](const std::string& path) {
				if (path.empty()) return;
				if (path_extension(path) != ".pth") {
					a.toast("请选择 .pth 模型");
					return;
				}
				a.cfg.rvc_model = path;
				a.dirty_settings = true;
				a.toast("RVC 模型已选择");
			}, "选择 RVC 模型", {{"RVC 模型", "*.pth"}, {"所有文件", "*.*"}});
		};

		auto& index = col.at<Id("rvcIndex")>();
		index.label = "索引 .index（可选；留空 = 按模型名 + 说话人自动匹配 added 索引）";
		index.valueFn = [&a] { return a.cfg.rvc_index.empty() ? std::string("（不使用）") : a.cfg.rvc_index; };
		index.showOpen = false;
		index.onBrowse = [&a] {
			dialogs().pick_file([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.rvc_index = path;
				a.dirty_settings = true;
				a.toast("RVC 索引已选择");
			}, "选择 RVC 索引", {{"faiss 索引", "*.index"}, {"所有文件", "*.*"}});
		};

		// —— 参数分组：每行 = 标签 + 数值，下一行全宽滑条 ——
		auto& pitchHead = col.at<Id("rvcPitchHead")>();
		pitchHead.at<Id("rvcPitchLabel")>().text = "音高（半音）";
		pitchHead.at<Id("rvcPitchLabel")>().textColor = mk::Col::TextDisabled;
		auto& pitch = col.at<Id("rvcPitch")>();
		pitch.name = "";
		pitch.value = &a.cfg.rvc_pitch;
		pitch.format = "%d";
		pitch.onChange = [&a](const std::int32_t&) { a.dirty_settings = true; };

		// —— f0 提取方法（官方 pm / rmvpe；默认 rmvpe）——
		f0_index = std::clamp(a.cfg.rvc_f0_method, 0, 2);
		applied_f0_index_ = f0_index;
		auto& f0Head = col.at<Id("rvcF0Head")>();
		f0Head.at<Id("rvcF0Label")>().text = "f0 提取方法";
		f0Head.at<Id("rvcF0Label")>().textColor = mk::Col::TextDisabled;
		auto& f0 = col.at<Id("rvcF0")>();
		f0.name = "";
		f0.current = &f0_index;
		f0.items = kF0Items;
		f0.count = 3;

		auto& indexHead = col.at<Id("rvcIndexHead")>();
		indexHead.at<Id("rvcIndexLabel")>().text = "索引混合率";
		indexHead.at<Id("rvcIndexLabel")>().textColor = mk::Col::TextDisabled;
		indexHead.at<Id("rvcIndexValue")>().textFn = [&a] {
			char buf[16];
			std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(a.cfg.rvc_index_rate));
			return std::string(buf);
		};
		auto& indexRate = col.at<Id("rvcIndexRate")>();
		indexRate.name = "";
		indexRate.hideValue = true;
		indexRate.value = &a.cfg.rvc_index_rate;
		indexRate.mn = 0.0f;
		indexRate.mx = 1.0f;
		indexRate.format = "%.2f";
		indexRate.onChange = [&a](const float&) { a.dirty_settings = true; };

		auto& protectHead = col.at<Id("rvcProtectHead")>();
		protectHead.at<Id("rvcProtectLabel")>().text = "清辅音保护";
		protectHead.at<Id("rvcProtectLabel")>().textColor = mk::Col::TextDisabled;
		protectHead.at<Id("rvcProtectValue")>().textFn = [&a] {
			char buf[16];
			std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(a.cfg.rvc_protect));
			return std::string(buf);
		};
		auto& protect = col.at<Id("rvcProtect")>();
		protect.name = "";
		protect.hideValue = true;
		protect.value = &a.cfg.rvc_protect;
		protect.mn = 0.0f;
		protect.mx = 0.5f;
		protect.format = "%.2f";
		protect.onChange = [&a](const float&) { a.dirty_settings = true; };

		auto& rmsHead = col.at<Id("rvcRmsHead")>();
		rmsHead.at<Id("rvcRmsLabel")>().text = "RMS 混合";
		rmsHead.at<Id("rvcRmsLabel")>().textColor = mk::Col::TextDisabled;
		rmsHead.at<Id("rvcRmsValue")>().textFn = [&a] {
			char buf[16];
			std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(a.cfg.rvc_rms_mix));
			return std::string(buf);
		};
		auto& rms = col.at<Id("rvcRmsMix")>();
		rms.name = "";
		rms.hideValue = true;
		rms.value = &a.cfg.rvc_rms_mix;
		rms.mn = 0.0f;
		rms.mx = 1.0f;
		rms.format = "%.2f";
		rms.onChange = [&a](const float&) { a.dirty_settings = true; };

		auto& sidHead = col.at<Id("rvcSidHead")>();
		sidHead.at<Id("rvcSidLabel")>().text = "说话人 ID";
		sidHead.at<Id("rvcSidLabel")>().textColor = mk::Col::TextDisabled;
		sidHead.at<Id("rvcSidValue")>().textFn = [&a] { return std::to_string(a.cfg.rvc_sid); };
		auto& sid = col.at<Id("rvcSid")>();
		sid.name = "";
		sid.hideValue = true;
		sid.value = &a.cfg.rvc_sid;
		sid.mn = 0;
		sid.mx = 64;
		sid.format = "%d";
		sid.onChange = [&a](const std::int32_t&) { a.dirty_settings = true; };

		// 有 speaker_info 时按名称选择，否则用模型的实际说话人数限定 ID。
		auto& speakerHead = col.at<Id("rvcSpeakerHead")>();
		speakerHead.at<Id("rvcSpeakerLabel")>().text = "说话人";
		speakerHead.at<Id("rvcSpeakerLabel")>().textColor = mk::Col::TextDisabled;
		speakerHead.at<Id("rvcSpeakerValue")>().textColor = mk::Col::TextDisabled;
		auto& speaker = col.at<Id("rvcSpeaker")>();
		speaker.name = "";
		speaker.current = &speaker_index;
		setVisible(speakerHead, false);
		setVisible(speaker, false);

		// 半精度三态（官方 get_device_dtype_sm 规则；持久化 rvc_use_fp16 字符串 auto/on/off）
		half_mode_index_ = a.cfg.rvc_use_fp16 == "on" ? 1 : (a.cfg.rvc_use_fp16 == "off" ? 2 : 0);
		applied_half_mode_index_ = half_mode_index_;
		auto& halfHead = col.at<Id("rvcHalfHead")>();
		halfHead.at<Id("rvcHalfLabel")>().text = "半精度 fp16（CUDA）";
		halfHead.at<Id("rvcHalfLabel")>().textColor = mk::Col::TextDisabled;
		auto& half = col.at<Id("rvcHalfMode")>();
		half.name = "";
		half.current = &half_mode_index_;
		half.items = kHalfItems;
		half.count = 3;

		// 输出格式（默认 WAV 16-bit；FLAC 无损，MP3/M4A 有损 + 码率可调）
		format_index = std::clamp(a.cfg.rvc_output_format, 0, 5);
		applied_format_index_ = format_index;
		auto& formatHead = col.at<Id("rvcFormatHead")>();
		formatHead.at<Id("rvcFormatLabel")>().text = "输出格式";
		formatHead.at<Id("rvcFormatLabel")>().textColor = mk::Col::TextDisabled;
		auto& format = col.at<Id("rvcFormat")>();
		format.name = "";
		format.current = &format_index;
		format.items = kFormatItems;
		format.count = 6;

		auto& bitrateHead = col.at<Id("rvcBitrateHead")>();
		bitrateHead.at<Id("rvcBitrateLabel")>().text = "MP3/M4A 码率";
		bitrateHead.at<Id("rvcBitrateLabel")>().textColor = mk::Col::TextDisabled;
		bitrateHead.at<Id("rvcBitrateValue")>().textFn = [&a] {
			return std::to_string(a.cfg.rvc_bitrate) + " kbps";
		};
		auto& bitrate = col.at<Id("rvcBitrate")>();
		bitrate.name = "";
		bitrate.hideValue = true;
		bitrate.value = &a.cfg.rvc_bitrate;
		bitrate.mn = 32;
		bitrate.mx = 512;
		bitrate.format = "%d";
		bitrate.onChange = [&a](const std::int32_t&) { a.dirty_settings = true; };

		// —— 推理进阶（默认折叠；对应 CLI --seed / --device cuda:N / --x-pad 等 / --probe-formats）——
		auto& advanced = col.at<Id("rvcAdvanced")>();
		advanced.title = "进阶（复现种子 / CUDA 卡号 / 切段覆盖 / 编码器探测）";
		advanced.defaultOpen = false;
		auto& adv = advanced.at<Id("rvcAdvancedCol")>();
		adv.spacing = fs * 0.35f;
		auto setup_adv_slider = [&a](auto& label, const char* text, auto& slider, auto* value, auto mn, auto mx,
			const char* fmt) {
			label.text = text;
			label.textColor = mk::Col::TextDisabled;
			sizeOf(label).fixedWEm = 6.8f;
			slider.name = "";
			slider.value = value;
			slider.mn = mn;
			slider.mx = mx;
			slider.format = fmt;
			slider.hideValue = false;
			setStretch(slider, 1.0f);
			slider.onChange = [&a](const auto&) { a.dirty_settings = true; };
		};
		{
			auto& row = adv.at<Id("rvcSeedRow")>();
			row.spacing = fs * 0.40f;
			setup_adv_slider(row.at<Id("rvcSeedLabel")>(), "种子(-1=不固定)", row.at<Id("rvcSeed")>(),
				&a.cfg.rvc_seed, -1, 999999, "%d");
		}
		{
			auto& row = adv.at<Id("rvcCudaIndexRow")>();
			row.spacing = fs * 0.40f;
			setup_adv_slider(row.at<Id("rvcCudaIndexLabel")>(), "CUDA 卡号", row.at<Id("rvcCudaIndex")>(),
				&a.cfg.rvc_device_index, 0, 15, "%d");
		}
		{
			auto& row = adv.at<Id("rvcXSegRow1")>();
			row.spacing = fs * 0.40f;
			setup_adv_slider(row.at<Id("rvcXPadLabel")>(), "x_pad", row.at<Id("rvcXPad")>(), &a.cfg.rvc_x_pad,
				-1, 200, "%d");
			setup_adv_slider(row.at<Id("rvcXQueryLabel")>(), "x_query", row.at<Id("rvcXQuery")>(),
				&a.cfg.rvc_x_query, -1, 200, "%d");
		}
		{
			auto& row = adv.at<Id("rvcXSegRow2")>();
			row.spacing = fs * 0.40f;
			setup_adv_slider(row.at<Id("rvcXCenterLabel")>(), "x_center", row.at<Id("rvcXCenter")>(),
				&a.cfg.rvc_x_center, -1, 200, "%d");
			setup_adv_slider(row.at<Id("rvcXMaxLabel")>(), "x_max", row.at<Id("rvcXMax")>(), &a.cfg.rvc_x_max,
				-1, 200, "%d");
		}
		{
			auto& row = adv.at<Id("rvcProbeRow")>();
			row.spacing = fs * 0.50f;
			setStretch(row.at<Id("rvcProbeGrow")>(), 1.0f);
			auto& probe = row.at<Id("rvcProbeFormats")>();
			probe.label = "探测输出格式编码器（--probe-formats）";
			probe.onClick = [&a] { a.probe_rvc_output_formats(); };
		}

		auto& resampleHead = col.at<Id("rvcResampleHead")>();
		resampleHead.at<Id("rvcResampleLabel")>().text = "输出采样率（0 为原采样率，16000 Hz 起生效）";
		resampleHead.at<Id("rvcResampleLabel")>().textColor = mk::Col::TextDisabled;
		auto& resample = col.at<Id("rvcResample")>();
		resample.name = "";
		resample.value = &a.cfg.rvc_resample_sr;
		resample.mn = 0;
		resample.mx = 48000;
		resample.format = "%d Hz";
		resample.onChange = [&a](const std::int32_t&) { a.dirty_settings = true; };

		auto& deviceHead = col.at<Id("rvcDeviceHead")>();
		deviceHead.at<Id("rvcDeviceLabel")>().text = "推理设备";
		deviceHead.at<Id("rvcDeviceLabel")>().textColor = mk::Col::TextDisabled;
		auto& device = col.at<Id("rvcDevice")>();
		device.name = "";
		device.current = &device_index;
		device.items = kDeviceItems;
		device.count = static_cast<int>(std::size(kDeviceItems));

		auto& hint = col.at<Id("rvcHint")>();
		hint.text = "输入选文件 = 单文件转换；选目录 = 批量转换（模型只加载一次，失败不中断，结束汇总成功/跳过/失败）。"
			"需要 RVC 整合包的 assets（HuBERT + RMVPE）与 .pth 模型；CUDA 约 0.4× 实时。";
		hint.textColor = mk::Col::TextDisabled;

		setStretch(col.at<Id("rvcParamsFill")>(), 1.0f);

		auto& actions = col.at<Id("rvcActions")>();
		actions.spacing = fs * 0.60f;
		actions.at<Id("rvcRun")>().label = "开始转换";
		actions.at<Id("rvcRun")>().onClick = [&a] { a.start_rvc(); };
		actions.at<Id("rvcCancel")>().label = "取消";
		actions.at<Id("rvcCancel")>().onClick = [&a] { a.cancel_rvc(); };
		actions.at<Id("rvcOpenOut")>().label = "输出目录";
		actions.at<Id("rvcOpenOut")>().onClick = [&a] {
			const bool batch = !a.rvc_inputs.empty() || is_directory(a.rvc_input);
			a.open_path(batch && !a.cfg.rvc_batch_output_dir.empty() ? a.cfg.rvc_batch_output_dir : a.cfg.output_dir);
		};

		// ============================ 左：模型工具页签（merge / extract-small） ============================
		{
			auto& tools = tabs.at<Id("rvcTabTools"), Id("rvcToolTabWrap"), Id("rvcToolScroll"),
				Id("rvcToolCol")>();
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
			alpha_head.at<Id("rvcToolAlphaLabel")>().textColor = mk::Col::TextDisabled;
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
				label.textColor = mk::Col::TextDisabled;
				auto& combo = merge_group.child.at<Id("rvcToolMergeSr")>();
				combo.name = "";
				combo.current = &tool_merge_sr_index_;
				combo.items = kToolSrItems;
				combo.count = 4;
			}
			{
				auto& label = merge_group.child.at<Id("rvcToolMergeF0Head")>().at<Id("rvcToolMergeF0Label")>();
				label.text = "融合 f0 结构";
				label.textColor = mk::Col::TextDisabled;
				auto& combo = merge_group.child.at<Id("rvcToolMergeF0")>();
				combo.name = "";
				combo.current = &tool_merge_f0_index_;
				combo.items = kToolF0Items;
				combo.count = 3;
			}
			{
				auto& label = merge_group.child.at<Id("rvcToolMergeVersionHead")>().at<Id("rvcToolMergeVersionLabel")>();
				label.text = "融合版本";
				label.textColor = mk::Col::TextDisabled;
				auto& combo = merge_group.child.at<Id("rvcToolMergeVersion")>();
				combo.name = "";
				combo.current = &tool_merge_version_index_;
				combo.items = kToolVersionItems;
				combo.count = 3;
			}
			{
				auto& label = merge_group.child.at<Id("rvcToolMergeInfoLabel")>();
				label.text = "融合模型说明 info（写入产物；可空 = 沿用默认文案）";
				label.textColor = mk::Col::TextDisabled;
				auto& info_edit = merge_group.child.at<Id("rvcToolMergeInfo")>();
				info_edit.name = "";
				info_edit.placeholder = "例如：alpha 0.5 融合模型";
				info_edit.onChange = [this](const std::string& text) { tool_merge_info_ = text; };
			}

			auto& merge_out_label = merge_group.child.at<Id("rvcToolMergeOutLabel")>();
			merge_out_label.text = "融合输出（.pth，可直接编辑路径）";
			merge_out_label.textColor = mk::Col::TextDisabled;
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
			sr_head.at<Id("rvcToolSrLabel")>().textColor = mk::Col::TextDisabled;
			auto& sr = extract_group.child.at<Id("rvcToolSr")>();
			sr.name = "";
			sr.current = &tool_sr_index_;
			sr.items = kToolSrItems;
			sr.count = 4;

			auto& f0_head = extract_group.child.at<Id("rvcToolF0Head")>();
			f0_head.at<Id("rvcToolF0Label")>().text = "f0 结构";
			f0_head.at<Id("rvcToolF0Label")>().textColor = mk::Col::TextDisabled;
			auto& f0 = extract_group.child.at<Id("rvcToolF0")>();
			f0.name = "";
			f0.current = &tool_f0_index_;
			f0.items = kToolF0Items;
			f0.count = 3;

			auto& version_head = extract_group.child.at<Id("rvcToolVersionHead")>();
			version_head.at<Id("rvcToolVersionLabel")>().text = "版本";
			version_head.at<Id("rvcToolVersionLabel")>().textColor = mk::Col::TextDisabled;
			auto& version = extract_group.child.at<Id("rvcToolVersion")>();
			version.name = "";
			version.current = &tool_version_index_;
			version.items = kToolVersionItems;
			version.count = 3;

			// extract-small 的 info / no-half（官方 process_ckpt.extract_small_model）
			{
				auto& label = extract_group.child.at<Id("rvcToolExtractInfoLabel")>();
				label.text = "提取模型说明 info（空 = 官方默认文案）";
				label.textColor = mk::Col::TextDisabled;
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
			extract_out_label.textColor = mk::Col::TextDisabled;
			auto& extract_out = extract_group.child.at<Id("rvcToolExtractOut")>();
			extract_out.name = "";
			extract_out.placeholder = "提取输出 .pth 路径";
			extract_out.onChange = [this](const std::string& text) { tool_extract_out_ = text; };

			auto& tool_hint = tools.at<Id("rvcToolHint")>();
			tool_hint.text = "融合：weight = alpha × A + (1-alpha) × B（half 存储，config 取 A）。"
				"提取：默认 half、info 用官方中文文案。两者都在后台线程执行，进度/日志见右侧；"
				"输出已存在时默认拒绝（勾选「覆盖已存在文件」才覆盖）。";
			tool_hint.textColor = mk::Col::TextDisabled;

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
	}

	// 结果操作条：试听 / 打开输出目录（固定在参数卡底部；状态在窗口底部状态栏）
	{
		auto& doneRow = root.at<Id("rvcParamsCard")>().child.at<Id("rvcDoneRow")>();
		doneRow.spacing = fs * 0.60f;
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
		doneRow.at<Id("rvcOpenDir")>().onClick = [&a] { a.open_path(path_parent(a.rvc.out_path)); };
		setVisible(doneRow, false);
	}
}

void RvcPage::switch_conversion_mode(bool batch) {
	if (batch == batch_mode_ || app->rvc.running || dialogs().busy()) return;
	if (batch) {
		single_input_ = std::move(app->rvc_input);
		app->rvc_input = std::move(batch_directory_);
		app->rvc_inputs = std::move(batch_files_);
	} else {
		batch_directory_ = std::move(app->rvc_input);
		batch_files_ = std::move(app->rvc_inputs);
		app->rvc_input = std::move(single_input_);
		app->rvc_inputs.clear();
	}
	batch_mode_ = batch;
	requestFrame();
}

void RvcPage::refresh_inference_models() {
	namespace fs = std::filesystem;
	catalog_root_ = app->cfg.rvc_root;
	catalog_model_ = app->cfg.rvc_model;
	catalog_paths_.assign(1, {});
	if (!catalog_root_.empty()) {
		std::error_code ec;
		const auto folder = to_path(catalog_root_) / "assets" / "weights";
		for (fs::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
			std::error_code entry_error;
			if (!it->is_regular_file(entry_error)) continue;
			const auto path = wide_to_utf8(it->path().wstring());
			if (path_extension(path) == ".pth") catalog_paths_.push_back(path);
		}
	}
	std::sort(catalog_paths_.begin() + 1, catalog_paths_.end());
	const auto selected = std::ranges::find(catalog_paths_, catalog_model_);
	catalog_index_ = static_cast<int>(selected - catalog_paths_.begin());
	if (selected == catalog_paths_.end()) catalog_paths_.push_back(catalog_model_);
	applied_catalog_index_ = catalog_index_;
	catalog_labels_.assign(1, "选择音色");
	for (std::size_t i = 1; i < catalog_paths_.size(); ++i)
		catalog_labels_.push_back(path_filename(catalog_paths_[i]));
	catalog_items_.clear();
	for (const auto& label : catalog_labels_) catalog_items_.push_back(label.c_str());
	auto& combo = root.at<Id("rvcParamsCard")>().child.at<Id("rvcParamsCol"), Id("rvcTabConvert"),
		Id("rvcConvertTabWrap"), Id("rvcConvertScroll"), Id("rvcConvertCol"), Id("rvcModelMenu"),
		Id("rvcModelPreset")>();
	combo.items = catalog_items_.data();
	combo.count = static_cast<int>(catalog_items_.size());
}

void RvcPage::setup_separation(SeparationCol& col) {
	col.spacing = metrics::fontSize() * 0.42f;
	col.at<Id("rvcSepTitle")>().title = "PyMSS 音源分离";
	const auto workspace = find_workspace_root();
	separation_models_ = app->cfg.gsv_uvr.empty() ? std::string{} : path_join(app->cfg.gsv_uvr, "roformer");
	if (!is_directory(separation_models_))
		separation_models_ = path_join(workspace, "gsv_cpp/out/models/uvr/roformer");
	if (!is_directory(separation_models_))
		separation_models_ = path_join(app->cfg.rvc_root, "assets/pymss_weights");
	separation_primary_ = path_join(path_join(app->cfg.output_dir, "rvc"), "separation");
	const auto file_row = [](auto& row, std::string& value, const char* label, const char* filter) {
		row.label = label;
		row.valueFn = [&value] { return value; };
		row.showOpen = false;
		row.onBrowse = [&value, label, filter] {
			dialogs().pick_file([&value](const std::string& path) { value = path; }, label, {{label, filter}});
		};
	};
	const auto folder_row = [this](auto& row, std::string& value, const char* label, bool open) {
		row.label = label;
		row.valueFn = [&value] { return value; };
		row.showOpen = open;
		row.onOpen = [this, &value] { if (!value.empty()) app->open_path(value); };
		row.onBrowse = [&value, label] {
			dialogs().pick_folder([&value](const std::string& path) { value = path; }, label);
		};
	};
	auto& input = col.at<Id("rvcSepInput")>();
	input.label = "输入音频（可多选）";
	input.valueFn = [this] {
		if (separation_inputs_.size() == 1) return separation_inputs_.front();
		if (!separation_inputs_.empty()) return "已选择 " + std::to_string(separation_inputs_.size()) + " 个音频";
		return separation_input_;
	};
	input.showOpen = false;
	input.onBrowse = [this] {
		dialogs().pick_files([this](std::vector<std::string> paths) {
			separation_input_.clear();
			separation_inputs_ = std::move(paths);
		}, "选择一个或多个输入音频", {{kInputFilters, kInputPatterns}});
	};
	auto& input_dir = col.at<Id("rvcSepInputDir")>();
	input_dir.label = "选择输入目录";
	input_dir.onClick = [this] {
		dialogs().pick_folder([this](const std::string& path) {
			separation_input_ = path;
			separation_inputs_.clear();
		}, "选择输入目录");
	};
	separation_preset_items_.push_back("自定义 Roformer");
	for (const auto& preset : rvc::pipeline::separation_presets()) {
		separation_preset_items_.push_back(preset.id.data());
	}
	auto& preset = col.at<Id("rvcSepPreset")>();
	preset.current = &separation_preset_;
	preset.items = separation_preset_items_.data();
	preset.count = static_cast<int>(separation_preset_items_.size());
	folder_row(col.at<Id("rvcSepModels")>(), separation_models_, "预设模型目录", false);
	file_row(col.at<Id("rvcSepWeights")>(), separation_weights_, "模型权重", "*.ckpt");
	file_row(col.at<Id("rvcSepYaml")>(), separation_yaml_, "YAML 配置（可选，同名自动读取）", "*.yaml;*.yml");
	folder_row(col.at<Id("rvcSepPrimary")>(), separation_primary_, "主音轨输出目录", true);
	folder_row(col.at<Id("rvcSepSecondary")>(), separation_secondary_, "附属音轨目录（默认同主音轨）", true);
	auto& device = col.at<Id("rvcSepDevice")>();
	static constexpr const char* devices[] = {"CPU", "CUDA", "DirectML（使用所选适配器）"};
	device.current = &separation_device_;
	device.items = devices;
	device.count = static_cast<int>(std::size(devices));
	auto& format = col.at<Id("rvcSepFormat")>();
	static constexpr const char* formats[] = {"WAV 浮点", "FLAC 无损", "MP3", "M4A"};
	format.current = &separation_format_;
	format.items = formats;
	format.count = 4;
	auto& bitrate = col.at<Id("rvcSepBitrate")>();
	bitrate.name = "码率 (kbps)";
	bitrate.value = &separation_bitrate_;
	bitrate.mn = 32;
	bitrate.mx = 320;
	auto& actions = col.at<Id("rvcSepActions")>();
	actions.at<Id("rvcSepStart")>().label = "开始分离";
	actions.at<Id("rvcSepStart")>().onClick = [this] { start_separation(); };
	actions.at<Id("rvcSepStop")>().label = "取消";
	actions.at<Id("rvcSepStop")>().onClick = [this] { separation_thread_.request_stop(); };
}

void RvcPage::draw_separation(SeparationCol& col, float fs) {
	bool busy;
	{
		const std::scoped_lock lock(separation_mutex_);
		busy = separation_running_;
	}
	const auto style_path = [&](auto& row) {
		mk::styleOf(row.browse_) = path_button_style(fs);
		sizeOf(row).fixedHEm = 3.15f;
		setEnabled(row, !busy);
	};
	style_path(col.at<Id("rvcSepInput")>());
	style_path(col.at<Id("rvcSepModels")>());
	style_path(col.at<Id("rvcSepWeights")>());
	style_path(col.at<Id("rvcSepYaml")>());
	style_path(col.at<Id("rvcSepPrimary")>());
	style_path(col.at<Id("rvcSepSecondary")>());
	const bool custom = separation_preset_ == 0;
	auto& model_info = col.at<Id("rvcSepModelInfo")>();
	setVisible(model_info, !custom);
	if (!custom) {
		const auto& preset = rvc::pipeline::separation_presets()[separation_preset_ - 1];
		model_info.text = std::format("底层模型 · {} | {}", preset.model_type, preset.id);
	}
	setVisible(col.at<Id("rvcSepModels")>(), !custom);
	setVisible(col.at<Id("rvcSepWeights")>(), custom);
	setVisible(col.at<Id("rvcSepYaml")>(), custom);
	setVisible(col.at<Id("rvcSepBitrate")>(), separation_format_ >= 2);
	setEnabled(col.at<Id("rvcSepInputDir")>(), !busy);
	setEnabled(col.at<Id("rvcSepPreset")>(), !busy);
	setEnabled(col.at<Id("rvcSepDevice")>(), !busy);
	setEnabled(col.at<Id("rvcSepFormat")>(), !busy);
	setEnabled(col.at<Id("rvcSepBitrate")>(), !busy);
	auto& actions = col.at<Id("rvcSepActions")>();
	auto& start = actions.at<Id("rvcSepStart")>();
	auto& stop = actions.at<Id("rvcSepStop")>();
	setEnabled(start, !busy && (!separation_input_.empty() || !separation_inputs_.empty()) && !separation_primary_.empty()
		&& (custom ? !separation_weights_.empty() : !separation_models_.empty()));
	setEnabled(stop, busy);
	apply_button_style(start, style_primary(pal(), fs), fs);
	apply_button_style(stop, style_secondary(pal(), fs), fs);
}

void RvcPage::start_separation() {
	rvc::pipeline::SeparationRequest request;
	request.input = to_path(separation_input_);
	for (const auto& path : separation_inputs_) request.inputs.push_back(to_path(path));
	request.primary = to_path(separation_primary_);
	request.secondary = to_path(separation_secondary_.empty() ? separation_primary_ : separation_secondary_);
	if (separation_preset_ == 0) {
		request.weights = to_path(separation_weights_);
		request.config = to_path(separation_yaml_);
	} else {
		request.models = to_path(separation_models_);
		request.preset_id = separation_preset_items_.at(separation_preset_);
	}
	request.device = separation_device_ == 2 ? "dml:" + std::to_string(app->cfg.rvc_device_index)
		: separation_device_ == 1 ? "cuda" : "cpu";
	static constexpr rvc::io::AudioFormat formats[] = {rvc::io::AudioFormat::Wav, rvc::io::AudioFormat::Flac,
		rvc::io::AudioFormat::Mp3, rvc::io::AudioFormat::M4a};
	request.format = formats[std::clamp(separation_format_, 0, 3)];
	request.bitrate = separation_bitrate_;
	{
		const std::scoped_lock lock(separation_mutex_);
		if (separation_running_) return;
		separation_running_ = true;
		separation_progress_ = 0.0f;
		separation_status_ = "准备分离";
		separation_error_.clear();
	}
	separation_thread_ = std::jthread([this, request = std::move(request)](std::stop_token stop) {
		try {
			const auto result = rvc::pipeline::separate_audio(request, stop, [this](auto event) {
				const std::scoped_lock lock(separation_mutex_);
				separation_progress_ = (static_cast<float>(event.processed) + event.file_fraction) /
					static_cast<float>(event.total);
				if (event.error) separation_error_ = std::move(event.message);
				else if (!event.message.empty()) separation_status_ = std::move(event.message);
			});
			const std::scoped_lock lock(separation_mutex_);
			separation_status_ = std::format("{} · 成功 {} / {} · 失败 {}",
				result.cancelled ? "已取消" : "已完成", result.completed, result.total, result.failed);
			separation_running_ = false;
		} catch (const std::exception& error) {
			const std::scoped_lock lock(separation_mutex_);
			separation_status_ = "分离失败";
			separation_error_ = error.what();
			separation_running_ = false;
		}
	});
}

void RvcPage::draw(const Rect& r) {
	if (!app) return;
	App& a = *app;
	const float fs = metrics::fontSize();
	const Palette& p = pal();

	root.spacing = fs * 0.90f;
	auto& paramsCard = root.at<Id("rvcParamsCard")>();
	style_card(paramsCard, fs);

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
			scroll.padding = ImVec2{fs * 0.10f, fs * 0.10f};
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

	if (catalog_root_ != a.cfg.rvc_root || catalog_model_ != a.cfg.rvc_model) refresh_inference_models();
	if (catalog_index_ != applied_catalog_index_ && !a.rvc_runner.busy()) {
		a.rvc_runner.unload_model();
		a.cfg.rvc_model = catalog_paths_[catalog_index_];
		a.cfg.rvc_index.clear();
		a.dirty_settings = true;
		catalog_model_ = a.cfg.rvc_model;
		applied_catalog_index_ = catalog_index_;
	}
	auto& model_menu = cvt.at<Id("rvcModelMenu")>();
	model_menu.spacing = fs * 0.35f;
	setEnabled(model_menu, !a.rvc_runner.busy());
	setEnabled(model_menu.at<Id("rvcModelUnload")>(), !a.cfg.rvc_model.empty());
	apply_button_style(model_menu.at<Id("rvcModelRefresh")>(), style_secondary(p, fs), fs);
	apply_button_style(model_menu.at<Id("rvcModelUnload")>(), style_secondary(p, fs), fs);
	auto& mode = cvt.at<Id("rvcConvertMode")>();
	mode.spacing = fs * 0.35f;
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
		setEnabled(run, !a.rvc.running && a.rvc_can_run());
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
		auto& merge_group = tools.at<Id("rvcMergeGroup")>();
		auto& extract_group = tools.at<Id("rvcExtractGroup")>();
		auto& info_group = tools.at<Id("rvcInfoGroup")>();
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

	// 分离线程状态镜像到 App，底部状态栏用
	{
		const std::scoped_lock lock(separation_mutex_);
		a.rvc_sep_running = separation_running_;
		a.rvc_sep_progress = separation_progress_;
		a.rvc_sep_status = separation_status_;
		a.rvc_sep_error = separation_error_;
	}

	// 结果操作条：试听 / 打开输出目录（固定在参数卡底部；状态在窗口底部状态栏）
	auto& doneRow = paramsCard.child.at<Id("rvcDoneRow")>();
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
		footer.spacing = fs * 0.60f;
		const bool faq = a.rvc_tab_index == 3;
		setVisible(footer, !faq);
		auto& primary = footer.at<Id("rvcFooterPrimary")>();
		auto& secondary = footer.at<Id("rvcFooterSecondary")>();
		auto& cancel = footer.at<Id("rvcFooterCancel")>();
		if (a.rvc_tab_index == 0) {
			primary.label = a.rvc.running ? "转换中…" : "开始转换";
			setEnabled(primary, !a.rvc.running && a.rvc_can_run());
			primary.onClick = [&a] { a.start_rvc(); };
			secondary.label = "输出目录";
			setEnabled(secondary, true);
			secondary.onClick = [&a] { a.open_path(a.cfg.output_dir); };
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
			bool sep_busy = false;
			{
				const std::scoped_lock lock(separation_mutex_);
				sep_busy = separation_running_;
			}
			primary.label = sep_busy ? "分离中…" : "开始分离";
			setEnabled(primary, !sep_busy);
			primary.onClick = [this] { start_separation(); };
			secondary.label = "输出目录";
			setEnabled(secondary, true);
			secondary.onClick = [this] { app->open_path(path_parent(separation_primary_)); };
			cancel.label = "停止分离";
			setEnabled(cancel, sep_busy);
			cancel.onClick = [this] { separation_thread_.request_stop(); };
			setVisible(tabs.at<Id("rvcTabSep"), Id("rvcSepWrap"), Id("rvcSepScroll"), Id("rvcSepCol")>().at<Id("rvcSepActions")>(), false);
		}
		apply_button_style(primary, style_primary(p, fs), fs);
		apply_button_style(secondary, style_secondary(p, fs), fs);
		apply_button_style(cancel, style_secondary(p, fs), fs);
	}

	// —— 多说话人信息（模型切换时读取一次；只读 .pth 的 speaker_info/emb_g）——
	if (a.cfg.rvc_model != speakers_model_path_) {
		speakers_model_path_ = a.cfg.rvc_model;
		speakers_.clear();
		speaker_items_.clear();
		speaker_item_ptrs_.clear();
		speaker_count_ = 0;
		speakers_error_.clear();
		speaker_index = 0;
		if (!a.cfg.rvc_model.empty() && path_exists(a.cfg.rvc_model)) {
			auto info = voc::inspect_rvc_model_speakers(a.cfg.rvc_model);
			if (info) {
				speaker_count_ = info->speaker_count;
				for (const auto& entry : info->speakers) {
					speakers_.push_back(entry);
					speaker_items_.push_back(entry.name + "（id " + std::to_string(entry.id) + "）");
				}
			} else {
				speakers_error_ = info.error();
			}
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
			setEnabled(sidW, !a.rvc.running);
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
		if (!speakers_error_.empty()) {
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
