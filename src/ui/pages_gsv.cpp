#include "ui/gsv_i18n.h"
#include "ui/page_gsv.h"
#include "gsv/tts.h"
#include "gsv/checkpoint_version.h"

#include "core/audio_clip.h"
#include "core/fsutil.h"
#include "core/text.h"
#include "ui/dialog_service.h"
#include "ui/theme.h"
#include "ui/widgets.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

// GPT-SoVITS v5 合成页：左侧模型/参考音/文本/参数，右侧运行状态与日志。
// 引擎在 gsv_cpp 的 gsv_engine（进程内静态库），加载/编码/生成在后台线程跑（App::poll_gsv）。

namespace voc::ui {

using namespace Mk::wg2;

namespace {

const char* const kVersionItems[2] = {gsv_caption("v5turbo（4 步，快）"), gsv_caption("v5dev（32 步，质量）")};
const char* const kWeightItems[3] = {"GPT S1", "SoVITS S2", gsv_caption("LoRA 底模")};

std::string& gsv_weight_path(AppConfig& cfg, int index) {
	if (index == 0) return cfg.gsv_gpt_weights;
	if (index == 1) return cfg.gsv_sovits_weights;
	return cfg.gsv_sovits_base;
}
const char* const kSplitItems[6] = {"cut0", "cut1", "cut2", "cut3", "cut4", "cut5"};
const char* const kDeviceItems[2] = {"CPU", gsv_caption("CUDA（需 GPU 构建）")};
const char* const kLanguageValues[]{"", "zh", "all_zh", "en", "auto", "yue", "all_yue", "auto_yue", "ja", "all_ja", "ko", "all_ko"};
const char* const kLanguageItems[]{gsv_caption("跟随待合成文本"), gsv_caption("中英混读", "中英混合"), gsv_caption("指定中文", "中文"), gsv_caption("英语", "英文"), gsv_caption("自动识别", "多语种混合"),
	gsv_caption("粤英混读", "粤英混合"), gsv_caption("指定粤语", "粤语"), gsv_caption("自动粤语", "多语种混合(粤语)"), gsv_caption("日英混读", "日英混合"), gsv_caption("指定日语", "日文"), gsv_caption("韩英混读", "韩英混合"), gsv_caption("指定韩语", "韩文")};
constexpr int kLanguageCount = static_cast<int>(std::size(kLanguageValues));
static_assert(std::size(kLanguageValues) == std::size(kLanguageItems));

int language_index_from(std::string_view value, int first) {
	for (int i = first; i < kLanguageCount; ++i) {
		if (value == kLanguageValues[i]) return i - first;
	}
	return 0;
}
// CFM 变体下拉：默认项映射到 Request 的 0 / NaN（= 按模型 meta.json 默认），其余为导出期常量
const char* const kStepsItems[5] = {gsv_caption("默认"), gsv_caption("4 步"), gsv_caption("8 步"), gsv_caption("16 步"), gsv_caption("32 步")};
const char* const kCfgItems[4] = {gsv_caption("默认"), "0.0", "1.0", "1.3"};
constexpr int kStepsValues[5] = {0, 4, 8, 16, 32};
constexpr float kCfgValues[4] = {-1.0f, 0.0f, 1.0f, 1.3f};
// fp16 三态（持久化到 settings.ini 的 gsv_use_fp16：auto/on/off）
const char* const kFp16Items[3] = {gsv_caption("auto（CUDA 满足官方规则才开）"), gsv_caption("on（强制 CUDA half）"), gsv_caption("off（强制 fp32）")};
const char* const kFp16Values[3] = {"auto", "on", "off"};

// 参考音格式（引擎侧 Media Foundation 解码；WAV 走内置读取）：与 gsv_infer/官方 TTS 一致
bool is_supported_ref_extension(const std::string& path) {
	std::string ext = path_extension(path);
	for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return ext == ".wav" || ext == ".wave" || ext == ".flac" || ext == ".mp3" || ext == ".m4a" ||
		   ext == ".aac" || ext == ".wma" || ext == ".ogg" || ext == ".oga" || ext == ".opus";
}

int fp16_index_from(const std::string& value) {
	for (int i = 0; i < 3; ++i) {
		if (value == kFp16Values[i]) return i;
	}
	return 0;   // 未知值按 auto（config 加载时已回退）
}

int split_index_from(const std::string& method) {
	for (int i = 0; i < 6; ++i) {
		if (method == kSplitItems[i]) return i;
	}
	return 5;
}

int steps_index_from(int steps) {
	for (int i = 0; i < 5; ++i) {
		if (kStepsValues[i] == steps) return i;
	}
	return 0;
}

int cfg_index_from(float cfg_rate) {
	if (cfg_rate < 0.0f) return 0;
	for (int i = 1; i < 4; ++i) {
		if (kCfgValues[i] == cfg_rate) return i;
	}
	return 0;
}

std::string models_for_version(const AppConfig& cfg, int version) {
	// 自动模式（默认）：跟程序目录模型根（<exe>\models\gsv\v5*）走；
	// 手动指定了模型目录：沿用它的兄弟目录（v5turbo <-> v5dev）。
	if (cfg.gsv_models.empty() || cfg.gsv_models == AppConfig::auto_gsv_models(cfg.gsv_version))
		return AppConfig::auto_gsv_models(version);
	return path_join(path_parent(cfg.gsv_models), version == 1 ? "v5dev" : "v5turbo");
}

// cache-dit 模式（官方 inference_webui.py:1392-1396 的 dropdown choices）
const char* const kCacheDitItems[5] = {gsv_caption("off（默认，关闭）"), gsv_caption("auto（v5dev ≥16 步选 F8）"), "f4", "f8", "f16"};
const char* const kCacheDitValues[5] = {"off", "auto", "f4", "f8", "f16"};

int cache_dit_index_from(const std::string& value) {
	for (int i = 0; i < 5; ++i) {
		if (value == kCacheDitValues[i]) return i;
	}
	return 0;
}

// —— 权重目录枚举（官方 config.py:100-135 get_weights_names 的 C++ 等价）——
// 双入口：手选文件（PathRow）+ 目录扫描下拉。候选来源：
//   * 模型包目录（含 t2s.pt 的 <gsv_root>/out/models/*）→ 作为 GPT S1 目录直载候选
//   * <gsv_root>/out/models/*/、<gsv_root>/assets/weights/ 下的 .ckpt / .pth
//   * 参考 Py 工程（<root>/GPT-SoVITS）的 GPT_weights_v5* / SoVITS_weights_v5*（存在才扫描）
struct WeightCandidate {
	std::string path;    // 空 = 不指定（用模型包默认权重）
	std::string label;
};

void push_weight_candidate(std::vector<WeightCandidate>& out, const std::string& path, std::string label) {
	if (path.empty()) return;
	for (const WeightCandidate& candidate : out) {
		if (candidate.path == path) return;
	}
	out.push_back({path, std::move(label)});
}

void scan_weight_dir(std::vector<WeightCandidate>& out, const std::string& dir, const char* extension,
	const std::string& prefix) {
	if (!is_directory(dir)) return;
	for (const auto& entry : list_directory(dir)) {
		if (entry.directory || path_extension(entry.name) != extension) continue;
		push_weight_candidate(out, entry.path, prefix + entry.name);
	}
}

std::string pretrained_s2_path(const AppConfig& cfg, int version) {
	const std::string dir = cfg.gsv_training_base.empty()
		? path_join(cfg.root, "GPT-SoVITS/GPT_SoVITS/pretrained_models/gsv-v5-pretrained")
		: cfg.gsv_training_base;
	return path_join(dir, version == 0 ? "s2Gv5turbo.pth" : "s2Gv5dev.pth");
}

void collect_weight_candidates(const AppConfig& cfg, int type, std::vector<WeightCandidate>& out) {
	out.clear();
	out.push_back({std::string(), gsv_caption("（不指定：用模型包默认权重）")});
	const std::string models_root = is_directory(path_parent(cfg.gsv_models))
		? path_parent(cfg.gsv_models)
		: path_join(path_join(path_join(cfg.gsv_root, "out"), "models"), "");
	const std::string assets = path_join(path_join(cfg.gsv_root, "assets"), "weights");
	const std::string ref_repo = path_join(cfg.root, "GPT-SoVITS");
	if (type == 0) {
		// GPT S1：模型包目录 + *.ckpt（官方 GPT_weights* 同口径）
		if (is_directory(models_root)) {
			for (const auto& entry : list_directory(models_root)) {
				if (!entry.directory) continue;
				if (path_exists(path_join(entry.path, "t2s.pt")))
					push_weight_candidate(out, entry.path, entry.name + gsv_caption("（模型包 t2s.pt）"));
				scan_weight_dir(out, entry.path, ".ckpt", entry.name + "/");
			}
		}
		scan_weight_dir(out, assets, ".ckpt", "assets/weights/");
		scan_weight_dir(out, path_join(cfg.gsv_root, "GPT_weights_v5turbo"), ".ckpt", "GPT_weights_v5turbo/");
		scan_weight_dir(out, path_join(cfg.gsv_root, "GPT_weights_v5dev"), ".ckpt", "GPT_weights_v5dev/");
		scan_weight_dir(out, path_join(ref_repo, "GPT_weights_v5turbo"), ".ckpt", "GPT_weights_v5turbo/");
		scan_weight_dir(out, path_join(ref_repo, "GPT_weights_v5dev"), ".ckpt", "GPT_weights_v5dev/");
		return;
	}
	// SoVITS S2 / LoRA 底模：*.pth（models 包目录 + assets/weights + 官方 SoVITS_weights_v5*）
	for (int version = 0; version < 2; ++version) {
		const auto path = pretrained_s2_path(cfg, version);
		if (std::filesystem::is_regular_file(to_path(path)))
			push_weight_candidate(out, path, version == 0 ? gsv_caption("不训练直接推 v5turbo 底模") : gsv_caption("不训练直接推 v5dev 底模"));
	}
	if (is_directory(models_root)) {
		for (const auto& entry : list_directory(models_root)) {
			if (!entry.directory) continue;
			scan_weight_dir(out, entry.path, ".pth", entry.name + "/");
		}
	}
	scan_weight_dir(out, assets, ".pth", "assets/weights/");
	scan_weight_dir(out, path_join(ref_repo, "SoVITS_weights_v5turbo"), ".pth", "SoVITS_weights_v5turbo/");
	scan_weight_dir(out, path_join(cfg.gsv_root, "SoVITS_weights_v5turbo"), ".pth", "SoVITS_weights_v5turbo/");
	scan_weight_dir(out, path_join(cfg.gsv_root, "SoVITS_weights_v5dev"), ".pth", "SoVITS_weights_v5dev/");
	scan_weight_dir(out, path_join(ref_repo, "SoVITS_weights_v5dev"), ".pth", "SoVITS_weights_v5dev/");
	if (type == 2) {
		// LoRA 底模 = 全量 S2；排除官方 07/08 前缀的 LoRA 适配器（gsv_cpp docs §3.27）
		std::vector<WeightCandidate> filtered;
		filtered.push_back(out.front());
		for (const WeightCandidate& candidate : out) {
			if (candidate.path.empty()) continue;
			std::ifstream stream(to_path(candidate.path), std::ios::binary);
			char header[2]{};
			const bool lora = stream.read(header, 2) && header[0] == '0' && (header[1] == '7' || header[1] == '8');
			if (!lora) filtered.push_back(candidate);
		}
		out = std::move(filtered);
	}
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

// ChildRegion 渲染回调：GSV 运行日志（只画放得下的最后若干行）
void draw_gsv_log(App& app) {
	const Palette& p = pal();
	const float fs = metrics::fontSize();
	Canvas dl = Canvas::window();
	const Rect area = metrics::screenContentRect();
	const float line_h = fs * 1.38f;
	const float text_sz = fs * 0.78f;

	const auto& lines = app.gsv.lines;
	if (lines.empty()) {
		const char* hint = gsv_caption("选模型 / 参考音，填文本后点「开始生成」");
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

bool gsv_model_dir_complete(const std::string& dir, std::string& missing) {
    if (!is_directory(dir)) {
        missing = dir;
        return false;
    }
    for (const char* name : {"ssl.pt", "bert.pt", "vq.pt", "refprep.pt", "t2s.pt", "cfm.pt", "vocoder.pt"}) {
        if (!path_exists(path_join(dir, name))) {
            missing = name;
            return false;
        }
    }
    const bool split_encp = path_exists(path_join(dir, "encp_s1.pt")) &&
        path_exists(path_join(dir, "encp_s2.pt")) && path_exists(path_join(dir, "encp_bridge.pt"));
    if (!split_encp && !path_exists(path_join(dir, "encp.pt"))) {
        missing = "encp.pt";
        return false;
    }
    return true;
}

GsvPage::GsvPage(App& a) : app(&a), slice_panel(a), enhance_panel(a), asr_panel(a), annotation_panel(a),
	prepare_panel(a), training_panel(a) {
	data_views.at<Id("gsvSliceView")>().label = gsv_caption("音频切片", "语音切分");
	data_views.at<Id("gsvSliceView")>().onClick = [this] { data_tool = DataTool::Slice; };
	data_views.at<Id("gsvUvrView")>().label = "UVR5";
	data_views.at<Id("gsvUvrView")>().onClick = [this] { data_tool = DataTool::Uvr; };
	data_views.at<Id("gsvDenoiseView")>().label = gsv_caption("降噪", "语音降噪");
	data_views.at<Id("gsvDenoiseView")>().onClick = [this] { data_tool = DataTool::Denoise; };
	data_views.at<Id("gsvAsrView")>().label = gsv_caption("语音识别", "语音识别");
	data_views.at<Id("gsvAsrView")>().onClick = [this] { data_tool = DataTool::Asr; };
	data_views.at<Id("gsvAnnotationView")>().label = gsv_caption("标注校对", "语音文本校对标注工具");
	data_views.at<Id("gsvAnnotationView")>().onClick = [this] { data_tool = DataTool::Annotation; };
	data_views.at<Id("gsvPrepareView")>().label = gsv_caption("数据集准备", "训练集格式化工具");
	data_views.at<Id("gsvPrepareView")>().onClick = [this] { data_tool = DataTool::Prepare; };
	const float fs = metrics::fontSize();
	const Palette& p = pal();

	version_index = std::clamp(a.cfg.gsv_version, 0, 1);
	split_index = split_index_from(a.cfg.gsv_split);
	device_index = std::clamp(a.cfg.gsv_device, 0, 1);
	steps_index = steps_index_from(a.cfg.gsv_sample_steps);
	cfg_index = cfg_index_from(a.cfg.gsv_cfg_rate);
	fp16_index = fp16_index_from(a.cfg.gsv_use_fp16);
	cache_dit_index_ = cache_dit_index_from(a.cfg.gsv_cache_dit_mode);
	language_index = language_index_from(a.cfg.gsv_lang, 1);
	reference_language_index = language_index_from(a.cfg.gsv_ref_lang, 0);

	root.marginX = 0.0f;
	root.marginY = 0.0f;
	root.spacing = fs * 0.90f;
	setStretch(root.at<Id("gsvParamsCard")>(), 1.0f);

	// ============================ 左：模型 / 参考音 / 文本 / 参数 ============================
	{
		auto& card = root.at<Id("gsvParamsCard")>();
		style_card(card, fs);
		auto& col = card.child.at<Id("gsvParamsScroll")>().at<Id("gsvParamsCol")>();
		col.spacing = fs * 0.30f;

		// Combo 没有 onChange：绑定 shadow 索引，draw() 里比较后写回 cfg
		auto setup_combo = [](auto& combo, int* current, const char* const* items, int count) {
			combo.name = "";
			combo.current = current;
			combo.items = items;
			combo.count = count;
			setStretch(combo, 1.0f);
		};
		auto setup_combo_label = [](auto& label, const char* text) {
			label.text = text;
			label.textColor = mk::Col::TextDisabled;
		};
		// 采样参数行：左侧标签固定宽，右侧滑条铺满（数值显示在滑条内）
		auto setup_slider = [&a](auto& label, const char* text, auto& slider, auto* value, auto mn, auto mx,
			const char* fmt) {
			label.text = text;
			label.textColor = mk::Col::TextDisabled;
			sizeOf(label).fixedWEm = 7.2f;
			slider.name = "";
			slider.value = value;
			slider.mn = mn;
			slider.mx = mx;
			slider.format = fmt;
			slider.hideValue = false;
			setStretch(slider, 1.0f);
			slider.onChange = [&a](const auto&) { a.dirty_settings = true; };
		};

		auto& head = col.at<Id("gsvParamsTitle")>();
		head.title = gsv_caption("GPT-SoVITS 语音合成");
		head.subtitle = gsv_caption("v5：参考音 + 文本 → 48 kHz 音频（进程内推理，无需 Python）");

		auto& models = col.at<Id("gsvModels")>();
		models.label = gsv_caption("模型目录（v5turbo / v5dev）");
		models.valueFn = [&a] { return a.cfg.gsv_models; };
		models.showOpen = false;
		models.onBrowse = [&a] {
			dialogs().pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				std::string missing;
				if (!gsv_model_dir_complete(path, missing)) {
					const bool training_log = path.find("logs_s1") != std::string::npos || path.find("logs_s2") != std::string::npos;
					a.toast(training_log
						? gsv_caption("这是训练输出目录，不是完整模型包：请选 models\\gsv\\v5turbo；训练权重在下方单独选择")
						: gsv_caption("模型目录不完整，缺少：") + missing);
					return;
				}
				a.cfg.gsv_models = path;
				a.dirty_settings = true;
				a.toast(gsv_caption("GSV 模型目录已更新"));
			}, gsv_caption("选择 GPT-SoVITS 模型目录（含 ssl.pt / bert.pt / cfm.pt ...）"));
		};

		auto& weight_row = col.at<Id("gsvWeightRow")>();
		auto& weight_type = weight_row.at<Id("gsvWeightType")>();
		setup_combo(weight_type, &weight_index, kWeightItems, 3);
		sizeOf(weight_type).fixedWEm = 7.5f;
		auto& weight_file = weight_row.at<Id("gsvWeightFile")>();
		weight_file.compact = true;
		weight_file.openLabel = gsv_caption("清除");
		setStretch(weight_file, 1.0f);
		weight_file.valueFn = [this, &a] {
			const auto& path = gsv_weight_path(a.cfg, weight_index);
			return path.empty() ? std::string(weight_index == 2 ? gsv_caption("未选择") : gsv_caption("模型包默认权重"))
			                    : path_filename(path);
		};
		weight_file.onBrowse = [this, &a] {
			const int index = weight_index;
			if (index == 2 && a.cfg.gsv_sovits_weights.empty()) {
				a.toast(gsv_caption("请先选择 SoVITS S2 LoRA 适配器"));
				return;
			}
			const bool gpt = index == 0;
			const std::string_view extension = gpt ? ".ckpt" : ".pth";
			dialogs().pick_file([this, &a, index, extension](const std::string& path) {
				if (path.empty()) return;
				if (path_extension(path) != extension) {
					a.toast(gsv_format("请选择 {} 权重文件", extension));
					return;
				}
				select_weight(a, index, path);
			}, index == 2 ? gsv_caption("选择 LoRA 训练所用的 V5 SoVITS 底模") :
				index == 1 ? gsv_caption("选择 V5 SoVITS S2 全量权重或 LoRA") : gsv_caption("选择 GPT S1 权重"),
				{{gpt ? gsv_caption("GPT 权重") : gsv_caption("SoVITS 权重"), gpt ? "*.ckpt" : "*.pth"}});
		};
		weight_file.onOpen = [this, &a] {
			select_weight(a, weight_index, {});
		};

		// 权重目录枚举下拉（官方 config.py:100-135 get_weights_names 等价）：
		// 与上一行「手选文件」双入口——枚举项只是快捷候选，手选仍可覆盖任意路径。
		auto& weight_pick = col.at<Id("gsvWeightPickRow")>();
		weight_pick.spacing = fs * 0.35f;
		auto& weight_preset = weight_pick.at<Id("gsvWeightPreset")>();
		weight_preset.name = "";
		weight_preset.current = &weight_preset_index_;
		sizeOf(weight_preset).fixedWEm = 15.0f;
		setStretch(weight_preset, 1.0f);
		auto& weight_refresh = weight_pick.at<Id("gsvWeightRefresh")>();
		weight_refresh.label = gsv_caption("刷新", "刷新模型路径");
		weight_refresh.onClick = [this] { rescan_weight_candidates_ = true; };
		rescan_weights(a);   // 首次枚举（候选列表 + 当前路径回填索引）

		auto& mode_row = col.at<Id("gsvModeRow")>();
		mode_row.spacing = fs * 0.55f;
		setup_combo_label(mode_row.at<Id("gsvVersionLabel")>(), gsv_caption("版本"));
		setup_combo(mode_row.at<Id("gsvVersion")>(), &version_index, kVersionItems, 2);
		setup_combo_label(mode_row.at<Id("gsvDeviceLabel")>(), gsv_caption("设备"));
		setup_combo(mode_row.at<Id("gsvDevice")>(), &device_index, kDeviceItems, 2);

		// fp16 三态（持久化 gsv_use_fp16）
		auto& fp16_row = col.at<Id("gsvFp16Row")>();
		fp16_row.spacing = fs * 0.45f;
		setup_combo_label(fp16_row.at<Id("gsvFp16Label")>(), gsv_caption("半精度 fp16"));
		setup_combo(fp16_row.at<Id("gsvFp16")>(), &fp16_index, kFp16Items, 3);

		auto& language_row = col.at<Id("gsvLanguageRow")>();
		language_row.spacing = fs * 0.45f;
		setup_combo_label(language_row.at<Id("gsvLanguageLabel")>(), gsv_caption("合成语言", "需要合成的文本的语种"));
		setup_combo(language_row.at<Id("gsvLanguage")>(), &language_index, kLanguageItems + 1, kLanguageCount - 1);
		setup_combo_label(language_row.at<Id("gsvRefLanguageLabel")>(), gsv_caption("参考语言", "参考音频的语种"));
		setup_combo(language_row.at<Id("gsvRefLanguage")>(), &reference_language_index, kLanguageItems, kLanguageCount);

		auto& ref = col.at<Id("gsvRef")>();
		ref.label = gsv_caption("参考音频（WAV/FLAC/MP3/M4A…，3~10 秒）");
		ref.valueFn = [&a] { return a.cfg.gsv_ref_wav.empty() ? std::string(gsv_caption("（未选择）")) : a.cfg.gsv_ref_wav; };
		ref.showOpen = false;
		ref.onBrowse = [&a] {
			dialogs().pick_file([&a](const std::string& path) {
				if (path.empty()) return;
				if (!is_supported_ref_extension(path)) {
					a.toast(gsv_caption("参考音频支持 WAV、FLAC、MP3、M4A、AAC、WMA 和 Ogg"));
					return;
				}
				const auto checked = gsv::validate_reference_audio(path);
				if (!checked.ok) {
					a.toast(checked.error);
					return;
				}
				a.cfg.gsv_ref_wav = path;
				a.dirty_settings = true;
				a.toast(gsv_caption("参考音频已选择"));
			}, gsv_caption("选择 3~10 秒参考音频"),
				{{gsv_caption("音频"), "*.wav;*.wave;*.flac;*.mp3;*.m4a;*.aac;*.wma;*.ogg;*.oga;*.opus"}, {gsv_caption("所有文件"), "*.*"}});
		};

		auto& ref_label = col.at<Id("gsvRefTextLabel")>();
		ref_label.text = gsv_caption("参考文本（与参考音频内容一致）", "参考音频的文本");
		ref_label.textColor = mk::Col::TextDisabled;
		auto& ref_text = col.at<Id("gsvRefText")>();
		ref_text.name = "##gsvRefTextEdit";
		ref_text.placeholder = gsv_caption("例如：大家好，这是一段用于测试的参考音频。");
		ref_text.setText(a.cfg.gsv_ref_text);
		ref_text.onChange = [&a](const std::string& value) {
			a.cfg.gsv_ref_text = value;
			a.dirty_settings = true;
		};

		auto& text_label = col.at<Id("gsvTextLabel")>();
		text_label.text = gsv_caption("待合成文本", "需要合成的文本");
		text_label.textColor = mk::Col::TextDisabled;

		// 语音合成页内 Tab：合成参数 / 待合成文本
		synth_tabs_.spacing = fs * 0.40f;
		auto& params_tab = synth_tabs_.at<Id("gsvSynthParamsTab")>();
		params_tab.label = gsv_caption("合成参数");
		params_tab.onClick = [this] { synth_tab_ = 0; };
		auto& text_tab = synth_tabs_.at<Id("gsvSynthTextTab")>();
		text_tab.label = gsv_caption("待合成文本", "编辑需要合成的文本");
		text_tab.onClick = [this] { synth_tab_ = 1; };

		// 「待合成文本」Tab 页（全宽编辑页）
		auto& editor_col = text_editor_.child;
		auto& editor_head = editor_col.at<Id("gsvTextEditorHead")>();
		editor_head.at<Id("gsvTextEditorTitle")>().title = gsv_caption("待合成文本", "编辑需要合成的文本");
		editor_head.at<Id("gsvTextEditorTitle")>().subtitle =
			gsv_caption("支持多行长文本；完成后返回合成参数。");
		auto& editor = editor_col.at<Id("gsvTextEditorInput")>();
		editor.name = "##gsvTextEditorInput";
		editor.onChange = [&a](const std::string& value) {
			a.cfg.gsv_text = value;
			a.dirty_settings = true;
		};
		auto& editor_actions = editor_col.at<Id("gsvTextEditorActions")>();
		editor_actions.spacing = fs * 0.55f;
		auto& clear = editor_actions.at<Id("gsvTextEditorClear")>();
		clear.label = gsv_caption("清空");
		clear.onClick = [&a] {
			a.cfg.gsv_text.clear();
			a.dirty_settings = true;
		};
		auto& paste = editor_actions.at<Id("gsvTextEditorPaste")>();
		paste.label = gsv_caption("粘贴");
		paste.onClick = [&a] {
			const std::string clip = metrics::clipboard();
			if (clip.empty()) return;
			a.cfg.gsv_text = clip;
			a.dirty_settings = true;
		};
		auto& done = editor_actions.at<Id("gsvTextEditorDone")>();
		done.label = gsv_caption("返回参数");
		done.onClick = [this] { synth_tab_ = 0; };
		editor_head.at<Id("gsvTextEditorCount")>().textColor = mk::Col::TextDisabled;

		auto& split_row = col.at<Id("gsvSplitRow")>();
		split_row.spacing = fs * 0.45f;
		setup_combo_label(split_row.at<Id("gsvSplitLabel")>(), gsv_caption("切分", "切分"));
		setup_combo(split_row.at<Id("gsvSplit")>(), &split_index, kSplitItems, 6);
		setup_combo_label(split_row.at<Id("gsvStepsLabel")>(), gsv_caption("步数"));
		setup_combo(split_row.at<Id("gsvSteps")>(), &steps_index, kStepsItems, 5);
		setup_combo_label(split_row.at<Id("gsvCfgLabel")>(), "CFG");
		setup_combo(split_row.at<Id("gsvCfg")>(), &cfg_index, kCfgItems, 4);

		auto& top_k_row = col.at<Id("gsvTopKRow")>();
		setup_slider(top_k_row.at<Id("gsvTopKLabel")>(), "Top-K", top_k_row.at<Id("gsvTopK")>(),
			&a.cfg.gsv_top_k, 1, 100, "%d");
		auto& top_p_row = col.at<Id("gsvTopPRow")>();
		setup_slider(top_p_row.at<Id("gsvTopPLabel")>(), "Top-P", top_p_row.at<Id("gsvTopP")>(),
			&a.cfg.gsv_top_p, 0.1f, 1.0f, "%.2f");
		auto& temperature_row = col.at<Id("gsvTemperatureRow")>();
		setup_slider(temperature_row.at<Id("gsvTemperatureLabel")>(), gsv_caption("温度", "temperature"),
			temperature_row.at<Id("gsvTemperature")>(), &a.cfg.gsv_temperature, 0.5f, 2.0f, "%.2f");
		auto& repetition_row = col.at<Id("gsvRepetitionRow")>();
		setup_slider(repetition_row.at<Id("gsvRepetitionLabel")>(), gsv_caption("重复惩罚", "重复惩罚"),
			repetition_row.at<Id("gsvRepetition")>(), &a.cfg.gsv_repetition_penalty, 1.0f, 2.0f, "%.2f");
		auto& fragment_row = col.at<Id("gsvFragmentRow")>();
		setup_slider(fragment_row.at<Id("gsvFragmentLabel")>(), gsv_caption("片段间隔", "分段间隔(秒)"),
			fragment_row.at<Id("gsvFragment")>(), &a.cfg.gsv_fragment_interval, 0.0f, 1.0f, "%.2f");
		auto& speed_row = col.at<Id("gsvSpeedRow")>();
		setup_slider(speed_row.at<Id("gsvSpeedLabel")>(), gsv_caption("语速", "语速"), speed_row.at<Id("gsvSpeed")>(),
			&a.cfg.gsv_speed, 0.5f, 2.0f, "%.2f");
		auto& seed_row = col.at<Id("gsvSeedRow")>();
		setup_slider(seed_row.at<Id("gsvSeedLabel")>(), gsv_caption("种子", "随机种子"), seed_row.at<Id("gsvSeed")>(),
			&a.cfg.gsv_seed, 0, 999999, "%d");

		// —— 进阶：官方 TTS.run / WebUI 高级参数（INTEGRATION G19/G20/G23/G24/G25；默认折叠）——
		auto& advanced = col.at<Id("gsvAdvanced")>();
		advanced.title = gsv_caption("进阶（官方 TTS.run / WebUI 参数）");
		advanced.defaultOpen = false;
		auto& adv = advanced.at<Id("gsvAdvancedCol")>();
		adv.spacing = fs * 0.35f;
		{
			auto& batch_row = adv.at<Id("gsvBatchRow")>();
			batch_row.spacing = fs * 0.40f;
			setup_slider(batch_row.at<Id("gsvBatchLabel")>(), "batch", batch_row.at<Id("gsvBatchSize")>(),
				&a.cfg.gsv_batch_size, 1, 16, "%d");
			setup_slider(batch_row.at<Id("gsvBatchThrLabel")>(), gsv_caption("阈值"), batch_row.at<Id("gsvBatchThreshold")>(),
				&a.cfg.gsv_batch_threshold, 0.0f, 1.0f, "%.2f");
		}
		{
			auto& toggles = adv.at<Id("gsvBatchToggleRow")>();
			toggles.spacing = fs * 0.45f;
			auto setup_check = [&a](auto& box, const char* text, bool* value) {
				box.name = text;
				box.checked = value;
				box.onChange = [&a](bool) { a.dirty_settings = true; };
			};
			setup_check(toggles.at<Id("gsvSplitBucket")>(), gsv_caption("分桶", "数据分桶(并行推理时会降低一点计算量)"), &a.cfg.gsv_split_bucket);
			setup_check(toggles.at<Id("gsvReturnFragment")>(), gsv_caption("逐段返回"), &a.cfg.gsv_return_fragment);
			setup_check(toggles.at<Id("gsvSemanticStream")>(), gsv_caption("语义流式"), &a.cfg.gsv_semantic_streaming);
			setup_check(toggles.at<Id("gsvFlashAttention")>(), "FlashAttn", &a.cfg.gsv_use_flash_attention);
			setup_check(toggles.at<Id("gsvCudaGraph")>(), "CUDA Graph", &a.cfg.gsv_use_cuda_graph);
		}
		{
			auto& cache_row = adv.at<Id("gsvCacheDitRow")>();
			cache_row.spacing = fs * 0.45f;
			auto& cache_label = cache_row.at<Id("gsvCacheDitLabel")>();
			cache_label.text = "cache-dit";
			cache_label.textColor = mk::Col::TextDisabled;
			sizeOf(cache_label).fixedWEm = 6.5f;
			auto& cache_combo = cache_row.at<Id("gsvCacheDit")>();
			cache_combo.name = "";
			cache_combo.current = &cache_dit_index_;
			cache_combo.items = kCacheDitItems;
			cache_combo.count = 5;
			setStretch(cache_combo, 1.0f);
		}
		{
			auto& params_row = adv.at<Id("gsvCacheDitParamsRow")>();
			params_row.spacing = fs * 0.40f;
			setup_slider(params_row.at<Id("gsvCacheFnLabel")>(), "fn", params_row.at<Id("gsvCacheFn")>(),
				&a.cfg.gsv_cache_dit_fn, -1, 64, "%d");
			setup_slider(params_row.at<Id("gsvCacheThrLabel")>(), "thr", params_row.at<Id("gsvCacheThr")>(),
				&a.cfg.gsv_cache_dit_threshold, 0.0f, 0.1f, "%.3f");
		}
		{
			auto& params_row = adv.at<Id("gsvCacheDitParamsRow2")>();
			params_row.spacing = fs * 0.40f;
			setup_slider(params_row.at<Id("gsvCacheWarmupLabel")>(), "warmup",
				params_row.at<Id("gsvCacheWarmup")>(), &a.cfg.gsv_cache_dit_warmup, 0, 32, "%d");
			setup_slider(params_row.at<Id("gsvCacheDsLabel")>(), "ds", params_row.at<Id("gsvCacheDs")>(),
				&a.cfg.gsv_cache_dit_downsample, 1, 32, "%d");
		}

		auto& hint = col.at<Id("gsvHint")>();
		hint.text = gsv_caption("参考音 3~10 秒，支持 WAV、FLAC、MP3、M4A、AAC、WMA 和 Ogg。进阶区含官方 TTS.run 参数（batch/逐段返回/cache-dit/FlashAttention/CUDA Graph）：CPU/进程内引擎路径生效，CUDA(DLL) 路径不支持（见运行日志）。");

		setStretch(col.at<Id("gsvParamsFill")>(), 1.0f);

		auto& actions = card.child.at<Id("gsvActions")>();
		actions.spacing = fs * 0.60f;
		actions.at<Id("gsvRun")>().label = gsv_caption("开始生成", "合成语音");
		actions.at<Id("gsvRun")>().onClick = [&a] { a.start_gsv(); };
		actions.at<Id("gsvCancel")>().label = gsv_caption("取消", "终止合成");
		actions.at<Id("gsvCancel")>().onClick = [&a] { a.cancel_gsv(); };
		actions.at<Id("gsvOpenOut")>().label = gsv_caption("输出目录", "输出文件夹路径");
		actions.at<Id("gsvOpenOut")>().onClick = [&a] { a.open_path(a.cfg.output_dir); };
	}

	// 结果操作条：试听 / 打开输出目录（固定在参数卡底部，状态信息在窗口底部状态栏）
	{
		auto& done_row = root.at<Id("gsvParamsCard")>().child.at<Id("gsvDoneRow")>();
		done_row.spacing = fs * 0.60f;
		done_row.at<Id("gsvPlay")>().label = gsv_caption("试听结果");
		done_row.at<Id("gsvPlay")>().onClick = [&a] {
			if (a.gsv.out_path.empty() || !path_exists(a.gsv.out_path)) {
				a.toast(gsv_caption("还没有可试听的结果"));
				return;
			}
			if (a.clip_playing && a.clip_path == a.gsv.out_path) {
				stop_playback();
				a.clip_playing = false;
				return;
			}
			if (start_playback(a.gsv.out_path, static_cast<float>(a.gsv.audio_seconds))) {
				a.clip_playing = true;
				a.clip_path = a.gsv.out_path;
				a.toast(gsv_caption("试听 · GPT-SoVITS 结果"));
			} else {
				a.toast(gsv_caption("无法播放结果文件"));
			}
		};
		done_row.at<Id("gsvOpenDir")>().label = gsv_caption("打开输出目录");
		done_row.at<Id("gsvOpenDir")>().onClick = [&a] { a.open_path(a.cfg.output_dir); };
		setVisible(done_row, false);
	}
	(void)p;
}

void GsvPage::select_weight(App& a, int type, const std::string& picked) {
	auto& selected = gsv_weight_path(a.cfg,type);
	if (selected == picked) return;
	if (type == 1) {
		a.cfg.gsv_sovits_base.clear();
		const auto detected = picked.empty() ? std::string{} : gsv::model::identify_v5_checkpoint(to_path(picked));
		if (!detected.empty()) {
			const int version = detected == "v5dev" ? 1 : 0;
			if (a.cfg.gsv_version != version || picked == pretrained_s2_path(a.cfg,version))
				a.cfg.gsv_models = models_for_version(a.cfg,version);
			version_index = applied_version_index_ = a.cfg.gsv_version = version;
		}
	}
	selected = picked;
	a.dirty_settings = true;
	a.request_gsv_weight_reload();
}

void GsvPage::rescan_weights(App& a) {
	// 枚举候选（官方 get_weights_names 语义）：模型包目录 / out/models / assets/weights / 参考 Py 工程权重目录
	std::vector<WeightCandidate> candidates;
	collect_weight_candidates(a.cfg, weight_index, candidates);
	weight_preset_paths_.clear();
	weight_preset_labels_.clear();
	for (const WeightCandidate& candidate : candidates) {
		weight_preset_paths_.push_back(candidate.path);
		weight_preset_labels_.push_back(candidate.label);
	}
	weight_preset_ptrs_.clear();
	weight_preset_ptrs_.reserve(weight_preset_labels_.size());
	for (const std::string& label : weight_preset_labels_) weight_preset_ptrs_.push_back(label.c_str());
	// 当前 cfg 路径在候选里时同步下拉索引，否则回「不指定」
	const std::string& current = gsv_weight_path(a.cfg, weight_index);
	weight_preset_index_ = 0;
	for (int i = 0; i < static_cast<int>(weight_preset_paths_.size()); ++i) {
		if (weight_preset_paths_[static_cast<std::size_t>(i)] == current) {
			weight_preset_index_ = i;
			break;
		}
	}
	weight_preset_applied_ = weight_preset_index_;
	weight_preset_type_ = weight_index;
	weight_preset_root_ = a.cfg.gsv_root;
	rescan_weight_candidates_ = false;
}

void GsvPage::draw(const Rect& available) {
	if (!app) return;
	App& a = *app;
	// 侧栏按模块导航：NavItem 的 view 请求在这里落到页内视图，并把当前视图回写给侧栏高亮
	if (a.gsv_view_request >= 0) {
		view = a.gsv_view_request == 1 ? View::Data
			: (a.gsv_view_request == 2 ? View::Training : View::Synthesis);
		a.gsv_view_request = -1;
		synth_tab_ = 0;   // 点侧栏「语音合成」回到合成参数 Tab
	}
	if (view != View::Synthesis) synth_tab_ = 0;
	// 截图/冒烟钩子：VOC_GUI_GSV_TEXT_EDITOR=1 启动时切到「待合成文本」Tab
	if (const char* editor = std::getenv("VOC_GUI_GSV_TEXT_EDITOR"); editor != nullptr)
		synth_tab_ = std::atoi(editor) != 0 ? 1 : 0;
	a.gsv_view_index = static_cast<int>(view);
	// 截图/冒烟钩子：VOC_GUI_GSV_DATA_TOOL=0..5 指定数据工具子页签（0 切片 / 1 UVR5 / 2 降噪 / 3 识别 / 4 标注 / 5 数据集）
	if (const char* tool = std::getenv("VOC_GUI_GSV_DATA_TOOL"); tool != nullptr) {
		data_tool = static_cast<DataTool>(std::clamp(std::atoi(tool), 0, 5));
	}
	const float fs = metrics::fontSize();
	const Palette& p = pal();
	// 语音合成 / 数据工具 / 微调训练 已由侧栏导航切换，页面内不再重复放三个页签
	Rect r = available;
	if (view == View::Training) {
		training_panel.draw(r, prepare_panel.latest_dataset());
		return;
	}
	if (view == View::Data) {
		const float nav_height = fs * 2.2f;
		const float tool_offset = nav_height + fs * 0.55f;
		data_views.spacing = fs * 0.4f;
		apply_button_style(data_views.at<Id("gsvSliceView")>(), data_tool == DataTool::Slice ? style_primary(p, fs) : style_secondary(p, fs), fs);
		apply_button_style(data_views.at<Id("gsvUvrView")>(), data_tool == DataTool::Uvr ? style_primary(p, fs) : style_secondary(p, fs), fs);
		apply_button_style(data_views.at<Id("gsvDenoiseView")>(), data_tool == DataTool::Denoise ? style_primary(p, fs) : style_secondary(p, fs), fs);
		apply_button_style(data_views.at<Id("gsvAsrView")>(), data_tool == DataTool::Asr ? style_primary(p, fs) : style_secondary(p, fs), fs);
		apply_button_style(data_views.at<Id("gsvAnnotationView")>(), data_tool == DataTool::Annotation ? style_primary(p, fs) : style_secondary(p, fs), fs);
		apply_button_style(data_views.at<Id("gsvPrepareView")>(), data_tool == DataTool::Prepare ? style_primary(p, fs) : style_secondary(p, fs), fs);
		layout(data_views, Rect{r.x, r.y, std::min(r.w, fs * 43.0f), nav_height});
		const Rect tool{r.x, r.y + tool_offset, r.w, std::max(0.0f, r.h - tool_offset)};
		if (data_tool == DataTool::Slice) slice_panel.draw(tool);
		else if (data_tool == DataTool::Asr) asr_panel.draw(tool);
		else if (data_tool == DataTool::Annotation) annotation_panel.draw(tool, asr_panel.last_manifest());
		else if (data_tool == DataTool::Prepare) {
			const auto& corrected = annotation_panel.saved_manifest();
			prepare_panel.draw(tool, path_extension(corrected) == ".list" ? corrected : asr_panel.last_manifest());
		}
		else enhance_panel.draw(tool, data_tool == DataTool::Uvr);
		return;
	}

	// —— 语音合成 Tab 页：合成参数 / 待合成文本 ——
	synth_tabs_.spacing = fs * 0.40f;
	apply_button_style(synth_tabs_.at<Id("gsvSynthParamsTab")>(),
		synth_tab_ == 0 ? style_primary(p, fs) : style_secondary(p, fs), fs);
	apply_button_style(synth_tabs_.at<Id("gsvSynthTextTab")>(),
		synth_tab_ == 1 ? style_primary(p, fs) : style_secondary(p, fs), fs);
	const float synth_tab_h = fs * 2.2f;
	layout(synth_tabs_, Rect{r.x, r.y, std::min(r.w, fs * 22.0f), synth_tab_h});
	const float synth_tab_offset = synth_tab_h + fs * 0.55f;
	const Rect content{r.x, r.y + synth_tab_offset, r.w, std::max(0.0f, r.h - synth_tab_offset)};
	if (synth_tab_ == 1) {
		style_card(text_editor_, fs);
		auto& editor_col = text_editor_.child;
		editor_col.spacing = fs * 0.55f;
		editor_col.at<Id("gsvTextEditorHead")>().spacing = fs * 0.55f;
		auto& input = editor_col.at<Id("gsvTextEditorInput")>();
		if (a.cfg.gsv_text != input.c_str()) input.setText(a.cfg.gsv_text);
		input.lines = std::max(8, static_cast<int>((content.h - fs * 9.0f) / (fs * 1.45f)));
		std::size_t chars = utf8_count(a.cfg.gsv_text);
		int line_count = 1;
		for (const char ch : a.cfg.gsv_text) if (ch == '\n') ++line_count;
		char count_buf[96];
		std::snprintf(count_buf, sizeof(count_buf), "%zu 字 · %d 行", chars, line_count);
		editor_col.at<Id("gsvTextEditorHead"), Id("gsvTextEditorCount")>().text = count_buf;
		auto& editor_actions = editor_col.at<Id("gsvTextEditorActions")>();
		editor_actions.spacing = fs * 0.55f;
		apply_button_style(editor_actions.at<Id("gsvTextEditorClear")>(), style_secondary(p, fs), fs);
		apply_button_style(editor_actions.at<Id("gsvTextEditorPaste")>(), style_secondary(p, fs), fs);
		apply_button_style(editor_actions.at<Id("gsvTextEditorDone")>(), style_primary(p, fs), fs);
		layout(text_editor_, content);
		return;
	}
	r = content;

	root.spacing = fs * 0.90f;
	auto& params_card = root.at<Id("gsvParamsCard")>();
	style_card(params_card, fs);

	// 权重目录枚举：类型 / 工程根变化或点「刷新」时重扫（官方 get_weights_names 等价）
	if (rescan_weight_candidates_ || weight_index != weight_preset_type_ || a.cfg.gsv_root != weight_preset_root_)
		rescan_weights(a);

	{
		const float gap = fs * 0.90f;
		const float usable = std::max(0.0f, r.w - gap);
		sizeOf(params_card).prefW = r.w;
	}

	auto& params_scroll = params_card.child.at<Id("gsvParamsScroll")>();
	{
		// 参数卡内容超出时页内滚动（进阶区展开后也放得下，不越出卡片）
		const float pad = fs * 0.45f;
		params_scroll.height = std::max(240.0f, r.h - fs * 6.0f);
		params_scroll.border = false;
		params_scroll.padding = Vec2{pad, pad};
		params_scroll.spacing = fs * 0.30f;
	}
	auto& params = params_scroll.at<Id("gsvParamsCol")>();
	params.spacing = fs * 0.30f;

	// 待合成文本入口：参数卡里只显示摘要 + 「编辑…」，正文在独立子界面里编辑
	{
		auto& summary = params.at<Id("gsvTextSummary")>();
		if (a.cfg.gsv_text.empty()) {
			summary.text = gsv_caption("（空）点「编辑…」输入待合成文本。");
		} else {
			std::string first = a.cfg.gsv_text.substr(0, a.cfg.gsv_text.find('\n'));
			first = Mk::wg2::detail::ellipsize(first, fs * 30.0f);
			summary.text = std::to_string(utf8_count(a.cfg.gsv_text)) + " 字 · " + first;
		}
	}

	// 路径行按钮样式
	{
		const WidgetStyle path_style = path_button_style(fs);
		mk::styleOf(params.at<Id("gsvModels")>().browse_) = path_style;
		auto& weight_row = params.at<Id("gsvWeightRow")>();
		weight_row.spacing = fs * 0.35f;
		auto& weight_file = weight_row.at<Id("gsvWeightFile")>();
		weight_file.showOpen = !gsv_weight_path(a.cfg, weight_index).empty();
		mk::styleOf(weight_file.open_) = path_style;
		mk::styleOf(weight_file.browse_) = path_style;
		mk::styleOf(params.at<Id("gsvRef")>().browse_) = path_style;
		sizeOf(params.at<Id("gsvModels")>()).fixedHEm = 3.15f;
		sizeOf(params.at<Id("gsvRef")>()).fixedHEm = 3.15f;
		// 权重枚举下拉：候选刷新后指针/数量每帧同步（Combo 无 onChange，索引在 draw 末尾写回 cfg）
		auto& weight_pick = params.at<Id("gsvWeightPickRow")>();
		auto& weight_preset = weight_pick.at<Id("gsvWeightPreset")>();
		weight_preset.items = weight_preset_ptrs_.data();
		weight_preset.count = static_cast<int>(weight_preset_ptrs_.size());
		apply_button_style(weight_pick.at<Id("gsvWeightRefresh")>(),
			soft_button_style(fs, p.hover, rgba(p.text_muted)), fs);
	}

	// 操作按钮
	{
		auto& actions = params_card.child.at<Id("gsvActions")>();
		auto& run = actions.at<Id("gsvRun")>();
		run.label = a.gsv.active() ? gsv_caption("生成中…") : gsv_caption("开始生成", "合成语音");
		setEnabled(run, !a.gsv.active() && a.gsv_can_run());
		apply_button_style(run, style_primary(p, fs), fs);

		auto& cancel = actions.at<Id("gsvCancel")>();
		cancel.label = gsv_caption("取消", "终止合成");
		setEnabled(cancel, a.gsv.active());
		apply_button_style(cancel, style_secondary(p, fs), fs);

		auto& open = actions.at<Id("gsvOpenOut")>();
		open.label = gsv_caption("输出目录", "输出文件夹路径");
		apply_button_style(open, soft_button_style(fs, p.hover, rgba(p.text_muted)), fs);
	}


	// 进阶参数：运行中禁用；FlashAttention / CUDA Graph 仅 CUDA 会话有意义（CPU 置灰）
	{
		auto& adv = params.at<Id("gsvAdvanced")>().at<Id("gsvAdvancedCol")>();
		auto& toggles = adv.at<Id("gsvBatchToggleRow")>();
		auto& batch_row = adv.at<Id("gsvBatchRow")>();
		auto& cache_row = adv.at<Id("gsvCacheDitRow")>();
		auto& cache_params = adv.at<Id("gsvCacheDitParamsRow")>();
		auto& cache_params2 = adv.at<Id("gsvCacheDitParamsRow2")>();
		const bool idle = !a.gsv.active();
		const bool cuda = a.cfg.gsv_device == 1;
		setEnabled(toggles.at<Id("gsvSplitBucket")>(), idle);
		setEnabled(toggles.at<Id("gsvReturnFragment")>(), idle && !a.cfg.gsv_semantic_streaming);
		setEnabled(toggles.at<Id("gsvSemanticStream")>(), idle && (a.cfg.gsv_semantic_streaming || (!a.cfg.gsv_return_fragment && a.cfg.gsv_batch_size == 1)));
		setEnabled(toggles.at<Id("gsvFlashAttention")>(), idle && cuda);
		setEnabled(toggles.at<Id("gsvCudaGraph")>(), idle && cuda);
		set_text_color(toggles.at<Id("gsvFlashAttention")>(), cuda ? p.text : p.text_dim);
		set_text_color(toggles.at<Id("gsvCudaGraph")>(), cuda ? p.text : p.text_dim);
		setEnabled(batch_row.at<Id("gsvBatchSize")>(), idle && !a.cfg.gsv_semantic_streaming);
		setEnabled(batch_row.at<Id("gsvBatchThreshold")>(), idle);
		setEnabled(cache_row.at<Id("gsvCacheDit")>(), idle);
		setEnabled(cache_params.at<Id("gsvCacheFn")>(), idle);
		setEnabled(cache_params.at<Id("gsvCacheThr")>(), idle);
		setEnabled(cache_params2.at<Id("gsvCacheWarmup")>(), idle);
		setEnabled(cache_params2.at<Id("gsvCacheDs")>(), idle);
	}

	// 结果操作条：试听 / 打开输出目录
	auto& done_row = params_card.child.at<Id("gsvDoneRow")>();
	const bool has_result = a.gsv.done && !a.gsv.out_path.empty() && path_exists(a.gsv.out_path);
	setVisible(done_row, has_result);
	if (has_result) {
		setEnabled(done_row.at<Id("gsvPlay")>(), true);
		done_row.at<Id("gsvPlay")>().label =
			(a.clip_playing && a.clip_path == a.gsv.out_path) ? gsv_caption("停止试听") : gsv_caption("试听结果");
		apply_button_style(done_row.at<Id("gsvPlay")>(), style_secondary(p, fs), fs);
		apply_button_style(done_row.at<Id("gsvOpenDir")>(), style_ghost(p, fs), fs);
	}
	layout(root, r);

	// —— Combo → cfg（Combo 无 onChange，用 shadow 比较）——
	if (language_index != applied_language_index_) {
		const auto value = kLanguageValues[1 + std::clamp(language_index, 0, kLanguageCount - 2)];
		if (a.cfg.gsv_lang != value) {
			a.cfg.gsv_lang = value;
			a.dirty_settings = true;
		}
		applied_language_index_ = language_index;
	}
	if (reference_language_index != applied_reference_language_index_) {
		const auto value = kLanguageValues[std::clamp(reference_language_index, 0, kLanguageCount - 1)];
		if (a.cfg.gsv_ref_lang != value) {
			a.cfg.gsv_ref_lang = value;
			a.dirty_settings = true;
		}
		applied_reference_language_index_ = reference_language_index;
	}
	if (version_index != applied_version_index_) {
		if (a.cfg.gsv_version != version_index) {
			a.cfg.gsv_version = version_index;
			a.cfg.gsv_models = models_for_version(a.cfg, version_index);
			a.cfg.gsv_sovits_weights.clear();
			a.cfg.gsv_sovits_base.clear();
			a.dirty_settings = true;
			a.request_gsv_weight_reload();
		}
		applied_version_index_ = version_index;
	}
	if (split_index != applied_split_index_) {
		if (a.cfg.gsv_split != kSplitItems[std::clamp(split_index, 0, 5)]) {
			a.cfg.gsv_split = kSplitItems[std::clamp(split_index, 0, 5)];
			a.dirty_settings = true;
		}
		applied_split_index_ = split_index;
	}
	if (steps_index != applied_steps_index_) {
		const int value = kStepsValues[std::clamp(steps_index, 0, 4)];
		if (a.cfg.gsv_sample_steps != value) {
			a.cfg.gsv_sample_steps = value;
			a.dirty_settings = true;
		}
		applied_steps_index_ = steps_index;
	}
	if (cfg_index != applied_cfg_index_) {
		const float value = kCfgValues[std::clamp(cfg_index, 0, 3)];
		if (a.cfg.gsv_cfg_rate != value) {
			a.cfg.gsv_cfg_rate = value;
			a.dirty_settings = true;
		}
		applied_cfg_index_ = cfg_index;
	}
	if (device_index != applied_device_index_) {
		const int device = std::clamp(device_index, 0, 1);
		if (a.cfg.gsv_device != device) {
			a.cfg.gsv_device = device;
			a.dirty_settings = true;
			a.toast(device == 1 ? gsv_caption("已切换到 CUDA（需要 GPU 版 gsv_cpp 构建，否则生成时会报错）")
				: gsv_caption("已切换到 CPU 推理"));
		}
		applied_device_index_ = device_index;
	}
	if (fp16_index != applied_fp16_index_) {
		const std::string value = kFp16Values[std::clamp(fp16_index, 0, 2)];
		if (a.cfg.gsv_use_fp16 != value) {
			a.cfg.gsv_use_fp16 = value;
			a.dirty_settings = true;
			a.toast(value == "auto" ? gsv_caption("GSV fp16：auto（CUDA 满足官方规则才开；CPU 恒 fp32）")
				: value == "on" ? gsv_caption("GSV fp16：on（仅 CUDA 生效；CPU 会被引擎降级并告警）")
				: gsv_caption("GSV fp16：off（强制 fp32）"));
		}
		applied_fp16_index_ = fp16_index;
	}
	// 权重目录枚举下拉 → cfg 路径（手选文件入口仍是主入口，这里只是快捷候选）
	if (weight_preset_index_ != weight_preset_applied_) {
		weight_preset_applied_ = weight_preset_index_;
		const int count = static_cast<int>(weight_preset_paths_.size());
		if (count > 0) {
			const int index = std::clamp(weight_preset_index_, 0, count - 1);
			const std::string& picked = weight_preset_paths_[static_cast<std::size_t>(index)];
			select_weight(a,weight_index,picked);
		}
	}
	// cache-dit 模式下拉 → cfg 字符串（off/auto/f4/f8/f16）
	if (cache_dit_index_ != cache_dit_applied_) {
		const std::string value = kCacheDitValues[std::clamp(cache_dit_index_, 0, 4)];
		if (a.cfg.gsv_cache_dit_mode != value) {
			a.cfg.gsv_cache_dit_mode = value;
			a.dirty_settings = true;
		}
		cache_dit_applied_ = cache_dit_index_;
	}
}

} // namespace voc::ui
