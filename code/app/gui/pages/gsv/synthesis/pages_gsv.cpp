// GPT-SoVITS v5 合成页：左侧模型/参考音/文本/参数，右侧运行状态与日志。
// 引擎在 gsv_cpp 的 gsv_engine（进程内静态库），加载/编码/生成在后台线程跑（voc::GsvSynthesis::poll_gsv）。
import std;
import mkui;
import gsv;
import voc.audio.buffer.audio_clip;
import voc.gui.components;
import voc.gui.pages.gsv.gsv_i18n;
import voc.gui.pages.gsv.synthesis;
import voc.gui.platform;
import voc.gui.theme;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc::ui {

PageStatus GsvPage::status() {
    const auto& p = pal();
    PageStatus s;
    if (view == GsvPage::View::Data) {
        s.text = "GSV 数据工具 · 音频切片 / UVR5 / 降噪 / 识别 / 标注 / 数据集准备";
    } else if (view == GsvPage::View::Training) {
        const bool active = synthesis.gsv_training_busy();
        s.busy = active;
        s.dot = active ? rgba(p.accent) : rgba(p.text_dim);
        s.text = active ? "GSV 微调训练 · 进行中" : "GSV 微调训练 · 待命";
    } else {
        const auto& g = synthesis.gsv;
        if (g.active()) {
            s.busy = true;
            s.dot = rgba(p.accent);
            s.text = g.phase_text.empty() ? "正在合成" : g.phase_text;
            if (g.chunks > 0 && g.chunk > 0) s.text += " · 第 " + std::to_string(g.chunk) + " / " + std::to_string(g.chunks) + " 段";
            s.progress = animate_progress(progress, g.progress);
        } else if (g.failed) {
            s.dot = rgba(p.danger);
            s.text = "合成失败";
            if (!g.error.empty()) s.text += " · " + g.error.substr(0, g.error.find('\n'));
        } else if (g.done) {
            s.dot = rgba(p.success);
            char line[192];
            std::snprintf(line, sizeof(line), "合成完成 · %.1fs · 用时 %.1fs", g.audio_seconds, g.elapsed());
            s.text = line;
            s.progress = animate_progress(progress, g.progress);
        } else {
            s.dot = g.loaded ? rgba(p.warning) : rgba(p.text_dim);
            s.text = g.loaded ? "GSV 就绪 · 填好文本后开始生成" : "GSV 待命 · 首次生成会自动加载模型";
        }
    }
    return s;
}

Monitor GsvPage::monitor() const {
    if (view == View::Synthesis) return {};
    if (view == GsvPage::View::Data) {
        const auto& g = *this;
        return {"数据准备", "识别、校对后可制作数据集", {{
            {"识别清单", g.asr_panel.last_manifest().empty() ? "暂无" : "已生成"},
            {"标注输入", g.annotation_panel.input_manifest().empty() ? "未选择" : "已选择"},
            {"校对清单", g.annotation_panel.saved_manifest().empty() ? "暂无" : "已保存"}
        }}, &synthesis.settings.log.log_lines, &gsv_tools[2]};
    }
    {
        const auto t = synthesis.gsv_training_status();
        return {"微调进度", t.message.empty() ? "待命" : t.message, {{
            {"训练步数", std::to_string(t.global_step)},
            {"进度", std::format("{:.0f}%", t.fraction * 100.f)},
            {"权重", t.weights.empty() ? "暂无" : "已写入"}
        }}, &synthesis.settings.log.log_lines, &gsv_tools[0]};
    }
}

using Mk::ui::operator""_id;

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
// 仅改变显示文本，配置和推理请求仍使用 cut0..cut5。
const char* const kSplitLabels[] = {
    gsv_caption("不切分"), gsv_caption("按多句分组"), gsv_caption("约 50 字一段"),
    gsv_caption("按中文句号"), gsv_caption("按英文句号"), gsv_caption("按标点切分")
};
static_assert(std::size(kSplitLabels) == std::size(kSplitItems));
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

// 参考音格式：WAV 直接读取，其他格式使用内置 FFmpeg。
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


void GsvPage::load_defaults() {
    auto& a = synthesis;
	version_index = std::clamp(a.settings.cfg.gsv_version, 0, 1);
	split_index = split_index_from(a.settings.cfg.gsv_split);
	device_index = std::clamp(a.settings.cfg.gsv_device, 0, 1);
	steps_index = steps_index_from(a.settings.cfg.gsv_sample_steps);
	cfg_index = cfg_index_from(a.settings.cfg.gsv_cfg_rate);
	fp16_index = fp16_index_from(a.settings.cfg.gsv_use_fp16);
	cache_dit_index_ = cache_dit_index_from(a.settings.cfg.gsv_cache_dit_mode);
	language_index = language_index_from(a.settings.cfg.gsv_lang, 1);
	reference_language_index = language_index_from(a.settings.cfg.gsv_ref_lang, 0);

    rescan_weights(a);
    auto& col = root["gsvParamsCard"_id]["gsvParamsBody"_id]["gsvParamsScroll"_id]["gsvParamsCol"_id];
    col["gsvRefText"_id].setText(a.settings.cfg.gsv_ref_text);
}

void GsvPage::init() {
    auto& a = synthesis;
    // 把可见条件绑定到容器的子项，布局时只测量和绘制当前工具。
    setVisibleFn(panels.at<Id("training")>(), [this] { return view == View::Training; });
    setVisibleFn(panels.at<Id("slice")>(), [this] { return data_tool == DataTool::Slice && view == View::Data; });
    setVisibleFn(panels.at<Id("asr")>(), [this] { return data_tool == DataTool::Asr && view == View::Data; });
    setVisibleFn(panels.at<Id("annotation")>(), [this] { return data_tool == DataTool::Annotation && view == View::Data; });
    setVisibleFn(panels.at<Id("prepare")>(), [this] { return data_tool == DataTool::Prepare && view == View::Data; });
    setVisibleFn(panels.at<Id("enhance")>(), [this] {
        return view == View::Data && (data_tool == DataTool::Uvr || data_tool == DataTool::Denoise);
    });
	data_views["gsvSliceView"_id].onClick([this] { data_tool = DataTool::Slice; });
	data_views["gsvUvrView"_id].onClick([this] { data_tool = DataTool::Uvr; });
	data_views["gsvDenoiseView"_id].onClick([this] { data_tool = DataTool::Denoise; });
	data_views["gsvAsrView"_id].onClick([this] { data_tool = DataTool::Asr; });
	data_views["gsvAnnotationView"_id].onClick([this] { data_tool = DataTool::Annotation; });
	data_views["gsvPrepareView"_id].onClick([this] { data_tool = DataTool::Prepare; });

	root.marginX = 0.0f;
	root.marginY = 0.0f;
	setStretch(root["gsvParamsCard"_id], 1.0f);

	// ============================ 左：模型 / 参考音 / 文本 / 参数 ============================
	{
		auto& card = root["gsvParamsCard"_id];
		auto& col = card["gsvParamsBody"_id]["gsvParamsScroll"_id]["gsvParamsCol"_id];

		// 参数列已经负责行距，内层横排不再叠加默认的窗口内边距。
		const auto align_row = [](auto& row) {
			row.marginX = row.marginY = 0.0f;
		};
		// Combo 没有 onChange：绑定 shadow 索引，draw() 里比较后写回 cfg
		auto setup_combo = [](auto& combo, int* current, const char* const* items, int count, float stretch = 1.0f) {
			combo.name = "";
			combo.current = current;
			combo.items = items;
			combo.count = count;
			setStretch(combo, stretch);
		};
		auto setup_combo_label = [](auto& label, const char* text) {
			label.text = text;
			label.textColor = mk::ColorSlot::TextDisabled;
		};
		// 采样参数行：左侧标签固定宽，右侧滑条铺满（数值显示在滑条内）
		auto setup_slider = [&a](auto& label, const char* text, auto& slider, auto* value, auto mn, auto mx,
			const char* fmt) {
			label.text = text;
			label.textColor = mk::ColorSlot::TextDisabled;
			setSizeOverrides(label, {.fixedWEm = 4.6f});
			slider.name = "";
			slider.value = value;
			slider.mn = mn;
			slider.mx = mx;
			slider.format = fmt;
			slider.hideValue = false;
			setStretch(slider, 1.0f);
			slider.onChange = [&a](const auto&) { a.settings.dirty_settings = true; };
		};

		auto& head = col["gsvParamsTitle"_id];
		head.title = gsv_caption("GPT-SoVITS 语音合成");
		head.subtitle = gsv_caption("选择模型和参考音频，填写对应的参考文本。");

		auto& models = col["gsvModels"_id];
		models.label = gsv_caption("模型目录（v5turbo / v5dev）");
		models.valueFn = [&a] { return a.settings.cfg.gsv_models; };
		models.showOpen = false;
		models.onBrowse = [this, &a] {
			dialogs.pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				std::string missing;
				if (!gsv_model_dir_complete(path, missing)) {
					const bool training_log = path.find("logs_s1") != std::string::npos || path.find("logs_s2") != std::string::npos;
					a.settings.feedback.toast(training_log
						? gsv_caption("这是训练输出目录，不是完整模型包：请选 models\\gsv\\v5turbo；训练权重在下方单独选择")
						: gsv_caption("模型目录不完整，缺少：") + missing);
					return;
				}
				a.settings.cfg.gsv_models = path;
				a.settings.dirty_settings = true;
				a.settings.feedback.toast(gsv_caption("GSV 模型目录已更新"));
			}, gsv_caption("选择 GPT-SoVITS 模型目录（含 ssl.pt / bert.pt / cfm.pt ...）"));
		};

		auto& weight_row = col["gsvWeightRow"_id];
		align_row(weight_row);
		auto& weight_type = weight_row["gsvWeightType"_id];
		setup_combo(weight_type, &weight_index, kWeightItems, 3, 0.0f);
		auto& weight_file = weight_row["gsvWeightFile"_id];
		weight_file.compact = true;
		weight_file.openLabel = gsv_caption("清除");
		setStretch(weight_file, 1.0f);
		weight_file.valueFn = [this, &a] {
			const auto& path = gsv_weight_path(a.settings.cfg, weight_index);
			return path.empty() ? std::string(weight_index == 2 ? gsv_caption("未选择") : gsv_caption("模型包默认权重"))
			                    : path_filename(path);
		};
		weight_file.onBrowse = [this, &a] {
			const int index = weight_index;
			if (index == 2 && a.settings.cfg.gsv_sovits_weights.empty()) {
				a.settings.feedback.toast(gsv_caption("请先选择 SoVITS S2 LoRA 适配器"));
				return;
			}
			const bool gpt = index == 0;
			const std::string_view extension = gpt ? ".ckpt" : ".pth";
			dialogs.pick_file([this, &a, index, extension](const std::string& path) {
				if (path.empty()) return;
				if (path_extension(path) != extension) {
					a.settings.feedback.toast(gsv_format("请选择 {} 权重文件", extension));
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
		auto& weight_pick = col["gsvWeightPickRow"_id];
		auto& weight_preset = weight_pick["gsvWeightPreset"_id];
		align_row(weight_pick);
		weight_preset.name = "";
		weight_preset.current = &weight_preset_index_;
		setStretch(weight_preset, 1.0f);
		auto& weight_refresh = weight_pick["gsvWeightRefresh"_id];
		weight_refresh.onClick([this] { rescan_weight_candidates_ = true; });

		auto& mode_row = col["gsvModeRow"_id];
		align_row(mode_row);
		setup_combo_label(mode_row["gsvVersionLabel"_id], gsv_caption("版本"));
		setup_combo(mode_row["gsvVersion"_id], &version_index, kVersionItems, 2);
		setup_combo_label(mode_row["gsvDeviceLabel"_id], gsv_caption("设备"));
		setup_combo(mode_row["gsvDevice"_id], &device_index, kDeviceItems, 2);

		// fp16 三态（持久化 gsv_use_fp16）
		auto& fp16_row = col["gsvFp16Row"_id];
		align_row(fp16_row);
		setSizeOverrides(fp16_row["gsvFp16Label"_id], {.fixedWEm = 4.6f});
		setup_combo_label(fp16_row["gsvFp16Label"_id], gsv_caption("半精度 fp16"));
		setup_combo(fp16_row["gsvFp16"_id], &fp16_index, kFp16Items, 3);

		auto& language_row = col["gsvLanguageRow"_id];
		align_row(language_row);
		setSizeOverrides(language_row["gsvLanguageLabel"_id], {.fixedWEm = 4.6f});
		setup_combo_label(language_row["gsvLanguageLabel"_id], gsv_caption("合成语言", "需要合成的文本的语种"));
		setup_combo(language_row["gsvLanguage"_id], &language_index, kLanguageItems + 1, kLanguageCount - 1);
		setSizeOverrides(language_row["gsvRefLanguageLabel"_id], {.fixedWEm = 3.9f});
		setup_combo_label(language_row["gsvRefLanguageLabel"_id], gsv_caption("参考语言", "参考音频的语种"));
		setup_combo(language_row["gsvRefLanguage"_id], &reference_language_index, kLanguageItems, kLanguageCount);

		auto& ref = col["gsvRef"_id];
		ref.label = gsv_caption("参考音频（WAV/FLAC/MP3/M4A…，3~10 秒）");
		ref.valueFn = [this, &a] {
			if (checking_reference_) return std::string(gsv_caption("正在校验参考音"));
			return a.settings.cfg.gsv_ref_wav.empty() ? std::string(gsv_caption("（未选择）")) : a.settings.cfg.gsv_ref_wav;
		};
		ref.showOpen = false;
		ref.onBrowse = [this, &a] {
			cancel_reference_check();
			reference_project_ = a.settings.cfg.gsv_root;
			dialogs.pick_file([this, &a, request = reference_request_](const std::string& path) {
				if (request != reference_request_ || reference_project_ != a.settings.cfg.gsv_root || path.empty()) return;
				if (!is_supported_ref_extension(path)) {
					a.settings.feedback.toast(gsv_caption("参考音频支持 WAV、FLAC、MP3、M4A、AAC、WMA 和 Ogg"));
					return;
				}
				checking_reference_ = true;
				reference_check_.submit([path](std::stop_token stop) {
					return ReferenceCheck{path, stop.stop_requested() ? gsv::Status{.cancelled = true}
					                                                   : gsv::validate_reference_audio(path)};
				});
			}, gsv_caption("选择 3~10 秒参考音频"),
				{{gsv_caption("音频"), "*.wav;*.wave;*.flac;*.mp3;*.m4a;*.aac;*.wma;*.ogg;*.oga;*.opus"}, {gsv_caption("所有文件"), "*.*"}});
		};

		auto& ref_label = col["gsvRefTextLabel"_id];
		ref_label.textColor = mk::ColorSlot::TextDisabled;
		auto& ref_text = col["gsvRefText"_id];
		ref_text.name = "";
		ref_text.placeholder = gsv_caption("例如：大家好，这是一段用于测试的参考音频。");
		ref_text.onChange = [&a](const std::string& value) {
			a.settings.cfg.gsv_ref_text = value;
			a.settings.dirty_settings = true;
		};

		auto& text_label = col["gsvTextLabel"_id];
		text_label.textColor = mk::ColorSlot::TextDisabled;

		// 语音合成页内 Tab：合成参数 / 待合成文本
		auto& params_tab = synth_tabs_["gsvSynthParamsTab"_id];
		synth_tabs_.marginX = synth_tabs_.marginY = 0.0f;
		setSizeOverrides(params_tab, {.fixedWEm = 6.5f});
		params_tab.onClick([this] { synth_tab_ = 0; });
		auto& text_tab = synth_tabs_["gsvSynthTextTab"_id];
		setSizeOverrides(text_tab, {.fixedWEm = 6.5f});
		text_tab.onClick([this] { synth_tab_ = 1; });

		// 「待合成文本」Tab 页（全宽编辑页）
		auto& editor_col = text_editor_["gsvTextEditorCol"_id];
		auto& editor_head = editor_col["gsvTextEditorHead"_id];
		editor_head["gsvTextEditorTitle"_id].title = gsv_caption("待合成文本", "编辑需要合成的文本");
		editor_head["gsvTextEditorTitle"_id].subtitle =
			gsv_caption("输入或粘贴多行文本");
		auto& editor = editor_col["gsvTextEditorInput"_id];
		editor.name = "##gsvTextEditorInput";
		editor.onChange = [&a](const std::string& value) {
			a.settings.cfg.gsv_text = value;
			a.settings.dirty_settings = true;
		};
		auto& editor_actions = editor_col["gsvTextEditorActions"_id];
		editor_actions["copyText"_id].onClick([&a] { setClipboard(a.settings.cfg.gsv_text); });
		auto& clear = editor_actions["gsvTextEditorClear"_id];
		clear.onClick([&a] {
			a.settings.cfg.gsv_text.clear();
			a.settings.dirty_settings = true;
		});
		auto& paste = editor_actions["gsvTextEditorPaste"_id];
		paste.onClick([&a] {
			const std::string clip = metrics::clipboard();
			if (clip.empty()) return;
			a.settings.cfg.gsv_text = clip;
			a.settings.dirty_settings = true;
		});
		auto& done = editor_actions["gsvTextEditorDone"_id];
		done.onClick([this] { synth_tab_ = 0; });
		editor_head["gsvTextEditorCount"_id].textColor = mk::ColorSlot::TextDisabled;

		auto& split_row = col["gsvSplitRow"_id];
		align_row(split_row);
		setSizeOverrides(split_row["gsvSplitLabel"_id], {.fixedWEm = 4.6f});
		setup_combo_label(split_row["gsvSplitLabel"_id], gsv_caption("文本切分", "切分"));
		setup_combo(split_row["gsvSplit"_id], &split_index, kSplitLabels, static_cast<int>(std::size(kSplitLabels)));

		auto& sampling = col["gsvSamplingRow"_id];
		align_row(sampling);
		setSizeOverrides(sampling["gsvStepsLabel"_id], {.fixedWEm = 4.6f});
		setSizeOverrides(sampling["gsvCfgLabel"_id], {.fixedWEm = 2.5f});
		setup_combo_label(sampling["gsvStepsLabel"_id], gsv_caption("采样步数"));
		setup_combo(sampling["gsvSteps"_id], &steps_index, kStepsItems, 5);
		setup_combo_label(sampling["gsvCfgLabel"_id], "CFG");
		setup_combo(sampling["gsvCfg"_id], &cfg_index, kCfgItems, 4);

		auto& top_k_row = col["gsvTopKRow"_id];
		align_row(top_k_row);
		setup_slider(top_k_row["gsvTopKLabel"_id], "Top-K", top_k_row["gsvTopK"_id],
			&a.settings.cfg.gsv_top_k, 1, 100, "%d");
		auto& top_p_row = col["gsvTopPRow"_id];
		align_row(top_p_row);
		setup_slider(top_p_row["gsvTopPLabel"_id], "Top-P", top_p_row["gsvTopP"_id],
			&a.settings.cfg.gsv_top_p, 0.1f, 1.0f, "%.2f");
		auto& temperature_row = col["gsvTemperatureRow"_id];
		align_row(temperature_row);
		setup_slider(temperature_row["gsvTemperatureLabel"_id], gsv_caption("温度", "temperature"),
			temperature_row["gsvTemperature"_id], &a.settings.cfg.gsv_temperature, 0.5f, 2.0f, "%.2f");
		auto& repetition_row = col["gsvRepetitionRow"_id];
		align_row(repetition_row);
		setup_slider(repetition_row["gsvRepetitionLabel"_id], gsv_caption("重复惩罚", "重复惩罚"),
			repetition_row["gsvRepetition"_id], &a.settings.cfg.gsv_repetition_penalty, 1.0f, 2.0f, "%.2f");
		auto& fragment_row = col["gsvFragmentRow"_id];
		align_row(fragment_row);
		setup_slider(fragment_row["gsvFragmentLabel"_id], gsv_caption("片段间隔", "分段间隔(秒)"),
			fragment_row["gsvFragment"_id], &a.settings.cfg.gsv_fragment_interval, 0.0f, 1.0f, "%.2f");
		auto& speed_row = col["gsvSpeedRow"_id];
		align_row(speed_row);
		setup_slider(speed_row["gsvSpeedLabel"_id], gsv_caption("语速", "语速"), speed_row["gsvSpeed"_id],
			&a.settings.cfg.gsv_speed, 0.5f, 2.0f, "%.2f");
		auto& seed_row = col["gsvSeedRow"_id];
		align_row(seed_row);
		setup_slider(seed_row["gsvSeedLabel"_id], gsv_caption("种子", "随机种子"), seed_row["gsvSeed"_id],
			&a.settings.cfg.gsv_seed, 0, 999999, "%d");

		// —— 进阶：官方 TTS.run / WebUI 高级参数（INTEGRATION G19/G20/G23/G24/G25；默认折叠）——
		auto& advanced = col["gsvAdvanced"_id];
		advanced.title = gsv_caption("进阶（官方 TTS.run / WebUI 参数）");
		advanced.defaultOpen = false;
		auto& adv = advanced["gsvAdvancedCol"_id];
		{
			auto& batch_row = adv["gsvBatchRow"_id];
			setup_slider(batch_row["gsvBatchLabel"_id], "batch", batch_row["gsvBatchSize"_id],
				&a.settings.cfg.gsv_batch_size, 1, 16, "%d");
			setup_slider(batch_row["gsvBatchThrLabel"_id], gsv_caption("阈值"), batch_row["gsvBatchThreshold"_id],
				&a.settings.cfg.gsv_batch_threshold, 0.0f, 1.0f, "%.2f");
		}
		{
			auto& toggles = adv["gsvBatchToggleRow"_id];
			auto setup_check = [&a](auto& box, const char* text, bool* value) {
				box.name = text;
				box.checked = value;
				box.onChange = [&a](bool) { a.settings.dirty_settings = true; };
			};
			setup_check(toggles["gsvSplitBucket"_id], gsv_caption("分桶", "数据分桶(并行推理时会降低一点计算量)"), &a.settings.cfg.gsv_split_bucket);
			setup_check(toggles["gsvReturnFragment"_id], gsv_caption("逐段返回"), &a.settings.cfg.gsv_return_fragment);
			setup_check(toggles["gsvSemanticStream"_id], gsv_caption("语义流式"), &a.settings.cfg.gsv_semantic_streaming);
			setup_check(toggles["gsvFlashAttention"_id], "FlashAttn", &a.settings.cfg.gsv_use_flash_attention);
			setup_check(toggles["gsvCudaGraph"_id], "CUDA Graph", &a.settings.cfg.gsv_use_cuda_graph);
		}
		{
			auto& cache_row = adv["gsvCacheDitRow"_id];
			auto& cache_label = cache_row["gsvCacheDitLabel"_id];
			cache_label.textColor = mk::ColorSlot::TextDisabled;
			setSizeOverrides(cache_label, {.fixedWEm = 6.5f});
			auto& cache_combo = cache_row["gsvCacheDit"_id];
			cache_combo.name = "";
			cache_combo.current = &cache_dit_index_;
			cache_combo.items = kCacheDitItems;
			cache_combo.count = 5;
			setStretch(cache_combo, 1.0f);
		}
		{
			auto& params_row = adv["gsvCacheDitParamsRow"_id];
			setup_slider(params_row["gsvCacheFnLabel"_id], "fn", params_row["gsvCacheFn"_id],
				&a.settings.cfg.gsv_cache_dit_fn, -1, 64, "%d");
			setup_slider(params_row["gsvCacheThrLabel"_id], "thr", params_row["gsvCacheThr"_id],
				&a.settings.cfg.gsv_cache_dit_threshold, 0.0f, 0.1f, "%.3f");
		}
		{
			auto& params_row = adv["gsvCacheDitParamsRow2"_id];
			setup_slider(params_row["gsvCacheWarmupLabel"_id], "warmup",
				params_row["gsvCacheWarmup"_id], &a.settings.cfg.gsv_cache_dit_warmup, 0, 32, "%d");
			setup_slider(params_row["gsvCacheDsLabel"_id], "ds", params_row["gsvCacheDs"_id],
				&a.settings.cfg.gsv_cache_dit_downsample, 1, 32, "%d");
		}

		auto& hint = col["gsvHint"_id];
		hint.text = gsv_caption("参考音 3~10 秒，支持 WAV、FLAC、MP3、M4A、AAC、WMA 和 Ogg。进阶区含官方 TTS.run 参数（batch/逐段返回/cache-dit/FlashAttention/CUDA Graph）：CPU/进程内引擎路径生效，CUDA(DLL) 路径不支持（见运行日志）。");

		setStretch(col["gsvParamsFill"_id], 1.0f);

		auto& actions = card["gsvParamsBody"_id]["gsvActions"_id];
		actions["gsvRun"_id].onClick([this, &a] { if (!checking_reference_) a.start_gsv(); });
		actions["gsvCancel"_id].onClick([&a] { a.cancel_gsv(); });
		actions["gsvOpenOut"_id].onClick([&a] { open_path(a.settings.log, a.settings.feedback, a.settings.cfg.output_dir); });
	}

	// 结果操作条：试听 / 打开输出目录（固定在参数卡底部，状态信息在窗口底部状态栏）
	{
		auto& done_row = root["gsvParamsCard"_id]["gsvParamsBody"_id]["gsvDoneRow"_id];
		done_row["gsvPlay"_id].onClick([&a] {
			if (a.gsv.out_path.empty() || !path_exists(a.gsv.out_path)) {
				a.settings.feedback.toast(gsv_caption("还没有可试听的结果"));
				return;
			}
			if (a.history.player.playing(a.gsv.out_path)) {
				a.history.player.stop();
				return;
			}
			if (a.history.player.play(a.gsv.out_path, static_cast<float>(a.gsv.audio_seconds))) {
				a.settings.feedback.toast(gsv_caption("试听 · GPT-SoVITS 结果"));
			} else {
				a.settings.feedback.toast(gsv_caption("无法播放结果文件"));
			}
		});
		done_row["gsvOpenDir"_id].onClick([&a] { open_path(a.settings.log, a.settings.feedback, a.settings.cfg.output_dir); });
		setVisible(done_row, false);
	}
}

void GsvPage::select_weight(voc::GsvSynthesis& a, int type, const std::string& picked) {
	auto& selected = gsv_weight_path(a.settings.cfg,type);
	if (selected == picked) return;
	if (type == 1) {
		a.settings.cfg.gsv_sovits_base.clear();
		const auto detected = picked.empty() ? std::string{} : gsv::model::identify_v5_checkpoint(to_path(picked));
		if (!detected.empty()) {
			const int version = detected == "v5dev" ? 1 : 0;
			if (a.settings.cfg.gsv_version != version || picked == assets::pretrained_s2_path(a.settings.cfg,version))
				a.settings.cfg.gsv_models = models_for_version(a.settings.cfg,version);
			version_index = applied_version_index_ = a.settings.cfg.gsv_version = version;
		}
	}
	selected = picked;
	a.settings.dirty_settings = true;
	a.request_gsv_weight_reload();
}

void GsvPage::rescan_weights(voc::GsvSynthesis& a) {
    weight_preset_type_ = weight_index;
    weight_preset_root_ = a.settings.cfg.gsv_root;
    weight_preset_models_ = a.settings.cfg.gsv_models;
    weight_preset_training_base_ = a.settings.cfg.gsv_training_base;
    rescan_weight_candidates_ = false;
    scanning_weights_ = true;
    weight_preset_applied_ = weight_preset_index_;
    weight_scan_.submit([config = a.settings.cfg, type = weight_index](std::stop_token) {
        return assets::collect_weight_candidates(config, type);
    });
}

void GsvPage::poll_weights(voc::GsvSynthesis& a) {
    auto result = weight_scan_.poll();
    if (!result) {
        if (scanning_weights_) requestFrame();
        return;
    }
    scanning_weights_ = false;
    if (!result->first) {
        a.settings.feedback.toast(gsv_caption("无法读取权重目录"));
        return;
    }
    const auto& candidates = *result->first;
	weight_preset_paths_.clear();
	weight_preset_labels_.clear();
	for (const auto& candidate : candidates) {
		weight_preset_paths_.push_back(candidate.path);
		weight_preset_labels_.push_back(candidate.label);
	}
	weight_preset_ptrs_.clear();
	weight_preset_ptrs_.reserve(weight_preset_labels_.size());
	for (const std::string& label : weight_preset_labels_) weight_preset_ptrs_.push_back(label.c_str());
	// 当前 cfg 路径在候选里时同步下拉索引，否则回「不指定」
	const std::string& current = gsv_weight_path(a.settings.cfg, weight_index);
	weight_preset_index_ = 0;
	for (int i = 0; i < static_cast<int>(weight_preset_paths_.size()); ++i) {
		if (weight_preset_paths_[static_cast<std::size_t>(i)] == current) {
			weight_preset_index_ = i;
			break;
		}
	}
	weight_preset_applied_ = weight_preset_index_;
}

void GsvPage::cancel_reference_check() {
	++reference_request_;
	reference_project_.reset();
	if (std::exchange(checking_reference_, false)) reference_check_.cancel();
}

void GsvPage::poll_reference_check(voc::GsvSynthesis& a) {
	if (reference_project_ && *reference_project_ != a.settings.cfg.gsv_root) cancel_reference_check();
	if (!checking_reference_) return;
	auto outcome = reference_check_.poll();
	if (!outcome) {
		requestFrame();
		return;
	}
	checking_reference_ = false;
	if (!outcome->first) {
		try {
			std::rethrow_exception(outcome->second);
		} catch (const std::exception& error) {
			a.settings.feedback.toast(error.what());
		} catch (...) {
			a.settings.feedback.toast(gsv_caption("参考音频校验失败"));
		}
		return;
	}
	auto& checked = *outcome->first;
	if (checked.status.cancelled) return;
	if (!checked.status.ok) {
		a.settings.feedback.toast(checked.status.error);
		return;
	}
	a.settings.cfg.gsv_ref_wav = std::move(checked.path);
	a.settings.dirty_settings = true;
	a.settings.feedback.toast(gsv_caption("参考音频已选择"));
}

void GsvPage::leave() {
	if (reference_project_) cancel_reference_check();
	enhance_panel.leave_presets();
}

void GsvPage::draw(const Rect& available) {
	annotation_panel.poll(asr_panel.last_manifest());
	voc::GsvSynthesis& a = synthesis;
	device_index = applied_device_index_ = a.settings.cfg.gsv_device;
	if (view != View::Synthesis) synth_tab_ = 0;
	if (view != View::Synthesis && reference_project_) cancel_reference_check();
	if (view == View::Synthesis) poll_reference_check(a);
	if (view != View::Data || data_tool != DataTool::Uvr) enhance_panel.leave_presets();
	const float fs = metrics::fontSize();
	const Palette& p = pal();
	// 语音合成 / 数据工具 / 微调训练 由顶部导航切换，页面内不再重复放三个页签
	Rect r = available;
    if (view == View::Training) {
        training_panel.refresh(r, prepare_panel.latest_dataset());
        layout(panels, r);
		return;
	}
	if (view == View::Data) {
		const float nav_height = fs * 2.2f;
		const float tool_offset = nav_height + fs * 0.55f;
		data_views.spacing = fs * 0.4f;
		apply_button_style(data_views["gsvSliceView"_id], data_tool == DataTool::Slice ? style_primary(p, fs) : style_secondary(p, fs), fs);
		apply_button_style(data_views["gsvUvrView"_id], data_tool == DataTool::Uvr ? style_primary(p, fs) : style_secondary(p, fs), fs);
		apply_button_style(data_views["gsvDenoiseView"_id], data_tool == DataTool::Denoise ? style_primary(p, fs) : style_secondary(p, fs), fs);
		apply_button_style(data_views["gsvAsrView"_id], data_tool == DataTool::Asr ? style_primary(p, fs) : style_secondary(p, fs), fs);
		apply_button_style(data_views["gsvAnnotationView"_id], data_tool == DataTool::Annotation ? style_primary(p, fs) : style_secondary(p, fs), fs);
		apply_button_style(data_views["gsvPrepareView"_id], data_tool == DataTool::Prepare ? style_primary(p, fs) : style_secondary(p, fs), fs);
		layout(data_views, Rect{r.x, r.y, std::min(r.w, fs * 43.0f), nav_height});
		const Rect tool{r.x, r.y + tool_offset, r.w, std::max(0.0f, r.h - tool_offset)};
		if (data_tool == DataTool::Slice) slice_panel.refresh(tool);
		else if (data_tool == DataTool::Asr) asr_panel.refresh(tool);
		else if (data_tool == DataTool::Annotation) annotation_panel.refresh(tool, asr_panel.last_manifest());
		else if (data_tool == DataTool::Prepare) {
			const auto& corrected = annotation_panel.saved_manifest();
			prepare_panel.refresh(tool, path_extension(corrected) == ".list" ? corrected : asr_panel.last_manifest());
		}
		else enhance_panel.refresh(tool, data_tool == DataTool::Uvr);
        layout(panels, tool);
		return;
	}

	// 宽屏编辑文本时仍可直接改参数和试听，窄屏共享同一份编辑状态。
	const bool split = r.w >= fs * 55.f;
	Rect content{};
	if (split) {
		content = cut_left(r, std::min(r.w * .37f, fs * 31.f), fs * .84f);
	} else {
		style_action_row(synth_tabs_, fs);
		apply_button_style(synth_tabs_["gsvSynthParamsTab"_id], style_toggle(p, fs, synth_tab_ == 0), fs);
		apply_button_style(synth_tabs_["gsvSynthTextTab"_id], style_toggle(p, fs, synth_tab_ == 1), fs);
		layout(synth_tabs_, cut_top(r, fs * 1.8f, fs * .66f));
		content = r;
	}
	if (split || synth_tab_ == 1) {
		style_card(text_editor_, fs);
		auto& editor_col = text_editor_["gsvTextEditorCol"_id];
		editor_col.spacing = fs * 0.55f;
		editor_col["gsvTextEditorHead"_id].spacing = fs * 0.55f;
		auto& input = editor_col["gsvTextEditorInput"_id];
		const auto& text = a.settings.cfg.gsv_text;
        const bool preview = text.size() >= gsv_ui::text_capacity;
        auto& full = editor_col["fullText"_id];
        setVisible(input, !preview);
        setVisible(full, preview);
        full.height = std::max(fs * 4.f, content.h - fs * 9.f);
        if (preview) {
            auto& displayed = full["textContent"_id].text;
            if (displayed.get() != text) displayed = text;
        } else if (text != input.c_str()) {
            input.setText(text);
        }
        auto& heading = editor_col["gsvTextEditorHead"_id]["gsvTextEditorTitle"_id];
        heading.subtitle = preview ? "全文预览 · 只读" : gsv_caption("输入或粘贴多行文本");
		input.lines = std::max(8, static_cast<int>((content.h - fs * 9.0f) / (fs * 1.45f)));
		std::size_t chars = utf8_count(a.settings.cfg.gsv_text);
		int line_count = 1;
		for (const char ch : a.settings.cfg.gsv_text) if (ch == '\n') ++line_count;
		char count_buf[96];
		std::snprintf(count_buf, sizeof(count_buf), "%zu 字 · %d 行", chars, line_count);
		editor_col["gsvTextEditorHead"_id]["gsvTextEditorCount"_id].text = count_buf;
		auto& editor_actions = editor_col["gsvTextEditorActions"_id];
		editor_actions.spacing = fs * 0.55f;
        setVisible(editor_actions["copyText"_id], preview);
        apply_button_style(editor_actions["copyText"_id], style_secondary(p, fs), fs);
		apply_button_style(editor_actions["gsvTextEditorClear"_id], style_secondary(p, fs), fs);
		apply_button_style(editor_actions["gsvTextEditorPaste"_id], style_secondary(p, fs), fs);
		apply_button_style(editor_actions["gsvTextEditorDone"_id], style_primary(p, fs), fs);
		setVisible(editor_actions["gsvTextEditorDone"_id], !split);
		layout(text_editor_, content);
		if (!split) return;
	}

	root.spacing = fs * 0.90f;
	auto& params_card = root["gsvParamsCard"_id];
	style_card(params_card, fs);

	// 权重目录枚举：类型 / 工程根变化或点「刷新」时重扫（官方 get_weights_names 等价）
	if (rescan_weight_candidates_ || weight_index != weight_preset_type_ ||
        a.settings.cfg.gsv_root != weight_preset_root_ || a.settings.cfg.gsv_models != weight_preset_models_ ||
        a.settings.cfg.gsv_training_base != weight_preset_training_base_)
        rescan_weights(a);
    poll_weights(a);

	setSizeOverrides(params_card, {.prefW = r.w});

	auto& params_scroll = params_card["gsvParamsBody"_id]["gsvParamsScroll"_id];
	{
		// 参数卡内容超出时页内滚动（进阶区展开后也放得下，不越出卡片）
		const float pad = fs * kFormGapEm;
		params_scroll.height = std::max(fs * 3.f, r.h - fs * 5.5f);
		params_scroll.border = false;
		params_scroll.padding = Vec2{pad, pad};
		params_scroll.spacing = fs * 0.30f;
	}
	auto& params = params_scroll["gsvParamsCol"_id];
	params.spacing = fs * 0.50f;
	params.marginX = fs * kFormGapEm;
	params.marginY = 0.0f;
	// 窄窗下缩短标签列，让版本说明和下拉箭头保留各自的空间。
	auto& mode = params["gsvModeRow"_id];
	const bool compact = r.w < fs * 35.0f;
	setSizeOverrides(params["gsvSamplingRow"_id]["gsvCfgLabel"_id], {.fixedWEm = compact ? 2.5f : 3.9f});
	setSizeOverrides(mode["gsvVersionLabel"_id], {.fixedWEm = compact ? 1.9f : 4.6f});
	setSizeOverrides(mode["gsvDeviceLabel"_id], {.fixedWEm = compact ? 1.9f : 3.9f});

	setVisible(params["gsvTextLabel"_id], !split);
	setVisible(params["gsvTextSummary"_id], !split);
	if (!split) {
		auto& summary = params["gsvTextSummary"_id];
		if (a.settings.cfg.gsv_text.empty()) {
			summary.text = gsv_caption("请在「待合成文本」中输入内容。");
		} else {
			std::string first = a.settings.cfg.gsv_text.substr(0, a.settings.cfg.gsv_text.find('\n'));
			first = fit_text(first, fs * 30.0f);
			summary.text = std::to_string(utf8_count(a.settings.cfg.gsv_text)) + " 字 · " + first;
		}
	}

	// 路径与输入选项
	{
		auto& weight_row = params["gsvWeightRow"_id];
		setSizeOverrides(weight_row["gsvWeightType"_id], {.fixedH = metrics::frameHeight(), .fixedWEm = 7.5f});
		auto& weight_file = weight_row["gsvWeightFile"_id];
		weight_file.showOpen = !gsv_weight_path(a.settings.cfg, weight_index).empty();
		setSizeOverrides(params["gsvModels"_id], {.fixedHEm = 3.15f});
		setSizeOverrides(params["gsvRef"_id], {.fixedHEm = 3.15f});
		// 权重枚举下拉：候选刷新后指针/数量每帧同步（Combo 无 onChange，索引在 draw 末尾写回 cfg）
		auto& weight_pick = params["gsvWeightPickRow"_id];
		setEnabled(params["gsvSplitRow"_id], !a.gsv.active());
		setEnabled(params["gsvSamplingRow"_id], !a.gsv.active());
		setEnabled(weight_row, !a.gsv.active());
		setEnabled(weight_pick, !a.gsv.active());
		setEnabled(mode, !a.gsv.active());
		auto& weight_preset = weight_pick["gsvWeightPreset"_id];
		weight_preset.items = weight_preset_ptrs_.data();
		weight_preset.count = scanning_weights_ ? 0 : static_cast<int>(weight_preset_ptrs_.size());
		auto& refresh = weight_pick["gsvWeightRefresh"_id];
		setSizeOverrides(refresh, {.fixedW = fs * 4.6f});
		apply_button_style(refresh, style_secondary(p, fs), fs);
	}

	// 操作按钮
	{
		auto& actions = params_card["gsvParamsBody"_id]["gsvActions"_id];
		style_action_row(actions, fs);
		auto& run = actions["gsvRun"_id];
		run.label = a.gsv.active() ? gsv_caption("生成中…") : gsv_caption("开始生成", "合成语音");
		setEnabled(run, !checking_reference_ && !a.gsv_busy() && !a.gsv_training_busy() && a.gsv_can_run());
		apply_button_style(run, style_primary(p, fs), fs);

		auto& cancel = actions["gsvCancel"_id];
		cancel.label = gsv_caption("取消", "终止合成");
		setEnabled(cancel, a.gsv.active());
		apply_button_style(cancel, style_secondary(p, fs), fs);

		auto& open = actions["gsvOpenOut"_id];
		open.label = gsv_caption("输出目录", "输出文件夹路径");
		apply_button_style(open, style_secondary(p, fs), fs);
	}

	// 进阶参数：运行中禁用；FlashAttention / CUDA Graph 仅 CUDA 会话有意义（CPU 置灰）
	{
		auto& adv = params["gsvAdvanced"_id]["gsvAdvancedCol"_id];
		adv.spacing = fs * kFormGapEm;
		auto& toggles = adv["gsvBatchToggleRow"_id];
		auto& batch_row = adv["gsvBatchRow"_id];
		auto& cache_row = adv["gsvCacheDitRow"_id];
		auto& cache_params = adv["gsvCacheDitParamsRow"_id];
		auto& cache_params2 = adv["gsvCacheDitParamsRow2"_id];
		const bool idle = !a.gsv.active();
		const bool cuda = a.settings.cfg.gsv_device == 1;
		setEnabled(toggles["gsvSplitBucket"_id], idle);
		setEnabled(toggles["gsvReturnFragment"_id], idle && !a.settings.cfg.gsv_semantic_streaming);
		setEnabled(toggles["gsvSemanticStream"_id], idle && (a.settings.cfg.gsv_semantic_streaming || (!a.settings.cfg.gsv_return_fragment && a.settings.cfg.gsv_batch_size == 1)));
		setEnabled(toggles["gsvFlashAttention"_id], idle && cuda);
		setEnabled(toggles["gsvCudaGraph"_id], idle && cuda);
		set_text_color(toggles["gsvFlashAttention"_id], cuda ? p.text : p.text_dim);
		set_text_color(toggles["gsvCudaGraph"_id], cuda ? p.text : p.text_dim);
		setEnabled(batch_row["gsvBatchSize"_id], idle && !a.settings.cfg.gsv_semantic_streaming);
		setEnabled(batch_row["gsvBatchThreshold"_id], idle);
		setEnabled(cache_row["gsvCacheDit"_id], idle);
		setEnabled(cache_params["gsvCacheFn"_id], idle);
		setEnabled(cache_params["gsvCacheThr"_id], idle);
		setEnabled(cache_params2["gsvCacheWarmup"_id], idle);
		setEnabled(cache_params2["gsvCacheDs"_id], idle);
	}

	// 结果操作条：试听 / 打开输出目录
	auto& done_row = params_card["gsvParamsBody"_id]["gsvDoneRow"_id];
	done_row.spacing = fs * 0.50f;
	const bool has_result = a.gsv.done && !a.gsv.out_path.empty();
	setVisible(done_row, has_result);
	if (has_result) {
		setEnabled(done_row["gsvPlay"_id], true);
		done_row["gsvPlay"_id].label =
			(a.history.player.playing(a.gsv.out_path)) ? gsv_caption("停止试听") : gsv_caption("试听结果");
		apply_button_style(done_row["gsvPlay"_id], style_secondary(p, fs), fs);
		apply_button_style(done_row["gsvOpenDir"_id], style_ghost(p, fs), fs);
	}
	layout(root, r);

	// —— Combo → cfg（Combo 无 onChange，用 shadow 比较）——
	if (language_index != applied_language_index_) {
		const auto value = kLanguageValues[1 + std::clamp(language_index, 0, kLanguageCount - 2)];
		if (a.settings.cfg.gsv_lang != value) {
			a.settings.cfg.gsv_lang = value;
			a.settings.dirty_settings = true;
		}
		applied_language_index_ = language_index;
	}
	if (reference_language_index != applied_reference_language_index_) {
		const auto value = kLanguageValues[std::clamp(reference_language_index, 0, kLanguageCount - 1)];
		if (a.settings.cfg.gsv_ref_lang != value) {
			a.settings.cfg.gsv_ref_lang = value;
			a.settings.dirty_settings = true;
		}
		applied_reference_language_index_ = reference_language_index;
	}
	if (version_index != applied_version_index_) {
		if (a.settings.cfg.gsv_version != version_index) {
			a.settings.cfg.gsv_version = version_index;
			a.settings.cfg.gsv_models = models_for_version(a.settings.cfg, version_index);
			a.settings.cfg.gsv_sovits_weights.clear();
			a.settings.cfg.gsv_sovits_base.clear();
			a.settings.dirty_settings = true;
			a.request_gsv_weight_reload();
		}
		applied_version_index_ = version_index;
	}
	if (split_index != applied_split_index_) {
		if (a.settings.cfg.gsv_split != kSplitItems[std::clamp(split_index, 0, 5)]) {
			a.settings.cfg.gsv_split = kSplitItems[std::clamp(split_index, 0, 5)];
			a.settings.dirty_settings = true;
		}
		applied_split_index_ = split_index;
	}
	if (steps_index != applied_steps_index_) {
		const int value = kStepsValues[std::clamp(steps_index, 0, 4)];
		if (a.settings.cfg.gsv_sample_steps != value) {
			a.settings.cfg.gsv_sample_steps = value;
			a.settings.dirty_settings = true;
		}
		applied_steps_index_ = steps_index;
	}
	if (cfg_index != applied_cfg_index_) {
		const float value = kCfgValues[std::clamp(cfg_index, 0, 3)];
		if (a.settings.cfg.gsv_cfg_rate != value) {
			a.settings.cfg.gsv_cfg_rate = value;
			a.settings.dirty_settings = true;
		}
		applied_cfg_index_ = cfg_index;
	}
	if (device_index != applied_device_index_) {
		const int device = std::clamp(device_index, 0, 1);
		if (a.settings.cfg.gsv_device != device) {
			a.settings.cfg.gsv_device = device;
			a.settings.dirty_settings = true;
			a.settings.feedback.toast(device == 1 ? gsv_caption("已切换到 CUDA（需要 GPU 版 gsv_cpp 构建，否则生成时会报错）")
				: gsv_caption("已切换到 CPU 推理"));
		}
		applied_device_index_ = device_index;
	}
	if (fp16_index != applied_fp16_index_) {
		const std::string value = kFp16Values[std::clamp(fp16_index, 0, 2)];
		if (a.settings.cfg.gsv_use_fp16 != value) {
			a.settings.cfg.gsv_use_fp16 = value;
			a.settings.dirty_settings = true;
			a.settings.feedback.toast(value == "auto" ? gsv_caption("GSV fp16：auto（CUDA 满足官方规则才开；CPU 恒 fp32）")
				: value == "on" ? gsv_caption("GSV fp16：on（仅 CUDA 生效；CPU 会被引擎降级并告警）")
				: gsv_caption("GSV fp16：off（强制 fp32）"));
		}
		applied_fp16_index_ = fp16_index;
	}
	// 权重目录枚举下拉 → cfg 路径（手选文件入口仍是主入口，这里只是快捷候选）
	if (!scanning_weights_ && weight_preset_index_ != weight_preset_applied_) {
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
		if (a.settings.cfg.gsv_cache_dit_mode != value) {
			a.settings.cfg.gsv_cache_dit_mode = value;
			a.settings.dirty_settings = true;
		}
		cache_dit_applied_ = cache_dit_index_;
	}
}

} // namespace voc::ui
