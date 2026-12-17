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

std::string models_for_version(const WorkspaceSettings& settings, int version) {
    const auto& path = settings.cfg.gsv_models;
    const auto& catalog = settings.models;
    // 默认目录由后台扫描解析。手动指定模型时，切换到相邻的版本目录。
    if (path.empty() || path == catalog.default_gsv_models(0) || path == catalog.default_gsv_models(1))
        return catalog.default_gsv_models(version);
    return path_join(path_parent(path), version == 1 ? "v5dev" : "v5turbo");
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

void GsvPage::load_defaults() {
    const auto& cfg = synthesis.settings.cfg;
    auto& col = parameters();
    col["gsvSplitRow"_id]["gsvSplit"_id].index = split_index_from(cfg.gsv_split);
    col["gsvSamplingRow"_id]["gsvSteps"_id].index = steps_index_from(cfg.gsv_sample_steps);
    col["gsvSamplingRow"_id]["gsvCfg"_id].index = cfg_index_from(cfg.gsv_cfg_rate);
    col["gsvFp16Row"_id]["gsvFp16"_id].index = fp16_index_from(cfg.gsv_use_fp16);
    col["gsvAdvanced"_id]["gsvAdvancedCol"_id]["gsvCacheDitRow"_id]["gsvCacheDit"_id].index =
        cache_dit_index_from(cfg.gsv_cache_dit_mode);
    col["gsvLanguageRow"_id]["gsvLanguage"_id].index = language_index_from(cfg.gsv_lang, 1);
    col["gsvLanguageRow"_id]["gsvRefLanguage"_id].index = language_index_from(cfg.gsv_ref_lang, 0);
    col["gsvRefText"_id].setText(cfg.gsv_ref_text);
}

void GsvModelRow::connect(GsvSynthesis& a, DialogService& files) {
    field_ui::title(root) = gsv_caption("模型目录（v5turbo / v5dev）");
    field_ui::value(root).valueFn = [&a] { return a.settings.cfg.gsv_models; };
    mk::setVisible(field_ui::open(root), false);
    field_ui::browse(root).onClick = [this, &files] {
        files.pick_folder([this](const std::string& path) {
            if (path.empty()) return;
            pending = true;
            check.submit([path](std::stop_token) { return std::pair{path, missing_gsv_model(path)}; });
        }, gsv_caption("选择 GPT-SoVITS 模型目录（含 ssl.pt / bert.pt / cfm.pt ...）"));
    };
}

void GsvModelRow::refresh(GsvSynthesis& a) {
    if (!pending) return;
    auto result = check.poll();
    if (!result) return;
    pending = false;
    if (!result->first) { a.settings.feedback.toast("模型目录校验失败"); return; }
    const auto& [path, missing] = *result->first;
    if (!missing.empty()) {
        const bool log = path.find("logs_s1") != std::string::npos || path.find("logs_s2") != std::string::npos;
        a.settings.feedback.toast(log ? gsv_caption("这是训练输出目录，请选择完整模型包，在下方单独选择训练权重")
                                      : gsv_caption("模型目录不完整，缺少：") + missing);
        return;
    }
    a.settings.cfg.gsv_models = path;
    a.settings.dirty_settings = true;
    a.settings.feedback.toast(gsv_caption("GSV 模型目录已更新"));
}

void GsvPage::poll(bool completed) {
    if (completed) {
        asr_panel.collect();
        prepare_panel.collect();
    }
    if (completed || synthesis.gsv_training_busy()) synthesis.poll_training();
    if (completed || synthesis.gsv_busy()) synthesis.poll_gsv();
}

void GsvPage::init(Mk::EventBus& events) {
    ready = events.on<WorkspaceReady>([this](const auto&) { load_defaults(); });
    // 下游始终借用最近一次成功结果。手动选取的输入由 LocalPath 优先使用。
    annotation_panel.ui["annotationScroll"_id]["annotationForm"_id]["input"_id].defaultPath =
        [this] { return asr_panel.last_manifest(); };
    prepare_panel.ui["prepareScroll"_id]["prepareForm"_id]["input"_id].defaultPath = [this] {
        const auto& corrected = annotation_panel.saved_manifest();
        return path_extension(corrected) == ".list" ? corrected : asr_panel.last_manifest();
    };
    training_panel.ui["trainingScroll"_id]["trainingForm"_id]["dataset"_id].defaultPath =
        [this] { return prepare_panel.latest_dataset(); };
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
		auto& scroll = card["gsvParamsBody"_id]["gsvParamsScroll"_id];
		auto& col = scroll["gsvParamsCol"_id];

		// 参数列已经负责行距，内层横排不再叠加默认的窗口内边距。
		const auto align_row = [](auto& row) {
			row.marginX = row.marginY = 0.0f;
		};
        auto setup_combo = [](auto& combo, const char* const* items, int count, float stretch = 1.f) {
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

        col["gsvModels"_id].connect(a, dialogs);
		auto& weight_row = col["gsvWeightRow"_id];
		align_row(weight_row);
		auto& weight_type = weight_row["gsvWeightType"_id];
		setup_combo(weight_type, kWeightItems, 3, 0.0f);
		auto& weight_file = weight_row["gsvWeightFile"_id];
		field_ui::configure(weight_file, "", true);
		field_ui::open(weight_file).label = gsv_caption("清除");
		setStretch(weight_file, 1.0f);
		field_ui::value(weight_file).valueFn = [this, &a] {
			const auto& path = gsv_weight_path(a.settings.cfg, parameters()["gsvWeightRow"_id]["gsvWeightType"_id].index);
			return path.empty() ? std::string(parameters()["gsvWeightRow"_id]["gsvWeightType"_id].index == 2 ? gsv_caption("未选择") : gsv_caption("模型包默认权重"))
			                    : path_filename(path);
		};
		field_ui::browse(weight_file).onClick = [this, &a] {
			const int index = parameters()["gsvWeightRow"_id]["gsvWeightType"_id].index;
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
				weights().select_weight(a, index, path);
			}, index == 2 ? gsv_caption("选择 LoRA 训练所用的 V5 SoVITS 底模") :
				index == 1 ? gsv_caption("选择 V5 SoVITS S2 全量权重或 LoRA") : gsv_caption("选择 GPT S1 权重"),
				{{gpt ? gsv_caption("GPT 权重") : gsv_caption("SoVITS 权重"), gpt ? "*.ckpt" : "*.pth"}});
		};
		field_ui::open(weight_file).onClick = [this, &a] {
			weights().select_weight(a, parameters()["gsvWeightRow"_id]["gsvWeightType"_id].index, {});
		};

		auto& weight_pick = col["gsvWeightPickRow"_id];
		auto& weight_preset = weight_pick["gsvWeightPreset"_id];
		align_row(weight_pick);
		weight_preset.name = "##weight";
        weight_preset.selected = &weight_preset.index;
        weight_preset.onChange = [&weight_preset, &a](int i) {
            weight_preset.select_weight(a, weight_preset.type, weight_preset.paths.at(i));
        };
        weight_type.onChange = [&weight_preset, &a](int i) { weight_preset.reload(a.settings.cfg, i); };
		setStretch(weight_preset, 1.0f);
		auto& weight_refresh = weight_pick["gsvWeightRefresh"_id];
		weight_refresh.onClick([&weight_preset, &a, &weight_type] { weight_preset.reload(a.settings.cfg, weight_type.index); });

		auto& mode_row = col["gsvModeRow"_id];
		align_row(mode_row);
		setup_combo_label(mode_row["gsvVersionLabel"_id], gsv_caption("版本"));
		setup_combo(mode_row["gsvVersion"_id], kVersionItems, 2);
        mode_row["gsvVersion"_id].current = &a.settings.cfg.gsv_version;
        mode_row["gsvVersion"_id].onChange = [&a](int i) {
            auto& cfg = a.settings.cfg;
            cfg.gsv_models = models_for_version(a.settings, i);
            cfg.gsv_sovits_weights.clear();
            cfg.gsv_sovits_base.clear();
            a.request_gsv_weight_reload();
            a.settings.dirty_settings = true;
        };
		setup_combo_label(mode_row["gsvDeviceLabel"_id], gsv_caption("设备"));
		setup_combo(mode_row["gsvDevice"_id], kDeviceItems, 2);
        mode_row["gsvDevice"_id].current = &a.settings.cfg.gsv_device;
        mode_row["gsvDevice"_id].onChange = [&a](int i) {
            a.settings.feedback.toast(i == 1 ? gsv_caption("已切换到 CUDA（需 GPU 构建）") : gsv_caption("已切换到 CPU 推理"));
            a.settings.dirty_settings = true;
        };

        scroll.onContentWidth = [&mode_row, &col](float width) {
            auto& version = mode_row["gsvVersion"_id];
            auto& device = mode_row["gsvDevice"_id];
            auto& version_label = mode_row["gsvVersionLabel"_id];
            auto& device_label = mode_row["gsvDeviceLabel"_id];
            const float available = std::max(0.f, width - 2.f * col.marginX.get());
            LayoutCandidate full;
            full.setFixedWidth(version, version.requiredWidth(ComboWidth::Longest));
            full.setFixedWidth(device, device.requiredWidth(ComboWidth::Longest));
            full.setSizeOverrides(version_label, {.fixedWEm = 4.6f});
            full.setSizeOverrides(device_label, {.fixedWEm = 3.9f});
            const bool compact = full.measureAtWidth(mode_row, available).w > available;
            setSizeOverrides(version_label, {.fixedWEm = compact ? 2.f : 4.6f});
            setSizeOverrides(device_label, {.fixedWEm = compact ? 2.f : 3.9f});
            setSizeOverrides(col["gsvSamplingRow"_id]["gsvCfgLabel"_id], {.fixedWEm = compact ? 2.5f : 3.9f});
        };

		// fp16 三态（持久化 gsv_use_fp16）
		auto& fp16_row = col["gsvFp16Row"_id];
		align_row(fp16_row);
		setSizeOverrides(fp16_row["gsvFp16Label"_id], {.fixedWEm = 4.6f});
		setup_combo_label(fp16_row["gsvFp16Label"_id], gsv_caption("半精度 fp16"));
		setup_combo(fp16_row["gsvFp16"_id], kFp16Items, 3);
        fp16_row["gsvFp16"_id].onChange = [&a](int i) {
            a.settings.cfg.gsv_use_fp16 = kFp16Values[i];
            a.settings.feedback.toast(std::string("GSV fp16：") + kFp16Values[i]);
            a.settings.dirty_settings = true;
        };

		auto& language_row = col["gsvLanguageRow"_id];
		align_row(language_row);
		setSizeOverrides(language_row["gsvLanguageLabel"_id], {.fixedWEm = 4.6f});
		setup_combo_label(language_row["gsvLanguageLabel"_id], gsv_caption("合成语言", "需要合成的文本的语种"));
		setup_combo(language_row["gsvLanguage"_id], kLanguageItems + 1, kLanguageCount - 1);
        language_row["gsvLanguage"_id].onChange = [&a](int i) {
            a.settings.cfg.gsv_lang = kLanguageValues[i+1];
            a.settings.dirty_settings = true;
        };
		setSizeOverrides(language_row["gsvRefLanguageLabel"_id], {.fixedWEm = 3.9f});
		setup_combo_label(language_row["gsvRefLanguageLabel"_id], gsv_caption("参考语言", "参考音频的语种"));
		setup_combo(language_row["gsvRefLanguage"_id], kLanguageItems, kLanguageCount);
        language_row["gsvRefLanguage"_id].onChange = [&a](int i) {
            a.settings.cfg.gsv_ref_lang = kLanguageValues[i];
            a.settings.dirty_settings = true;
        };

		auto& ref = col["gsvRef"_id];
        ref.connect(a, dialogs);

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
		editor.onChange = [&a, &editor_head](const std::string& value) {
            editor_head["gsvTextEditorCount"_id].text = "";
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
		setup_combo(split_row["gsvSplit"_id], kSplitLabels, static_cast<int>(std::size(kSplitLabels)));
        split_row["gsvSplit"_id].onChange = [&a](int i) {
            a.settings.cfg.gsv_split = kSplitItems[i];
            a.settings.dirty_settings = true;
        };

		auto& sampling = col["gsvSamplingRow"_id];
		align_row(sampling);
		setSizeOverrides(sampling["gsvStepsLabel"_id], {.fixedWEm = 4.6f});
		setSizeOverrides(sampling["gsvCfgLabel"_id], {.fixedWEm = 2.5f});
		setup_combo_label(sampling["gsvStepsLabel"_id], gsv_caption("采样步数"));
		setup_combo(sampling["gsvSteps"_id], kStepsItems, 5);
        sampling["gsvSteps"_id].onChange = [&a](int i) {
            a.settings.cfg.gsv_sample_steps = kStepsValues[i];
            a.settings.dirty_settings = true;
        };
		setup_combo_label(sampling["gsvCfgLabel"_id], "CFG");
		setup_combo(sampling["gsvCfg"_id], kCfgItems, 4);
        sampling["gsvCfg"_id].onChange = [&a](int i) {
            a.settings.cfg.gsv_cfg_rate = kCfgValues[i];
            a.settings.dirty_settings = true;
        };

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
			cache_combo.onChange = [&a](int index) {
                a.settings.cfg.gsv_cache_dit_mode = kCacheDitValues[index];
                a.settings.dirty_settings = true;
            };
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
        actions["gsvRun"_id].onClick([this, &a] {
            if (reference().checking_reference_ || weights().identifying || parameters()["gsvModels"_id].pending) return;
            a.start_gsv();
        });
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

void WeightPicker::select_weight(GsvSynthesis& a, int kind, const std::string& picked) {
    auto& selected_path = gsv_weight_path(a.settings.cfg, kind);
    if (selected_path == picked) return;
    if (kind == 1 && !picked.empty()) {
        identifying = true;
        identify.submit([picked](std::stop_token) {
            return Checkpoint{picked, std::string(gsv::model::identify_v5_checkpoint(to_path(picked)))};
        });
        return;
    }
    if (kind == 1) a.settings.cfg.gsv_sovits_base.clear();
    selected_path = picked;
    a.settings.dirty_settings = true;
    a.request_gsv_weight_reload();
}

void WeightPicker::reload(const AppConfig& cfg, int kind) {
    type = kind;
    directory = cfg.gsv_models;
    project = cfg.gsv_root;
    base = cfg.gsv_training_base;
    scanning = true;
    items = std::vector<std::string>{};
    paths.clear();
    index = -1;
    scan.submit([cfg, kind](std::stop_token) { return assets::collect_weight_candidates(cfg, kind); });
}

void WeightPicker::refresh(GsvSynthesis& a, int kind) {
    auto& cfg = a.settings.cfg;
    if (identifying) {
        if (auto result = identify.poll()) {
            identifying = false;
            if (!result->first) a.settings.feedback.toast("无法读取模型权重");
            else if (project == cfg.gsv_root && directory == cfg.gsv_models && base == cfg.gsv_training_base) {
                const auto& [path, detected] = *result->first;
                if (!detected.empty()) {
                    const int version = detected == "v5dev" ? 1 : 0;
                    const auto& base_cfg = cfg.gsv_training_base.empty() ? a.settings.models.automatic : cfg;
                    if (cfg.gsv_version != version || (!base_cfg.gsv_training_base.empty() &&
                        path == assets::pretrained_s2_path(base_cfg, version)))
                        cfg.gsv_models = models_for_version(a.settings, version);
                    cfg.gsv_version = version;
                }
                cfg.gsv_sovits_base.clear();
                cfg.gsv_sovits_weights = path;
                a.settings.dirty_settings = true;
                a.request_gsv_weight_reload();
            }
        }
    }
    if (type != kind || project != cfg.gsv_root || directory != cfg.gsv_models || base != cfg.gsv_training_base) {
        if (std::exchange(identifying, false)) identify.cancel();
        reload(cfg, kind);
    }
    if (scanning) {
        auto result = scan.poll();
        if (!result) return;
        scanning = false;
        if (!result->first) { a.settings.feedback.toast(gsv_caption("无法读取权重目录")); return; }
        std::vector<std::string> labels;
        for (auto& item : *result->first) {
            paths.push_back(std::move(item.path));
            labels.push_back(std::move(item.label));
        }
        items = std::move(labels);
    }
    const auto& path = gsv_weight_path(cfg, kind);
    if (index < 0 || index >= std::ssize(paths) || paths[index] != path) {
        const auto it = std::ranges::find(paths, path);
        index = it == paths.end() ? -1 : static_cast<int>(it - paths.begin());
        placeholder = path.empty() ? "模型包默认权重" : path_filename(path);
    }
}

void ReferenceAudioRow::connect(GsvSynthesis& a, DialogService& dialogs) {
		field_ui::title(root) = gsv_caption("参考音频（WAV/FLAC/MP3/M4A…，3~10 秒）");
		field_ui::value(root).valueFn = [this, &a] {
			if (checking_reference_) return std::string(gsv_caption("正在校验参考音"));
			return a.settings.cfg.gsv_ref_wav.empty() ? std::string(gsv_caption("（未选择）")) : a.settings.cfg.gsv_ref_wav;
		};
		mk::setVisible(field_ui::open(root), false);
		field_ui::browse(root).onClick = [this, &a, &dialogs] {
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

}
void ReferenceAudioRow::cancel_reference_check() {
	++reference_request_;
	reference_project_.reset();
	if (std::exchange(checking_reference_, false)) reference_check_.cancel();
}

void ReferenceAudioRow::poll_reference_check(voc::GsvSynthesis& a) {
	if (reference_project_ && *reference_project_ != a.settings.cfg.gsv_root) cancel_reference_check();
	if (!checking_reference_) return;
	auto outcome = reference_check_.poll();
	if (!outcome) return;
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
    // 离开后可在设置中更换模型，旧目录或权重的检查结果不得写回新配置。
    auto& model = parameters()["gsvModels"_id];
    if (std::exchange(model.pending, false)) model.check.cancel();
    if (std::exchange(weights().identifying, false)) weights().identify.cancel();
	if (reference().reference_project_) reference().cancel_reference_check();
	enhance_panel.leave_presets();
}

void GsvPage::draw(const Rect& available) {
	voc::GsvSynthesis& a = synthesis;
	if (view != View::Synthesis) synth_tab_ = 0;
	if (view != View::Synthesis && reference().reference_project_) reference().cancel_reference_check();
	if (view == View::Synthesis) reference().poll_reference_check(a);
    auto& model = parameters()["gsvModels"_id];
    model.refresh(a);
    if (view == View::Synthesis || weights().identifying)
        weights().refresh(a, parameters()["gsvWeightRow"_id]["gsvWeightType"_id].index);
	if (view != View::Data || data_tool != DataTool::Uvr) enhance_panel.leave_presets();
	const float fs = metrics::fontSize();
	const Palette& p = pal();
	// 语音合成 / 数据工具 / 微调训练 由顶部导航切换，页面内不再重复放三个页签
	Rect r = available;
    if (view == View::Training) {
        training_panel.refresh(r);
        layout(panels, r);
		return;
	}
	if (view == View::Data) {
		const float nav_height = fs * 2.2f;
		const float tool_offset = nav_height + fs * 0.55f;
		data_views.spacing = fs * 0.4f;
		mk::setStyle(data_views["gsvSliceView"_id], data_tool == DataTool::Slice ? style_primary(p, fs) : style_secondary(p, fs));
		mk::setStyle(data_views["gsvUvrView"_id], data_tool == DataTool::Uvr ? style_primary(p, fs) : style_secondary(p, fs));
		mk::setStyle(data_views["gsvDenoiseView"_id], data_tool == DataTool::Denoise ? style_primary(p, fs) : style_secondary(p, fs));
		mk::setStyle(data_views["gsvAsrView"_id], data_tool == DataTool::Asr ? style_primary(p, fs) : style_secondary(p, fs));
		mk::setStyle(data_views["gsvAnnotationView"_id], data_tool == DataTool::Annotation ? style_primary(p, fs) : style_secondary(p, fs));
		mk::setStyle(data_views["gsvPrepareView"_id], data_tool == DataTool::Prepare ? style_primary(p, fs) : style_secondary(p, fs));
		layout(data_views, Rect{r.x, r.y, std::min(r.w, fs * 43.0f), nav_height});
		const Rect tool{r.x, r.y + tool_offset, r.w, std::max(0.0f, r.h - tool_offset)};
		if (data_tool == DataTool::Slice) slice_panel.refresh(tool);
		else if (data_tool == DataTool::Asr) asr_panel.refresh(tool);
		else if (data_tool == DataTool::Annotation) annotation_panel.refresh(tool);
		else if (data_tool == DataTool::Prepare) prepare_panel.refresh(tool);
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
		mk::setStyle(synth_tabs_["gsvSynthParamsTab"_id], style_toggle(p, fs, synth_tab_ == 0));
		mk::setStyle(synth_tabs_["gsvSynthTextTab"_id], style_toggle(p, fs, synth_tab_ == 1));
		layout(synth_tabs_, cut_top(r, fs * 1.8f, fs * .66f));
		content = r;
	}
    auto& editor_col = text_editor_["gsvTextEditorCol"_id];
    auto& input = editor_col["gsvTextEditorInput"_id];
    auto& full = editor_col["fullText"_id];
    const auto& text = a.settings.cfg.gsv_text;
    const bool preview = text.size() >= gsv_ui::text_capacity;
    auto& count = editor_col["gsvTextEditorHead"_id]["gsvTextEditorCount"_id].text;
    auto& displayed = full["textContent"_id].text;
    // 编辑区和窄窗摘要复用同一次统计。切回短文本时释放全文预览。
    if (count.empty() || (preview ? displayed.get() != text : !displayed.empty() || text != input.c_str())) {
        if (preview) displayed = text;
        else {
            displayed = "";
            if (text != input.c_str()) input.setText(text);
        }
        const auto chars = utf8_count(text);
        count = std::format("{} 字 · {} 行", chars, 1 + std::ranges::count(text, '\n'));
        auto& summary = parameters()["gsvTextSummary"_id];
        if (text.empty()) summary.text = gsv_caption("请在「待合成文本」中输入内容。");
        else summary.text = std::to_string(chars) + " 字 · " + fit_text(text.substr(0, text.find('\n')), fs * 30.f);
    }
	if (split || synth_tab_ == 1) {
		style_card(text_editor_, fs);
		editor_col.spacing = fs * 0.55f;
		editor_col["gsvTextEditorHead"_id].spacing = fs * 0.55f;
        setVisible(input, !preview);
        setVisible(full, preview);
        full.height = std::max(fs * 4.f, content.h - fs * 9.f);
        auto& heading = editor_col["gsvTextEditorHead"_id]["gsvTextEditorTitle"_id];
        heading.subtitle = preview ? "全文预览 · 只读" : gsv_caption("输入或粘贴多行文本");
		input.lines = std::max(8, static_cast<int>((content.h - fs * 9.0f) / (fs * 1.45f)));
		auto& editor_actions = editor_col["gsvTextEditorActions"_id];
		editor_actions.spacing = fs * 0.55f;
        setVisible(editor_actions["copyText"_id], preview);
        mk::setStyle(editor_actions["copyText"_id], style_secondary(p, fs));
		mk::setStyle(editor_actions["gsvTextEditorClear"_id], style_secondary(p, fs));
		mk::setStyle(editor_actions["gsvTextEditorPaste"_id], style_secondary(p, fs));
		mk::setStyle(editor_actions["gsvTextEditorDone"_id], style_primary(p, fs));
		setVisible(editor_actions["gsvTextEditorDone"_id], !split);
		layout(text_editor_, content);
		if (!split) return;
	}

	root.spacing = fs * 0.90f;
	auto& params_card = root["gsvParamsCard"_id];
	style_card(params_card, fs);

    const bool changing = weights().identifying || model.pending;
    setEnabled(model, !changing && !a.gsv.active());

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
	auto& mode = params["gsvModeRow"_id];
	setVisible(params["gsvTextLabel"_id], !split);
	setVisible(params["gsvTextSummary"_id], !split);

	// 路径与输入选项
	{
		auto& weight_row = params["gsvWeightRow"_id];
		setSizeOverrides(weight_row["gsvWeightType"_id], {.fixedH = metrics::frameHeight(), .fixedWEm = 7.5f});
		auto& weight_file = weight_row["gsvWeightFile"_id];
		mk::setVisible(field_ui::open(weight_file), !gsv_weight_path(a.settings.cfg, parameters()["gsvWeightRow"_id]["gsvWeightType"_id].index).empty());
		setSizeOverrides(params["gsvModels"_id], {.fixedHEm = 3.15f});
		setSizeOverrides(params["gsvRef"_id], {.fixedHEm = 3.15f});
		auto& weight_pick = params["gsvWeightPickRow"_id];
		setEnabled(params["gsvSplitRow"_id], !a.gsv.active());
		setEnabled(params["gsvSamplingRow"_id], !a.gsv.active());
		setEnabled(weight_row, !changing && !a.gsv.active());
		setEnabled(weight_pick, !changing && !a.gsv.active());
		setEnabled(mode, !changing && !a.gsv.active());
        setEnabled(mode["gsvVersion"_id], !a.settings.models.automatic.root.empty());
		auto& weight_preset = weight_pick["gsvWeightPreset"_id];
        setEnabled(weight_preset, !weight_preset.scanning);
		auto& refresh = weight_pick["gsvWeightRefresh"_id];
		setSizeOverrides(refresh, {.fixedW = fs * 4.6f});
		mk::setStyle(refresh, style_secondary(p, fs));
	}

	// 操作按钮
	{
		auto& actions = params_card["gsvParamsBody"_id]["gsvActions"_id];
		style_action_row(actions, fs);
		auto& run = actions["gsvRun"_id];
		run.label = a.gsv.active() ? gsv_caption("生成中…") : gsv_caption("开始生成", "合成语音");
		setEnabled(run, !changing && !reference().checking_reference_ && !a.gsv_busy() && !a.gsv_training_busy() && a.gsv_can_run());
		mk::setStyle(run, style_primary(p, fs));

		auto& cancel = actions["gsvCancel"_id];
		cancel.label = gsv_caption("取消", "终止合成");
		setEnabled(cancel, a.gsv.active());
		mk::setStyle(cancel, style_secondary(p, fs));

		auto& open = actions["gsvOpenOut"_id];
		open.label = gsv_caption("输出目录", "输出文件夹路径");
		mk::setStyle(open, style_secondary(p, fs));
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
		mk::setStyle(done_row["gsvPlay"_id], style_secondary(p, fs));
		mk::setStyle(done_row["gsvOpenDir"_id], style_ghost(p, fs));
	}
	layout(root, r);

}

} // namespace voc::ui
