// 模型路径、推理设备与资源检查按业务集中显示。生成参数在声音克隆工作区。
import std;
import mkui;
import voc.gui.components;
import voc.gui.pages.system.settings.page;
import voc.gui.platform;
import voc.gui.theme;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc::ui {

PageStatus SettingsPage::status() {
    const auto& p = pal();
    PageStatus s;
    s.dot = prefs.dirty_settings ? rgba(p.warning) : rgba(p.success);
    s.text = prefs.dirty_settings ? "设置已修改 · 点击「保存设置」写入"
        : prefs.saving() ? "正在保存设置" : "设置已保存";
    return s;
}

Monitor SettingsPage::monitor() const {
    const auto& cfg = prefs.cfg;
    return {"工作区", prefs.dirty_settings ? "有未保存的更改" : prefs.saving() ? "正在保存" : "设置已保存", {{
        {"界面缩放", std::format("{:.0f}%", cfg.font_scale * 100.f)},
        {"龙猫模型", prefs.models.longcat.ready ? "就绪" : "待配置"},
        {"GSV 模型", prefs.models.gsv_ready ? "就绪" : "待配置"}
    }}, &prefs.log.log_lines, &output_tools[0]};
}

using Mk::ui::operator""_id;

using namespace Mk::wg2;

namespace {

// ============================ 按钮样式（与工作台页保持一致） ============================

// 分段式开关（预设 / 主题 / 引擎）：选中用强调色软底

constexpr const char* kBusinesses[] = {"声音克隆", "语音合成", "变声", "识别与切片", "音频增强"};
constexpr const char* kDevice[] = {"CPU", "CUDA", "自动", "DirectML"};
constexpr const char* kTrainDevice[] = {"CPU", "CUDA", "多卡 CUDA"};
constexpr const char* kAsrDevice[] = {"CPU", "GPU 优先"};

// —— 模型卡文案 ——

std::string package_text(const ModelStatus& st) {
	if (st.package.empty()) return "（未找到 dit_lt*_pkg 模型包）";
	std::string text = st.package;
	if (st.lt > 0 || st.tl > 0) text += " · LT=" + std::to_string(st.lt) + " TL=" + std::to_string(st.tl);
	return text;
}

std::string format_size_compact(std::uint64_t bytes) {
	char buf[48];
	constexpr std::uint64_t kKb = 1024ull;
	constexpr std::uint64_t kMb = kKb * 1024ull;
	constexpr std::uint64_t kGb = kMb * 1024ull;
	if (bytes >= kGb) std::snprintf(buf, sizeof(buf), "%.1f GB", static_cast<double>(bytes) / static_cast<double>(kGb));
	else if (bytes >= kMb) std::snprintf(buf, sizeof(buf), "%.0f MB", static_cast<double>(bytes) / static_cast<double>(kMb));
	else if (bytes >= kKb) std::snprintf(buf, sizeof(buf), "%.0f KB", static_cast<double>(bytes) / static_cast<double>(kKb));
	else std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
	return buf;
}

std::string file_status_text(const ModelFileInfo& info) {
	if (info.present) return info.bytes > 0 ? "已就绪 · " + format_size_compact(info.bytes) : "已就绪";
	return info.required ? "缺失" : "缺失（可选）";
}

Vec4 file_status_color(const ModelFileInfo& info, const Palette& p) {
	if (info.present) return p.success;
	return info.required ? p.danger : p.text_dim;
}

// ============================ 模型加载卡：区块状态 ============================

std::string model_path_text(const std::string& current, const std::string& auto_value) {
	if (!current.empty()) return current + (current == auto_value ? "  （自动）" : "");
	if (!auto_value.empty()) return auto_value + "  （自动，未写入设置）";
	return "（未找到，请手动指定）";
}

} // namespace

// ============================ 构造：静态绑定（文案 / 回调 / 指针） ============================


void SettingsPage::connect(LongCat& studio, const GsvState& gsv) {
    studio_ = &studio;
    gsv_ = &gsv;
	// 数值镜像初始化（cfg 是 double，控件要 float/int）
	scale_percent = prefs.cfg.font_scale * 100.0f;
	min_conf = static_cast<float>(prefs.cfg.min_confidence * 100.0);
	vad_pad = static_cast<float>(prefs.cfg.vad_padding);
	vad_gap = static_cast<float>(prefs.cfg.vad_min_gap);
	vad_min = static_cast<float>(prefs.cfg.vad_min_speech);

	root.marginX = 0.0f;
	root.marginY = 0.0f;

	auto& tabs = root["setTabs"_id];
	tabs.idname = "vocSettingsTabs";
	tabs["tabGeneral"_id].title = "常规";
	tabs["tabModel"_id].title = "模型与设备";
	auto& save = tabs["save"_id];
	save.title = "保存设置";
	save.flags = tabitemflags::Trailing;
	save.onClick = [this] {
		prefs.save_settings(true);
	};
	tabs["tabSlice"_id].title = "声音切片";
	tabs["tabLook"_id].title = "外观";
	tabs["tabAbout"_id].title = "关于";

	// ---------------------------- 常规：路径 ----------------------------
	{
		auto& card = tabs["tabGeneral"_id]["tabGeneralWrap"_id]["generalScroll"_id]["tabGeneralCol"_id]["pathsCard"_id];
		auto& col = card["pathsCol"_id];

		auto& head = col["pathsHead"_id];
		head.title = "路径";
		head.subtitle = "工作区、音色库与输出位置";

		auto& rowRoot = col["rowRoot"_id];
		rowRoot.label = "工作区";
		rowRoot.compact = true;
		rowRoot.valueFn = [this] { return prefs.cfg.root.empty() ? std::string("（未设置）") : prefs.cfg.root; };
		rowRoot.onOpen = [this] { open_path(prefs.log, prefs.feedback, prefs.cfg.root); };
		rowRoot.onBrowse = [this] {
			dialogs.pick_folder([this](const std::string& path) {
				if (path.empty()) return;
				prefs.cfg.root = path;
				prefs.dirty_settings = true;
				prefs.feedback.toast("工作区已更新");
			}, "选择工作区根目录");
		};

		auto& rowVoices = col["rowVoices"_id];
		rowVoices.label = "音色库";
		rowVoices.compact = true;
		rowVoices.valueFn = [this] {
			return prefs.cfg.voices_dir.empty() ? std::string("（未设置）") : prefs.cfg.voices_dir;
		};
		rowVoices.onOpen = [this] { open_path(prefs.log, prefs.feedback, prefs.cfg.voices_dir); };
		rowVoices.onBrowse = [this] {
			dialogs.pick_folder([this](const std::string& path) {
				if (path.empty()) return;
				prefs.cfg.voices_dir = path;
				prefs.dirty_settings = true;
				prefs.feedback.toast("音色库已更新");
				voices.rescan_library();
			}, "选择音色库目录");
		};

		auto& rowOut = col["rowOut"_id];
		rowOut.label = "生成结果目录";
		rowOut.compact = true;
		rowOut.valueFn = [this] {
			return prefs.cfg.output_dir.empty() ? std::string("（未设置）") : prefs.cfg.output_dir;
		};
		rowOut.onOpen = [this] { open_path(prefs.log, prefs.feedback, prefs.cfg.output_dir); };
		rowOut.onBrowse = [this] {
			dialogs.pick_folder([this](const std::string& path) {
				if (path.empty()) return;
				prefs.cfg.output_dir = path;
				prefs.dirty_settings = true;
				prefs.feedback.toast("生成结果目录已更新");
				history.rescan_results();
			}, "选择生成结果目录");
		};

		auto& rowCfg = col["rowCfg"_id];
		rowCfg.label = "设置文件";
		rowCfg.compact = true;
		rowCfg.valueFn = [this] { return prefs.cfg.settings_path(); };
		rowCfg.onOpen = [this] { open_path(prefs.log, prefs.feedback, prefs.cfg.settings_path()); };
		rowCfg.showBrowse = false;

		setStretch(col["pathsFill"_id], 1.0f);
		setStretch(col["pathsActions"_id]["actionsGrow"_id], 1.0f);

		auto& rescan = col["pathsActions"_id]["rescan"_id];
		rescan.onClick([this] {
			voices.rescan_library();
			history.rescan_results();
			prefs.feedback.toast("音色库与生成记录已重新扫描");
		});

		auto& tip = col["pathsTip"_id];
		tip.textColor = mk::ColorSlot::TextDisabled;
	}

	// 模型与设备：大窗口显示左侧业务列表，窄窗口改用下拉框。
	{
		auto& tab = tabs["tabModel"_id]["tabModelWrap"_id];
		auto& picker = tab["businessPicker"_id];
		picker.current = &business;
		picker.items = kBusinesses;
		picker.count = BusinessCount;
		auto& body = tab["modelBody"_id];
		auto& nav = body["businessNav"_id];
		auto& scroll = body["modelScroll"_id];
		setStretch(scroll, 1.0f);
		setStretch(nav["navFill"_id], 1.0f);
		const auto bind_business = [this](auto& btn, Business group) {
			btn.label = kBusinesses[group];
			btn.onClick([this, group] { business = group; });
		};
		bind_business(nav["clone"_id], Clone);
		bind_business(nav["synthesis"_id], Synthesis);
		bind_business(nav["conversion"_id], Conversion);
		bind_business(nav["recognition"_id], Recognition);
		bind_business(nav["enhancement"_id], Enhancement);
		auto& col = scroll["tabModelCol"_id]["modelLoadCard"_id]["modelLoadCol"_id];
		auto& title = col["modelTitle"_id];
		setStretch(title["heading"_id], 1.f);
		setVisible(title["titleGrow"_id], false);
		auto& restore = title["restore"_id];
		restore.onClick([this] {
			auto& c = prefs.cfg;
            const auto& automatic = prefs.models.automatic;
            if (automatic.root.empty() || automatic.gsv_version != c.gsv_version) return;
			switch (business) {
			case Clone:
				if (studio_->editing_locked()) return;
				if (const auto dir = automatic.models_dir; dir != c.models_dir) {
					c.models_dir = dir;
					studio_->invalidate_engine("模型目录已恢复自动");
				}
				break;
			case Synthesis:
				c.gsv_models = automatic.gsv_models;
				c.gsv_frontend = automatic.gsv_frontend;
				c.gsv_training_base = automatic.gsv_training_base;
				break;
			case Conversion:
				c.rvc_root = automatic.rvc_root;
				c.rvc_model = automatic.rvc_model;
				c.rvc_index = automatic.rvc_index;
				break;
			case Recognition:
				c.whisper_model = automatic.whisper_model;
				c.vad_model = automatic.vad_model;
				c.ctc_model = automatic.ctc_model;
				c.ctc_vocab = automatic.ctc_vocab;
				break;
			case Enhancement: c.gsv_uvr = automatic.gsv_uvr; break;
			default: return;
			}
			prefs.dirty_settings = true;
			prefs.feedback.toast(std::string(kBusinesses[business]) + "的模型路径已恢复自动查找");
		});
		auto& summary = col["summary"_id];
		setStretch(summary["statusGrow"_id], 1.f);
		summary["details"_id].onClick([this] { expanded[business] = !expanded[business]; });
		col["modelsBar"_id].fractionFn = [this] { return studio_->engine.progress; };
		auto& actions = col["modelsActions"_id];
		setStretch(actions["actionGrow"_id], 1.f);
		auto& rescan = actions["modelRescan"_id];
		rescan.onClick([this] { prefs.refresh_models(); prefs.feedback.toast("正在扫描模型目录"); });
		actions["modelLoad"_id].onClick([this] {
			if (!studio_->can_load()) return;
			if (studio_->engine.ready()) studio_->reload_engine();
			else studio_->load_engine();
		});
		auto& unload = actions["modelUnload"_id];
		unload.onClick([this] { studio_->unload_engine(); });

		const auto bind_folder = [this](auto& row, const char* label, std::string AppConfig::*field,
			const char* toast_text, bool reload_engine) {
			row.label = label;
			row.compact = true;
			row.valueFn = [this, field] { return model_path_text(prefs.cfg.*field, prefs.models.automatic.*field); };
			row.onOpen = [this, field] { open_path(prefs.log, prefs.feedback, prefs.cfg.*field); };
			row.onBrowse = [this, field, toast_text, reload_engine, label] {
				dialogs.pick_folder([this, field, toast_text, reload_engine](const std::string& path) {
					if (path.empty()) return;
					if (reload_engine && studio_->editing_locked()) {
						prefs.feedback.toast("请等当前任务结束后再修改模型目录");
						return;
					}
					if (prefs.cfg.*field == path) return;
					prefs.cfg.*field = path;
					prefs.dirty_settings = true;
					if (reload_engine) studio_->invalidate_engine("模型路径已修改");
					prefs.feedback.toast(std::string(toast_text) + "；记得保存设置");
				}, label);
			};
		};
		bind_folder(col["mlRowLongcat"_id], "模型目录（longcat_3.5b）", &AppConfig::models_dir,
			"龙猫模型目录已更新", true);
		bind_folder(col["mlRowGsvModels"_id], "模型目录（v5turbo / v5dev）", &AppConfig::gsv_models,
			"GSV 模型目录已更新", false);
		bind_folder(col["mlRowGsvFrontend"_id], "文本前端目录（frontend）", &AppConfig::gsv_frontend,
			"GSV 文本前端目录已更新", false);
		bind_folder(col["mlRowGsvUvr"_id], "分离模型目录（uvr）", &AppConfig::gsv_uvr,
			"GSV 分离模型目录已更新", false);
		bind_folder(col["mlRowGsvTrainingBase"_id], "微调底模目录（training_base）", &AppConfig::gsv_training_base,
			"GSV 微调底模目录已更新", false);
		bind_folder(col["mlRowRvcRoot"_id], "RVC 包根目录（assets）", &AppConfig::rvc_root,
			"RVC 包根目录已更新", false);

		const auto bind_file = [this](auto& row, const char* label, std::string AppConfig::*field,
			const char* filter, const char* toast_text) {
			row.label = label;
			row.compact = true;
			row.valueFn = [this, field] { return model_path_text(prefs.cfg.*field, prefs.models.automatic.*field); };
			row.onOpen = [this, field] { open_path(prefs.log, prefs.feedback, prefs.cfg.*field); };
			row.onBrowse = [this, field, filter, toast_text, label] {
				dialogs.pick_file([this, field, toast_text](const std::string& path) {
					if (path.empty()) return;
					prefs.cfg.*field = path;
					prefs.dirty_settings = true;
					prefs.feedback.toast(std::string(toast_text) + "；记得保存设置");
				}, label, {{"模型文件", filter}, {"所有文件", "*.*"}});
			};
		};
		bind_file(col["mlRowRvcModel"_id], "默认推理权重（.pth）", &AppConfig::rvc_model,
			"*.pth", "RVC 推理权重已更新");
		bind_file(col["mlRowRvcIndex"_id], "检索索引（.index，可选）", &AppConfig::rvc_index,
			"*.index", "RVC 索引已更新");

		auto& denoise = col["denoise"_id];
		denoise.label = "FRCRN 降噪权重（自动）";
		denoise.valueFn = [this] { return prefs.models.denoise.empty() ? std::string("未找到") : prefs.models.denoise; };
		denoise.showBrowse = false;
		denoise.onOpen = [this] { open_path(prefs.log, prefs.feedback, prefs.models.denoise); };
		auto& whisper = col["sliceWhisper"_id];
		whisper.label = "语音识别模型（ggml-*.bin）";
		whisper.compact = true;
		whisper.valueFn = [this] {
			return prefs.cfg.whisper_model.empty() ? std::string("（未设置：用启发式切分）") : prefs.cfg.whisper_model;
		};
		whisper.onOpen = [this] { open_path(prefs.log, prefs.feedback, prefs.cfg.whisper_model); };
		whisper.onBrowse = [this] {
			dialogs.pick_file([this](const std::string& path) {
				if (path.empty()) return;
				prefs.cfg.whisper_model = path;
				prefs.dirty_settings = true;
				prefs.feedback.toast("语音识别模型已更新");
			}, "选择 whisper 模型", {{"whisper 模型", "*.bin"}, {"所有文件", "*.*"}});
		};

		auto& vad = col["sliceVad"_id];
		vad.label = "人声检测模型（silero_vad.jit）";
		vad.compact = true;
		vad.valueFn = [this] {
			return prefs.cfg.vad_model.empty() ? std::string("（未设置：用能量法）") : prefs.cfg.vad_model;
		};
		vad.onOpen = [this] { open_path(prefs.log, prefs.feedback, prefs.cfg.vad_model); };
		vad.onBrowse = [this] {
			dialogs.pick_file([this](const std::string& path) {
				if (path.empty()) return;
				prefs.cfg.vad_model = path;
				prefs.dirty_settings = true;
				prefs.feedback.toast("人声检测模型已更新");
			}, "选择 Silero VAD 模型", {{"Silero VAD 模型", "*.jit"}, {"所有文件", "*.*"}});
		};

		auto& ctc = col["sliceCtc"_id];
		ctc.label = "边界精修模型（wav2vec2 *.pt）";
		ctc.compact = true;
		ctc.valueFn = [this] {
			return prefs.cfg.ctc_model.empty() ? std::string("（未设置：不精修切点）") : prefs.cfg.ctc_model;
		};
		ctc.onOpen = [this] { open_path(prefs.log, prefs.feedback, prefs.cfg.ctc_model); };
		ctc.onBrowse = [this] {
			dialogs.pick_file([this](const std::string& path) {
				if (path.empty()) return;
				prefs.cfg.ctc_model = path;
				prefs.dirty_settings = true;
				prefs.cfg.ctc_vocab = path_join(path_parent(path), "vocab.json");
				prefs.feedback.toast(path_exists(prefs.cfg.ctc_vocab) ? "边界精修模型已更新" : "已选模型，但同目录没有 vocab.json");
			}, "选择 CTC 对齐模型", {{"TorchScript 模型", "*.pt"}, {"所有文件", "*.*"}});
		};

	}

	// ---------------------------- 声音切片 ----------------------------
	{
		auto& card = tabs["tabSlice"_id]["tabSliceWrap"_id]["sliceScroll"_id]["tabSliceCol"_id]["sliceCard"_id];
		auto& col = card["sliceCol"_id];

		auto& head = col["sliceHead"_id];
		head.title = "声音切片";
		head.subtitle = "把长录音切成一句一句的音色包";

		col["sliceIntro"_id].text =
			"「批量音色包」会按台词切分录音。可直接选择预设，也可在这里调整分段参数。";
		col["sliceIntro"_id].textColor = mk::ColorSlot::TextDisabled;

		auto& presetRow = col["slicePresetRow"_id];
		presetRow["slicePresetLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		setStretch(presetRow["slicePresetGrow"_id], 1.0f);
		auto apply = [this](const char* preset) {
			AppConfig::apply_slice_preset(prefs.cfg, preset);
			prefs.dirty_settings = true;
			prefs.feedback.toast(std::string("切片预设：") + AppConfig::slice_preset_label(prefs.cfg.slice_preset));
		};
		presetRow["sliceQuick"_id].onClick([apply] { apply("quick"); });
		presetRow["sliceStd"_id].onClick([apply] { apply("standard"); });
		presetRow["sliceHigh"_id].onClick([apply] { apply("high"); });
		col["slicePresetHint"_id].text =
			"快速 = 不找回漏句；标准 = 推荐；高质量 = 门槛更严、只保留高置信片段。";
		col["slicePresetHint"_id].textColor = mk::ColorSlot::TextDisabled;

		auto& manage = col["sliceModels"_id];
		manage.onClick([this] {
			business = Recognition;
			root["setTabs"_id].select(1);
		});

		auto& confHead = col["confHead"_id];
		confHead["confLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		setStretch(confHead["confGrow"_id], 1.0f);
		auto& conf = col["sliceConf"_id];
		conf.name = "";
		conf.hideValue = true;
		conf.value = &min_conf;
		conf.mn = 0.0f;
		conf.mx = 100.0f;
		conf.format = "%.0f%%";
		conf.onChange = [this](float v) {
			min_conf = v;
			prefs.cfg.min_confidence = static_cast<double>(v) / 100.0;
			prefs.cfg.slice_preset = "custom";
			prefs.dirty_settings = true;
		};
		col["confHint"_id].text =
			"低于门槛的片段进「待复核」、不会直接入库；调低会多收但可能夹带杂音（推荐 30%）。";
		col["confHint"_id].textColor = mk::ColorSlot::TextDisabled;

		auto& toggles = col["sliceToggles"_id];
		setStretch(toggles["sliceToggleGrow"_id], 1.0f);
		auto& segAsr = toggles["segAsr"_id];
		segAsr.name = "逐段识别台词";
		segAsr.checked = &prefs.cfg.segment_asr;
		segAsr.onChange = [this](bool v) {
			prefs.cfg.segment_asr = v;
			prefs.cfg.slice_preset = "custom";
			prefs.dirty_settings = true;
			prefs.feedback.toast(v ? "文本证据：逐段识别（更准、稍慢）" : "文本证据：整段切片（更快、较差）");
		};
		auto& recover = toggles["recover"_id];
		recover.name = "自动找回漏句";
		recover.checked = &prefs.cfg.recover_missed;
		recover.onChange = [this](bool v) {
			prefs.cfg.recover_missed = v;
			prefs.cfg.slice_preset = "custom";
			prefs.dirty_settings = true;
			prefs.feedback.toast(v ? "已开启：把漏掉的台词找回来" : "已关闭：不找回漏句");
		};
		auto& strict = toggles["strict"_id];
		strict.name = "只保留高置信片段";
		strict.checked = &prefs.cfg.strict_quality;
		strict.onChange = [this](bool v) {
			prefs.cfg.strict_quality = v;
			prefs.cfg.slice_preset = "custom";
			prefs.dirty_settings = true;
			prefs.feedback.toast(v ? "开启：只收高置信片段（数量会减少）" : "关闭：待复核片段也保留");
		};
		col["toggleHint"_id].text =
			"逐段识别更准但更慢；找回漏句能补回漏掉的台词；严格模式只收最可靠的片段。";
		col["toggleHint"_id].textColor = mk::ColorSlot::TextDisabled;

		auto& adv = col["sliceAdvanced"_id];
		adv.title = "高级参数（一般不用改）";
		auto& advCol = adv["sliceAdvancedCol"_id];

		// 语音段预设：只改下面「留白 / 合并 / 最短」三个数（顶部切片预设管的是另一组参数）
		auto& vadPresetRow = advCol["vadPresetRow"_id];
		vadPresetRow["vadPresetLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		setStretch(vadPresetRow["vadPresetGrow"_id], 1.0f);
		auto apply_vad = [this](const char* preset) {
			AppConfig::apply_vad_preset(prefs.cfg, preset);
			prefs.dirty_settings = true;
			prefs.feedback.toast(std::string("语音段预设：") + AppConfig::vad_preset_label(prefs.cfg.vad_preset));
		};
		vadPresetRow["vadPresetLoose"_id].onClick([apply_vad] { apply_vad("loose"); });
		vadPresetRow["vadPresetStd"_id].onClick([apply_vad] { apply_vad("standard"); });
		vadPresetRow["vadPresetStrict"_id].onClick([apply_vad] { apply_vad("strict"); });
		advCol["vadPresetHint"_id].textColor = mk::ColorSlot::TextDisabled;

		advCol["vadLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		auto& vadRow = advCol["vadRow"_id];
		auto& pad = vadRow["vadPad"_id];
		pad.value = &vad_pad;
		pad.speed = 0.005f;
		pad.mn = 0.0f;
		pad.mx = 0.20f;
		pad.format = "留白 %.2f";
		pad.onChange = [this](float v) {
			vad_pad = v;
			prefs.cfg.vad_padding = v;
			prefs.cfg.vad_preset = "custom";
			prefs.dirty_settings = true;
		};
		auto& gap = vadRow["vadGap"_id];
		gap.value = &vad_gap;
		gap.speed = 0.005f;
		gap.mn = 0.0f;
		gap.mx = 1.0f;
		gap.format = "合并 %.2f";
		gap.onChange = [this](float v) {
			vad_gap = v;
			prefs.cfg.vad_min_gap = v;
			prefs.cfg.vad_preset = "custom";
			prefs.dirty_settings = true;
		};
		auto& minSpeech = vadRow["vadMin"_id];
		minSpeech.value = &vad_min;
		minSpeech.speed = 0.005f;
		minSpeech.mn = 0.05f;
		minSpeech.mx = 1.0f;
		minSpeech.format = "最短 %.2f";
		minSpeech.onChange = [this](float v) {
			vad_min = v;
			prefs.cfg.vad_min_speech = v;
			prefs.cfg.vad_preset = "custom";
			prefs.dirty_settings = true;
		};
		advCol["vadHint"_id].text =
			"留白：每句两端多留一点气声；合并：短于此的停顿算同一句；最短：太短的片段丢弃。";
		advCol["vadHint"_id].textColor = mk::ColorSlot::TextDisabled;

		advCol["engineLabel"_id].textColor = mk::ColorSlot::TextDisabled;
		auto& engineRow = advCol["engineRow"_id];
		setStretch(engineRow["engineGrow"_id], 1.0f);
		auto& engineStd = engineRow["engineStd"_id];
		engineStd.onClick([this] {
			prefs.cfg.aligner = "v5";
			prefs.dirty_settings = true;
			prefs.feedback.toast("切片引擎：标准");
		});
		auto& engineCompat = engineRow["engineCompat"_id];
		engineCompat.onClick([this] {
			prefs.cfg.aligner = "v4";
			prefs.dirty_settings = true;
			prefs.feedback.toast("切片引擎：兼容旧版");
		});
		advCol["engineHint"_id].textColor = mk::ColorSlot::TextDisabled;

		setStretch(col["sliceFill"_id], 1.0f);
	}

	// ---------------------------- 外观 ----------------------------
	{
		auto& card = tabs["tabLook"_id]["tabLookWrap"_id]["lookScroll"_id]["tabLookCol"_id]["lookCard"_id];
		auto& col = card["lookCol"_id];

		auto& head = col["lookHead"_id];
		head.title = "外观";
		head.subtitle = "主题与界面缩放";

		col["themeLabel"_id].textColor = mk::ColorSlot::TextDisabled;

		auto& themeRow = col["themeRow"_id];
		setStretch(themeRow["themeGrow"_id], 1.0f);
		auto& dark = themeRow["themeDark"_id];
		dark.onClick([this] {
			if (!prefs.cfg.light_theme) return;
            prefs.cfg.light_theme = false;
            prefs.dirty_settings = true;
			prefs.feedback.toast("已切换到暗夜主题");
		});
		auto& light = themeRow["themeLight"_id];
		light.onClick([this] {
			if (prefs.cfg.light_theme) return;
            prefs.cfg.light_theme = true;
            prefs.dirty_settings = true;
			prefs.feedback.toast("已切换到晨光主题");
		});

		col["scaleInfo"_id].key = "界面缩放";
		auto& slider = col["scale"_id];
		slider.value = &scale_percent;
		slider.mn = 85.0f;
		slider.mx = 130.0f;
		slider.format = "%.0f%%";
		slider.hideValue = true;
		slider.onChange = [this](float percent) {
			scale_percent = percent;
			prefs.cfg.font_scale = percent / 100.0f;
            prefs.dirty_settings = true;
		};
		col["scaleHint"_id].textColor = mk::ColorSlot::TextDisabled;
		setStretch(col["lookFill"_id], 1.0f);
	}

	// ---------------------------- 关于 ----------------------------
	{
		auto& card = tabs["tabAbout"_id]["tabAboutWrap"_id]["aboutScroll"_id]["tabAboutCol"_id]["aboutCard"_id];
		auto& col = card["aboutCol"_id];

		auto& head = col["aboutHead"_id];
		head.title = "关于";
		head.subtitle = "声匠 · 音色克隆工作台";

		col["abVer"_id].key = "版本";
		col["abVer"_id].value = "v1.0.0";
		col["abUi"_id].key = "界面框架";
		col["abUi"_id].value = "mkui / ImGui · C++23";
		col["abEngine"_id].key = "推理引擎";
		col["abEngine"_id].value = "LibTorch · AVX512 CPU";
		col["abModel"_id].key = "模型";
		col["abModel"_id].value = "LongCat-AudioDiT-3.5B";
		col["abSpec"_id].key = "输出规格";
		col["abSpec"_id].value = "24 kHz · 16 bit · 单声道";
		// 路径较长时使用与设置页其它目录相同的行控件：标签不被挤掉，路径省略显示并可直接打开。
		auto& cfgRow = col["abCfg"_id];
		cfgRow.label = "设置文件";
		cfgRow.compact = true;
		cfgRow.valueFn = [this] { return prefs.cfg.settings_path(); };
		cfgRow.onOpen = [this] { open_path(prefs.log, prefs.feedback, prefs.cfg.settings_path()); };
		cfgRow.showBrowse = false;
		setStretch(col["aboutFill"_id], 1.0f);

		setStretch(col["aboutBtns1"_id]["aboutGrow1"_id], 1.0f);
		setStretch(col["aboutBtns2"_id]["aboutGrow2"_id], 1.0f);

		auto& docs = col["aboutBtns1"_id]["docs"_id];
		docs.onClick([this] { open_path(prefs.log, prefs.feedback, path_join(prefs.cfg.root, "docs")); });
		auto& rootDir = col["aboutBtns1"_id]["rootDir"_id];
		rootDir.onClick([this] { open_path(prefs.log, prefs.feedback, prefs.cfg.root); });

		auto& reset = col["aboutBtns2"_id]["reset"_id];
		reset.onClick([this] {
			const auto& d = prefs.models.automatic;
            if (d.root.empty() || d.gsv_version != prefs.cfg.gsv_version) {
                prefs.feedback.toast("正在查找默认路径，请稍后重试");
                return;
            }
            if (studio_->editing_locked() || studio_->engine.loading() || gsv_->active()) {
                prefs.feedback.toast("请等待当前任务结束后再恢复默认设置");
                return;
            }
            const bool changed = prefs.cfg.models_dir != d.models_dir;
			prefs.cfg.root = d.root;
			prefs.cfg.models_dir = d.models_dir;
			prefs.cfg.voices_dir = d.voices_dir;
			prefs.cfg.output_dir = d.output_dir;
			prefs.cfg.gsv_models = d.gsv_models;
			prefs.cfg.gsv_frontend = d.gsv_frontend;
			prefs.cfg.gsv_uvr = d.gsv_uvr;
			prefs.cfg.gsv_training_base = d.gsv_training_base;
			prefs.cfg.rvc_root = d.rvc_root;
			prefs.cfg.rvc_model = d.rvc_model;
			prefs.cfg.rvc_index = d.rvc_index;
			prefs.cfg.whisper_model = d.whisper_model;
			prefs.cfg.vad_model = d.vad_model;
			prefs.cfg.ctc_model = d.ctc_model;
			prefs.cfg.ctc_vocab = d.ctc_vocab;
			AppConfig::apply_slice_preset(prefs.cfg, "standard");
			AppConfig::apply_gen_preset(prefs.cfg, "standard");
            prefs.dirty_settings = true;
            if (changed) studio_->invalidate_engine("已恢复默认模型路径");
			voices.rescan_library();
			history.rescan_results();
			prefs.feedback.toast("已恢复默认路径与参数");
		});
		auto& quit = col["aboutBtns2"_id]["quit"_id];
		quit.onClick([this] { onQuit(); });
	}

}

// ============================ 绘制（逐帧同步 + 布局） ============================

void SettingsPage::draw(const Rect& r) {
	const float fs = metrics::fontSize();
	const Palette& p = pal();

	root.spacing = fs * 0.55f;

	auto& tabs = root["setTabs"_id];
	// 页签条几何随字号缩放
	tabs.padding = Mk::wg2::Vec2{fs * (r.w < 36.f * fs ? 0.38f : 0.90f), fs * 0.36f};
	tabs.spacing = fs * 0.55f;

	// 页签内容包 ScrollArea：高度 = 页面高 - 页签条 - 间距（内容超出时页内滚动，不再被裁）
	{
		const float barH = fs + fs * 0.36f * 2.0f;   // 与 tabs.padding.y 一致
		const float gap = fs * 0.55f;
		const float scrollH = std::max(140.0f, r.h - barH - gap - 2.0f);
		const auto setup_scroll = [&](auto& s, float extra = 0.0f) {
			s.height = scrollH - extra;
			s.border = false;
			s.padding = Mk::wg2::Vec2{fs * 0.15f, fs * 0.15f};
			s.spacing = fs * 0.55f;
		};
		setup_scroll(tabs["tabGeneral"_id]["tabGeneralWrap"_id]["generalScroll"_id]);
		auto& tab = tabs["tabModel"_id]["tabModelWrap"_id];
		auto& body = tab["modelBody"_id];
		auto& scroll = body["modelScroll"_id];
		const bool compact = r.w < fs * 51.f;
		setup_scroll(scroll, compact ? fs * 2.7f : 0.0f);
		tab.spacing = fs * .55f;
		body.spacing = fs * .8f;
		setVisible(tab["businessPicker"_id], compact);
		auto& nav = body["businessNav"_id];
		setVisible(nav, !compact);
		nav.spacing = fs * .4f;
		setSizeOverrides(nav, {.fixedWEm = 9.5f});
		const auto item = [&](auto& btn, int group) {
			apply_button_style(btn, style_toggle(p, fs, business == group), fs);
			setFixedSize(btn, fs * 9.3f, fs * 2.6f);
		};
		item(nav["clone"_id], Clone);
		item(nav["synthesis"_id], Synthesis);
		item(nav["conversion"_id], Conversion);
		item(nav["recognition"_id], Recognition);
		item(nav["enhancement"_id], Enhancement);
		setup_scroll(tabs["tabSlice"_id]["tabSliceWrap"_id]["sliceScroll"_id]);
		setup_scroll(tabs["tabLook"_id]["tabLookWrap"_id]["lookScroll"_id]);
		setup_scroll(tabs["tabAbout"_id]["tabAboutWrap"_id]["aboutScroll"_id]);
	}

	auto& pathsCard = tabs["tabGeneral"_id]["tabGeneralWrap"_id]["generalScroll"_id]["tabGeneralCol"_id]["pathsCard"_id];
	auto& modelLoadCard = tabs["tabModel"_id]["tabModelWrap"_id]["modelBody"_id]["modelScroll"_id]["tabModelCol"_id]["modelLoadCard"_id];
	auto& sliceCard = tabs["tabSlice"_id]["tabSliceWrap"_id]["sliceScroll"_id]["tabSliceCol"_id]["sliceCard"_id];
	auto& lookCard = tabs["tabLook"_id]["tabLookWrap"_id]["lookScroll"_id]["tabLookCol"_id]["lookCard"_id];
	auto& aboutCard = tabs["tabAbout"_id]["tabAboutWrap"_id]["aboutScroll"_id]["tabAboutCol"_id]["aboutCard"_id];
	style_card(pathsCard, fs);
	style_card(modelLoadCard, fs);
	style_card(sliceCard, fs);
	style_card(lookCard, fs);
	style_card(aboutCard, fs);

	pathsCard["pathsCol"_id].spacing = fs * 0.5f;
	modelLoadCard["modelLoadCol"_id].spacing = fs * 0.4f;
	sliceCard["sliceCol"_id].spacing = fs * 0.4f;
	lookCard["lookCol"_id].spacing = fs * 0.5f;
	aboutCard["aboutCol"_id].spacing = fs * 0.5f;

	const int group = business;
	auto& col = modelLoadCard["modelLoadCol"_id];
	const auto& catalog = prefs.models;
	const auto& model = catalog.longcat;
	const auto& cfg = prefs.cfg;
	const bool clone = group == Clone, gsv = group == Synthesis, rvc = group == Conversion;
	const bool asr = group == Recognition, enhance = group == Enhancement;
	const bool busy = studio_->editing_locked() || studio_->engine.loading();
	const bool can_edit = clone ? !busy : gsv ? !gsv_->active() : true;
	auto& title = col["modelTitle"_id];
	auto& head = title["heading"_id];
	constexpr const char* titles[] = {"龙猫 LongCat 3.5B", "GPT-SoVITS", "RVC 变声", "识别与切片", "音频增强"};
	constexpr const char* subtitles[] = {"声音克隆 · 文本编码、VAE 与 DiT", "语音合成 · 文本前端跟随合成配置", "文件变声与实时变声共用设备",
		"切片工作台 · 语音识别、人声检测与边界精修", "切片预处理 · 分离与降噪分别选择设备"};
	head.title = titles[group];
	head.subtitle = subtitles[group];
	setEnabled(title["restore"_id], can_edit && !prefs.models.automatic.root.empty());
	auto path = [&](auto& row, bool show) {
		setVisible(row, show);
		row.compact = r.w >= fs * 55.f;
		setEnabled(row["content"_id]["browse"_id], can_edit);
	};
	path(col["mlRowLongcat"_id], clone);
	path(col["mlRowGsvModels"_id], gsv);
	path(col["mlRowGsvFrontend"_id], gsv);
	path(col["mlRowGsvTrainingBase"_id], gsv);
	path(col["mlRowRvcRoot"_id], rvc);
	path(col["mlRowRvcModel"_id], rvc);
	path(col["mlRowRvcIndex"_id], rvc);
	path(col["sliceWhisper"_id], asr);
	path(col["sliceVad"_id], asr);
	path(col["sliceCtc"_id], asr);
	path(col["mlRowGsvUvr"_id], enhance);
	path(col["denoise"_id], enhance);
	setEnabled(col["denoise"_id]["content"_id]["open"_id], !catalog.denoise.empty());

	auto& fixed = col["fixedDevice"_id];
	setVisible(fixed, clone);
	fixed.key = "推理设备";
	fixed.value = "CPU（固定）";
	const auto device = [&](auto& row, const char* text, int& value, const char* const* items, int count) {
		row["deviceLabel"_id].text = text;
		setStretch(row["deviceFill"_id], 1.f);
		auto& combo = row["deviceChoice"_id];
		setSizeOverrides(combo, {.fixedWEm = 10.f});
		combo.current = &value;
		combo.items = items;
		combo.count = count;
		setEnabled(combo, can_edit);
	};
	auto& main = col["deviceMain"_id];
	auto& extra = col["deviceExtra"_id];
	setVisible(main, !clone);
	setVisible(extra, rvc || enhance);
	primary_device = gsv ? cfg.gsv_device : rvc ? cfg.rvc_device : asr ? int(cfg.asr_gpu) : cfg.uvr_device;
	secondary_device = rvc ? cfg.rvc_train_device : cfg.denoise_device;
	const int before = primary_device, extra_before = secondary_device;
	if (gsv) device(main, "合成设备", primary_device, kDevice, 2);
	if (rvc) {
		device(main, "变声设备", primary_device, kDevice, 4);
		device(extra, "训练设备", secondary_device, kTrainDevice, 3);
	}
	if (asr) device(main, "Whisper 设备", primary_device, kAsrDevice, 2);
	if (enhance) {
		device(main, "UVR5 人声分离", primary_device, kDevice, 3);
		device(extra, "FRCRN 降噪", secondary_device, kDevice, 3);
	}

	// 文件、总状态和加载条件共享后台扫描结果，不在绘制时读取磁盘。
	auto& files = col["files"_id];
	files.spacing = fs * .4f;
	const auto& blocks = clone ? model.files : gsv ? catalog.gsv_blocks : catalog.rvc_blocks;
	const auto state = [&](const std::string& value) {
		const auto it = catalog.path_state.find(value);
		return it == catalog.path_state.end() ? std::string("检查中…") : it->second;
	};
	bool missing = false;
	auto show_file = [&](auto& row, std::size_t i) {
		setVisible(row, false);
		if (asr || enhance) {
			const std::pair<const char*, const std::string*> entries[] = {
				{"Whisper", &cfg.whisper_model}, {"Silero VAD", &cfg.vad_model}, {"CTC", &cfg.ctc_model},
				{"CTC 词表", &cfg.ctc_vocab}, {"UVR5", &cfg.gsv_uvr}, {"FRCRN", &catalog.denoise}};
			if (i >= (asr ? 4u : 2u)) return;
			const auto& [label, value] = entries[i + (asr ? 0 : 4)];
			row.name = label;
			row.status = state(*value);
			const bool absent = row.status == "缺失" || row.status == "未设置";
			missing |= absent;
			row.statusColor = absent ? p.warning : p.text_muted;
		} else if (clone && i == 5) {
			row.name = "DiT 模型包";
			row.status = package_text(model);
			row.statusColor = model.package_ok ? p.success : p.danger;
			missing |= !model.package_ok;
		} else if (i < blocks.size()) {
			const auto& item = blocks[i];
			row.name = item.name;
			row.status = file_status_text(item);
			row.statusColor = file_status_color(item, p);
			missing |= !item.present && item.required;
		} else return;
		setVisible(row, true);
	};
	show_file(files["file0"_id], 0);
	show_file(files["file1"_id], 1);
	show_file(files["file2"_id], 2);
	show_file(files["file3"_id], 3);
	show_file(files["file4"_id], 4);
	show_file(files["file5"_id], 5);
	show_file(files["file6"_id], 6);
	show_file(files["file7"_id], 7);
	const bool scanning = catalog.path_state.empty();
	if (clone) missing = !model.ready;
	if (gsv) missing = !catalog.gsv_ready;
	if (!scanning) {
		if (missing && !had_issues[group]) expanded[group] = true;
		had_issues[group] = missing;
	}
	auto& summary = col["summary"_id];
	auto& status = summary["status"_id];
	status.text = scanning ? "正在检查模型…" : missing ? "部分模型文件需要检查" :
		clone ? "4 个必需文件及 DiT 包就绪" : gsv ? "合成模型文件齐全" :
		rvc ? "基础变声文件齐全" : "已找到模型路径";
	set_text_color(status, scanning ? p.text_dim : missing ? p.warning : p.success);
	auto& details = summary["details"_id];
	details.label = expanded[group] ? "收起明细" : "展开明细";
	apply_button_style(details, style_ghost(p, fs), fs);
	setVisible(files, !scanning && expanded[group]);
	auto& hint = col["hint"_id];
	set_text_color(hint, p.text_muted);
	if (clone) {
		const auto* voice = voices.voice();
		if (studio_->engine.loading()) hint.text = "正在加载 · " + studio_->engine.stage_text;
		else if (studio_->engine.failed()) hint.text = "加载失败 · " + studio_->engine.error;
		else if (!model.issues.empty()) hint.text = model.issues.front();
		else if (!voice || !voice->usable()) hint.text = "请在声音克隆页选择可用音色";
		else hint.text = std::string(studio_->engine_loaded_current() ? "已加载" : "未加载") + "  ·  当前音色  " + voice->name;
		if (studio_->engine.failed() || !model.issues.empty()) set_text_color(hint, p.danger);
	} else if (gsv) hint.text = "微调底模 · " + state(cfg.gsv_training_base) + "    文本前端 · " + state(cfg.gsv_frontend);
	else if (rvc) hint.text = cfg.rvc_device == 3 ? "DirectML 部分环节需要配套 ONNX 文件" :
		"检索索引（可选） · " + state(cfg.rvc_index);
	else if (asr) hint.text = "CTC 词表 vocab.json · " + state(cfg.ctc_vocab);
	else hint.text = "自动模式优先使用 GPU，失败时回退 CPU。";
	setVisible(col["modelsBar"_id], clone && studio_->engine.loading());
	auto& actions = col["modelsActions"_id];
	auto& load = actions["modelLoad"_id];
	auto& unload = actions["modelUnload"_id];
	setVisible(load, clone);
	setVisible(unload, clone);
	setEnabled(load, studio_->can_load());
	setEnabled(unload, studio_->can_unload());
	load.label = studio_->engine.ready() ? "重新加载" : "加载模型";
	apply_button_style(load, style_primary(p, fs), fs);
	apply_button_style(unload, style_secondary(p, fs), fs);
	apply_button_style(actions["modelRescan"_id], style_secondary(p, fs), fs);

	// —— 切片页：预设高亮 + 数值 + 高级区引擎高亮 ——
	{
		auto& sliceCol = sliceCard["sliceCol"_id];
		auto& presetRow = sliceCol["slicePresetRow"_id];
		const auto style_preset = [&](auto& btn, bool active) {
			apply_button_style(btn, style_toggle(p, fs, active), fs);
		};
		style_preset(presetRow["sliceQuick"_id], prefs.cfg.slice_preset == "quick");
		style_preset(presetRow["sliceStd"_id], prefs.cfg.slice_preset == "standard");
		style_preset(presetRow["sliceHigh"_id], prefs.cfg.slice_preset == "high");
		sliceCol["slicePresetHint"_id].text = std::string("当前：")
			+ (prefs.cfg.slice_preset == "custom" ? "自定义" : AppConfig::slice_preset_label(prefs.cfg.slice_preset));

		min_conf = static_cast<float>(prefs.cfg.min_confidence * 100.0);
		auto& confHead = sliceCol["confHead"_id];
		confHead["confValue"_id].text = std::to_string(static_cast<int>(min_conf + 0.5f)) + "%";
		set_text_color(confHead["confValue"_id], p.accent);

		vad_pad = static_cast<float>(prefs.cfg.vad_padding);
		vad_gap = static_cast<float>(prefs.cfg.vad_min_gap);
		vad_min = static_cast<float>(prefs.cfg.vad_min_speech);
		sliceCol["sliceToggles"_id].spacing = fs * 0.9f;
		auto& advCol = sliceCol["sliceAdvanced"_id]["sliceAdvancedCol"_id];
		advCol.spacing = fs * kFormGapEm;
		auto& vadPresetRow = advCol["vadPresetRow"_id];
		style_preset(vadPresetRow["vadPresetLoose"_id], prefs.cfg.vad_preset == "loose");
		style_preset(vadPresetRow["vadPresetStd"_id], prefs.cfg.vad_preset == "standard");
		style_preset(vadPresetRow["vadPresetStrict"_id], prefs.cfg.vad_preset == "strict");
		advCol["vadPresetHint"_id].text = std::string("当前：")
			+ (prefs.cfg.vad_preset == "custom" ? "自定义" : AppConfig::vad_preset_label(prefs.cfg.vad_preset))
			+ " · 松散 = 多收短句；标准 = 推荐；严格 = 只留长而干净的句子";
		auto& engineRow = advCol["engineRow"_id];
		apply_button_style(engineRow["engineStd"_id], style_toggle(p, fs, prefs.cfg.aligner != "v4"), fs);
		apply_button_style(engineRow["engineCompat"_id], style_toggle(p, fs, prefs.cfg.aligner == "v4"), fs);
	}

	// —— 外观：主题高亮 + 缩放同步 ——
	{
		auto& lookCol = lookCard["lookCol"_id];
		auto& themeRow = lookCol["themeRow"_id];
		apply_button_style(themeRow["themeDark"_id], style_toggle(p, fs, !prefs.cfg.light_theme), fs);
		apply_button_style(themeRow["themeLight"_id], style_toggle(p, fs, prefs.cfg.light_theme), fs);

		scale_percent = prefs.cfg.font_scale * 100.0f;
		char buf[32];
		std::snprintf(buf, sizeof(buf), "%d%%", static_cast<int>(scale_percent + 0.5f));
		lookCol["scaleInfo"_id].value = buf;
	}

	layout(root, r);

	// Combo 将选择写入绑定值。只在用户改变选择时回写，避免跨页覆盖。
	if (business != group) return;
	if (primary_device != before) {
		if (gsv) prefs.cfg.gsv_device = primary_device;
		else if (rvc) prefs.cfg.rvc_device = primary_device;
		else if (asr) prefs.cfg.asr_gpu = primary_device != 0;
		else if (enhance) prefs.cfg.uvr_device = primary_device;
		prefs.dirty_settings = true;
	}
	if (secondary_device != extra_before) {
		if (rvc) prefs.cfg.rvc_train_device = secondary_device;
		else if (enhance) prefs.cfg.denoise_device = secondary_device;
		prefs.dirty_settings = true;
	}
}

} // namespace voc::ui
