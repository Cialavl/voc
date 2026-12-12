// 模型路径、推理设备与资源检查按业务集中显示。生成参数在声音克隆工作区。
import std;
import mkui;
import voc.gui.desktop_state;
import voc.gui.components;
import voc.gui.pages.system.settings.page;
import voc.gui.platform;
import voc.gui.theme;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc::ui {

using namespace Mk::wg2;

namespace {

// ============================ 按钮样式（与工作台页保持一致） ============================

// 分段式开关（预设 / 主题 / 引擎）：选中用强调色软底

template<class W>
void set_text_color(W& w, const Vec4& color) {
	styleOf(w).text = color;
}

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

SettingsPage::SettingsPage(DesktopApp& a) : app(&a) {
	// 数值镜像初始化（cfg 是 double，控件要 float/int）
	scale_percent = a.cfg.font_scale * 100.0f;
	min_conf = static_cast<float>(a.cfg.min_confidence * 100.0);
	vad_pad = static_cast<float>(a.cfg.vad_padding);
	vad_gap = static_cast<float>(a.cfg.vad_min_gap);
	vad_min = static_cast<float>(a.cfg.vad_min_speech);

	root.marginX = 0.0f;
	root.marginY = 0.0f;

	auto& tabs = root.at<Id("setTabs")>();
	tabs.idname = "vocSettingsTabs";
	tabs.at<Id("tabGeneral")>().title = "常规";
	tabs.at<Id("tabModel")>().title = "模型与设备";
	auto& save = tabs.at<Id("save")>();
	save.title = "保存设置";
	save.flags = tabitemflags::Trailing;
	save.onClick = [&a] {
		const bool ok = a.save_settings();
		a.toast((ok ? "设置已保存到 " : "写入设置失败，请检查路径与权限 ") + a.cfg.settings_path());
	};
	tabs.at<Id("tabSlice")>().title = "声音切片";
	tabs.at<Id("tabLook")>().title = "外观";
	tabs.at<Id("tabAbout")>().title = "关于";

	// ---------------------------- 常规：路径 ----------------------------
	{
		auto& card = tabs.at<Id("tabGeneral"), Id("tabGeneralWrap"), Id("generalScroll"), Id("tabGeneralCol"), Id("pathsCard")>();
		auto& col = card.child;

		auto& head = col.at<Id("pathsHead")>();
		head.title = "路径";
		head.subtitle = "工作区、音色库与输出位置";

		auto& rowRoot = col.at<Id("rowRoot")>();
		rowRoot.label = "工作区";
		rowRoot.compact = true;
		rowRoot.valueFn = [&a] { return a.cfg.root.empty() ? std::string("（未设置）") : a.cfg.root; };
		rowRoot.onOpen = [&a] { open_path(a, a.cfg.root); };
		rowRoot.onBrowse = [&a] {
			dialogs().pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.root = path;
				a.dirty_settings = true;
				a.toast("工作区已更新");
			}, "选择工作区根目录");
		};

		auto& rowVoices = col.at<Id("rowVoices")>();
		rowVoices.label = "音色库";
		rowVoices.compact = true;
		rowVoices.valueFn = [&a] {
			return a.cfg.voices_dir.empty() ? std::string("（未设置）") : a.cfg.voices_dir;
		};
		rowVoices.onOpen = [&a] { open_path(a, a.cfg.voices_dir); };
		rowVoices.onBrowse = [&a] {
			dialogs().pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.voices_dir = path;
				a.dirty_settings = true;
				a.toast("音色库已更新");
				a.rescan_library();
			}, "选择音色库目录");
		};

		auto& rowOut = col.at<Id("rowOut")>();
		rowOut.label = "生成结果目录";
		rowOut.compact = true;
		rowOut.valueFn = [&a] {
			return a.cfg.output_dir.empty() ? std::string("（未设置）") : a.cfg.output_dir;
		};
		rowOut.onOpen = [&a] { open_path(a, a.cfg.output_dir); };
		rowOut.onBrowse = [&a] {
			dialogs().pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.output_dir = path;
				a.dirty_settings = true;
				a.toast("生成结果目录已更新");
				a.rescan_results();
			}, "选择生成结果目录");
		};

		auto& rowCfg = col.at<Id("rowCfg")>();
		rowCfg.label = "设置文件";
		rowCfg.compact = true;
		rowCfg.valueFn = [&a] { return a.cfg.settings_path(); };
		rowCfg.onOpen = [&a] { open_path(a, a.cfg.settings_path()); };
		rowCfg.showBrowse = false;

		setStretch(col.at<Id("pathsFill")>(), 1.0f);
		setStretch(col.at<Id("pathsActions"), Id("actionsGrow")>(), 1.0f);

		auto& rescan = col.at<Id("pathsActions"), Id("rescan")>();
		rescan.label = "刷新音色库与生成记录";
		rescan.onClick = [&a] {
			a.rescan_library();
			a.rescan_results();
			a.toast("音色库与生成记录已重新扫描");
		};

		auto& tip = col.at<Id("pathsTip")>();
		tip.text = "模型路径和运行设备可在「模型与设备」中按业务设置。";
		tip.textColor = mk::ColorSlot::TextDisabled;
	}

	// 模型与设备：大窗口显示左侧业务列表，窄窗口改用下拉框。
	{
		auto& tab = tabs.at<Id("tabModel"), Id("tabModelWrap")>();
		auto& picker = tab.at<Id("businessPicker")>();
		picker.current = &business;
		picker.items = kBusinesses;
		picker.count = BusinessCount;
		auto& body = tab.at<Id("modelBody")>();
		auto& nav = body.at<Id("businessNav")>();
		auto& scroll = body.at<Id("modelScroll")>();
		setStretch(scroll, 1.0f);
		setStretch(nav.at<Id("navFill")>(), 1.0f);
		const auto bind_business = [this](auto& btn, Business group) {
			btn.label = kBusinesses[group];
			btn.onClick = [this, group] { business = group; };
		};
		bind_business(nav.at<Id("clone")>(), Clone);
		bind_business(nav.at<Id("synthesis")>(), Synthesis);
		bind_business(nav.at<Id("conversion")>(), Conversion);
		bind_business(nav.at<Id("recognition")>(), Recognition);
		bind_business(nav.at<Id("enhancement")>(), Enhancement);
		auto& col = scroll.at<Id("tabModelCol"), Id("modelLoadCard")>().child;
		auto& title = col.at<Id("modelTitle")>();
		setStretch(title.at<Id("heading")>(), 1.f);
		setVisible(title.at<Id("titleGrow")>(), false);
		auto& restore = title.at<Id("restore")>();
		restore.label = "恢复自动";
		restore.onClick = [this, &a] {
			auto& c = a.cfg;
			switch (business) {
			case Clone:
				if (a.runner.busy() || a.run.active() || a.factory.active()) return;
				if (const auto dir = AppConfig::auto_models_dir(); dir != c.models_dir) {
					c.models_dir = dir;
					a.invalidate_engine("模型目录已恢复自动");
				}
				break;
			case Synthesis:
				c.gsv_models = AppConfig::auto_gsv_models(c.gsv_version);
				c.gsv_frontend = AppConfig::auto_gsv_frontend();
				c.gsv_training_base = AppConfig::auto_gsv_training_base();
				break;
			case Conversion:
				c.rvc_root = AppConfig::auto_rvc_root();
				c.rvc_model = AppConfig::auto_rvc_model();
				c.rvc_index = AppConfig::auto_rvc_index();
				break;
			case Recognition:
				c.whisper_model = AppConfig::auto_whisper_model();
				c.vad_model = AppConfig::auto_vad_model();
				c.ctc_model = AppConfig::auto_ctc_model();
				c.ctc_vocab = AppConfig::auto_ctc_vocab();
				break;
			case Enhancement: c.gsv_uvr = AppConfig::auto_gsv_uvr(); break;
			default: return;
			}
			a.dirty_settings = true;
			a.toast(std::string(kBusinesses[business]) + "的模型路径已恢复自动查找");
		};
		auto& summary = col.at<Id("summary")>();
		setStretch(summary.at<Id("statusGrow")>(), 1.f);
		summary.at<Id("details")>().onClick = [this] { expanded[business] = !expanded[business]; };
		col.at<Id("modelsBar")>().fractionFn = [&a] { return a.engine.progress; };
		auto& actions = col.at<Id("modelsActions")>();
		setStretch(actions.at<Id("actionGrow")>(), 1.f);
		auto& rescan = actions.at<Id("modelRescan")>();
		rescan.label = "重新扫描模型";
		rescan.onClick = [&a] { a.refresh_models(); a.toast("正在扫描模型目录"); };
		actions.at<Id("modelLoad")>().onClick = [&a] {
			if (!a.can_load()) return;
			if (a.engine.ready()) a.reload_engine();
			else a.load_engine();
		};
		auto& unload = actions.at<Id("modelUnload")>();
		unload.label = "卸载模型";
		unload.onClick = [&a] { a.unload_engine(); };

		const auto bind_folder = [&a](auto& row, const char* label, std::string AppConfig::*field,
			const char* toast_text, bool reload_engine) {
			row.label = label;
			row.compact = true;
			row.valueFn = [&a, field] { return model_path_text(a.cfg.*field, a.models.automatic.*field); };
			row.onOpen = [&a, field] { open_path(a, a.cfg.*field); };
			row.onBrowse = [&a, field, toast_text, reload_engine, label] {
				dialogs().pick_folder([&a, field, toast_text, reload_engine](const std::string& path) {
					if (path.empty()) return;
					if (reload_engine && (a.runner.busy() || a.run.active() || a.factory.active())) {
						a.toast("请等当前任务结束后再修改模型目录");
						return;
					}
					if (a.cfg.*field == path) return;
					a.cfg.*field = path;
					a.dirty_settings = true;
					if (reload_engine) a.invalidate_engine("模型路径已修改");
					a.toast(std::string(toast_text) + "；记得保存设置");
				}, label);
			};
		};
		bind_folder(col.at<Id("mlRowLongcat")>(), "模型目录（longcat_3.5b）", &AppConfig::models_dir,
			"龙猫模型目录已更新", true);
		bind_folder(col.at<Id("mlRowGsvModels")>(), "模型目录（v5turbo / v5dev）", &AppConfig::gsv_models,
			"GSV 模型目录已更新", false);
		bind_folder(col.at<Id("mlRowGsvFrontend")>(), "文本前端目录（frontend）", &AppConfig::gsv_frontend,
			"GSV 文本前端目录已更新", false);
		bind_folder(col.at<Id("mlRowGsvUvr")>(), "分离模型目录（uvr）", &AppConfig::gsv_uvr,
			"GSV 分离模型目录已更新", false);
		bind_folder(col.at<Id("mlRowGsvTrainingBase")>(), "微调底模目录（training_base）", &AppConfig::gsv_training_base,
			"GSV 微调底模目录已更新", false);
		bind_folder(col.at<Id("mlRowRvcRoot")>(), "RVC 包根目录（assets）", &AppConfig::rvc_root,
			"RVC 包根目录已更新", false);

		const auto bind_file = [&a](auto& row, const char* label, std::string AppConfig::*field,
			const char* filter, const char* toast_text) {
			row.label = label;
			row.compact = true;
			row.valueFn = [&a, field] { return model_path_text(a.cfg.*field, a.models.automatic.*field); };
			row.onOpen = [&a, field] { open_path(a, a.cfg.*field); };
			row.onBrowse = [&a, field, filter, toast_text, label] {
				dialogs().pick_file([&a, field, toast_text](const std::string& path) {
					if (path.empty()) return;
					a.cfg.*field = path;
					a.dirty_settings = true;
					a.toast(std::string(toast_text) + "；记得保存设置");
				}, label, {{"模型文件", filter}, {"所有文件", "*.*"}});
			};
		};
		bind_file(col.at<Id("mlRowRvcModel")>(), "默认推理权重（.pth）", &AppConfig::rvc_model,
			"*.pth", "RVC 推理权重已更新");
		bind_file(col.at<Id("mlRowRvcIndex")>(), "检索索引（.index，可选）", &AppConfig::rvc_index,
			"*.index", "RVC 索引已更新");

		auto& denoise = col.at<Id("denoise")>();
		denoise.label = "FRCRN 降噪权重（自动）";
		denoise.valueFn = [&a] { return a.models.denoise.empty() ? std::string("未找到") : a.models.denoise; };
		denoise.showBrowse = false;
		denoise.onOpen = [&a] { open_path(a, a.models.denoise); };
		auto& whisper = col.at<Id("sliceWhisper")>();
		whisper.label = "语音识别模型（ggml-*.bin）";
		whisper.compact = true;
		whisper.valueFn = [&a] {
			return a.cfg.whisper_model.empty() ? std::string("（未设置：用启发式切分）") : a.cfg.whisper_model;
		};
		whisper.onOpen = [&a] { open_path(a, a.cfg.whisper_model); };
		whisper.onBrowse = [&a] {
			dialogs().pick_file([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.whisper_model = path;
				a.dirty_settings = true;
				a.toast("语音识别模型已更新");
			}, "选择 whisper 模型", {{"whisper 模型", "*.bin"}, {"所有文件", "*.*"}});
		};

		auto& vad = col.at<Id("sliceVad")>();
		vad.label = "人声检测模型（silero_vad.jit）";
		vad.compact = true;
		vad.valueFn = [&a] {
			return a.cfg.vad_model.empty() ? std::string("（未设置：用能量法）") : a.cfg.vad_model;
		};
		vad.onOpen = [&a] { open_path(a, a.cfg.vad_model); };
		vad.onBrowse = [&a] {
			dialogs().pick_file([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.vad_model = path;
				a.dirty_settings = true;
				a.toast("人声检测模型已更新");
			}, "选择 Silero VAD 模型", {{"Silero VAD 模型", "*.jit"}, {"所有文件", "*.*"}});
		};

		auto& ctc = col.at<Id("sliceCtc")>();
		ctc.label = "边界精修模型（wav2vec2 *.pt）";
		ctc.compact = true;
		ctc.valueFn = [&a] {
			return a.cfg.ctc_model.empty() ? std::string("（未设置：不精修切点）") : a.cfg.ctc_model;
		};
		ctc.onOpen = [&a] { open_path(a, a.cfg.ctc_model); };
		ctc.onBrowse = [&a] {
			dialogs().pick_file([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.ctc_model = path;
				a.dirty_settings = true;
				a.cfg.ctc_vocab = path_join(path_parent(path), "vocab.json");
				a.toast(path_exists(a.cfg.ctc_vocab) ? "边界精修模型已更新" : "已选模型，但同目录没有 vocab.json");
			}, "选择 CTC 对齐模型", {{"TorchScript 模型", "*.pt"}, {"所有文件", "*.*"}});
		};

	}

	// ---------------------------- 声音切片 ----------------------------
	{
		auto& card = tabs.at<Id("tabSlice"), Id("tabSliceWrap"), Id("sliceScroll"), Id("tabSliceCol"), Id("sliceCard")>();
		auto& col = card.child;

		auto& head = col.at<Id("sliceHead")>();
		head.title = "声音切片";
		head.subtitle = "把长录音切成一句一句的音色包";

		col.at<Id("sliceIntro")>().text =
			"给「音色工厂」用：从整段录音里找出每句台词，切成单独的音色包。不想细调就选预设。";
		col.at<Id("sliceIntro")>().textColor = mk::ColorSlot::TextDisabled;

		auto& presetRow = col.at<Id("slicePresetRow")>();
		presetRow.at<Id("slicePresetLabel")>().text = "切片预设";
		presetRow.at<Id("slicePresetLabel")>().textColor = mk::ColorSlot::TextDisabled;
		setStretch(presetRow.at<Id("slicePresetGrow")>(), 1.0f);
		auto apply = [&a](const char* preset) {
			AppConfig::apply_slice_preset(a.cfg, preset);
			a.dirty_settings = true;
			a.toast(std::string("切片预设：") + AppConfig::slice_preset_label(a.cfg.slice_preset));
		};
		presetRow.at<Id("sliceQuick")>().label = "快速";
		presetRow.at<Id("sliceQuick")>().onClick = [apply] { apply("quick"); };
		presetRow.at<Id("sliceStd")>().label = "标准";
		presetRow.at<Id("sliceStd")>().onClick = [apply] { apply("standard"); };
		presetRow.at<Id("sliceHigh")>().label = "高质量";
		presetRow.at<Id("sliceHigh")>().onClick = [apply] { apply("high"); };
		col.at<Id("slicePresetHint")>().text =
			"快速 = 不找回漏句；标准 = 推荐；高质量 = 门槛更严、只保留高置信片段。";
		col.at<Id("slicePresetHint")>().textColor = mk::ColorSlot::TextDisabled;

		auto& manage = col.at<Id("sliceModels")>();
		manage.label = "管理识别与切片模型";
		manage.onClick = [this] {
			business = Recognition;
			root.at<Id("setTabs")>().select(1);
		};

		auto& confHead = col.at<Id("confHead")>();
		confHead.at<Id("confLabel")>().text = "切片可信度门槛";
		confHead.at<Id("confLabel")>().textColor = mk::ColorSlot::TextDisabled;
		setStretch(confHead.at<Id("confGrow")>(), 1.0f);
		auto& conf = col.at<Id("sliceConf")>();
		conf.name = "";
		conf.hideValue = true;
		conf.value = &min_conf;
		conf.mn = 0.0f;
		conf.mx = 100.0f;
		conf.format = "%.0f%%";
		conf.onChange = [this, &a](float v) {
			min_conf = v;
			a.cfg.min_confidence = static_cast<double>(v) / 100.0;
			a.cfg.slice_preset = "custom";
			a.dirty_settings = true;
		};
		col.at<Id("confHint")>().text =
			"低于门槛的片段进「待复核」、不会直接入库；调低会多收但可能夹带杂音（推荐 30%）。";
		col.at<Id("confHint")>().textColor = mk::ColorSlot::TextDisabled;

		auto& toggles = col.at<Id("sliceToggles")>();
		setStretch(toggles.at<Id("sliceToggleGrow")>(), 1.0f);
		auto& segAsr = toggles.at<Id("segAsr")>();
		segAsr.name = "逐段识别台词";
		segAsr.checked = &a.cfg.segment_asr;
		segAsr.onChange = [&a](bool v) {
			a.cfg.segment_asr = v;
			a.cfg.slice_preset = "custom";
			a.dirty_settings = true;
			a.toast(v ? "文本证据：逐段识别（更准、稍慢）" : "文本证据：整段切片（更快、较差）");
		};
		auto& recover = toggles.at<Id("recover")>();
		recover.name = "自动找回漏句";
		recover.checked = &a.cfg.recover_missed;
		recover.onChange = [&a](bool v) {
			a.cfg.recover_missed = v;
			a.cfg.slice_preset = "custom";
			a.dirty_settings = true;
			a.toast(v ? "已开启：把漏掉的台词找回来" : "已关闭：不找回漏句");
		};
		auto& strict = toggles.at<Id("strict")>();
		strict.name = "只保留高置信片段";
		strict.checked = &a.cfg.strict_quality;
		strict.onChange = [&a](bool v) {
			a.cfg.strict_quality = v;
			a.cfg.slice_preset = "custom";
			a.dirty_settings = true;
			a.toast(v ? "开启：只收高置信片段（数量会减少）" : "关闭：待复核片段也保留");
		};
		col.at<Id("toggleHint")>().text =
			"逐段识别更准但更慢；找回漏句能补回漏掉的台词；严格模式只收最可靠的片段。";
		col.at<Id("toggleHint")>().textColor = mk::ColorSlot::TextDisabled;

		auto& adv = col.at<Id("sliceAdvanced")>();
		adv.title = "高级参数（一般不用改）";
		auto& advCol = adv.at<Id("sliceAdvancedCol")>();

		// 语音段预设：只改下面「留白 / 合并 / 最短」三个数（顶部切片预设管的是另一组参数）
		auto& vadPresetRow = advCol.at<Id("vadPresetRow")>();
		vadPresetRow.at<Id("vadPresetLabel")>().text = "语音段预设";
		vadPresetRow.at<Id("vadPresetLabel")>().textColor = mk::ColorSlot::TextDisabled;
		setStretch(vadPresetRow.at<Id("vadPresetGrow")>(), 1.0f);
		auto apply_vad = [&a](const char* preset) {
			AppConfig::apply_vad_preset(a.cfg, preset);
			a.dirty_settings = true;
			a.toast(std::string("语音段预设：") + AppConfig::vad_preset_label(a.cfg.vad_preset));
		};
		vadPresetRow.at<Id("vadPresetLoose")>().label = "松散";
		vadPresetRow.at<Id("vadPresetLoose")>().onClick = [apply_vad] { apply_vad("loose"); };
		vadPresetRow.at<Id("vadPresetStd")>().label = "标准";
		vadPresetRow.at<Id("vadPresetStd")>().onClick = [apply_vad] { apply_vad("standard"); };
		vadPresetRow.at<Id("vadPresetStrict")>().label = "严格";
		vadPresetRow.at<Id("vadPresetStrict")>().onClick = [apply_vad] { apply_vad("strict"); };
		advCol.at<Id("vadPresetHint")>().textColor = mk::ColorSlot::TextDisabled;

		advCol.at<Id("vadLabel")>().text = "语音段参数（秒）";
		advCol.at<Id("vadLabel")>().textColor = mk::ColorSlot::TextDisabled;
		auto& vadRow = advCol.at<Id("vadRow")>();
		auto& pad = vadRow.at<Id("vadPad")>();
		pad.value = &vad_pad;
		pad.speed = 0.005f;
		pad.mn = 0.0f;
		pad.mx = 0.20f;
		pad.format = "留白 %.2f";
		pad.onChange = [this, &a](float v) {
			vad_pad = v;
			a.cfg.vad_padding = v;
			a.cfg.vad_preset = "custom";
			a.dirty_settings = true;
		};
		auto& gap = vadRow.at<Id("vadGap")>();
		gap.value = &vad_gap;
		gap.speed = 0.005f;
		gap.mn = 0.0f;
		gap.mx = 1.0f;
		gap.format = "合并 %.2f";
		gap.onChange = [this, &a](float v) {
			vad_gap = v;
			a.cfg.vad_min_gap = v;
			a.cfg.vad_preset = "custom";
			a.dirty_settings = true;
		};
		auto& minSpeech = vadRow.at<Id("vadMin")>();
		minSpeech.value = &vad_min;
		minSpeech.speed = 0.005f;
		minSpeech.mn = 0.05f;
		minSpeech.mx = 1.0f;
		minSpeech.format = "最短 %.2f";
		minSpeech.onChange = [this, &a](float v) {
			vad_min = v;
			a.cfg.vad_min_speech = v;
			a.cfg.vad_preset = "custom";
			a.dirty_settings = true;
		};
		advCol.at<Id("vadHint")>().text =
			"留白：每句两端多留一点气声；合并：短于此的停顿算同一句；最短：太短的片段丢弃。";
		advCol.at<Id("vadHint")>().textColor = mk::ColorSlot::TextDisabled;

		advCol.at<Id("engineLabel")>().text = "切片引擎";
		advCol.at<Id("engineLabel")>().textColor = mk::ColorSlot::TextDisabled;
		auto& engineRow = advCol.at<Id("engineRow")>();
		setStretch(engineRow.at<Id("engineGrow")>(), 1.0f);
		auto& engineStd = engineRow.at<Id("engineStd")>();
		engineStd.label = "标准（推荐）";
		engineStd.onClick = [&a] {
			a.cfg.aligner = "v5";
			a.dirty_settings = true;
			a.toast("切片引擎：标准");
		};
		auto& engineCompat = engineRow.at<Id("engineCompat")>();
		engineCompat.label = "兼容旧版";
		engineCompat.onClick = [&a] {
			a.cfg.aligner = "v4";
			a.dirty_settings = true;
			a.toast("切片引擎：兼容旧版");
		};
		advCol.at<Id("engineHint")>().text = "标准引擎切得更准；兼容旧版仅在排查问题时使用。";
		advCol.at<Id("engineHint")>().textColor = mk::ColorSlot::TextDisabled;

		setStretch(col.at<Id("sliceFill")>(), 1.0f);
	}

	// ---------------------------- 外观 ----------------------------
	{
		auto& card = tabs.at<Id("tabLook"), Id("tabLookWrap"), Id("lookScroll"), Id("tabLookCol"), Id("lookCard")>();
		auto& col = card.child;

		auto& head = col.at<Id("lookHead")>();
		head.title = "外观";
		head.subtitle = "主题与界面缩放";

		col.at<Id("themeLabel")>().text = "界面主题";
		col.at<Id("themeLabel")>().textColor = mk::ColorSlot::TextDisabled;

		auto& themeRow = col.at<Id("themeRow")>();
		setStretch(themeRow.at<Id("themeGrow")>(), 1.0f);
		auto& dark = themeRow.at<Id("themeDark")>();
		dark.label = "暗夜 深色";
		dark.onClick = [&a] {
			a.cfg.light_theme = false;
			if (hooks().apply_theme) hooks().apply_theme(false);
			a.toast("已切换到暗夜主题");
		};
		auto& light = themeRow.at<Id("themeLight")>();
		light.label = "晨光 浅色";
		light.onClick = [&a] {
			a.cfg.light_theme = true;
			if (hooks().apply_theme) hooks().apply_theme(true);
			a.toast("已切换到晨光主题");
		};

		col.at<Id("scaleInfo")>().key = "界面缩放";
		auto& slider = col.at<Id("scale")>();
		slider.value = &scale_percent;
		slider.mn = 85.0f;
		slider.mx = 130.0f;
		slider.format = "%.0f%%";
		slider.hideValue = true;
		slider.onChange = [this, &a](float percent) {
			scale_percent = percent;
			a.cfg.font_scale = percent / 100.0f;
			if (hooks().apply_font_scale) hooks().apply_font_scale(a.cfg.font_scale);
		};
		col.at<Id("scaleHint")>().text = "调整后立即生效，所有界面一起放大/缩小。";
		col.at<Id("scaleHint")>().textColor = mk::ColorSlot::TextDisabled;
		setStretch(col.at<Id("lookFill")>(), 1.0f);
	}

	// ---------------------------- 关于 ----------------------------
	{
		auto& card = tabs.at<Id("tabAbout"), Id("tabAboutWrap"), Id("aboutScroll"), Id("tabAboutCol"), Id("aboutCard")>();
		auto& col = card.child;

		auto& head = col.at<Id("aboutHead")>();
		head.title = "关于";
		head.subtitle = "声匠 · 音色克隆工作台";

		col.at<Id("abVer")>().key = "版本";
		col.at<Id("abVer")>().value = "v1.0.0";
		col.at<Id("abUi")>().key = "界面框架";
		col.at<Id("abUi")>().value = "mkui / ImGui · C++23";
		col.at<Id("abEngine")>().key = "推理引擎";
		col.at<Id("abEngine")>().value = "LibTorch · AVX512 CPU";
		col.at<Id("abModel")>().key = "模型";
		col.at<Id("abModel")>().value = "LongCat-AudioDiT-3.5B";
		col.at<Id("abSpec")>().key = "输出规格";
		col.at<Id("abSpec")>().value = "24 kHz · 16 bit · 单声道";
		col.at<Id("abCfg")>().key = "设置文件";
		col.at<Id("abCfg")>().value = a.cfg.settings_path();
		setStretch(col.at<Id("aboutFill")>(), 1.0f);

		setStretch(col.at<Id("aboutBtns1"), Id("aboutGrow1")>(), 1.0f);
		setStretch(col.at<Id("aboutBtns2"), Id("aboutGrow2")>(), 1.0f);

		auto& docs = col.at<Id("aboutBtns1"), Id("docs")>();
		docs.label = "打开文档";
		docs.onClick = [&a] { open_path(a, path_join(a.cfg.root, "docs")); };
		auto& rootDir = col.at<Id("aboutBtns1"), Id("rootDir")>();
		rootDir.label = "工作区目录";
		rootDir.onClick = [&a] { open_path(a, a.cfg.root); };

		auto& reset = col.at<Id("aboutBtns2"), Id("reset")>();
		reset.label = "恢复默认设置";
		reset.onClick = [&a] {
			const AppConfig d = AppConfig::defaults();
			a.cfg.root = d.root;
			a.cfg.models_dir = d.models_dir;
			a.cfg.voices_dir = d.voices_dir;
			a.cfg.output_dir = d.output_dir;
			a.cfg.gsv_models = d.gsv_models;
			a.cfg.gsv_frontend = d.gsv_frontend;
			a.cfg.gsv_uvr = d.gsv_uvr;
			a.cfg.gsv_training_base = d.gsv_training_base;
			a.cfg.rvc_root = d.rvc_root;
			a.cfg.rvc_model = d.rvc_model;
			a.cfg.rvc_index = d.rvc_index;
			a.cfg.whisper_model = d.whisper_model;
			a.cfg.vad_model = d.vad_model;
			a.cfg.ctc_model = d.ctc_model;
			a.cfg.ctc_vocab = d.ctc_vocab;
			a.cfg.steps = d.steps;
			a.cfg.guidance = d.guidance;
			a.cfg.method = d.method;
			AppConfig::apply_slice_preset(a.cfg, "standard");
			AppConfig::apply_gen_preset(a.cfg, "standard");
			a.rescan_library();
			a.rescan_results();
			a.toast("已恢复默认路径与参数");
		};
		auto& quit = col.at<Id("aboutBtns2"), Id("quit")>();
		quit.label = "退出应用";
		quit.onClick = [] {
			if (hooks().request_close) hooks().request_close();
		};
	}

	// 保留原有冒烟入口，按可见页签编号定位。
	if (const auto* value = std::getenv("VOC_GUI_SETTINGS_TAB")) {
		const std::string_view name = value;
		tabs.select(name == "model" || name == "hardware" ? 1 : name == "slice" ? 2 :
		            name == "look" ? 3 : name == "about" ? 4 : 0);
	}
	if (const auto* value = std::getenv("VOC_GUI_SETTINGS_BUSINESS")) {
		constexpr std::string_view names[] = {"longcat", "gsv", "rvc", "asr", "enhance"};
		for (int i = 0; i < BusinessCount; ++i)
			if (names[i] == value) business = i;
	}
}

// ============================ 绘制（逐帧同步 + 布局） ============================

void SettingsPage::draw(const Rect& r) {
	if (!app) return;
	DesktopApp& a = *app;
	const float fs = metrics::fontSize();
	const Palette& p = pal();

	root.spacing = fs * 0.55f;

	auto& tabs = root.at<Id("setTabs")>();
	// 页签条几何随字号缩放
	tabs.padding = Mk::wg2::Vec2{fs * (r.w < 36.f * fs ? 0.38f : 0.90f), fs * 0.36f};
	tabs.spacing = fs * 0.55f;

	// 页签内容包 ScrollArea：高度 = 页面高 - 页签条 - 间距（内容超出时页内滚动，不再被裁）
	{
		const float barH = fs + fs * 0.36f * 2.0f;   // 与 tabs.padding.y 一致
		const float gap = fs * 0.55f;
		const float scrollH = std::max(140.0f, r.h - barH - gap - 2.0f);
		const auto setup_scroll = [&](auto& s) {
			s.height = scrollH;
			s.border = false;
			s.padding = Mk::wg2::Vec2{fs * 0.15f, fs * 0.15f};
			s.spacing = fs * 0.55f;
		};
		setup_scroll(tabs.at<Id("tabGeneral"), Id("tabGeneralWrap"), Id("generalScroll")>());
		auto& tab = tabs.at<Id("tabModel"), Id("tabModelWrap")>();
		auto& body = tab.at<Id("modelBody")>();
		auto& scroll = body.at<Id("modelScroll")>();
		setup_scroll(scroll);
		const bool compact = r.w < fs * 51.f;
		tab.spacing = fs * .55f;
		body.spacing = fs * .8f;
		setVisible(tab.at<Id("businessPicker")>(), compact);
		auto& nav = body.at<Id("businessNav")>();
		setVisible(nav, !compact);
		nav.spacing = fs * .4f;
		sizeOf(nav).fixedWEm = 9.5f;
		const auto item = [&](auto& btn, int group) {
			apply_button_style(btn, style_toggle(p, fs, business == group), fs);
			sizeOf(btn).fixedW = fs * 9.3f;
			sizeOf(btn).fixedH = fs * 2.6f;
		};
		item(nav.at<Id("clone")>(), Clone);
		item(nav.at<Id("synthesis")>(), Synthesis);
		item(nav.at<Id("conversion")>(), Conversion);
		item(nav.at<Id("recognition")>(), Recognition);
		item(nav.at<Id("enhancement")>(), Enhancement);
		if (compact) scroll.height -= fs * 2.7f;
		setup_scroll(tabs.at<Id("tabSlice"), Id("tabSliceWrap"), Id("sliceScroll")>());
		setup_scroll(tabs.at<Id("tabLook"), Id("tabLookWrap"), Id("lookScroll")>());
		setup_scroll(tabs.at<Id("tabAbout"), Id("tabAboutWrap"), Id("aboutScroll")>());
	}

	auto& pathsCard = tabs.at<Id("tabGeneral"), Id("tabGeneralWrap"), Id("generalScroll"), Id("tabGeneralCol"), Id("pathsCard")>();
	auto& modelLoadCard = tabs.at<Id("tabModel"), Id("tabModelWrap"), Id("modelBody"), Id("modelScroll"), Id("tabModelCol"), Id("modelLoadCard")>();
	auto& sliceCard = tabs.at<Id("tabSlice"), Id("tabSliceWrap"), Id("sliceScroll"), Id("tabSliceCol"), Id("sliceCard")>();
	auto& lookCard = tabs.at<Id("tabLook"), Id("tabLookWrap"), Id("lookScroll"), Id("tabLookCol"), Id("lookCard")>();
	auto& aboutCard = tabs.at<Id("tabAbout"), Id("tabAboutWrap"), Id("aboutScroll"), Id("tabAboutCol"), Id("aboutCard")>();
	style_card(pathsCard, fs);
	style_card(modelLoadCard, fs);
	style_card(sliceCard, fs);
	style_card(lookCard, fs);
	style_card(aboutCard, fs);

	pathsCard.child.spacing = fs * 0.5f;
	modelLoadCard.child.spacing = fs * 0.4f;
	sliceCard.child.spacing = fs * 0.4f;
	lookCard.child.spacing = fs * 0.5f;
	aboutCard.child.spacing = fs * 0.5f;

	const int group = business;
	auto& col = modelLoadCard.child;
	const auto& catalog = a.models;
	const auto& model = catalog.longcat;
	const auto& cfg = a.cfg;
	const bool clone = group == Clone, gsv = group == Synthesis, rvc = group == Conversion;
	const bool asr = group == Recognition, enhance = group == Enhancement;
	const bool busy = a.runner.busy() || a.engine.loading() || a.run.active() || a.factory.active();
	const bool can_edit = clone ? !busy : gsv ? !a.gsv.active() : true;
	auto& title = col.at<Id("modelTitle")>();
	auto& head = title.at<Id("heading")>();
	constexpr const char* titles[] = {"龙猫 LongCat 3.5B", "GPT-SoVITS", "RVC 变声", "识别与切片", "音频增强"};
	constexpr const char* subtitles[] = {"声音克隆 · 文本编码、VAE 与 DiT", "语音合成 · 文本前端跟随合成配置", "文件变声与实时变声共用设备",
		"切片工作台 · 语音识别、人声检测与边界精修", "切片预处理 · 分离与降噪分别选择设备"};
	head.title = titles[group];
	head.subtitle = subtitles[group];
	setEnabled(title.at<Id("restore")>(), can_edit);
	auto path = [&](auto& row, bool show) {
		setVisible(row, show);
		row.compact = r.w >= fs * 55.f;
		setEnabled(row.browse_, can_edit);
	};
	path(col.at<Id("mlRowLongcat")>(), clone);
	path(col.at<Id("mlRowGsvModels")>(), gsv);
	path(col.at<Id("mlRowGsvFrontend")>(), gsv);
	path(col.at<Id("mlRowGsvTrainingBase")>(), gsv);
	path(col.at<Id("mlRowRvcRoot")>(), rvc);
	path(col.at<Id("mlRowRvcModel")>(), rvc);
	path(col.at<Id("mlRowRvcIndex")>(), rvc);
	path(col.at<Id("sliceWhisper")>(), asr);
	path(col.at<Id("sliceVad")>(), asr);
	path(col.at<Id("sliceCtc")>(), asr);
	path(col.at<Id("mlRowGsvUvr")>(), enhance);
	path(col.at<Id("denoise")>(), enhance);
	setEnabled(col.at<Id("denoise")>().open_, !catalog.denoise.empty());

	auto& fixed = col.at<Id("fixedDevice")>();
	setVisible(fixed, clone);
	fixed.key = "推理设备";
	fixed.value = "CPU（固定）";
	const auto device = [&](auto& row, const char* text, int& value, const char* const* items, int count) {
		row.template at<Id("deviceLabel")>().text = text;
		setStretch(row.template at<Id("deviceFill")>(), 1.f);
		auto& combo = row.template at<Id("deviceChoice")>();
		sizeOf(combo).fixedWEm = 10.f;
		combo.current = &value;
		combo.items = items;
		combo.count = count;
		setEnabled(combo, can_edit);
	};
	auto& main = col.at<Id("deviceMain")>();
	auto& extra = col.at<Id("deviceExtra")>();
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
	auto& files = col.at<Id("files")>();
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
	show_file(files.at<Id("file0")>(), 0);
	show_file(files.at<Id("file1")>(), 1);
	show_file(files.at<Id("file2")>(), 2);
	show_file(files.at<Id("file3")>(), 3);
	show_file(files.at<Id("file4")>(), 4);
	show_file(files.at<Id("file5")>(), 5);
	show_file(files.at<Id("file6")>(), 6);
	show_file(files.at<Id("file7")>(), 7);
	const bool scanning = catalog.path_state.empty();
	if (clone) missing = !model.ready;
	if (gsv) missing = !catalog.gsv_ready;
	if (!scanning) {
		if (missing && !had_issues[group]) expanded[group] = true;
		had_issues[group] = missing;
	}
	auto& summary = col.at<Id("summary")>();
	auto& status = summary.at<Id("status")>();
	status.text = scanning ? "正在检查模型…" : missing ? "部分模型文件需要检查" :
		clone ? "4 个必需文件及 DiT 包就绪" : gsv ? "合成模型文件齐全" :
		rvc ? "基础变声文件齐全" : "已找到模型路径";
	set_text_color(status, scanning ? p.text_dim : missing ? p.warning : p.success);
	auto& details = summary.at<Id("details")>();
	details.label = expanded[group] ? "收起明细" : "展开明细";
	apply_button_style(details, style_ghost(p, fs), fs);
	setVisible(files, !scanning && expanded[group]);
	auto& hint = col.at<Id("hint")>();
	set_text_color(hint, p.text_muted);
	if (clone) {
		const auto* voice = a.voice();
		if (a.engine.loading()) hint.text = "正在加载 · " + a.engine.stage_text;
		else if (a.engine.failed()) hint.text = "加载失败 · " + a.engine.error;
		else if (!model.issues.empty()) hint.text = model.issues.front();
		else if (!voice || !voice->usable()) hint.text = "请在声音克隆页选择可用音色";
		else hint.text = std::string(a.engine_loaded_current() ? "已加载" : "未加载") + "  ·  当前音色  " + voice->name;
		if (a.engine.failed() || !model.issues.empty()) set_text_color(hint, p.danger);
	} else if (gsv) hint.text = "微调底模 · " + state(cfg.gsv_training_base) + "    文本前端 · " + state(cfg.gsv_frontend);
	else if (rvc) hint.text = cfg.rvc_device == 3 ? "DirectML 部分环节需要配套 ONNX 文件" :
		"检索索引（可选） · " + state(cfg.rvc_index);
	else if (asr) hint.text = "CTC 词表 vocab.json · " + state(cfg.ctc_vocab);
	else hint.text = "自动模式优先使用 GPU，失败时回退 CPU。";
	setVisible(col.at<Id("modelsBar")>(), clone && a.engine.loading());
	auto& actions = col.at<Id("modelsActions")>();
	auto& load = actions.at<Id("modelLoad")>();
	auto& unload = actions.at<Id("modelUnload")>();
	setVisible(load, clone);
	setVisible(unload, clone);
	setEnabled(load, a.can_load());
	setEnabled(unload, a.can_unload());
	load.label = a.engine.ready() ? "重新加载" : "加载模型";
	apply_button_style(load, style_primary(p, fs), fs);
	apply_button_style(unload, style_secondary(p, fs), fs);
	apply_button_style(actions.at<Id("modelRescan")>(), style_secondary(p, fs), fs);

	// —— 切片页：预设高亮 + 数值 + 高级区引擎高亮 ——
	{
		auto& sliceCol = sliceCard.child;
		auto& presetRow = sliceCol.at<Id("slicePresetRow")>();
		const auto style_preset = [&](auto& btn, bool active) {
			apply_button_style(btn, style_toggle(p, fs, active), fs);
		};
		style_preset(presetRow.at<Id("sliceQuick")>(), a.cfg.slice_preset == "quick");
		style_preset(presetRow.at<Id("sliceStd")>(), a.cfg.slice_preset == "standard");
		style_preset(presetRow.at<Id("sliceHigh")>(), a.cfg.slice_preset == "high");
		sliceCol.at<Id("slicePresetHint")>().text = std::string("当前：")
			+ (a.cfg.slice_preset == "custom" ? "自定义" : AppConfig::slice_preset_label(a.cfg.slice_preset));

		min_conf = static_cast<float>(a.cfg.min_confidence * 100.0);
		auto& confHead = sliceCol.at<Id("confHead")>();
		confHead.at<Id("confValue")>().text = std::to_string(static_cast<int>(min_conf + 0.5f)) + "%";
		styleOf(confHead.at<Id("confValue")>()).text = p.accent;

		vad_pad = static_cast<float>(a.cfg.vad_padding);
		vad_gap = static_cast<float>(a.cfg.vad_min_gap);
		vad_min = static_cast<float>(a.cfg.vad_min_speech);
		sliceCol.at<Id("sliceToggles")>().spacing = fs * 0.9f;
		auto& advCol = sliceCol.at<Id("sliceAdvanced")>().at<Id("sliceAdvancedCol")>();
		advCol.spacing = fs * kFormGapEm;
		auto& vadPresetRow = advCol.at<Id("vadPresetRow")>();
		style_preset(vadPresetRow.at<Id("vadPresetLoose")>(), a.cfg.vad_preset == "loose");
		style_preset(vadPresetRow.at<Id("vadPresetStd")>(), a.cfg.vad_preset == "standard");
		style_preset(vadPresetRow.at<Id("vadPresetStrict")>(), a.cfg.vad_preset == "strict");
		advCol.at<Id("vadPresetHint")>().text = std::string("当前：")
			+ (a.cfg.vad_preset == "custom" ? "自定义" : AppConfig::vad_preset_label(a.cfg.vad_preset))
			+ " · 松散 = 多收短句；标准 = 推荐；严格 = 只留长而干净的句子";
		auto& engineRow = advCol.at<Id("engineRow")>();
		apply_button_style(engineRow.at<Id("engineStd")>(), style_toggle(p, fs, a.cfg.aligner != "v4"), fs);
		apply_button_style(engineRow.at<Id("engineCompat")>(), style_toggle(p, fs, a.cfg.aligner == "v4"), fs);
	}

	// —— 外观：主题高亮 + 缩放同步 ——
	{
		auto& lookCol = lookCard.child;
		auto& themeRow = lookCol.at<Id("themeRow")>();
		apply_button_style(themeRow.at<Id("themeDark")>(), style_toggle(p, fs, !a.cfg.light_theme), fs);
		apply_button_style(themeRow.at<Id("themeLight")>(), style_toggle(p, fs, a.cfg.light_theme), fs);

		scale_percent = a.cfg.font_scale * 100.0f;
		char buf[32];
		std::snprintf(buf, sizeof(buf), "%d%%", static_cast<int>(scale_percent + 0.5f));
		lookCol.at<Id("scaleInfo")>().value = buf;
	}

	// —— 关于：设置文件路径 ——
	aboutCard.child.at<Id("abCfg")>().value = a.cfg.settings_path();

	layout(root, r);

	// Combo 将选择写入绑定值。只在用户改变选择时回写，避免跨页覆盖。
	if (business != group) return;
	if (primary_device != before) {
		if (gsv) a.cfg.gsv_device = primary_device;
		else if (rvc) a.cfg.rvc_device = primary_device;
		else if (asr) a.cfg.asr_gpu = primary_device != 0;
		else if (enhance) a.cfg.uvr_device = primary_device;
		a.dirty_settings = true;
	}
	if (secondary_device != extra_before) {
		if (rvc) a.cfg.rvc_train_device = secondary_device;
		else if (enhance) a.cfg.denoise_device = secondary_device;
		a.dirty_settings = true;
	}
}

} // namespace voc::ui
