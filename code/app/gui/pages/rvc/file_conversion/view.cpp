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

using namespace rvc_page;
namespace {
// 重采样下拉：索引 0..4 ↔ 目标采样率（0 = 保持模型采样率）
const char* const kDeviceItems[] = {"CPU", "CUDA", "自动", "DirectML"};
// 扩展名用于文件筛选。非 WAV 由 FFmpeg 探测容器并解码，错误写入日志。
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
}

void ConversionPanel::init() {
    ready = ui.events().on<WorkspaceReady>([this](const auto&) { load_defaults(); });
	auto& col = ui["rvcConvertTabWrap"_id]["rvcConvertScroll"_id]["rvcConvertCol"_id];
	auto& a = *conversion;
    auto& doneRow = ui["rvcDoneRow"_id];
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
	auto& head = col["rvcParamsTitle"_id];
	head.title = "RVC 变声";
	head.subtitle = "用 RVC 模型把任意音频转成目标音色（进程内推理，无需 Python）";
	setSizeOverrides(col["rvcHeadGap"_id], {.fixedHEm = 0.35f});
	auto& model_menu = col["rvcModelMenu"_id];
	// 显式给下拉行高度：Combo 的 Preferred/Minimum 策略在 125%/150% 缩放下
	// 可能把内容压进下一行（模型路径标签被遮住）。
	setSizeOverrides(model_menu, {.fixedHEm = 2.65f});
	setSizeOverrides(model_menu["rvcModelPreset"_id], {.fixedHEm = 2.65f});
	setStretch(model_menu["rvcModelPreset"_id], 1.0f);
	auto& picker = model_menu["rvcModelPreset"_id];
    picker.selected = &picker.index;
    picker.name = "##model";
    // 目录候选和手动浏览共用同一条切换路径，避免沿用上一模型的索引。
    const auto select_model = [&a](const std::string& path) {
        if (a.settings.cfg.rvc_model == path) return true;
        if (!a.rvc_runner.unload_model()) return false;
        a.settings.cfg.rvc_model = path;
        a.settings.cfg.rvc_index.clear();
        a.settings.dirty_settings = true;
        return true;
    };
    picker.onChange = [&picker, &a, select_model](int index) {
        if (index < 0 || index >= std::ssize(picker.paths)) return;
        const auto& path = picker.paths[index];
        if (select_model(path)) picker.model = path;
        else picker.reload(a.settings.cfg);
    };
	model_menu["rvcModelRefresh"_id].onClick([&picker, &a] { picker.reload(a.settings.cfg); });
	model_menu["rvcModelUnload"_id].onClick([&picker, &a] {
		if (!a.rvc_runner.unload_model()) return;
		a.settings.cfg.rvc_model.clear();
		a.settings.cfg.rvc_index.clear();
		a.settings.dirty_settings = true;
		picker.reload(a.settings.cfg);
	});

	auto& mode = col["rvcConvertMode"_id];
	auto& single = mode["rvcSingleMode"_id];
	single.onClick([this] { switch_conversion_mode(false); });
	auto& batch = mode["rvcBatchMode"_id];
	setSizeOverrides(single, {.fixedWEm = 6.5f});
	setSizeOverrides(batch, {.fixedWEm = 6.5f});
	batch.onClick([this] { switch_conversion_mode(true); });

	auto& input = col["rvcInput"_id];
	field_ui::value(input).valueFn = [&input] {
		const auto& source = input.active();
		if (!source.selected_files.empty()) return "已选择 " + std::to_string(source.selected_files.size()) + " 个音频";
		return source.input.empty() ? std::string("（未选择）") : source.input;
	};
	mk::setVisible(field_ui::open(input), false);
	field_ui::browse(input).onClick = [this, &a, &input] {
		if (!input.batch_mode) {
			files.pick_file([&input](const std::string& path) {
				if (is_supported_input_ext(path)) input.single.input = path;
			}, "选择输入音频", {{kInputFilters, kInputPatterns}});
			return;
		}
		files.pick_files([&a, &input](std::vector<std::string> paths) {
			if (paths.empty()) return;
			if (!std::ranges::all_of(paths, is_supported_input_ext)) {
				a.settings.feedback.toast("RVC 输入支持 wav/flac/mp3/m4a/aac/wma 等（其它格式可先用工具转换）");
				return;
			}
			input.batch.input.clear();
			input.batch.selected_files = std::move(paths);
		}, "选择一个或多个输入音频", {{kInputFilters, kInputPatterns}});
	};

	// —— 目录批量：递归 / 覆盖已存在 / 选择输入目录（task-32）——
	auto& recursive = col["rvcRecursive"_id];
	recursive.name = "递归子目录（输入为目录时）";
	recursive.checked = &input.batch.recursive;
	auto& overwrite = col["rvcOverwrite"_id];
	overwrite.name = "覆盖已生成文件（批量）";
	overwrite.checked = &input.batch.overwrite;
	auto& pick_dir = col["rvcPickDir"_id];
	pick_dir.onClick([this, &a, &input] {
		files.pick_folder([&a, &input](const std::string& path) {
			if (path.empty()) return;
			input.batch.input = path;
			input.batch.selected_files.clear();
			a.settings.feedback.toast("输入目录已选择（批量转换）");
		}, "选择输入目录");
	});
	auto& batch_output = col["rvcBatchOutput"_id];
	auto& batch_path = batch_output["rvcBatchOutputPath"_id];
	batch_path.placeholder = "批量输出目录（留空使用通用目录）";
	setStretch(batch_path, 1.0f);
	batch_path.onChange = [&a](const std::string& path) {
		a.settings.cfg.rvc_batch_output_dir = path;
		a.settings.dirty_settings = true;
	};
	auto& batch_browse = batch_output["rvcBatchOutputBrowse"_id];
	batch_browse.onClick([this, &a] {
		files.pick_folder([&a](const std::string& path) {
			if (path.empty()) return;
			a.settings.cfg.rvc_batch_output_dir = path;
			a.settings.dirty_settings = true;
		}, "选择批量输出目录");
	});

	auto& root_row = col["rvcRoot"_id];
	field_ui::configure(root_row, "RVC 包根目录（含 assets/hubert_base、assets/rmvpe）");
	field_ui::value(root_row).valueFn = [&a] { return a.settings.cfg.rvc_root.empty() ? std::string("（未设置）") : a.settings.cfg.rvc_root; };
	mk::setVisible(field_ui::open(root_row), false);
	field_ui::browse(root_row).onClick = [this, &a] {
		files.pick_folder([&a](const std::string& path) {
			if (path.empty()) return;
			a.settings.cfg.rvc_root = path;
			a.settings.dirty_settings = true;
			a.settings.feedback.toast("RVC 根目录已更新");
		}, "选择 RVC 包根目录");
	};

	auto& model = col["rvcModel"_id];
	field_ui::configure(model, "RVC 模型（.pth）");
	field_ui::value(model).valueFn = [&a] { return a.settings.cfg.rvc_model.empty() ? std::string("（未设置）") : a.settings.cfg.rvc_model; };
	mk::setVisible(field_ui::open(model), false);
	field_ui::browse(model).onClick = [this, &a, select_model] {
		files.pick_file([&a, select_model](const std::string& path) {
			if (path.empty()) return;
			if (path_extension(path) != ".pth") {
				a.settings.feedback.toast("请选择 .pth 模型");
				return;
			}
			a.settings.feedback.toast(select_model(path) ? "RVC 模型已选择" : "请等待当前转换结束后再切换模型");
		}, "选择 RVC 模型", {{"RVC 模型", "*.pth"}, {"所有文件", "*.*"}});
	};

	auto& index = col["rvcIndex"_id];
	field_ui::configure(index, "索引 .index（可选；留空 = 按模型名 + 说话人自动匹配 added 索引）");
	field_ui::value(index).valueFn = [&a] { return a.settings.cfg.rvc_index.empty() ? std::string("（不使用）") : a.settings.cfg.rvc_index; };
	field_ui::open(index).label = "清空";
	field_ui::open(index).onClick = [&a] {
		a.settings.cfg.rvc_index.clear();
		a.settings.dirty_settings = true;
	};
	field_ui::browse(index).onClick = [this, &a] {
		files.pick_file([&a](const std::string& path) {
			if (path.empty()) return;
			a.settings.cfg.rvc_index = path;
			a.settings.dirty_settings = true;
			a.settings.feedback.toast("RVC 索引已选择");
		}, "选择 RVC 索引", {{"faiss 索引", "*.index"}, {"所有文件", "*.*"}});
	};

	// —— 参数分组：每行 = 标签 + 数值，下一行全宽滑条 ——
	auto& pitchHead = col["rvcPitchHead"_id];
	pitchHead["rvcPitchLabel"_id].textColor = mk::ColorSlot::TextDisabled;
	auto& pitch = col["rvcPitch"_id];
	pitch.name = "";
	pitch.value = &a.settings.cfg.rvc_pitch;
	pitch.format = "%d";
	pitch.onChange = [&a](const std::int32_t&) { a.settings.dirty_settings = true; };

	// —— f0 提取方法（官方 pm / rmvpe；默认 rmvpe）——
	auto& f0Head = col["rvcF0Head"_id];
	f0Head["rvcF0Label"_id].textColor = mk::ColorSlot::TextDisabled;
	auto& f0 = col["rvcF0"_id];
	f0.name = "";
	f0.current = &a.settings.cfg.rvc_f0_method;
    f0.onChange = [&a](int) { a.settings.dirty_settings = true; };
	f0.items = kF0Items;
	f0.count = 3;

	auto& indexHead = col["rvcIndexHead"_id];
	indexHead["rvcIndexLabel"_id].textColor = mk::ColorSlot::TextDisabled;
	indexHead["rvcIndexValue"_id].textFn = [&a] {
		char buf[16];
		std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(a.settings.cfg.rvc_index_rate));
		return std::string(buf);
	};
	auto& indexRate = col["rvcIndexRate"_id];
	indexRate.name = "";
	indexRate.hideValue = true;
	indexRate.value = &a.settings.cfg.rvc_index_rate;
	indexRate.mn = 0.0f;
	indexRate.mx = 1.0f;
	indexRate.format = "%.2f";
	indexRate.onChange = [&a](const float&) { a.settings.dirty_settings = true; };

	auto& protectHead = col["rvcProtectHead"_id];
	protectHead["rvcProtectLabel"_id].textColor = mk::ColorSlot::TextDisabled;
	protectHead["rvcProtectValue"_id].textFn = [&a] {
		char buf[16];
		std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(a.settings.cfg.rvc_protect));
		return std::string(buf);
	};
	auto& protect = col["rvcProtect"_id];
	protect.name = "";
	protect.hideValue = true;
	protect.value = &a.settings.cfg.rvc_protect;
	protect.mn = 0.0f;
	protect.mx = 0.5f;
	protect.format = "%.2f";
	protect.onChange = [&a](const float&) { a.settings.dirty_settings = true; };

	auto& rmsHead = col["rvcRmsHead"_id];
	rmsHead["rvcRmsLabel"_id].textColor = mk::ColorSlot::TextDisabled;
	rmsHead["rvcRmsValue"_id].textFn = [&a] {
		char buf[16];
		std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(a.settings.cfg.rvc_rms_mix));
		return std::string(buf);
	};
	auto& rms = col["rvcRmsMix"_id];
	rms.name = "";
	rms.hideValue = true;
	rms.value = &a.settings.cfg.rvc_rms_mix;
	rms.mn = 0.0f;
	rms.mx = 1.0f;
	rms.format = "%.2f";
	rms.onChange = [&a](const float&) { a.settings.dirty_settings = true; };

	auto& sidHead = col["rvcSidHead"_id];
	sidHead["rvcSidLabel"_id].textColor = mk::ColorSlot::TextDisabled;
	sidHead["rvcSidValue"_id].textFn = [&a] { return std::to_string(a.settings.cfg.rvc_sid); };
	auto& sid = col["rvcSid"_id];
	sid.name = "";
	sid.hideValue = true;
	sid.value = &a.settings.cfg.rvc_sid;
	sid.mn = 0;
	sid.mx = 64;
	sid.format = "%d";
	sid.onChange = [&a](const std::int32_t&) { a.settings.dirty_settings = true; };

	// 有 speaker_info 时按名称选择，否则用模型的实际说话人数限定 ID。
	auto& speakerHead = col["rvcSpeakerHead"_id];
	speakerHead["rvcSpeakerLabel"_id].textColor = mk::ColorSlot::TextDisabled;
	speakerHead["rvcSpeakerValue"_id].textColor = mk::ColorSlot::TextDisabled;
	auto& speaker = col["rvcSpeaker"_id];
	speaker.name = "##speaker";
    speaker.selected = &speaker.index;
    speaker.onChange = [&a, &speaker](int i) {
        a.settings.cfg.rvc_sid = speaker.ids.at(i);
        a.settings.dirty_settings = true;
    };
	setVisible(speakerHead, false);
	setVisible(speaker, false);

	// 半精度三态（官方 get_device_dtype_sm 规则；持久化 rvc_use_fp16 字符串 auto/on/off）
	auto& halfHead = col["rvcHalfHead"_id];
	halfHead["rvcHalfLabel"_id].textColor = mk::ColorSlot::TextDisabled;
	auto& half = col["rvcHalfMode"_id];
	half.name = "";
	half.onChange = [&a](int mode) {
        a.settings.cfg.rvc_use_fp16 = mode == 1 ? "on" : mode == 2 ? "off" : "auto";
        a.settings.dirty_settings = true;
        a.settings.feedback.toast("RVC fp16：" + a.settings.cfg.rvc_use_fp16);
    };
	half.items = kHalfItems;
	half.count = 3;

	// 输出格式（默认 WAV 16-bit；FLAC 无损，MP3/M4A 有损 + 码率可调）
	auto& formatHead = col["rvcFormatHead"_id];
	formatHead["rvcFormatLabel"_id].textColor = mk::ColorSlot::TextDisabled;
	auto& format = col["rvcFormat"_id];
	format.name = "";
	format.current = &a.settings.cfg.rvc_output_format;
    format.onChange = [&a](int) { a.settings.dirty_settings = true; };
	format.items = kFormatItems;
	format.count = 6;

	auto& bitrateHead = col["rvcBitrateHead"_id];
	bitrateHead["rvcBitrateLabel"_id].textColor = mk::ColorSlot::TextDisabled;
	bitrateHead["rvcBitrateValue"_id].textFn = [&a] {
		return std::to_string(a.settings.cfg.rvc_bitrate) + " kbps";
	};
	auto& bitrate = col["rvcBitrate"_id];
	bitrate.name = "";
	bitrate.hideValue = true;
	bitrate.value = &a.settings.cfg.rvc_bitrate;
	bitrate.mn = 32;
	bitrate.mx = 512;
	bitrate.format = "%d";
	bitrate.onChange = [&a](const std::int32_t&) { a.settings.dirty_settings = true; };

	// —— 推理进阶（默认折叠；对应 CLI --seed / --device cuda:N / --x-pad 等 / --probe-formats）——
	auto& advanced = col["rvcAdvanced"_id];
	advanced.title = "进阶（复现种子 / CUDA 卡号 / 切段覆盖 / 编码器探测）";
	advanced.defaultOpen = false;
	auto& adv = advanced["rvcAdvancedCol"_id];
	auto setup_adv_slider = [&a](auto& label, const char* text, auto& slider, auto* value, auto mn, auto mx,
		const char* fmt) {
		label.text = text;
		label.textColor = mk::ColorSlot::TextDisabled;
		setSizeOverrides(label, {.fixedWEm = 6.8f});
		slider.name = "";
		slider.value = value;
		slider.mn = mn;
		slider.mx = mx;
		slider.format = fmt;
		slider.hideValue = false;
		setStretch(slider, 1.0f);
		slider.onChange = [&a](const auto&) { a.settings.dirty_settings = true; };
	};
	{
		auto& row = adv["rvcSeedRow"_id];
		setup_adv_slider(row["rvcSeedLabel"_id], "种子(-1=不固定)", row["rvcSeed"_id],
			&a.settings.cfg.rvc_seed, -1, 999999, "%d");
	}
	{
		auto& row = adv["rvcCudaIndexRow"_id];
		setup_adv_slider(row["rvcCudaIndexLabel"_id], "CUDA 卡号", row["rvcCudaIndex"_id],
			&a.settings.cfg.rvc_device_index, 0, 15, "%d");
	}
	{
		auto& row = adv["rvcXSegRow1"_id];
		setup_adv_slider(row["rvcXPadLabel"_id], "x_pad", row["rvcXPad"_id], &a.settings.cfg.rvc_x_pad,
			-1, 200, "%d");
		setup_adv_slider(row["rvcXQueryLabel"_id], "x_query", row["rvcXQuery"_id],
			&a.settings.cfg.rvc_x_query, -1, 200, "%d");
	}
	{
		auto& row = adv["rvcXSegRow2"_id];
		setup_adv_slider(row["rvcXCenterLabel"_id], "x_center", row["rvcXCenter"_id],
			&a.settings.cfg.rvc_x_center, -1, 200, "%d");
		setup_adv_slider(row["rvcXMaxLabel"_id], "x_max", row["rvcXMax"_id], &a.settings.cfg.rvc_x_max,
			-1, 200, "%d");
	}
	{
		auto& row = adv["rvcProbeRow"_id];
		setStretch(row["rvcProbeGrow"_id], 1.0f);
		auto& probe = row["rvcProbeFormats"_id];
		probe.onClick([&a] { a.probe_rvc_output_formats(); });
	}

	auto& resampleHead = col["rvcResampleHead"_id];
	resampleHead["rvcResampleLabel"_id].textColor = mk::ColorSlot::TextDisabled;
	auto& resample = col["rvcResample"_id];
	resample.name = "";
	resample.value = &a.settings.cfg.rvc_resample_sr;
	resample.mn = 0;
	resample.mx = 48000;
	resample.format = "%d Hz";
	resample.onChange = [&a](const std::int32_t&) { a.settings.dirty_settings = true; };

	auto& deviceHead = col["rvcDeviceHead"_id];
	deviceHead["rvcDeviceLabel"_id].textColor = mk::ColorSlot::TextDisabled;
	auto& device = col["rvcDevice"_id];
	device.name = "";
	device.current = &a.settings.cfg.rvc_device;
    device.onChange = [&a](int) { a.settings.dirty_settings = true; };
	device.items = kDeviceItems;
	device.count = static_cast<int>(std::size(kDeviceItems));

	auto& hint = col["rvcHint"_id];
	hint.text = "输入选文件 = 单文件转换；选目录 = 批量转换（模型只加载一次，失败不中断，结束汇总成功/跳过/失败）。"
		"需要 RVC 整合包的 assets（HuBERT + RMVPE）与 .pth 模型；CUDA 约 0.4× 实时。";
	hint.textColor = mk::ColorSlot::TextDisabled;

	setStretch(col["rvcParamsFill"_id], 1.0f);

	auto& actions = ui["rvcActions"_id];
	actions["rvcRun"_id].onClick([&a, &input] { a.start_rvc(input.active()); });
	actions["rvcCancel"_id].onClick([&a] { a.cancel_rvc(); });
	actions["rvcOpenOut"_id].onClick([&a, &input] {
		const bool batch = input.batch_mode;
		open_path(a.settings.log, a.settings.feedback, batch && !a.settings.cfg.rvc_batch_output_dir.empty() ? a.settings.cfg.rvc_batch_output_dir : a.settings.cfg.output_dir);
	});

}

void ConversionPanel::switch_conversion_mode(bool batch) {
	if (conversion->rvc.running || files.busy()) return;
	input().batch_mode = batch;
	requestFrame();
}

void ModelPicker::reload(const AppConfig& cfg) {
    directory = cfg.rvc_root;
    model = cfg.rvc_model;
    scanning = true;
    scan.submit([root = directory](std::stop_token stop) {
        namespace fs = std::filesystem;
        std::vector<std::string> paths{std::string{}};
        // 与 AppConfig::auto_rvc_model 的默认加载顺序一致：先 models，再 assets/weights。
        for (const auto& dir : AppConfig::rvc_model_scan_dirs(root)) {
            std::error_code error;
            for (fs::directory_iterator it(to_path(dir), error), end;
                 !error && it != end && !stop.stop_requested(); it.increment(error)) {
                std::error_code entry_error;
                if (!it->is_regular_file(entry_error)) continue;
                auto path = wide_to_utf8(it->path().wstring());
                if (path_extension(path) == ".pth") paths.push_back(std::move(path));
            }
        }
        std::sort(paths.begin() + 1, paths.end());
        paths.erase(std::unique(paths.begin() + 1, paths.end()), paths.end());
        return paths;
    });
}

void ModelPicker::refresh(RvcConversion& conversion) {
    const auto& cfg = conversion.settings.cfg;
    if (directory != cfg.rvc_root || model != cfg.rvc_model || (!scanning && paths.empty())) reload(cfg);
    auto result = scan.poll();
    if (!result) return;
    scanning = false;
    if (result->first) paths = std::move(*result->first);
    else {
        paths = {std::string{}};
        conversion.settings.feedback.toast("无法读取变声音色目录，请手动刷新");
    }
    index = static_cast<int>(std::ranges::find(paths, model) - paths.begin());
    if (index == std::ssize(paths)) paths.push_back(model);
    std::vector<std::string> labels{"选择音色"};
    std::unordered_set<std::string> seen;
    for (std::size_t i = 1; i < paths.size(); ++i) {
        auto label = path_filename(paths[i]);
        if (!seen.insert(label).second) label = paths[i];
        labels.push_back(std::move(label));
    }
    items = std::move(labels);
}

void SpeakerPicker::refresh(AppConfig& cfg) {
    if (model != cfg.rvc_model) {
        model = cfg.rvc_model;
        ids.clear();
        items = std::vector<std::string>{};
        count = 0;
        error.clear();
        index = 0;
        loading = !model.empty();
        if (!loading) read.cancel();
        else read.submit([path = model](std::stop_token stop) -> std::expected<RvcModelSpeakerInfo, std::string> {
            if (stop.stop_requested()) return std::unexpected("已取消读取模型说话人");
            return inspect_rvc_model_speakers(path);
        });
    }
    if (!loading) return;
    auto result = read.poll();
    if (!result) return;
    loading = false;
    if (!result->first) {
        error = "读取模型说话人失败";
        return;
    }
    auto& info = *result->first;
    if (!info) {
        error = std::move(info.error());
        return;
    }
    count = info->speaker_count;
    std::vector<std::string> labels;
    for (const auto& entry : info->speakers) {
        if (entry.id == cfg.rvc_sid) index = static_cast<int>(ids.size());
        ids.push_back(entry.id);
        labels.push_back(entry.name + "（id " + std::to_string(entry.id) + "）");
    }
    items = std::move(labels);
    if (!ids.empty()) cfg.rvc_sid = ids[index];
    else if (count > 0) cfg.rvc_sid = std::clamp(cfg.rvc_sid, 0, count - 1);
}

} // namespace voc::ui
} // extern "C++"
