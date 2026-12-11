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

using namespace rvc_page;
namespace {
// 重采样下拉：索引 0..4 ↔ 目标采样率（0 = 保持模型采样率）
const char* const kDeviceItems[] = {"CPU", "CUDA", "自动", "DirectML"};
// 推理输入支持的文件（非 WAV 由 backend/inference/models/rvc/common 的 Media Foundation 解码；扩展名仅用于文件对话框过滤，
// 真正的容器/编解码支持由 MF 决定，错误会以可读文本回到日志）。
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

void RvcPage::setup_conversion(ConvertCol& col, float fs) {
	auto& a = *app;
	col.spacing = fs * 0.42f;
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
	pitchHead.at<Id("rvcPitchLabel")>().textColor = mk::ColorSlot::TextDisabled;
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
	f0Head.at<Id("rvcF0Label")>().textColor = mk::ColorSlot::TextDisabled;
	auto& f0 = col.at<Id("rvcF0")>();
	f0.name = "";
	f0.current = &f0_index;
	f0.items = kF0Items;
	f0.count = 3;

	auto& indexHead = col.at<Id("rvcIndexHead")>();
	indexHead.at<Id("rvcIndexLabel")>().text = "索引混合率";
	indexHead.at<Id("rvcIndexLabel")>().textColor = mk::ColorSlot::TextDisabled;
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
	protectHead.at<Id("rvcProtectLabel")>().textColor = mk::ColorSlot::TextDisabled;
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
	rmsHead.at<Id("rvcRmsLabel")>().textColor = mk::ColorSlot::TextDisabled;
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
	sidHead.at<Id("rvcSidLabel")>().textColor = mk::ColorSlot::TextDisabled;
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
	speakerHead.at<Id("rvcSpeakerLabel")>().textColor = mk::ColorSlot::TextDisabled;
	speakerHead.at<Id("rvcSpeakerValue")>().textColor = mk::ColorSlot::TextDisabled;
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
	halfHead.at<Id("rvcHalfLabel")>().textColor = mk::ColorSlot::TextDisabled;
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
	formatHead.at<Id("rvcFormatLabel")>().textColor = mk::ColorSlot::TextDisabled;
	auto& format = col.at<Id("rvcFormat")>();
	format.name = "";
	format.current = &format_index;
	format.items = kFormatItems;
	format.count = 6;

	auto& bitrateHead = col.at<Id("rvcBitrateHead")>();
	bitrateHead.at<Id("rvcBitrateLabel")>().text = "MP3/M4A 码率";
	bitrateHead.at<Id("rvcBitrateLabel")>().textColor = mk::ColorSlot::TextDisabled;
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
		label.textColor = mk::ColorSlot::TextDisabled;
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
	resampleHead.at<Id("rvcResampleLabel")>().textColor = mk::ColorSlot::TextDisabled;
	auto& resample = col.at<Id("rvcResample")>();
	resample.name = "";
	resample.value = &a.cfg.rvc_resample_sr;
	resample.mn = 0;
	resample.mx = 48000;
	resample.format = "%d Hz";
	resample.onChange = [&a](const std::int32_t&) { a.dirty_settings = true; };

	auto& deviceHead = col.at<Id("rvcDeviceHead")>();
	deviceHead.at<Id("rvcDeviceLabel")>().text = "推理设备";
	deviceHead.at<Id("rvcDeviceLabel")>().textColor = mk::ColorSlot::TextDisabled;
	auto& device = col.at<Id("rvcDevice")>();
	device.name = "";
	device.current = &device_index;
	device.items = kDeviceItems;
	device.count = static_cast<int>(std::size(kDeviceItems));

	auto& hint = col.at<Id("rvcHint")>();
	hint.text = "输入选文件 = 单文件转换；选目录 = 批量转换（模型只加载一次，失败不中断，结束汇总成功/跳过/失败）。"
		"需要 RVC 整合包的 assets（HuBERT + RMVPE）与 .pth 模型；CUDA 约 0.4× 实时。";
	hint.textColor = mk::ColorSlot::TextDisabled;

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
		open_path(a, batch && !a.cfg.rvc_batch_output_dir.empty() ? a.cfg.rvc_batch_output_dir : a.cfg.output_dir);
	};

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
    catalog_root_ = app->cfg.rvc_root;
    catalog_model_ = app->cfg.rvc_model;
    scanning_catalog_ = true;
    catalog_scan_.submit([root = catalog_root_](std::stop_token stop) {
        namespace fs = std::filesystem;
        std::vector<std::string> paths{std::string{}};
        if (root.empty()) return paths;
        std::error_code error;
        const auto folder = to_path(root) / "assets" / "weights";
        for (fs::directory_iterator it(folder, error), end;
             !error && it != end && !stop.stop_requested(); it.increment(error)) {
            std::error_code entry_error;
            if (!it->is_regular_file(entry_error)) continue;
            auto path = wide_to_utf8(it->path().wstring());
            if (path_extension(path) == ".pth") paths.push_back(std::move(path));
        }
        std::sort(paths.begin() + 1, paths.end());
        return paths;
    });
}

void RvcPage::poll_inference_models() {
    auto result = catalog_scan_.poll();
    if (!result) {
        if (scanning_catalog_) requestFrame();
        return;
    }
    scanning_catalog_ = false;
    if (!result->first) {
        app->toast("无法读取变声音色目录");
        return;
    }
    catalog_paths_ = std::move(*result->first);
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

} // namespace voc::ui
} // extern "C++"
