// RVC 变声页：左侧资源/参数，右侧运行状态与日志。
// 引擎在 backend/models/torch/rvc/common（合并自 rvc_cpp），转换在 DesktopApp::start_rvc() 的后台线程里跑。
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

void RvcPage::setup_separation(SeparationCol& col) {
	col.at<Id("rvcSepTitle")>().title = "PyMSS 音源分离";
	separation_models_ = app->cfg.gsv_uvr.empty() ? std::string{} : path_join(app->cfg.gsv_uvr, "roformer");
	if (!is_directory(separation_models_))
		separation_models_ = path_join(AppConfig::auto_gsv_uvr(), "roformer");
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
		row.onOpen = [this, &value] { if (!value.empty()) open_path(*app, value); };
		row.onBrowse = [&value, label] {
			dialogs().pick_folder([&value](const std::string& path) { value = path; }, label);
		};
	};
	auto& input = col.at<Id("rvcSepInput")>();
	input.label = "输入音频（可多选）";
	input.valueFn = [this] {
		if (separation_inputs_.size() == 1) return separation_inputs_.front();
		if (!separation_inputs_.empty()) return "已选择 " + std::to_string(separation_inputs_.size()) + " 个音频";
		return separation_input_.empty() ? std::string("（未选择）") : separation_input_;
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
	for (const auto& preset : SeparationJob::presets()) {
		separation_preset_items_.push_back(preset.id.data());
	}
	const auto label_choice = [](auto& row, const char* text) {
		row.marginX = row.marginY = 0.0f;
		auto& label = row.template at<Id("caption")>();
		label.text = text;
		label.textColor = mk::ColorSlot::TextDisabled;
		sizeOf(label).fixedWEm = 4.5f;
		setStretch(row.template child<1>(), 1.0f);
	};
	label_choice(col.at<Id("rvcSepPresetRow")>(), "分离模型");
	label_choice(col.at<Id("rvcSepDeviceRow")>(), "运行设备");
	label_choice(col.at<Id("rvcSepFormatRow")>(), "输出格式");
	auto& preset = col.at<Id("rvcSepPresetRow"), Id("rvcSepPreset")>();
	preset.current = &separation_preset_;
	preset.items = separation_preset_items_.data();
	preset.count = static_cast<int>(separation_preset_items_.size());
	folder_row(col.at<Id("rvcSepModels")>(), separation_models_, "预设模型目录", false);
	file_row(col.at<Id("rvcSepWeights")>(), separation_weights_, "模型权重", "*.ckpt");
	file_row(col.at<Id("rvcSepYaml")>(), separation_yaml_, "YAML 配置（可选，同名自动读取）", "*.yaml;*.yml");
	folder_row(col.at<Id("rvcSepPrimary")>(), separation_primary_, "主音轨输出目录", true);
	folder_row(col.at<Id("rvcSepSecondary")>(), separation_secondary_, "附属音轨目录（默认同主音轨）", true);
	auto& device = col.at<Id("rvcSepDeviceRow"), Id("rvcSepDevice")>();
	static constexpr const char* devices[] = {"CPU", "CUDA", "DirectML（使用所选适配器）"};
	device.current = &separation_device_;
	device.items = devices;
	device.count = static_cast<int>(std::size(devices));
	auto& format = col.at<Id("rvcSepFormatRow"), Id("rvcSepFormat")>();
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
	actions.at<Id("rvcSepStop")>().onClick = [this] { app->rvc_separation.cancel(); };
}

void RvcPage::draw_separation(SeparationCol& col, float fs) {
	col.marginX = col.spacing = fs * kFormGapEm;
	auto& input_dir = col.at<Id("rvcSepInputDir")>();
	sizeOf(input_dir).fixedH = fs * 1.8f;
	apply_button_style(input_dir, style_secondary(pal(), fs), fs);
	const bool busy = app->rvc_separation.snapshot().running;
	const auto style_path = [&](auto& row) {
		mk::styleOf(row.browse_) = path_button_style(fs);
		if (row.showOpen) mk::styleOf(row.open_) = path_button_style(fs);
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
		const auto& preset = SeparationJob::presets()[separation_preset_ - 1];
		model_info.text = std::format("底层模型 · {} | {}", preset.model_type, preset.id);
	}
	setVisible(col.at<Id("rvcSepModels")>(), !custom);
	setVisible(col.at<Id("rvcSepWeights")>(), custom);
	setVisible(col.at<Id("rvcSepYaml")>(), custom);
	setVisible(col.at<Id("rvcSepBitrate")>(), separation_format_ >= 2);
	setEnabled(input_dir, !busy);
	setEnabled(col.at<Id("rvcSepPresetRow")>(), !busy);
	setEnabled(col.at<Id("rvcSepDeviceRow")>(), !busy);
	setEnabled(col.at<Id("rvcSepFormatRow")>(), !busy);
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
	SeparationRequest request;
	request.input = separation_input_;
	request.inputs = separation_inputs_;
	request.primary = separation_primary_;
	request.secondary = separation_secondary_;
	if (separation_preset_ == 0) {
		request.weights = separation_weights_;
		request.config = separation_yaml_;
	} else {
		request.models = separation_models_;
		request.preset_id = separation_preset_items_.at(separation_preset_);
	}
	static constexpr SeparationDevice devices[] = {SeparationDevice::Cpu, SeparationDevice::Cuda,
		SeparationDevice::DirectMl};
	static constexpr SeparationFormat formats[] = {SeparationFormat::Wav, SeparationFormat::Flac,
		SeparationFormat::Mp3, SeparationFormat::M4a};
	request.device = devices[std::clamp(separation_device_, 0, 2)];
	request.device_index = app->cfg.rvc_device_index;
	request.format = formats[std::clamp(separation_format_, 0, 3)];
	request.bitrate = separation_bitrate_;
	app->rvc_separation.start(std::move(request));
}

} // namespace voc::ui
} // extern "C++"
