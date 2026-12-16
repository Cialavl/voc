// RVC 变声页：左侧资源/参数，右侧运行状态与日志。
// 引擎在 backend/models/torch/rvc/common（合并自 rvc_cpp），转换在 ConversionModel::start_rvc() 的后台线程里跑。
// 页面只做：路径选择 / 参数滑条 / 按钮事件 / 状态展示。
module voc.gui.pages.rvc.page_rvc;
import std;
import mkui;
import voc.gui.page_models;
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

void RvcPage::setup_separation() {
	auto& col = root["rvcParamsCard"_id]["rvcParamsBody"_id]["rvcParamsCol"_id]["rvcTabSep"_id]["rvcSepWrap"_id]["rvcSepScroll"_id]["rvcSepCol"_id];
	col["rvcSepTitle"_id].title = "PyMSS 音源分离";
	separation_models_ = model_->cfg.gsv_uvr.empty() ? std::string{} : path_join(model_->cfg.gsv_uvr, "roformer");
	if (!is_directory(separation_models_))
		separation_models_ = path_join(AppConfig::auto_gsv_uvr(), "roformer");
	if (!is_directory(separation_models_))
		separation_models_ = path_join(model_->cfg.rvc_root, "assets/pymss_weights");
	separation_primary_ = path_join(path_join(model_->cfg.output_dir, "rvc"), "separation");
	const auto file_row = [this](auto& row, std::string& value, const char* label, const char* filter) {
		row.label = label;
		row.valueFn = [&value] { return value; };
		row.showOpen = false;
		row.onBrowse = [this, &value, label, filter] {
			model_->files.pick_file([&value](const std::string& path) { value = path; }, label, {{label, filter}});
		};
	};
	const auto folder_row = [this](auto& row, std::string& value, const char* label, bool open) {
		row.label = label;
		row.valueFn = [&value] { return value; };
		row.showOpen = open;
		row.onOpen = [this, &value] { if (!value.empty()) open_path(*model_, value); };
		row.onBrowse = [this, &value, label] {
			model_->files.pick_folder([&value](const std::string& path) { value = path; }, label);
		};
	};
	auto& input = col["rvcSepInput"_id];
	input.label = "输入音频（可多选）";
	input.valueFn = [this] {
		if (separation_inputs_.size() == 1) return separation_inputs_.front();
		if (!separation_inputs_.empty()) return "已选择 " + std::to_string(separation_inputs_.size()) + " 个音频";
		return separation_input_.empty() ? std::string("（未选择）") : separation_input_;
	};
	input.showOpen = false;
	input.onBrowse = [this] {
		model_->files.pick_files([this](std::vector<std::string> paths) {
			separation_input_.clear();
			separation_inputs_ = std::move(paths);
		}, "选择一个或多个输入音频", {{kInputFilters, kInputPatterns}});
	};
	auto& input_dir = col["rvcSepInputDir"_id];
	input_dir.onClick([this] {
		model_->files.pick_folder([this](const std::string& path) {
			separation_input_ = path;
			separation_inputs_.clear();
		}, "选择输入目录");
	});
	separation_preset_items_.push_back("自定义 Roformer");
	for (const auto& preset : SeparationJob::presets()) {
		separation_preset_items_.push_back(preset.id.data());
	}
	const auto label_choice = [](auto& row, const char* text) {
		row.marginX = row.marginY = 0.0f;
		auto& label = row["caption"_id];
		label.text = text;
		label.textColor = mk::ColorSlot::TextDisabled;
		setSizeOverrides(label, {.fixedWEm = 4.5f});
		setStretch(row.template child<1>(), 1.0f);
	};
	label_choice(col["rvcSepPresetRow"_id], "分离模型");
	label_choice(col["rvcSepDeviceRow"_id], "运行设备");
	label_choice(col["rvcSepFormatRow"_id], "输出格式");
	auto& preset = col["rvcSepPresetRow"_id]["rvcSepPreset"_id];
	preset.current = &separation_preset_;
	preset.items = separation_preset_items_.data();
	preset.count = static_cast<int>(separation_preset_items_.size());
	folder_row(col["rvcSepModels"_id], separation_models_, "预设模型目录", false);
	file_row(col["rvcSepWeights"_id], separation_weights_, "模型权重", "*.ckpt");
	file_row(col["rvcSepYaml"_id], separation_yaml_, "YAML 配置（可选，同名自动读取）", "*.yaml;*.yml");
	folder_row(col["rvcSepPrimary"_id], separation_primary_, "主音轨输出目录", true);
	folder_row(col["rvcSepSecondary"_id], separation_secondary_, "附属音轨目录（默认同主音轨）", true);
	auto& device = col["rvcSepDeviceRow"_id]["rvcSepDevice"_id];
	static constexpr const char* devices[] = {"CPU", "CUDA", "DirectML（使用所选适配器）"};
	device.current = &separation_device_;
	device.items = devices;
	device.count = static_cast<int>(std::size(devices));
	auto& format = col["rvcSepFormatRow"_id]["rvcSepFormat"_id];
	static constexpr const char* formats[] = {"WAV 浮点", "FLAC 无损", "MP3", "M4A"};
	format.current = &separation_format_;
	format.items = formats;
	format.count = 4;
	auto& bitrate = col["rvcSepBitrate"_id];
	bitrate.name = "码率 (kbps)";
	bitrate.value = &separation_bitrate_;
	bitrate.mn = 32;
	bitrate.mx = 320;
	auto& actions = root["rvcParamsCard"_id]["rvcParamsBody"_id]["rvcSepActions"_id];
	actions["rvcSepStart"_id].onClick([this] { start_separation(); });
	actions["rvcSepOpen"_id].onClick([this] { open_path(*model_, path_parent(separation_primary_)); });
	actions["rvcSepStop"_id].onClick([this] { model_->rvc_separation.cancel(); });
}

void RvcPage::draw_separation(float fs) {
	auto& col = root["rvcParamsCard"_id]["rvcParamsBody"_id]["rvcParamsCol"_id]["rvcTabSep"_id]["rvcSepWrap"_id]["rvcSepScroll"_id]["rvcSepCol"_id];
	col.marginX = col.spacing = fs * kFormGapEm;
	auto& input_dir = col["rvcSepInputDir"_id];
	setSizeOverrides(input_dir, {.fixedH = fs * 1.8f});
	apply_button_style(input_dir, style_secondary(pal(), fs), fs);
	const bool busy = model_->rvc_separation.snapshot().running;
	const auto style_path = [&](auto& row) {
		setSizeOverrides(row, {.fixedHEm = 3.15f});
		setEnabled(row, !busy);
	};
	style_path(col["rvcSepInput"_id]);
	style_path(col["rvcSepModels"_id]);
	style_path(col["rvcSepWeights"_id]);
	style_path(col["rvcSepYaml"_id]);
	style_path(col["rvcSepPrimary"_id]);
	style_path(col["rvcSepSecondary"_id]);
	const bool custom = separation_preset_ == 0;
	auto& model_info = col["rvcSepModelInfo"_id];
	setVisible(model_info, !custom);
	if (!custom) {
		const auto& preset = SeparationJob::presets()[separation_preset_ - 1];
		model_info.text = std::format("底层模型 · {} | {}", preset.model_type, preset.id);
	}
	setVisible(col["rvcSepModels"_id], !custom);
	setVisible(col["rvcSepWeights"_id], custom);
	setVisible(col["rvcSepYaml"_id], custom);
	setVisible(col["rvcSepBitrate"_id], separation_format_ >= 2);
	setEnabled(input_dir, !busy);
	setEnabled(col["rvcSepPresetRow"_id], !busy);
	setEnabled(col["rvcSepDeviceRow"_id], !busy);
	setEnabled(col["rvcSepFormatRow"_id], !busy);
	setEnabled(col["rvcSepBitrate"_id], !busy);
	auto& actions = root["rvcParamsCard"_id]["rvcParamsBody"_id]["rvcSepActions"_id];
	style_action_row(actions, fs);
	auto& start = actions["rvcSepStart"_id];
	start.label = busy ? "分离中…" : "开始分离";
	apply_button_style(actions["rvcSepOpen"_id], style_secondary(pal(), fs), fs);
	auto& stop = actions["rvcSepStop"_id];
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
	request.device_index = model_->cfg.rvc_device_index;
	request.format = formats[std::clamp(separation_format_, 0, 3)];
	request.bitrate = separation_bitrate_;
	model_->rvc_separation.start(std::move(request));
}

} // namespace voc::ui
} // extern "C++"
