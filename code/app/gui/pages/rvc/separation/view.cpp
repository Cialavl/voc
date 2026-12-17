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

void SeparationPanel::init() {
	auto& col = ui["rvcSepWrap"_id]["rvcSepScroll"_id]["rvcSepCol"_id];
	col["rvcSepTitle"_id].title = "PyMSS 音源分离";
	auto& input = col["rvcSepInput"_id];
	field_ui::title(input) = "输入音频（可多选）";
	field_ui::value(input).valueFn = [&input] {
		if (input.files.size() == 1) return input.files.front();
		if (!input.files.empty()) return "已选择 " + std::to_string(input.files.size()) + " 个音频";
		return input.override_path.value_or("（未选择）");
	};
	mk::setVisible(field_ui::open(input), false);
	field_ui::browse(input).onClick = [this, &input] {
		files.pick_files([&input](std::vector<std::string> paths) {
			if (paths.empty()) return;
			input.override_path.reset();
			input.files = std::move(paths);
		}, "选择一个或多个输入音频", {{kInputFilters, kInputPatterns}});
	};
	auto& input_dir = col["rvcSepInputDir"_id];
	input_dir.onClick([this, &input] {
		files.pick_folder([&input](const std::string& path) {
			if (path.empty()) return;
			input.override_path = path;
			input.files.clear();
		}, "选择输入目录");
	});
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
	std::vector<std::string> presets{"自定义 Roformer"};
	for (const auto& item : SeparationJob::presets()) presets.emplace_back(item.id);
	preset.name = "##separationPreset";
	preset.selected = &preset.index;
	preset.items = std::move(presets);
    col["rvcSepModels"_id].folder(files, settings.log, settings.feedback, "预设模型目录", false);
    col["rvcSepWeights"_id].file(files, "模型权重", "*.ckpt");
    col["rvcSepYaml"_id].file(files, "YAML 配置（可选，同名自动读取）", "*.yaml;*.yml");
    col["rvcSepYaml"_id].allow_clear();
    col["rvcSepPrimary"_id].folder(files, settings.log, settings.feedback, "主音轨输出目录");
    col["rvcSepPrimary"_id].defaultPath = [this] {
        return path_join(path_join(settings.cfg.output_dir, "rvc"), "separation");
    };
    auto& secondary = col["rvcSepSecondary"_id];
    secondary.folder(files, settings.log, settings.feedback, "附属音轨目录（默认同主音轨）");
    secondary.defaultPath = [&col] { return col["rvcSepPrimary"_id].path(); };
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
	auto& actions = ui["rvcSepActions"_id];
	actions["rvcSepStart"_id].onClick([this] { start(); });
	actions["rvcSepOpen"_id].onClick([this, &col] { open_path(settings.log, settings.feedback, col["rvcSepPrimary"_id].path()); });
	actions["rvcSepStop"_id].onClick([this] { job->cancel(); });
}

void SeparationModels::refresh(const AppConfig& cfg) {
    if (!override_path && (uvr != cfg.gsv_uvr || rvc != cfg.rvc_root || (!scanning && !defaultPath))) {
        uvr = cfg.gsv_uvr;
        rvc = cfg.rvc_root;
        scanning = true;
        scan.submit([dir = uvr, package = rvc](std::stop_token) {
            if (!dir.empty() && is_directory(path_join(dir, "roformer"))) return path_join(dir, "roformer");
            const auto fallback = path_join(AppConfig::auto_gsv_uvr(), "roformer");
            return is_directory(fallback) ? fallback : path_join(package, "assets/pymss_weights");
        });
    }
    if (auto result = scan.poll()) {
        scanning = false;
        defaultPath = [path = result->first.value_or("")] { return path; };
    }
}

void SeparationPanel::refresh(float fs) {
	auto& col = ui["rvcSepWrap"_id]["rvcSepScroll"_id]["rvcSepCol"_id];
    auto& models = col["rvcSepModels"_id];
    models.refresh(settings.cfg);
    auto& input = col["rvcSepInput"_id];
    const int preset_index = col["rvcSepPresetRow"_id]["rvcSepPreset"_id].index;
    col.marginX = col.spacing = fs * kFormGapEm;
	auto& input_dir = col["rvcSepInputDir"_id];
	setSizeOverrides(input_dir, {.fixedH = fs * 1.8f});
	mk::setStyle(input_dir, style_secondary(pal(), fs));
	const bool busy = job->snapshot().running;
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
	const bool custom = preset_index == 0;
	auto& model_info = col["rvcSepModelInfo"_id];
	setVisible(model_info, !custom);
	if (!custom) {
		const auto& preset = SeparationJob::presets()[preset_index - 1];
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
	auto& actions = ui["rvcSepActions"_id];
	style_action_row(actions, fs);
	auto& start = actions["rvcSepStart"_id];
	start.label = busy ? "分离中…" : "开始分离";
	mk::setStyle(actions["rvcSepOpen"_id], style_secondary(pal(), fs));
	auto& stop = actions["rvcSepStop"_id];
	setEnabled(start, !busy && (!input.path().empty() || !input.files.empty()) && !col["rvcSepPrimary"_id].path().empty()
		&& (custom ? !col["rvcSepWeights"_id].path().empty() : !models.scanning && !models.path().empty()));
	setEnabled(stop, busy);
	mk::setStyle(start, style_primary(pal(), fs));
	mk::setStyle(stop, style_secondary(pal(), fs));
}

void SeparationPanel::start() {
    auto& col = ui["rvcSepWrap"_id]["rvcSepScroll"_id]["rvcSepCol"_id];
    auto& input = col["rvcSepInput"_id];
    const int preset_index = col["rvcSepPresetRow"_id]["rvcSepPreset"_id].index;
    SeparationRequest request;
	request.input = input.path();
	request.inputs = input.files;
	request.primary = col["rvcSepPrimary"_id].path();
	request.secondary = col["rvcSepSecondary"_id].path();
	if (preset_index == 0) {
		request.weights = col["rvcSepWeights"_id].path();
		request.config = col["rvcSepYaml"_id].path();
	} else {
		request.models = col["rvcSepModels"_id].path();
		request.preset_id = SeparationJob::presets()[preset_index - 1].id;
	}
	static constexpr SeparationDevice devices[] = {SeparationDevice::Cpu, SeparationDevice::Cuda,
		SeparationDevice::DirectMl};
	static constexpr SeparationFormat formats[] = {SeparationFormat::Wav, SeparationFormat::Flac,
		SeparationFormat::Mp3, SeparationFormat::M4a};
	request.device = devices[std::clamp(separation_device_, 0, 2)];
	request.device_index = settings.cfg.rvc_device_index;
	request.format = formats[std::clamp(separation_format_, 0, 3)];
	request.bitrate = separation_bitrate_;
	job->start(std::move(request));
}

} // namespace voc::ui
} // extern "C++"
