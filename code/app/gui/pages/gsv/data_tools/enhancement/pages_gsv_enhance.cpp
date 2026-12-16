import std;
import mkui;
import voc.gui.components;
import voc.gui.pages.gsv.data_tools.enhancement.page_gsv_enhance;
import voc.gui.pages.gsv.gsv_i18n;
import voc.gui.platform;
import voc.gui.theme;

import voc.foundation.paths;

namespace voc::ui {
using Mk::ui::operator""_id;

using namespace Mk::wg2;

namespace {

constexpr const char* kDevices[] = {"CPU", "CUDA", "DirectML"};
constexpr const char* kDeviceValues[] = {"cpu", "cuda", "dml"};
constexpr const char* kFormats[] = {"FLAC", "WAV", "MP3", "M4A"};
constexpr const char* kFormatValues[] = {"flac", "wav", "mp3", "m4a"};

std::string utf8_path(const std::filesystem::path& path) {
	const auto text = path.u8string();
	return {text.begin(), text.end()};
}

std::string weight_extension(const std::filesystem::path& path) {
	auto text = utf8_path(path.extension());
	std::ranges::transform(text, text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
	return text;
}

void set_folder_row(auto& row, voc::WorkspaceSettings& app, DialogService& dialogs, const char* label, std::string& path, bool open = true) {
	row.label = label;
	row.valueFn = [&path] { return path; };
	row.showOpen = open;
	row.onOpen = [&app, &path] { open_path(app.log, app.feedback, path); };
	row.onBrowse = [&dialogs, label, &path] {
		dialogs.pick_folder([&path](const std::string& chosen) { if (!chosen.empty()) path = chosen; }, label);
	};
}

void set_model_row(voc::WorkspaceSettings& app, DialogService& dialogs, auto& row, const char* label, std::string& path, const char* hint,
	std::vector<FileDialog::Filter> filters, std::function<void()> on_change = {}) {
	row.label = label;
	row.showOpen = false;
	row.valueFn = [&path, hint] { return path.empty() ? std::string(hint) : path; };
	row.onBrowse = [&dialogs, label, &path, filters = std::move(filters), on_change = std::move(on_change)] {
		dialogs.pick_file([&path, on_change](const std::string& chosen) {
			if (chosen.empty()) return;
			path = chosen;
			if (on_change) on_change();
		}, label, filters);
	};
}

void set_slider(auto& slider, int& value, int minimum, int maximum, const char* format) {
	slider.value = &value;
	slider.mn = minimum;
	slider.mx = maximum;
	slider.format = format;
	setStretch(slider, 1.0f);
}

} // namespace

void GsvEnhancePanel::load_defaults() {
    auto& app = prefs_;
	models_dir_ = app.cfg.gsv_uvr.empty() ? AppConfig::auto_gsv_uvr() : app.cfg.gsv_uvr;
	project_root_ = app.cfg.gsv_root;
	project_uvr_ = app.cfg.gsv_uvr;
	vocal_dir_ = path_join(path_join(path_join(app.cfg.output_dir, "gsv"), "uvr"), "vocal");
	instrument_dir_ = path_join(path_join(path_join(app.cfg.output_dir, "gsv"), "uvr"), "instrument");
	denoise_dir_ = path_join(path_join(app.cfg.output_dir, "gsv"), "denoise");
	const auto default_denoise = AppConfig::auto_denoise_model(app.cfg.gsv_root);
	if (path_exists(default_denoise)) denoise_weight_ = default_denoise;
}

void GsvEnhancePanel::connect(DialogService& dialogs) {
    ready_ = ui.events().on<WorkspaceReady>([this](const auto&) { load_defaults(); });
    auto& app = prefs_;
    auto& form = ui["enhanceScroll"_id]["enhanceForm"_id];
	auto& input = form["input"_id];
	input.label = gsv_caption("输入音频或目录", "音频自动切分输入路径，可文件可文件夹");
	input.openLabel = gsv_caption("选目录");
	input.valueFn = [this] {
		const auto& paths = uvr_ ? uvr_inputs_ : denoise_inputs_;
		if (paths.empty()) return std::string{};
		return paths.size() == 1 ? paths.front() : gsv_format("已选择 {} 个文件", paths.size());
	};
	input.onOpen = [this, &dialogs] {
		auto& paths = uvr_ ? uvr_inputs_ : denoise_inputs_;
		dialogs.pick_folder([&paths](const std::string& chosen) { if (!chosen.empty()) paths = {chosen}; }, gsv_caption("选择输入目录"));
	};
	input.onBrowse = [this, &dialogs] {
		auto& paths = uvr_ ? uvr_inputs_ : denoise_inputs_;
		dialogs.pick_files([&paths](std::vector<std::string> chosen) { if (!chosen.empty()) paths = std::move(chosen); },
			gsv_caption("选择输入音频"), {{gsv_caption("音频文件"), "*.wav;*.wave;*.flac;*.mp3;*.m4a;*.aac;*.wma"}, {gsv_caption("所有文件"), "*.*"}});
	};
	set_folder_row(form["modelsDirectory"_id], app, dialogs, gsv_caption("UVR5 模型目录"), models_dir_, false);
	auto& models = form["enhanceModels"_id];
	models["preset"_id].current = &preset_;
	setStretch(models["preset"_id], 1.0f);
	models["refresh"_id].onClick([this] { scan_pending_ = true; });
	set_model_row(app, dialogs, form["uvrWeight"_id], gsv_caption("UVR5 权重"), uvr_weight_, gsv_caption("选择 .pth、.ckpt 或 .onnx"),
		{{gsv_caption("UVR5 权重"), "*.pth;*.ckpt;*.onnx"}, {gsv_caption("所有文件"), "*.*"}}, [this] { preset_ = 0; });
	set_model_row(app, dialogs, form["roformerConfig"_id], gsv_caption("Roformer 配置"), config_, gsv_caption("自动读取同名 YAML"),
		{{gsv_caption("YAML 配置"), "*.yaml;*.yml"}});
	set_model_row(app, dialogs, form["denoiseWeight"_id], gsv_caption("FRCRN 权重"), denoise_weight_, gsv_caption("选择 pytorch_model.bin"),
		{{gsv_caption("FRCRN 权重"), "*.bin;*.pth;*.pt"}, {gsv_caption("所有文件"), "*.*"}});
	auto& stems = form["enhanceStems"_id];
	stems["vocal"_id].name = gsv_caption("输出人声或主轨");
	stems["vocal"_id].checked = &write_vocal_;
	stems["instrument"_id].name = gsv_caption("输出伴奏或残差");
	stems["instrument"_id].checked = &write_instrument_;
	set_folder_row(form["vocalOutput"_id], app, dialogs, gsv_caption("人声或主轨输出"), vocal_dir_);
	set_folder_row(form["instrumentOutput"_id], app, dialogs, gsv_caption("伴奏或残差输出"), instrument_dir_);
	set_folder_row(form["denoiseOutput"_id], app, dialogs, gsv_caption("降噪输出目录"), denoise_dir_);
	auto& parameters = form["enhanceParameters"_id];
	parameters["device"_id].items = kDevices;
	setStretch(parameters["device"_id], 1.0f);
	auto& format = parameters["format"_id];
	format.items = kFormats;
	format.count = 4;
	format.current = &format_;
	setStretch(format, 1.0f);
	auto& quality = form["enhanceQuality"_id];
	set_slider(quality["aggression"_id], aggression_, 0, 20, "%d");
	set_slider(quality["bitrate"_id], bitrate_, 32, 320, "%d kbps");
	auto& actions = form["enhanceActions"_id];
	actions["run"_id].onClick([this] { start(); });
	actions["cancel"_id].onClick([this] { cancel(); });
}

void GsvEnhancePanel::refresh_presets() {
	submitted_dir_ = models_dir_;
	scan_pending_ = false;
	preset_error_.clear();
	preset_scan_->submit([dir = models_dir_](std::stop_token stop) {
		return gsv::train::list_uvr_presets(to_path(dir), stop);
	});
}

void GsvEnhancePanel::leave_presets() {
	if (!submitted_dir_) return;
	preset_scan_->cancel();
	submitted_dir_.reset();
	scan_pending_ = true;
}

void GsvEnhancePanel::poll_presets() {
	if (!submitted_dir_) return;
	auto outcome = preset_scan_->poll();
	if (!outcome) {
		requestFrame();
		return;
	}
	const bool same_dir = scanned_dir_ == submitted_dir_;
	const auto* selected = selected_preset();
	const auto previous = selected ? selected->path : std::filesystem::path{};
	scanned_dir_ = std::exchange(submitted_dir_, std::nullopt);
	presets_.clear();
	if (outcome->first) presets_ = std::move(*outcome->first);
	else try {
		std::rethrow_exception(outcome->second);
	} catch (const std::exception& error) {
		preset_error_ = error.what();
	} catch (...) {
		preset_error_ = gsv_caption("模型预设扫描失败");
	}
	preset_ = 0;
	preset_labels_ = {gsv_caption("手动选择权重")};
	for (const auto& item : presets_) {
		if (same_dir && item.path == previous) preset_ = static_cast<int>(preset_labels_.size());
		preset_labels_.push_back(item.name + "  ·  " + utf8_path(item.path.lexically_relative(to_path(models_dir_))));
	}
	if (!same_dir && uvr_weight_.empty() && !presets_.empty()) preset_ = 1;
	preset_names_.clear();
	for (const auto& label : preset_labels_) preset_names_.push_back(label.c_str());
}

const gsv::train::UvrPreset* GsvEnhancePanel::selected_preset() const {
	if (preset_ < 1 || static_cast<std::size_t>(preset_) > presets_.size()) return nullptr;
	return &presets_[static_cast<std::size_t>(preset_ - 1)];
}

void GsvEnhancePanel::start() {
	const bool uvr = uvr_;
	const auto& paths = uvr ? uvr_inputs_ : denoise_inputs_;
	gsv::train::UvrOptions uvr_request;
	gsv::train::DenoiseOptions denoise_request;
	try {
		if (uvr) {
			if (submitted_dir_ || scanned_dir_ != models_dir_) return;
			const auto* preset = selected_preset();
			for (const auto& path : paths) uvr_request.inputs.push_back(to_path(path));
			uvr_request.weights = preset ? preset->path : to_path(uvr_weight_);
			if (weight_extension(uvr_request.weights) == ".ckpt") uvr_request.config = to_path(config_);
			if (write_vocal_) uvr_request.vocal_dir = to_path(vocal_dir_);
			if (write_instrument_) uvr_request.instrument_dir = to_path(instrument_dir_);
			uvr_request.device = kDeviceValues[uvr_device_];
			uvr_request.format = kFormatValues[format_];
			uvr_request.bitrate = bitrate_;
			uvr_request.aggression = preset ? 10 : aggression_;
		} else {
			for (const auto& path : paths) denoise_request.inputs.push_back(to_path(path));
			denoise_request.weights = to_path(denoise_weight_);
			denoise_request.output = to_path(denoise_dir_);
			denoise_request.device = kDeviceValues[denoise_device_];
		}
		job_->start(uvr, std::move(uvr_request), std::move(denoise_request));
    } catch (const std::exception& error) { job_->fail(error.what()); }
}

void GsvEnhancePanel::cancel() { job_->cancel(); }

void GsvEnhancePanel::refresh(const Rect& rect, bool uvr) {
	uvr_ = uvr;
	if (uvr) {
		if (project_root_ != prefs_.cfg.gsv_root || project_uvr_ != prefs_.cfg.gsv_uvr) {
			project_root_ = prefs_.cfg.gsv_root;
			project_uvr_ = prefs_.cfg.gsv_uvr;
			models_dir_ = project_uvr_.empty() ? AppConfig::auto_gsv_uvr() : project_uvr_;
			scan_pending_ = true;
		}
		if (scan_pending_ || (submitted_dir_ ? submitted_dir_ != models_dir_ : scanned_dir_ != models_dir_))
			refresh_presets();
		poll_presets();
	} else {
		leave_presets();
	}
	const auto state = job_->snapshot();
	const bool active_tab = state.uvr == uvr;
	if (state.running) requestFrame();
	const float fs = metrics::fontSize();
	style_card(ui.root(), fs);
	auto& scroll = ui["enhanceScroll"_id];
	scroll.height = std::max(0.0f, rect.h - fs * 2.0f);
	scroll.border = false;   // 外层已有 Card，避免卡片里再套一圈边框
	scroll.padding = Vec2{fs * 0.6f, fs * 0.4f};
	auto& form = scroll["enhanceForm"_id];
	form.spacing = fs * 0.4f;
	auto& title = form["title"_id];
	title.title = uvr ? gsv_caption("UVR5 人声分离", "伴奏人声分离&去混响&去回声") : gsv_caption("FRCRN 降噪");
	title.subtitle = uvr ? gsv_caption("分离人声与伴奏，或输出去混响后的主轨与残差。") : gsv_caption("输出 16 kHz 单声道 PCM16 WAV。");
	auto& models = form["enhanceModels"_id];
	auto& preset = models["preset"_id];
	preset.items = preset_names_.data();
	preset.count = submitted_dir_ ? 0 : static_cast<int>(preset_names_.size());
	const auto* selected = scanned_dir_ == models_dir_ ? selected_preset() : nullptr;
	const auto weight = selected ? selected->path : to_path(uvr_weight_);
	const auto extension = weight_extension(weight);
	const bool onnx = extension == ".onnx" || (selected && selected->directory);
	const bool roformer = extension == ".ckpt";
	if (!submitted_dir_ && !onnx && uvr_device_ == 2) uvr_device_ = 0;
	setVisible(form["modelsDirectory"_id], uvr);
	setVisible(models, uvr);
	setVisible(form["uvrWeight"_id], uvr && !selected);
	setVisible(form["roformerConfig"_id], uvr && roformer);
	setVisible(form["denoiseWeight"_id], !uvr);
	auto& stems = form["enhanceStems"_id];
	setVisible(stems, uvr);
	setEnabled(stems, !state.running);
	setVisible(form["vocalOutput"_id], uvr && write_vocal_);
	setVisible(form["instrumentOutput"_id], uvr && write_instrument_);
	setVisible(form["denoiseOutput"_id], !uvr);
	auto& parameters = form["enhanceParameters"_id];
	auto& device = parameters["device"_id];
	device.current = uvr ? &uvr_device_ : &denoise_device_;
	device.count = uvr && onnx ? 3 : 2;
	setVisible(parameters["formatLabel"_id], uvr);
	setVisible(parameters["format"_id], uvr);
	auto& quality = form["enhanceQuality"_id];
	const bool has_aggression = uvr && !selected && !onnx && !roformer;
	const bool has_bitrate = uvr && format_ >= 2;
	setVisible(quality, has_aggression || has_bitrate);
	setVisible(quality["aggressionLabel"_id], has_aggression);
	setVisible(quality["aggression"_id], has_aggression);
	setVisible(quality["bitrateLabel"_id], has_bitrate);
	setVisible(quality["bitrate"_id], has_bitrate);
	setEnabled(form["input"_id], !state.running);
	setEnabled(form["modelsDirectory"_id], !state.running);
	setEnabled(form["uvrWeight"_id], !state.running);
	setEnabled(form["roformerConfig"_id], !state.running);
	setEnabled(form["denoiseWeight"_id], !state.running);
	setEnabled(form["vocalOutput"_id], !state.running);
	setEnabled(form["instrumentOutput"_id], !state.running);
	setEnabled(form["denoiseOutput"_id], !state.running);
	setEnabled(models, !state.running);
	setEnabled(parameters, !state.running);
	setEnabled(quality, !state.running);
	auto& actions = form["enhanceActions"_id];
	actions["run"_id].label = uvr ? gsv_caption("开始分离") : gsv_caption("开始降噪", "语音降噪");
	const bool ready = uvr ? !uvr_inputs_.empty() && !weight.empty() &&
		((write_vocal_ && !vocal_dir_.empty()) || (write_instrument_ && !instrument_dir_.empty()))
		: !denoise_inputs_.empty() && !denoise_weight_.empty() && !denoise_dir_.empty();
	setEnabled(actions["run"_id], ready && !state.running && (!uvr || !submitted_dir_));
	setEnabled(actions["cancel"_id], active_tab && state.running && !state.cancelling);
	auto& progress = form["progress"_id];
	const float fraction = state.total ? static_cast<float>(state.finished) / static_cast<float>(state.total) : 0.0f;
	progress.value = fraction;
	progress.overlay = std::format("{} / {}", state.finished, state.total);
	setVisible(progress, active_tab && state.total != 0);
	auto& status = form["status"_id];
	std::string message = active_tab ? (state.cancelling && state.running ? gsv_caption("正在取消") : state.message) :
		(state.running ? (state.uvr ? gsv_caption("UVR5 正在运行") : gsv_caption("FRCRN 正在运行")) : "");
	if (active_tab && !state.last_error.empty()) message += "\n" + state.last_error;
	if (uvr && !preset_error_.empty()) message += "\n" + preset_error_;
	if (uvr && submitted_dir_) message += "\n" + std::string(gsv_caption("正在扫描模型预设"));
	status.text = std::move(message);
}

} // namespace voc::ui
