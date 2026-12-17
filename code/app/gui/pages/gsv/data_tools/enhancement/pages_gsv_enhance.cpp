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

void set_slider(auto& slider, int& value, int minimum, int maximum, const char* format) {
	slider.value = &value;
	slider.mn = minimum;
	slider.mx = maximum;
	slider.format = format;
	setStretch(slider, 1.0f);
}

} // namespace

void GsvEnhancePanel::connect(DialogService& dialogs) {
    auto& app = prefs_;
    auto& form = ui["enhanceScroll"_id]["enhanceForm"_id];
	auto& input = form["input"_id];
	field_ui::title(input) = gsv_caption("输入音频或目录", "音频自动切分输入路径，可文件可文件夹");
	field_ui::value(input).valueFn = [this, &input] {
		const auto& paths = input.paths(uvr_);
		if (paths.empty()) return std::string{};
		return paths.size() == 1 ? paths.front() : gsv_format("已选择 {} 个文件", paths.size());
	};
	input.ui["content"_id]["folder"_id].onClick = [this, &dialogs, &input] {
		auto& paths = input.paths(uvr_);
		dialogs.pick_folder([&paths](const std::string& chosen) { if (!chosen.empty()) paths = {chosen}; }, gsv_caption("选择输入目录"));
	};
	field_ui::browse(input).onClick = [this, &dialogs, &input] {
		auto& paths = input.paths(uvr_);
		dialogs.pick_files([&paths](std::vector<std::string> chosen) { if (!chosen.empty()) paths = std::move(chosen); },
			gsv_caption("选择输入音频"), {{gsv_caption("音频文件"), "*.wav;*.wave;*.flac;*.mp3;*.m4a;*.aac;*.wma"}, {gsv_caption("所有文件"), "*.*"}});
	};
	auto& directory = form["modelsDirectory"_id];
	directory.folder(dialogs, gsv_caption("UVR5 模型目录"));
	directory.defaultPath = [&app] { return app.cfg.gsv_uvr.empty() ? app.models.automatic.gsv_uvr : app.cfg.gsv_uvr; };
	auto& models = form["enhanceModels"_id];
	auto& picker = models["preset"_id];
	picker.name = "##uvrPreset";
	setStretch(picker, 1.0f);
	models["refresh"_id].onClick([&picker] { picker.rescan = true; });
	auto& weight = form["uvrWeight"_id];
	weight.file(dialogs, gsv_caption("UVR5 权重"), "*.pth;*.ckpt;*.onnx");
	field_ui::value(weight).valueFn = [&weight] { return weight.override_path.value_or(gsv_caption("选择 .pth、.ckpt 或 .onnx")); };
	auto& config = form["roformerConfig"_id];
	config.file(dialogs, gsv_caption("Roformer 配置"), "*.yaml;*.yml");
	field_ui::value(config).valueFn = [&config] { return config.override_path.value_or(gsv_caption("自动读取同名 YAML")); };
	config.allow_clear(gsv_caption("清空"));
	auto& denoise = form["denoiseWeight"_id];
	denoise.file(dialogs, gsv_caption("FRCRN 权重"), "*.bin;*.pth;*.pt");
	denoise.defaultPath = [&app] { return app.models.denoise_available ? app.models.denoise : std::string{}; };
	field_ui::value(denoise).valueFn = [&denoise] {
		auto path = denoise.path();
		return path.empty() ? std::string(gsv_caption("选择 pytorch_model.bin")) : path;
	};
	auto& stems = form["enhanceStems"_id];
	stems["vocal"_id].name = gsv_caption("输出人声或主轨");
	stems["vocal"_id].checked = &write_vocal_;
	stems["instrument"_id].name = gsv_caption("输出伴奏或残差");
	stems["instrument"_id].checked = &write_instrument_;
	auto bind_output = [&](auto& row, const char* title, const char* subdir) {
		row.folder(dialogs, app.log, app.feedback, title);
		row.defaultPath = [&app, subdir] { return path_join(app.cfg.output_dir, subdir); };
	};
	bind_output(form["vocalOutput"_id], gsv_caption("人声或主轨输出"), "gsv/uvr/vocal");
	bind_output(form["instrumentOutput"_id], gsv_caption("伴奏或残差输出"), "gsv/uvr/instrument");
	bind_output(form["denoiseOutput"_id], gsv_caption("降噪输出目录"), "gsv/denoise");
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

void GsvEnhancePanel::leave_presets() {
    ui["enhanceScroll"_id]["enhanceForm"_id]["enhanceModels"_id]["preset"_id].cancel();
}

void EnhancementPresets::cancel() {
    if (!submitted) return;
    scan->cancel();
    submitted.reset();
}

void EnhancementPresets::refresh(const std::string& directory, bool manual) {
    if (std::exchange(rescan, false) || (submitted ? submitted : scanned) != directory) {
        submitted = directory;
        error.clear();
        scan->submit([directory](std::stop_token stop) {
            return gsv::train::list_uvr_presets(to_path(directory), stop);
        });
    }
    if (!submitted) return;
	auto outcome = scan->poll();
	if (!outcome) return;
	const bool same_dir = scanned == submitted;
	const auto* selected = current();
	const auto previous = selected ? selected->path : std::filesystem::path{};
	scanned = std::exchange(submitted, std::nullopt);
	if (outcome->first) presets = std::move(*outcome->first);
	else try {
		std::rethrow_exception(outcome->second);
	} catch (const std::exception& exception) {
		error = exception.what();
	} catch (...) {
		error = gsv_caption("模型预设扫描失败");
	}
	if (!outcome->first) {
		if (same_dir) return;
		presets.clear();
	}
	index = 0;
	std::vector<std::string> labels = {gsv_caption("手动选择权重")};
	for (const auto& item : presets) {
		if (same_dir && item.path == previous) index = static_cast<int>(labels.size());
		labels.push_back(item.name + "  ·  " + utf8_path(item.path.lexically_relative(to_path(directory))));
	}
	if (!same_dir && !manual && !presets.empty()) index = 1;
    items = std::move(labels);
}

const gsv::train::UvrPreset* EnhancementPresets::current() const {
    if (index < 1 || static_cast<std::size_t>(index) > presets.size()) return nullptr;
    return &presets[static_cast<std::size_t>(index - 1)];
}

void GsvEnhancePanel::start() {
	const bool uvr = uvr_;
	auto& form = ui["enhanceScroll"_id]["enhanceForm"_id];
	auto& picker = form["enhanceModels"_id]["preset"_id];
	const auto& paths = form["input"_id].paths(uvr);
	gsv::train::UvrOptions uvr_request;
	gsv::train::DenoiseOptions denoise_request;
	try {
		if (uvr) {
			if (picker.rescan || picker.submitted || picker.scanned != form["modelsDirectory"_id].path()) return;
			const auto* preset = picker.current();
			for (const auto& path : paths) uvr_request.inputs.push_back(to_path(path));
			uvr_request.weights = preset ? preset->path : to_path(form["uvrWeight"_id].path());
			if (weight_extension(uvr_request.weights) == ".ckpt") uvr_request.config = to_path(form["roformerConfig"_id].path());
			if (write_vocal_) uvr_request.vocal_dir = to_path(form["vocalOutput"_id].path());
			if (write_instrument_) uvr_request.instrument_dir = to_path(form["instrumentOutput"_id].path());
			uvr_request.device = kDeviceValues[uvr_device_];
			uvr_request.format = kFormatValues[format_];
			uvr_request.bitrate = bitrate_;
			uvr_request.aggression = preset ? 10 : aggression_;
		} else {
			for (const auto& path : paths) denoise_request.inputs.push_back(to_path(path));
			denoise_request.weights = to_path(form["denoiseWeight"_id].path());
			denoise_request.output = to_path(form["denoiseOutput"_id].path());
			denoise_request.device = kDeviceValues[denoise_device_];
		}
		job_->start(uvr, std::move(uvr_request), std::move(denoise_request));
    } catch (const std::exception& error) { job_->fail(error.what()); }
}

void GsvEnhancePanel::cancel() { job_->cancel(); }

void GsvEnhancePanel::refresh(const Rect& rect, bool uvr) {
	uvr_ = uvr;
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
	auto& picker = models["preset"_id];
	const auto directory = form["modelsDirectory"_id].path();
	if (uvr) picker.refresh(directory, form["uvrWeight"_id].override_path.has_value());
	else picker.cancel();
	setEnabled(picker, !picker.submitted);
	const auto* selected = picker.scanned == directory ? picker.current() : nullptr;
	const auto weight = selected ? selected->path : to_path(form["uvrWeight"_id].path());
	const auto extension = weight_extension(weight);
	const bool onnx = extension == ".onnx" || (selected && selected->directory);
	const bool roformer = extension == ".ckpt";
	if (!picker.submitted && !onnx && uvr_device_ == 2) uvr_device_ = 0;
	setVisible(form.at<mk::Id("modelsDirectory")>(), uvr);
	setVisible(models, uvr);
	setVisible(form.at<mk::Id("uvrWeight")>(), uvr && !selected);
	setVisible(form.at<mk::Id("roformerConfig")>(), uvr && roformer);
	setVisible(form.at<mk::Id("denoiseWeight")>(), !uvr);
	auto& stems = form["enhanceStems"_id];
	setVisible(stems, uvr);
	setEnabled(stems, !state.running);
	setVisible(form.at<mk::Id("vocalOutput")>(), uvr && write_vocal_);
	setVisible(form.at<mk::Id("instrumentOutput")>(), uvr && write_instrument_);
	setVisible(form.at<mk::Id("denoiseOutput")>(), !uvr);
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
	setEnabled(form.at<mk::Id("input")>(), !state.running);
	setEnabled(form.at<mk::Id("modelsDirectory")>(), !state.running);
	setEnabled(form.at<mk::Id("uvrWeight")>(), !state.running);
	setEnabled(form.at<mk::Id("roformerConfig")>(), !state.running);
	setEnabled(form.at<mk::Id("denoiseWeight")>(), !state.running);
	setEnabled(form.at<mk::Id("vocalOutput")>(), !state.running);
	setEnabled(form.at<mk::Id("instrumentOutput")>(), !state.running);
	setEnabled(form.at<mk::Id("denoiseOutput")>(), !state.running);
	setEnabled(models, !state.running);
	setEnabled(parameters, !state.running);
	setEnabled(quality, !state.running);
	auto& actions = form["enhanceActions"_id];
	actions["run"_id].label = uvr ? gsv_caption("开始分离") : gsv_caption("开始降噪", "语音降噪");
	const bool ready = uvr ? !form["input"_id].separation.empty() && !weight.empty() &&
		((write_vocal_ && !form["vocalOutput"_id].path().empty()) || (write_instrument_ && !form["instrumentOutput"_id].path().empty()))
		: !form["input"_id].denoise.empty() && !form["denoiseWeight"_id].path().empty() && !form["denoiseOutput"_id].path().empty();
	setEnabled(actions["run"_id], ready && !state.running && (!uvr || !picker.submitted));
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
	if (uvr && !picker.error.empty()) message += "\n" + picker.error;
	if (uvr && picker.submitted) message += "\n" + std::string(gsv_caption("正在扫描模型预设"));
	status.text = std::move(message);
}

} // namespace voc::ui
