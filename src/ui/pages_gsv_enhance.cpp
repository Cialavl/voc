#include "ui/gsv_i18n.h"
#include "ui/page_gsv_enhance.h"

#include "core/fsutil.h"
#include "ui/dialog_service.h"
#include "ui/theme.h"
#include "ui/widgets.h"

#include <algorithm>
#include <cctype>
#include <exception>
#include <format>
#include <utility>

namespace voc::ui {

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

void set_folder_row(auto& row, App& app, const char* label, std::string& path, bool open = true) {
	row.label = label;
	row.valueFn = [&path] { return path; };
	row.showOpen = open;
	row.onOpen = [&app, &path] { app.open_path(path); };
	row.onBrowse = [label, &path] {
		dialogs().pick_folder([&path](const std::string& chosen) { if (!chosen.empty()) path = chosen; }, label);
	};
}

void set_model_row(auto& row, const char* label, std::string& path, const char* hint,
	std::vector<FileDialog::Filter> filters, std::function<void()> on_change = {}) {
	row.label = label;
	row.showOpen = false;
	row.valueFn = [&path, hint] { return path.empty() ? std::string(hint) : path; };
	row.onBrowse = [label, &path, filters = std::move(filters), on_change = std::move(on_change)] {
		dialogs().pick_file([&path, on_change](const std::string& chosen) {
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

GsvEnhancePanel::GsvEnhancePanel(App& app) : app_(app),
	models_dir_(app.cfg.gsv_uvr.empty() ? path_join(app.cfg.gsv_root, "out/models/uvr") : app.cfg.gsv_uvr),
	vocal_dir_(path_join(path_join(path_join(app.cfg.output_dir, "gsv"), "uvr"), "vocal")),
	instrument_dir_(path_join(path_join(path_join(app.cfg.output_dir, "gsv"), "uvr"), "instrument")),
	denoise_dir_(path_join(path_join(app.cfg.output_dir, "gsv"), "denoise")) {
	const auto default_denoise = path_join(app.cfg.gsv_root, "out/models/denoise/pytorch_model.bin");
	if (path_exists(default_denoise)) denoise_weight_ = default_denoise;
	auto& form = panel_.child.at<Id("enhanceForm")>();
	auto& input = form.at<Id("input")>();
	input.label = gsv_caption("输入音频或目录", "音频自动切分输入路径，可文件可文件夹");
	input.openLabel = gsv_caption("选目录");
	input.valueFn = [this] {
		const auto& paths = uvr_ ? uvr_inputs_ : denoise_inputs_;
		if (paths.empty()) return std::string{};
		return paths.size() == 1 ? paths.front() : gsv_format("已选择 {} 个文件", paths.size());
	};
	input.onOpen = [this] {
		auto& paths = uvr_ ? uvr_inputs_ : denoise_inputs_;
		dialogs().pick_folder([&paths](const std::string& chosen) { if (!chosen.empty()) paths = {chosen}; }, gsv_caption("选择输入目录"));
	};
	input.onBrowse = [this] {
		auto& paths = uvr_ ? uvr_inputs_ : denoise_inputs_;
		dialogs().pick_files([&paths](std::vector<std::string> chosen) { if (!chosen.empty()) paths = std::move(chosen); },
			gsv_caption("选择输入音频"), {{gsv_caption("音频文件"), "*.wav;*.wave;*.flac;*.mp3;*.m4a;*.aac;*.wma"}, {gsv_caption("所有文件"), "*.*"}});
	};
	set_folder_row(form.at<Id("modelsDirectory")>(), app_, gsv_caption("UVR5 模型目录"), models_dir_, false);
	auto& models = form.at<Id("enhanceModels")>();
	models.at<Id("presetLabel")>().text = gsv_caption("模型预设");
	models.at<Id("preset")>().current = &preset_;
	setStretch(models.at<Id("preset")>(), 1.0f);
	models.at<Id("refresh")>().label = gsv_caption("刷新", "刷新模型路径");
	models.at<Id("refresh")>().onClick = [this] { scan_pending_ = true; };
	set_model_row(form.at<Id("uvrWeight")>(), gsv_caption("UVR5 权重"), uvr_weight_, gsv_caption("选择 .pth、.ckpt 或 .onnx"),
		{{gsv_caption("UVR5 权重"), "*.pth;*.ckpt;*.onnx"}, {gsv_caption("所有文件"), "*.*"}}, [this] { preset_ = 0; });
	set_model_row(form.at<Id("roformerConfig")>(), gsv_caption("Roformer 配置"), config_, gsv_caption("自动读取同名 YAML"),
		{{gsv_caption("YAML 配置"), "*.yaml;*.yml"}});
	set_model_row(form.at<Id("denoiseWeight")>(), gsv_caption("FRCRN 权重"), denoise_weight_, gsv_caption("选择 pytorch_model.bin"),
		{{gsv_caption("FRCRN 权重"), "*.bin;*.pth;*.pt"}, {gsv_caption("所有文件"), "*.*"}});
	auto& stems = form.at<Id("enhanceStems")>();
	stems.at<Id("vocal")>().name = gsv_caption("输出人声或主轨");
	stems.at<Id("vocal")>().checked = &write_vocal_;
	stems.at<Id("instrument")>().name = gsv_caption("输出伴奏或残差");
	stems.at<Id("instrument")>().checked = &write_instrument_;
	set_folder_row(form.at<Id("vocalOutput")>(), app_, gsv_caption("人声或主轨输出"), vocal_dir_);
	set_folder_row(form.at<Id("instrumentOutput")>(), app_, gsv_caption("伴奏或残差输出"), instrument_dir_);
	set_folder_row(form.at<Id("denoiseOutput")>(), app_, gsv_caption("降噪输出目录"), denoise_dir_);
	auto& parameters = form.at<Id("enhanceParameters")>();
	parameters.at<Id("deviceLabel")>().text = gsv_caption("设备");
	parameters.at<Id("device")>().items = kDevices;
	setStretch(parameters.at<Id("device")>(), 1.0f);
	parameters.at<Id("formatLabel")>().text = gsv_caption("输出格式", "导出文件格式");
	auto& format = parameters.at<Id("format")>();
	format.items = kFormats;
	format.count = 4;
	format.current = &format_;
	setStretch(format, 1.0f);
	auto& quality = form.at<Id("enhanceQuality")>();
	quality.at<Id("aggressionLabel")>().text = gsv_caption("分离强度");
	quality.at<Id("bitrateLabel")>().text = gsv_caption("输出码率");
	set_slider(quality.at<Id("aggression")>(), aggression_, 0, 20, "%d");
	set_slider(quality.at<Id("bitrate")>(), bitrate_, 32, 320, "%d kbps");
	auto& actions = form.at<Id("enhanceActions")>();
	actions.at<Id("run")>().onClick = [this] { start(); };
	actions.at<Id("cancel")>().label = gsv_caption("取消");
	actions.at<Id("cancel")>().onClick = [this] { cancel(); };
}

void GsvEnhancePanel::refresh_presets() {
	const bool same_dir = models_dir_ == scanned_dir_;
	const auto previous = preset_path() ? *preset_path() : std::filesystem::path{};
	scanned_dir_ = models_dir_;
	scan_pending_ = false;
	preset_error_.clear();
	try {
		presets_ = gsv::train::list_uvr_presets(to_path(models_dir_));
	} catch (const std::exception& error) {
		presets_.clear();
		preset_error_ = error.what();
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

const std::filesystem::path* GsvEnhancePanel::preset_path() const {
	if (preset_ < 1 || static_cast<std::size_t>(preset_) > presets_.size()) return nullptr;
	return &presets_[static_cast<std::size_t>(preset_ - 1)].path;
}

void GsvEnhancePanel::start() {
	if (worker_.joinable()) worker_.join();
	const bool uvr = uvr_;
	const auto& paths = uvr ? uvr_inputs_ : denoise_inputs_;
	gsv::train::UvrOptions uvr_request;
	gsv::train::DenoiseOptions denoise_request;
	{
		std::scoped_lock lock(mutex_);
		status_ = {.running = true, .uvr = uvr, .message = gsv_caption("正在扫描输入")};
	}
	try {
		if (uvr) {
			for (const auto& path : paths) uvr_request.inputs.push_back(to_path(path));
			uvr_request.weights = preset_path() ? *preset_path() : to_path(uvr_weight_);
			if (weight_extension(uvr_request.weights) == ".ckpt") uvr_request.config = to_path(config_);
			if (write_vocal_) uvr_request.vocal_dir = to_path(vocal_dir_);
			if (write_instrument_) uvr_request.instrument_dir = to_path(instrument_dir_);
			uvr_request.device = kDeviceValues[uvr_device_];
			uvr_request.format = kFormatValues[format_];
			uvr_request.bitrate = bitrate_;
			uvr_request.aggression = preset_path() ? 10 : aggression_;
		} else {
			for (const auto& path : paths) denoise_request.inputs.push_back(to_path(path));
			denoise_request.weights = to_path(denoise_weight_);
			denoise_request.output = to_path(denoise_dir_);
			denoise_request.device = kDeviceValues[denoise_device_];
		}
		worker_ = std::jthread([this, uvr, uvr_request = std::move(uvr_request),
			denoise_request = std::move(denoise_request)](std::stop_token stop) {
			try {
				const auto progress = [this](const gsv::train::AudioBatchProgress& event) {
					std::scoped_lock lock(mutex_);
					status_.finished = event.finished;
					status_.total = event.total;
					status_.message = event.file.empty() ? gsv_caption("正在加载模型") : utf8_path(event.file.filename());
					if (!event.error.empty()) status_.last_error = status_.message + "  " + event.error;
				};
				const auto result = uvr ? gsv::train::run_uvr(uvr_request, stop, progress)
					: gsv::train::run_denoise(denoise_request, stop, progress);
				std::scoped_lock lock(mutex_);
				status_.running = false;
				status_.message = gsv_format("{} · 成功 {} 个文件 · 输出 {} 轨 · 失败 {} 个文件",
					result.cancelled ? gsv_caption("已取消") : gsv_caption("处理结束"), result.succeeded, result.outputs, result.failed);
			} catch (const std::exception& error) {
				std::scoped_lock lock(mutex_);
				status_.running = false;
				status_.message = gsv_caption("处理失败");
				status_.last_error = error.what();
			}
		});
	} catch (const std::exception& error) {
		std::scoped_lock lock(mutex_);
		status_.running = false;
		status_.message = gsv_caption("无法启动任务");
		status_.last_error = error.what();
	}
}

void GsvEnhancePanel::cancel() {
	std::scoped_lock lock(mutex_);
	if (!status_.running) return;
	status_.cancelling = true;
	worker_.request_stop();
}

void GsvEnhancePanel::draw(const Rect& rect, bool uvr) {
	uvr_ = uvr;
	if (uvr && (scan_pending_ || models_dir_ != scanned_dir_)) refresh_presets();
	Status state;
	{
		std::scoped_lock lock(mutex_);
		state = status_;
	}
	const bool active_tab = state.uvr == uvr;
	if (state.running) requestFrame();
	const float fs = metrics::fontSize();
	style_card(panel_, fs);
	auto& scroll = panel_.child;
	scroll.height = std::max(0.0f, rect.h - fs * 2.0f);
	scroll.border = false;   // 外层已有 Card，避免卡片里再套一圈边框
	scroll.padding = Vec2{fs * 0.6f, fs * 0.4f};
	auto& form = scroll.at<Id("enhanceForm")>();
	form.spacing = fs * 0.4f;
	auto& title = form.at<Id("title")>();
	title.title = uvr ? gsv_caption("UVR5 人声分离", "伴奏人声分离&去混响&去回声") : gsv_caption("FRCRN 降噪");
	title.subtitle = uvr ? gsv_caption("分离人声与伴奏，或输出去混响后的主轨与残差。") : gsv_caption("输出 16 kHz 单声道 PCM16 WAV。");
	auto& models = form.at<Id("enhanceModels")>();
	auto& preset = models.at<Id("preset")>();
	preset.items = preset_names_.data();
	preset.count = static_cast<int>(preset_names_.size());
	const auto weight = preset_path() ? *preset_path() : to_path(uvr_weight_);
	const auto extension = weight_extension(weight);
	std::error_code ec;
	const bool onnx = extension == ".onnx" || (preset_path() && std::filesystem::is_directory(weight, ec));
	const bool roformer = extension == ".ckpt";
	if (!onnx && uvr_device_ == 2) uvr_device_ = 0;
	setVisible(form.at<Id("modelsDirectory")>(), uvr);
	setVisible(models, uvr);
	setVisible(form.at<Id("uvrWeight")>(), uvr && !preset_path());
	setVisible(form.at<Id("roformerConfig")>(), uvr && roformer);
	setVisible(form.at<Id("denoiseWeight")>(), !uvr);
	auto& stems = form.at<Id("enhanceStems")>();
	setVisible(stems, uvr);
	setEnabled(stems, !state.running);
	setVisible(form.at<Id("vocalOutput")>(), uvr && write_vocal_);
	setVisible(form.at<Id("instrumentOutput")>(), uvr && write_instrument_);
	setVisible(form.at<Id("denoiseOutput")>(), !uvr);
	auto& parameters = form.at<Id("enhanceParameters")>();
	auto& device = parameters.at<Id("device")>();
	device.current = uvr ? &uvr_device_ : &denoise_device_;
	device.count = uvr && onnx ? 3 : 2;
	setVisible(parameters.at<Id("formatLabel")>(), uvr);
	setVisible(parameters.at<Id("format")>(), uvr);
	auto& quality = form.at<Id("enhanceQuality")>();
	const bool has_aggression = uvr && !preset_path() && !onnx && !roformer;
	const bool has_bitrate = uvr && format_ >= 2;
	setVisible(quality, has_aggression || has_bitrate);
	setVisible(quality.at<Id("aggressionLabel")>(), has_aggression);
	setVisible(quality.at<Id("aggression")>(), has_aggression);
	setVisible(quality.at<Id("bitrateLabel")>(), has_bitrate);
	setVisible(quality.at<Id("bitrate")>(), has_bitrate);
	setEnabled(form.at<Id("input")>(), !state.running);
	setEnabled(form.at<Id("modelsDirectory")>(), !state.running);
	setEnabled(form.at<Id("uvrWeight")>(), !state.running);
	setEnabled(form.at<Id("roformerConfig")>(), !state.running);
	setEnabled(form.at<Id("denoiseWeight")>(), !state.running);
	setEnabled(form.at<Id("vocalOutput")>(), !state.running);
	setEnabled(form.at<Id("instrumentOutput")>(), !state.running);
	setEnabled(form.at<Id("denoiseOutput")>(), !state.running);
	setEnabled(models, !state.running);
	setEnabled(parameters, !state.running);
	setEnabled(quality, !state.running);
	auto& actions = form.at<Id("enhanceActions")>();
	actions.at<Id("run")>().label = uvr ? gsv_caption("开始分离") : gsv_caption("开始降噪", "语音降噪");
	const bool ready = uvr ? !uvr_inputs_.empty() && !weight.empty() &&
		((write_vocal_ && !vocal_dir_.empty()) || (write_instrument_ && !instrument_dir_.empty()))
		: !denoise_inputs_.empty() && !denoise_weight_.empty() && !denoise_dir_.empty();
	setEnabled(actions.at<Id("run")>(), ready && !state.running);
	setEnabled(actions.at<Id("cancel")>(), active_tab && state.running && !state.cancelling);
	auto& progress = form.at<Id("progress")>();
	const float fraction = state.total ? static_cast<float>(state.finished) / static_cast<float>(state.total) : 0.0f;
	progress.fractionFn = [fraction] { return fraction; };
	progress.overlay = std::format("{} / {}", state.finished, state.total);
	setVisible(progress, active_tab && state.total != 0);
	auto& status = form.at<Id("status")>();
	status.text = active_tab ? (state.cancelling && state.running ? gsv_caption("正在取消") : state.message) :
		(state.running ? (state.uvr ? gsv_caption("UVR5 正在运行") : gsv_caption("FRCRN 正在运行")) : "");
	if (active_tab && !state.last_error.empty()) status.text += "\n" + state.last_error;
	if (uvr && !preset_error_.empty()) status.text += "\n" + preset_error_;
	layout(panel_, rect);
}

} // namespace voc::ui
