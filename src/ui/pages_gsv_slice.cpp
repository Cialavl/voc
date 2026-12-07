#include "ui/gsv_i18n.h"
#include "ui/page_gsv_slice.h"

#include "core/fsutil.h"
#include "ui/dialog_service.h"
#include "ui/theme.h"
#include "ui/widgets.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <format>
#include <utility>

namespace voc::ui {

using namespace Mk::wg2;

namespace {

template<typename Row, typename T>
auto& bind_slice_parameter(Row& row, const char* title, T& value, const char* format) {
	auto& label = row.template at<Id("label")>();
	label.text = title;
	sizeOf(label).fixedWEm = 12.0f;
	auto& control = row.template at<Id("value")>();
	control.value = &value;
	control.format = format;
	setStretch(control, 1.0f);
	return control;
}

template<typename Row, typename T>
auto& bind_slice_slider(Row& row, const char* title, T& value, T minimum, T maximum, const char* format) {
	auto& slider = bind_slice_parameter(row, title, value, format);
	slider.mn = minimum;
	slider.mx = maximum;
	return slider;
}

} // namespace

GsvSlicePanel::GsvSlicePanel(App& app) : app_(app), output_(path_join(path_join(app.cfg.output_dir, "gsv"), "slice")) {
	auto& form = panel_.child.at<Id("sliceForm")>();
	auto& title = form.at<Id("sliceTitle")>();
	title.title = gsv_caption("音频切片", "语音切分");
	title.subtitle = gsv_caption("按静音切分素材，输出 32 kHz 单声道 WAV。");
	const auto select_input = [this](const std::string& path) { if (!path.empty()) input_ = path; };
	auto& input = form.at<Id("sliceInput")>();
	input.label = gsv_caption("输入音频或目录", "音频自动切分输入路径，可文件可文件夹");
	input.valueFn = [this] { return input_; };
	input.openLabel = gsv_caption("选目录");
	input.onOpen = [select_input] { dialogs().pick_folder(select_input, gsv_caption("选择输入目录")); };
	input.onBrowse = [select_input] {
		dialogs().pick_file(select_input, gsv_caption("选择待切片的音频"), {
			{gsv_caption("音频文件"), "*.wav;*.wave;*.flac;*.mp3;*.m4a;*.aac;*.wma"}, {gsv_caption("所有文件"), "*.*"}});
	};
	auto& output = form.at<Id("sliceOutput")>();
	output.label = gsv_caption("输出目录", "切分后的子音频的输出根目录");
	output.valueFn = [this] { return output_; };
	output.onOpen = [this] { app_.open_path(output_); };
	output.onBrowse = [this] {
		dialogs().pick_folder([this](const std::string& path) { if (!path.empty()) output_ = path; }, gsv_caption("选择切片输出目录"));
	};
	bind_slice_parameter(form.at<Id("threshold")>(), gsv_caption("静音阈值 (dB)"), options_.threshold_db, "%d");
	bind_slice_parameter(form.at<Id("minLength")>(), gsv_caption("最短切片 (ms)"), options_.min_length_ms, "%d");
	bind_slice_parameter(form.at<Id("minInterval")>(), gsv_caption("最短静音 (ms)"), options_.min_interval_ms, "%d");
	bind_slice_parameter(form.at<Id("hop")>(), gsv_caption("分析步长 (ms)"), options_.hop_ms, "%d");
	bind_slice_parameter(form.at<Id("maxSilence")>(), gsv_caption("保留静音上限 (ms)"), options_.max_silence_ms, "%d");
	bind_slice_slider(form.at<Id("peak")>(), gsv_caption("归一化峰值"), peak_, 0.0f, 1.0f, "%.2f").onChange =
		[this](float value) { peak_ = std::round(value * 20.0f) / 20.0f; };
	bind_slice_slider(form.at<Id("alpha")>(), gsv_caption("归一化混合比例"), alpha_, 0.0f, 1.0f, "%.2f").onChange =
		[this](float value) { alpha_ = std::round(value * 20.0f) / 20.0f; };
	bind_slice_slider(form.at<Id("workers")>(), gsv_caption("并行线程", "切割使用的进程数"), options_.n_process, 1, 32, "%d");
	auto& actions = form.at<Id("sliceActions")>();
	actions.at<Id("sliceRun")>().label = gsv_caption("开始切片", "语音切分");
	actions.at<Id("sliceRun")>().onClick = [this] { start(); };
	actions.at<Id("sliceCancel")>().label = gsv_caption("取消");
	actions.at<Id("sliceCancel")>().onClick = [this] { cancel(); };
}

void GsvSlicePanel::start() {
	if (input_.empty() || output_.empty()) return;
	if (worker_.joinable()) worker_.join();
	auto request = options_;
	request.input = to_path(input_);
	request.output = to_path(output_);
	request.peak = std::round(static_cast<double>(peak_) * 100.0) / 100.0;
	request.alpha = std::round(static_cast<double>(alpha_) * 100.0) / 100.0;
	{
		std::scoped_lock lock(mutex_);
		status_ = {.running = true, .message = gsv_caption("正在扫描输入")};
	}
	try {
		worker_ = std::jthread([this, request = std::move(request)](std::stop_token stop) {
			try {
				const auto result = gsv::train::run_slice_audio(request, stop, [this](const gsv::train::SliceProgress& event) {
					std::scoped_lock lock(mutex_);
					status_.finished = event.finished;
					status_.total = event.total;
					if (!event.error.empty()) {
						const auto name = event.file.filename().u8string();
						status_.last_error = std::string(name.begin(), name.end()) + "  " + event.error;
					}
				});
				std::scoped_lock lock(mutex_);
				status_.running = false;
				status_.message = gsv_format("{} · 成功 {} 个文件 · 输出 {} 段 · 失败 {} 个文件",
					result.cancelled ? gsv_caption("已取消") : gsv_caption("切片结束"), result.files, result.slices, result.failed);
			} catch (const std::exception& error) {
				std::scoped_lock lock(mutex_);
				status_.running = false;
				status_.message = gsv_caption("切片失败");
				status_.last_error = error.what();
			}
		});
	} catch (const std::exception& error) {
		std::scoped_lock lock(mutex_);
		status_.running = false;
		status_.message = gsv_caption("无法启动切片任务");
		status_.last_error = error.what();
	}
}

void GsvSlicePanel::cancel() {
	std::scoped_lock lock(mutex_);
	if (!status_.running) return;
	status_.cancelling = true;
	worker_.request_stop();
}

void GsvSlicePanel::draw(const Rect& rect) {
	const float fs = metrics::fontSize();
	style_card(panel_, fs);
	auto& scroll = panel_.child;
	scroll.height = std::max(0.0f, rect.h - fs * 2.0f);
	scroll.border = false;   // 外层已有 Card，避免卡片里再套一圈边框
	scroll.padding = Vec2{fs * 0.6f, fs * 0.4f};
	auto& form = scroll.at<Id("sliceForm")>();
	form.spacing = fs * 0.45f;
	Status state;
	{
		std::scoped_lock lock(mutex_);
		state = status_;
	}
	if (state.running) requestFrame();
	setEnabled(form.at<Id("sliceInput")>(), !state.running);
	setEnabled(form.at<Id("sliceOutput")>(), !state.running);
	auto& actions = form.at<Id("sliceActions")>();
	actions.spacing = fs * 0.6f;
	setEnabled(actions.at<Id("sliceRun")>(), !state.running && !input_.empty() && !output_.empty());
	setEnabled(actions.at<Id("sliceCancel")>(), state.running && !state.cancelling);
	auto& progress = form.at<Id("sliceProgress")>();
	const float fraction = state.total ? static_cast<float>(state.finished) / static_cast<float>(state.total) : 0.0f;
	progress.fractionFn = [fraction] { return fraction; };
	progress.overlay = state.total ? std::format("{} / {}", state.finished, state.total) : "";
	setVisible(progress, state.total != 0);
	auto& status = form.at<Id("sliceStatus")>();
	status.text = state.running ? (state.cancelling ? gsv_caption("正在取消") : state.total ? gsv_caption("正在切片") : state.message) : state.message;
	if (!state.last_error.empty()) status.text += "\n" + state.last_error;
	layout(panel_, rect);
}

} // namespace voc::ui
