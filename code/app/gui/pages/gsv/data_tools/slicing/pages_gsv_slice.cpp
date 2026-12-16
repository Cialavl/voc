import std;
import mkui;
import voc.gui.components;
import voc.gui.pages.gsv.data_tools.slicing.page_gsv_slice;
import voc.gui.pages.gsv.gsv_i18n;
import voc.gui.platform;
import voc.gui.theme;

import voc.foundation.paths;

namespace voc::ui {
using Mk::ui::operator""_id;

using namespace Mk::wg2;

namespace {

template<typename Row, typename T>
auto& bind_slice_parameter(Row& row, const char* title, T& value, const char* format) {
	auto& label = row["label"_id];
	label.text = title;
	setSizeOverrides(label, {.fixedWEm = 12.0f});
	auto& control = row["value"_id];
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

void GsvSlicePanel::load_defaults() {
    auto& app = prefs_;
	output_ = path_join(path_join(app.cfg.output_dir, "gsv"), "slice");
}

void GsvSlicePanel::connect(DialogService& dialogs) {
    ready_ = ui.events().on<WorkspaceReady>([this](const auto&) { load_defaults(); });
    auto& form = ui["sliceScroll"_id]["sliceForm"_id];
	auto& title = form["sliceTitle"_id];
	title.title = gsv_caption("音频切片", "语音切分");
	title.subtitle = gsv_caption("按静音切分素材，输出 32 kHz 单声道 WAV。");
	const auto select_input = [this](const std::string& path) { if (!path.empty()) input_ = path; };
	auto& input = form["sliceInput"_id];
	input.label = gsv_caption("输入音频或目录", "音频自动切分输入路径，可文件可文件夹");
	input.valueFn = [this] { return input_; };
	input.openLabel = gsv_caption("选目录");
	input.onOpen = [this, select_input, &dialogs] { dialogs.pick_folder(select_input, gsv_caption("选择输入目录")); };
	input.onBrowse = [this, select_input, &dialogs] {
		dialogs.pick_file(select_input, gsv_caption("选择待切片的音频"), {
			{gsv_caption("音频文件"), "*.wav;*.wave;*.flac;*.mp3;*.m4a;*.aac;*.wma"}, {gsv_caption("所有文件"), "*.*"}});
	};
	auto& output = form["sliceOutput"_id];
	output.label = gsv_caption("输出目录", "切分后的子音频的输出根目录");
	output.valueFn = [this] { return output_; };
	output.onOpen = [this] { open_path(prefs_.log, prefs_.feedback, output_); };
	output.onBrowse = [this, &dialogs] {
		dialogs.pick_folder([this](const std::string& path) { if (!path.empty()) output_ = path; }, gsv_caption("选择切片输出目录"));
	};
	bind_slice_parameter(form["threshold"_id], gsv_caption("静音阈值 (dB)"), options_.threshold_db, "%d");
	bind_slice_parameter(form["minLength"_id], gsv_caption("最短切片 (ms)"), options_.min_length_ms, "%d");
	bind_slice_parameter(form["minInterval"_id], gsv_caption("最短静音 (ms)"), options_.min_interval_ms, "%d");
	bind_slice_parameter(form["hop"_id], gsv_caption("分析步长 (ms)"), options_.hop_ms, "%d");
	bind_slice_parameter(form["maxSilence"_id], gsv_caption("保留静音上限 (ms)"), options_.max_silence_ms, "%d");
	bind_slice_slider(form["peak"_id], gsv_caption("归一化峰值"), peak_, 0.0f, 1.0f, "%.2f").onChange =
		[this](float value) { peak_ = std::round(value * 20.0f) / 20.0f; };
	bind_slice_slider(form["alpha"_id], gsv_caption("归一化混合比例"), alpha_, 0.0f, 1.0f, "%.2f").onChange =
		[this](float value) { alpha_ = std::round(value * 20.0f) / 20.0f; };
	bind_slice_slider(form["workers"_id], gsv_caption("并行线程", "切割使用的进程数"), options_.n_process, 1, 32, "%d");
	auto& actions = form["sliceActions"_id];
	actions["sliceRun"_id].onClick([this] { start(); });
	actions["sliceCancel"_id].onClick([this] { cancel(); });
}

void GsvSlicePanel::start() {
	if (input_.empty() || output_.empty()) return;
	auto request = options_;
	request.input = to_path(input_);
	request.output = to_path(output_);
	request.peak = std::round(static_cast<double>(peak_) * 100.0) / 100.0;
	request.alpha = std::round(static_cast<double>(alpha_) * 100.0) / 100.0;
    job_->start(std::move(request));
}

void GsvSlicePanel::cancel() { job_->cancel(); }

void GsvSlicePanel::refresh(const Rect& rect) {
	const float fs = metrics::fontSize();
	style_card(ui.root(), fs);
	auto& scroll = ui["sliceScroll"_id];
	scroll.height = std::max(0.0f, rect.h - fs * 2.0f);
	scroll.border = false;   // 外层已有 Card，避免卡片里再套一圈边框
	scroll.padding = Vec2{fs * 0.6f, fs * 0.4f};
	auto& form = scroll["sliceForm"_id];
	form.spacing = fs * 0.45f;
	const auto state = job_->snapshot();
	if (state.running) requestFrame();
	setEnabled(form["sliceInput"_id], !state.running);
	setEnabled(form["sliceOutput"_id], !state.running);
	auto& actions = form["sliceActions"_id];
	actions.spacing = fs * 0.6f;
	setEnabled(actions["sliceRun"_id], !state.running && !input_.empty() && !output_.empty());
	setEnabled(actions["sliceCancel"_id], state.running && !state.cancelling);
	auto& progress = form["sliceProgress"_id];
	const float fraction = state.total ? static_cast<float>(state.finished) / static_cast<float>(state.total) : 0.0f;
	progress.value = fraction;
	progress.overlay = state.total ? std::format("{} / {}", state.finished, state.total) : "";
	setVisible(progress, state.total != 0);
	auto& status = form["sliceStatus"_id];
	std::string message = state.running ? (state.cancelling ? gsv_caption("正在取消") : state.total ? gsv_caption("正在切片") : state.message) : state.message;
	if (!state.last_error.empty()) message += "\n" + state.last_error;
	status.text = std::move(message);
}

} // namespace voc::ui
