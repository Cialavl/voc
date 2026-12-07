#include "ui/page_train.h"

#include "core/fsutil.h"
#include "core/text.h"
#include "rvc/train/multispeaker.hpp"
#include "ui/dialog_service.h"
#include "ui/theme.h"
#include "ui/widgets.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <deque>
#include <format>
#include <limits>
#include <optional>
#include <string>

namespace voc::ui {

using namespace Mk::wg2;

namespace {

const char* const kTrainDeviceItems[] = {"CPU", "CUDA", "全部 CUDA 显卡（同步训练）"};
// 训练集类型（官方 webui.py:2262-2266：单说话人=目录内音频；多说话人=名称_ID_重复次数 子目录）
const char* const kDatasetModeItems[] = {"自动识别（多说话人名目录优先）", "单说话人目录（目录内全部音频）",
	"多说话人根目录（名称_ID_重复次数）", "多说话人清单（手动编辑）"};
// AMP 三态（0=官方 dtype 规则自动 / 1=强制开 / 2=强制关）
const char* const kAmpModeItems[3] = {"自动（官方 dtype 规则）", "强制开启", "强制关闭"};

Color32 level_color(int level) {
	const Palette& p = pal();
	switch (level) {
	case 1: return rgba(p.accent);
	case 3: return rgba(p.warning);
	case 4: return rgba(p.danger);
	case 5: return rgba(p.success);
	default: return rgba(p.text_muted);
	}
}

WidgetStyle soft_button_style(float fs, Vec4 fill, Color32 text) {
	const Palette& p = pal();
	WidgetStyle style;
	style.rounding = fs * 0.45f;
	style.borderSize = 1.0f;
	style.padding = Vec2{fs * 1.05f, fs * 0.40f};
	style.background = Vec4{fill.x, fill.y, fill.z, fill.w};
	style.hovered = Vec4{fill.x, fill.y, fill.z, fill.w * 1.9f + 0.02f};
	style.active = Vec4{fill.x, fill.y, fill.z, fill.w * 2.6f + 0.03f};
	style.border = p.border;
	style.text = mk::toVec4(text);
	return style;
}

WidgetStyle path_button_style(float fs) {
	const Palette& p = pal();
	WidgetStyle style;
	style.rounding = fs * 0.45f;
	style.borderSize = 1.0f;
	style.padding = Vec2{fs * 1.30f, fs * 0.50f};
	style.background = p.hover;
	style.hovered = Vec4{p.hover.x, p.hover.y, p.hover.z, p.hover.w * 1.9f};
	style.active = Vec4{p.hover.x, p.hover.y, p.hover.z, p.hover.w * 2.6f};
	style.border = p.border;
	style.text = p.text_muted;
	return style;
}

WidgetStyle style_primary(const Palette& p, float fs) {
	WidgetStyle s;
	s.background = p.accent;
	s.hovered = Vec4(std::min(1.0f, p.accent.x * 1.12f), std::min(1.0f, p.accent.y * 1.12f),
		std::min(1.0f, p.accent.z * 1.12f), p.accent.w);
	s.active = Vec4(p.accent.x * 0.88f, p.accent.y * 0.88f, p.accent.z * 0.92f, p.accent.w);
	s.border = Vec4(0.0f, 0.0f, 0.0f, 0.0f);
	s.borderSize = 0.0f;
	s.text = Vec4(1.0f, 1.0f, 1.0f, 0.97f);
	s.rounding = fs * 0.45f;
	return s;
}

WidgetStyle style_secondary(const Palette& p, float fs) {
	WidgetStyle s;
	s.background = p.card_alt;
	s.hovered = Vec4(1.0f, 1.0f, 1.0f, 0.10f);
	s.active = Vec4(1.0f, 1.0f, 1.0f, 0.13f);
	s.border = p.border;
	s.borderSize = 1.0f;
	s.text = p.text_muted;
	s.rounding = fs * 0.42f;
	return s;
}

WidgetStyle style_ghost(const Palette& p, float fs) {
	WidgetStyle s;
	s.background = Vec4(0.0f, 0.0f, 0.0f, 0.0f);
	s.hovered = p.hover;
	s.active = Vec4(1.0f, 1.0f, 1.0f, 0.10f);
	s.border = Vec4(0.0f, 0.0f, 0.0f, 0.0f);
	s.borderSize = 0.0f;
	s.text = p.text_muted;
	s.rounding = fs * 0.42f;
	return s;
}

template<class W>
void set_text_color(W& w, const Vec4& color) {
	styleOf(w).text = color;
}

void draw_train_log(App& app) {
	const Palette& p = pal();
	const float fs = metrics::fontSize();
	Canvas dl = Canvas::window();
	const Rect area = metrics::screenContentRect();
	const float line_h = fs * 1.38f;
	const float text_sz = fs * 0.78f;

	const auto& lines = app.rvc_train.lines;
	if (lines.empty()) {
		// 空状态：说明一键训练的四个阶段和右侧指标含义，避免右侧整块空白
		const char* hints[] = {
			"训练日志：开始后实时显示每个阶段的输出。",
			"一键训练流程：预处理（切分/重采样）→ 提取 HuBERT/RMVPE/mel 特征 → 微调 net_g → 构建索引。",
			"右侧指标区显示 loss / 学习率 / 显存 / ETA；产物写入「模型输出目录」，完成后可用「用此模型」。",
		};
		float y = area.y + fs * 0.6f;
		for (const char* hint : hints) {
			text(dl, Vec2{area.x + fs * 0.4f, y}, hint, rgba(p.text_dim), fs * 0.80f);
			y += line_h;
		}
		return;
	}
	const int max_lines = static_cast<int>(area.h / line_h);
	const int count = std::max(0, std::min<int>(max_lines, static_cast<int>(lines.size())));
	float y = area.y;
	for (int i = static_cast<int>(lines.size()) - count; i < static_cast<int>(lines.size()); ++i) {
		if (i < 0) continue;
		const auto& line = lines[static_cast<std::size_t>(i)];
		const std::string shown = Mk::wg2::detail::ellipsize(line.text, area.w);
		const Vec2 ts = metrics::textSizeAt(text_sz, shown);
		text(dl, Vec2{area.x, y + (line_h - ts.y) * 0.5f}, shown, level_color(line.level), text_sz);
		y += line_h;
	}
}

void draw_loss_curve(Canvas& canvas, const Rect& card, const std::deque<RvcTrainLossPoint>& points,
	float RvcTrainLossPoint::* value, const char* title, const Vec4& tone, float fs) {
	const auto& p = pal();
	text(canvas, {card.x, card.y}, std::format("{}  {:.4g}", title, points.back().*value), rgba(tone), fs * 0.85f);
	const Rect plot{card.x, card.y + fs * 1.20f, card.w, card.h - fs * 1.20f};
	canvas.rectFilled(plot, rgba(p.card_alt), fs * 0.18f);
	float min_value = std::numeric_limits<float>::infinity();
	float max_value = -min_value;
	for (const auto& point : points) {
		const auto observation = point.*value;
		if (!std::isfinite(observation)) continue;
		min_value = std::min(min_value, observation);
		max_value = std::max(max_value, observation);
	}
	if (!std::isfinite(min_value)) return;
	const auto range = std::format("{:.3g}–{:.3g}", min_value, max_value);
	const float range_size = fs * 0.69f;
	const float range_width = metrics::textSizeAt(range_size, range).x;
	if (range_width < card.w * 0.41f)
		text(canvas, {card.x + card.w - range_width, card.y}, range, rgba(p.text_dim), range_size);
	const auto step_first = points.front().step;
	const auto step_span = points.back().step - step_first;
	const float inset = fs * 0.42f;
	const float inner_width = std::max(1.0f, plot.w - inset * 2.0f);
	const float inner_height = std::max(1.0f, plot.h - inset * 2.0f);
	canvas.line({plot.x + inset, plot.y + plot.h * 0.5f}, {plot.x + plot.w - inset, plot.y + plot.h * 0.5f},
		rgba(p.border), 1.0f);
	std::optional<Vec2> previous;
	for (const auto& point : points) {
		const auto observation = point.*value;
		if (!std::isfinite(observation)) {
			previous.reset();
			continue;
		}
		const auto relative_x = step_span == 0 ? 0.5f : static_cast<float>(point.step - step_first) / step_span;
		const auto relative_y = max_value == min_value ? 0.5f :
			static_cast<float>((static_cast<double>(max_value) - observation) /
				(static_cast<double>(max_value) - min_value));
		const Vec2 here{plot.x + inset + relative_x * inner_width, plot.y + inset + relative_y * inner_height};
		if (previous) canvas.line(*previous, here, rgba(tone), fs * 0.13f);
		else canvas.circleFilled(here, fs * 0.16f, rgba(tone));
		previous = here;
	}
}

void draw_mel_spectrum(Canvas& canvas, const Rect& card, const rvc::train::TrainMelSpectrum& spectrum,
	const char* title, float low, float high, float fs) {
	text(canvas, {card.x, card.y}, title, rgba(pal().text_muted), fs * 0.80f);
	if (spectrum.bins <= 0 || spectrum.frames <= 0) return;
	const float y = card.y + fs * 1.08f;
	const float cell_w = card.w / spectrum.frames;
	const float cell_h = (card.h - fs * 1.08f) / spectrum.bins;
	for (int bin = 0; bin < spectrum.bins; ++bin) {
		const int row = spectrum.bins - 1 - bin;
		for (int frame = 0; frame < spectrum.frames; ++frame) {
			const float value = spectrum.values[static_cast<std::size_t>(bin) * spectrum.frames + frame];
			const float heat = std::isfinite(value) && high > low ? std::clamp((value - low) / (high - low), 0.0f, 1.0f) : 0.0f;
			const Vec4 color{0.08f + 0.91f * heat, 0.08f + 0.76f * heat * heat, 0.21f + 0.56f * heat * (1.0f - heat), 1.0f};
			canvas.rectFilled({card.x + frame * cell_w, y + row * cell_h},
				{card.x + (frame + 1) * cell_w + 0.25f, y + (row + 1) * cell_h + 0.25f}, rgba(color));
		}
	}
}

void draw_train_diagnostics(const RvcTrainDiagnostics& data) {
	const auto& points = data.points;
	if (points.empty()) return;
	const float fs = metrics::fontSize();
	const Rect area = metrics::screenContentRect();
	if (area.w < fs * 10.0f || area.h < fs * 4.0f) return;
	const auto& p = pal();
	Canvas canvas = Canvas::window();
	const float gap = fs * 0.75f;
	const float loss_width = (area.w - gap) * 0.5f;
	const float curve_height = data.mel ? area.h * 0.42f : area.h - fs * 1.15f;
	draw_loss_curve(canvas, {area.x, area.y, loss_width, curve_height}, points,
		&RvcTrainLossPoint::loss, "总损失", p.accent, fs);
	draw_loss_curve(canvas, {area.x + loss_width + gap, area.y, loss_width, curve_height}, points,
		&RvcTrainLossPoint::mel_loss, "Mel L1", p.success, fs);
	const float step_y = area.y + curve_height + fs * 0.20f;
	text(canvas, {area.x, step_y}, std::format("训练步 {}–{}", points.front().step, points.back().step),
		rgba(p.text_dim), fs * 0.74f);
	if (!data.mel || area.h < fs * 8.0f) return;
	const auto& mel = *data.mel;
	float low = std::numeric_limits<float>::infinity();
	float high = -low;
	for (const auto* spectrum : {&mel.reference, &mel.generated, &mel.full_reference}) {
		for (const auto value : spectrum->values) {
			if (!std::isfinite(value)) continue;
			low = std::min(low, value);
			high = std::max(high, value);
		}
	}
	const float mel_y = step_y + fs * 1.20f;
	text(canvas, {area.x, mel_y}, std::format("Mel 频谱 · 第 {} 步", mel.step), rgba(p.text), fs * 0.84f);
	const float panel_y = mel_y + fs * 1.23f;
	const float panel_height = area.y + area.h - panel_y;
	const float panel_width = (area.w - 2.0f * gap) / 3.0f;
	draw_mel_spectrum(canvas, {area.x, panel_y, panel_width, panel_height}, mel.reference, "参考切片", low, high, fs);
	draw_mel_spectrum(canvas, {area.x + panel_width + gap, panel_y, panel_width, panel_height}, mel.generated,
		"生成切片", low, high, fs);
	draw_mel_spectrum(canvas, {area.x + 2.0f * (panel_width + gap), panel_y, panel_width, panel_height},
		mel.full_reference, "完整参考", low, high, fs);
}

} // namespace

TrainPage::TrainPage(App& a) : app(&a) {
	const float fs = metrics::fontSize();
	device_index = std::clamp(a.cfg.rvc_train_device, 0, 2);
	applied_f0_method_ = a.cfg.rvc_train_f0_method;
	dataset_mode_index = std::clamp(a.cfg.rvc_train_dataset_mode, 0, 3);
	applied_dataset_mode_index_ = dataset_mode_index;
	amp_mode_index = std::clamp(a.cfg.rvc_train_amp_mode, 0, 2);
	applied_amp_mode_index_ = amp_mode_index;

	root.marginX = 0.0f;
	root.marginY = 0.0f;
	root.spacing = fs * 0.90f;
	setStretch(root.at<Id("trainParamsCard")>(), 1.0f);

	// —— 左：资源 + 参数 + 操作 ——
	{
		auto& card = root.at<Id("trainParamsCard")>();
		style_card(card, fs);
		auto& col = card.child.at<Id("trainParamsScroll")>().at<Id("trainParamsCol")>();
		col.spacing = fs * 0.42f;

		auto& head = col.at<Id("trainParamsTitle")>();
		head.title = "RVC 训练";
		head.subtitle = "纯 C++/LibTorch：素材 → 特征 → 微调 net_g → 导出 .pth";

		auto& media = col.at<Id("trainMedia")>();
		media.label = "训练素材（单文件；或用下面两行选目录：单说话人目录 / 多说话人根）";
		media.valueFn = [&a] {
			return a.cfg.rvc_train_media.empty() ? std::string("（未选择）") : a.cfg.rvc_train_media;
		};
		media.showOpen = false;
		media.onBrowse = [&a] {
			dialogs().pick_file([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.rvc_train_media = path;
				a.dirty_settings = true;
				a.toast("训练素材已选择");
			}, "选择训练素材", {{"音视频", "*.mp4;*.mkv;*.m4a;*.mp3;*.wav;*.mov"}, {"所有文件", "*.*"}});
		};

		// 多说话人：目录结构 = <名称>_<ID>_<重复次数>/<音频…>（官方 multispeaker_manifest 约定）；
		// 选择目录后 media_path 指向该目录，训练 runner 自动扫描并进入多说话人模式。
		auto& mediaDir = col.at<Id("trainMediaDirRow")>();
		mediaDir.at<Id("trainMediaDirLabel")>().text =
			"训练目录（单说话人=目录内音频；多说话人=名称_ID_重复次数 子目录，ID 0~109）";
		mediaDir.at<Id("trainMediaDirLabel")>().textColor = mk::Col::TextDisabled;
		auto& mediaDirPick = mediaDir.at<Id("trainMediaDirPick")>();
		mediaDirPick.label = "选择目录";
		mediaDirPick.onClick = [&a] {
			dialogs().pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.rvc_train_media = path;
				a.dirty_settings = true;
				a.toast("训练目录已选择（训练时按「训练集类型」自动识别单/多说话人）");
			}, "选择训练目录（单说话人目录或多说话人根）");
		};

		// 训练集类型（官方 webui.py:2229-2235/2262-2266 的 radio：单说话人目录 vs 多说话人根）
		auto& datasetModeHead = col.at<Id("trainDatasetModeHead")>();
		datasetModeHead.at<Id("trainDatasetModeLabel")>().text = "训练集类型";
		datasetModeHead.at<Id("trainDatasetModeLabel")>().textColor = mk::Col::TextDisabled;
		setStretch(datasetModeHead.at<Id("trainDatasetModeGrow")>(), 1.0f);
		auto& datasetMode = col.at<Id("trainDatasetMode")>();
		datasetMode.name = "";
		datasetMode.current = &dataset_mode_index;
		datasetMode.items = kDatasetModeItems;
		datasetMode.count = static_cast<int>(std::size(kDatasetModeItems));
		auto& single_id = col.at<Id("trainSingleSpeakerId")>();
		single_id.name = "单说话人 ID";
		single_id.value = &a.cfg.rvc_train_speaker_id;
		single_id.mn = 0;
		single_id.mx = 109;
		single_id.format = "%d";
		single_id.onChange = [&a](const std::int32_t&) { a.dirty_settings = true; };

		auto& dataset = col.at<Id("trainDataset")>();
		dataset.label = "数据集目录（特征缓存）";
		dataset.valueFn = [&a] {
			return a.cfg.rvc_train_dataset.empty() ? std::string("（未设置）") : a.cfg.rvc_train_dataset;
		};
		dataset.showOpen = false;
		dataset.onBrowse = [&a] {
			dialogs().pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.rvc_train_dataset = path;
				a.dirty_settings = true;
				a.toast("数据集目录已更新");
			}, "选择数据集目录");
		};

		auto& editor = col.at<Id("trainSpeakerEditor")>();
		editor.spacing = fs * 0.34f;
		auto& path_row = editor.at<Id("trainSpeakerPathRow")>();
		path_row.spacing = fs * 0.36f;
		auto& speaker_path = path_row.at<Id("trainSpeakerPath")>();
		setStretch(speaker_path, 1.0f);
		speaker_path.placeholder = "说话人音频目录";
		speaker_path.onChange = [this](const std::string& value) { speaker_rows_[speaker_row_].path = value; };
		auto& browse = path_row.at<Id("trainSpeakerBrowse")>();
		browse.label = "选择目录";
		browse.onClick = [this] {
			dialogs().pick_folder([this, row = speaker_row_, source = speaker_source_](const std::string& path) {
				if (!path.empty() && source == speaker_source_ && row < speaker_rows_.size())
					speaker_rows_[row].path = path;
			}, "选择该说话人的音频目录");
		};
		auto& speaker_name = editor.at<Id("trainSpeakerName")>();
		speaker_name.placeholder = "说话人名称";
		speaker_name.onChange = [this](const std::string& value) { speaker_rows_[speaker_row_].name = value; };
		auto& speaker_id = editor.at<Id("trainSpeakerId")>();
		speaker_id.placeholder = "说话人 ID（0–109）";
		speaker_id.onChange = [this](const std::string& value) { speaker_rows_[speaker_row_].id = value; };
		auto& repeat = editor.at<Id("trainSpeakerRepeat")>();
		repeat.placeholder = "重复次数（正整数）";
		repeat.onChange = [this](const std::string& value) { speaker_rows_[speaker_row_].repeat = value; };
		auto& nav = editor.at<Id("trainSpeakerNav")>();
		nav.spacing = fs * 0.30f;
		nav.at<Id("trainSpeakerPrev")>().label = "上一行";
		nav.at<Id("trainSpeakerPrev")>().onClick = [this] { if (speaker_row_ > 0) --speaker_row_; };
		nav.at<Id("trainSpeakerNext")>().label = "下一行";
		nav.at<Id("trainSpeakerNext")>().onClick = [this] { if (speaker_row_ + 1 < speaker_rows_.size()) ++speaker_row_; };
		nav.at<Id("trainSpeakerAdd")>().label = "新增行";
		nav.at<Id("trainSpeakerAdd")>().onClick = [this] {
			speaker_rows_.emplace_back();
			speaker_row_ = speaker_rows_.size() - 1;
		};
		nav.at<Id("trainSpeakerRemove")>().label = "删除当前行";
		nav.at<Id("trainSpeakerRemove")>().onClick = [this] {
			if (speaker_rows_.size() > 1) {
				speaker_rows_.erase(speaker_rows_.begin() + speaker_row_);
				speaker_row_ = std::min(speaker_row_, speaker_rows_.size() - 1);
			}
		};
		auto& save = editor.at<Id("trainSpeakerSave")>();
		save.label = "保存训练集清单";
		save.onClick = [this] { save_speaker_rows(); };

		auto& output = col.at<Id("trainOutput")>();
		output.label = "模型输出目录";
		output.valueFn = [&a] {
			return a.cfg.rvc_train_output.empty() ? std::string("（未设置）") : a.cfg.rvc_train_output;
		};
		output.showOpen = false;
		output.onBrowse = [&a] {
			dialogs().pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.rvc_train_output = path;
				a.dirty_settings = true;
				a.toast("模型输出目录已更新");
			}, "选择模型输出目录");
		};

		auto& baseRow = col.at<Id("trainBase")>();
		baseRow.label = "生成器底模 G（默认 RVC v2 40 kHz）";
		baseRow.valueFn = [&a] { return a.rvc_train_base_path(); };
		baseRow.openLabel = "用默认";
		baseRow.onOpen = [&a] { a.cfg.rvc_train_base_model.clear(); a.dirty_settings = true; };
		baseRow.onBrowse = [&a] {
			dialogs().pick_file([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.rvc_train_base_model = path;
				a.dirty_settings = true;
				a.toast("训练底模已选择");
			}, "选择训练底模（含 enc_q 的 .pth）", {{"RVC 模型", "*.pth"}, {"所有文件", "*.*"}});
		};

		auto& discriminator = col.at<Id("trainDiscriminatorBase")>();
		discriminator.label = "判别器底模 D";
		discriminator.valueFn = [&a] {
			auto path = a.rvc_train_discriminator_path();
			return path.empty() ? std::string("随机初始化") : path;
		};
		discriminator.openLabel = "用默认";
		discriminator.onOpen = [&a] { a.cfg.rvc_train_discriminator_base.clear(); a.dirty_settings = true; };
		discriminator.onBrowse = [&a] {
			dialogs().pick_file([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.rvc_train_discriminator_base = path;
				a.dirty_settings = true;
			}, "选择判别器底模 D", {{"RVC 模型", "*.pth"}, {"所有文件", "*.*"}});
		};

		auto& baseInfo = col.at<Id("trainBaseInfo")>();
		baseInfo.text = "";
		baseInfo.textColor = mk::Col::TextDisabled;

		auto& epochHead = col.at<Id("trainEpochHead")>();
		epochHead.at<Id("trainEpochLabel")>().text = "训练轮数（epoch）";
		epochHead.at<Id("trainEpochLabel")>().textColor = mk::Col::TextDisabled;
		epochHead.at<Id("trainEpochValue")>().textFn = [&a] { return std::to_string(a.cfg.rvc_train_epochs); };
		auto& epochs = col.at<Id("trainEpochs")>();
		epochs.name = "";
		epochs.hideValue = true;
		epochs.value = &a.cfg.rvc_train_epochs;
		epochs.mn = 1;
		epochs.mx = 1200;   // 官方 webui.py:2397-2404（2..1200；C++ 允许 1 便于冒烟）
		epochs.format = "%d";
		epochs.onChange = [&a](const std::int32_t&) { a.dirty_settings = true; };

		auto& batchHead = col.at<Id("trainBatchHead")>();
		batchHead.at<Id("trainBatchLabel")>().text = "batch size";
		batchHead.at<Id("trainBatchLabel")>().textColor = mk::Col::TextDisabled;
		batchHead.at<Id("trainBatchValue")>().textFn = [&a] { return std::to_string(a.cfg.rvc_train_batch); };
		auto& batch = col.at<Id("trainBatch")>();
		batch.name = "";
		batch.hideValue = true;
		batch.value = &a.cfg.rvc_train_batch;
		batch.mn = 1;
		batch.mx = 40;      // 官方 webui.py:2405-2412（1..40）
		batch.format = "%d";
		batch.onChange = [&a](const std::int32_t&) { a.dirty_settings = true; };

		// save_every_epoch（官方 webui.py:2389-2396 滑条 1..50，默认 5）
		auto& saveHead = col.at<Id("trainSaveEveryHead")>();
		saveHead.at<Id("trainSaveEveryLabel")>().text = "保存频率 save_every_epoch（每 N 轮存检查点）";
		saveHead.at<Id("trainSaveEveryLabel")>().textColor = mk::Col::TextDisabled;
		setStretch(saveHead.at<Id("trainSaveEveryGrow")>(), 1.0f);
		saveHead.at<Id("trainSaveEveryValue")>().textFn = [&a] {
			return std::to_string(a.cfg.rvc_train_save_every);
		};
		auto& saveEvery = col.at<Id("trainSaveEvery")>();
		saveEvery.name = "";
		saveEvery.hideValue = true;
		saveEvery.value = &a.cfg.rvc_train_save_every;
		saveEvery.mn = 1;
		saveEvery.mx = 50;
		saveEvery.format = "%d";
		saveEvery.onChange = [&a](const std::int32_t&) { a.dirty_settings = true; };

		auto& save_latest = col.at<Id("trainSaveLatest")>();
		save_latest.name = "仅保存最新检查点";
		save_latest.checked = &a.cfg.rvc_train_save_latest;
		save_latest.onChange = [&a](bool) { a.dirty_settings = true; };
		auto& save_weights = col.at<Id("trainSaveWeights")>();
		save_weights.name = "每次保存检查点时导出小模型";
		save_weights.checked = &a.cfg.rvc_train_save_weights;
		save_weights.onChange = [&a](bool) { a.dirty_settings = true; };

		auto& lrHead = col.at<Id("trainLrHead")>();
		lrHead.at<Id("trainLrLabel")>().text = "学习率";
		lrHead.at<Id("trainLrLabel")>().textColor = mk::Col::TextDisabled;
		lrHead.at<Id("trainLrValue")>().textFn = [&a] {
			char buf[32];
			std::snprintf(buf, sizeof(buf), "%.5f", static_cast<double>(a.cfg.rvc_train_lr));
			return std::string(buf);
		};
		auto& lr = col.at<Id("trainLr")>();
		lr.name = "";
		lr.hideValue = true;
		lr.value = &a.cfg.rvc_train_lr;
		lr.mn = 0.000001f;
		lr.mx = 0.001f;
		lr.format = "%.6f";
		lr.onChange = [&a](const float&) { a.dirty_settings = true; };

		auto& minutesHead = col.at<Id("trainMinutesHead")>();
		minutesHead.at<Id("trainMinutesLabel")>().text = "数据集时长上限（分钟，0=全量）";
		minutesHead.at<Id("trainMinutesLabel")>().textColor = mk::Col::TextDisabled;
		minutesHead.at<Id("trainMinutesValue")>().textFn = [&a] { return std::to_string(a.cfg.rvc_train_max_minutes); };
		auto& minutes = col.at<Id("trainMinutes")>();
		minutes.name = "";
		minutes.hideValue = true;
		minutes.value = &a.cfg.rvc_train_max_minutes;
		minutes.mn = 0;
		minutes.mx = 30;
		minutes.format = "%d";
		minutes.onChange = [&a](const std::int32_t&) { a.dirty_settings = true; };

		auto& segHead = col.at<Id("trainSegmentsHead")>();
		segHead.at<Id("trainSegmentsLabel")>().text = "最多训练段数（0=全部）";
		segHead.at<Id("trainSegmentsLabel")>().textColor = mk::Col::TextDisabled;
		segHead.at<Id("trainSegmentsValue")>().textFn = [&a] { return std::to_string(a.cfg.rvc_train_max_segments); };
		auto& segments = col.at<Id("trainSegments")>();
		segments.name = "";
		segments.hideValue = true;
		segments.value = &a.cfg.rvc_train_max_segments;
		segments.mn = 0;
		segments.mx = 500;
		segments.format = "%d";
		segments.onChange = [&a](const std::int32_t&) { a.dirty_settings = true; };

		auto& ganRow = col.at<Id("trainGanRow")>();
		ganRow.spacing = fs * 0.5f;
		ganRow.at<Id("trainGanLabel")>().text = "判别器 GAN 微调（MPD/MSD）";
		ganRow.at<Id("trainGanLabel")>().textColor = mk::Col::TextDisabled;
		setStretch(ganRow.at<Id("trainGanGrow")>(), 1.0f);
		ganRow.at<Id("trainGanToggle")>().onClick = [&a] {
			a.cfg.rvc_train_use_gan = !a.cfg.rvc_train_use_gan;
			a.dirty_settings = true;
		};
		auto& indexRow = col.at<Id("trainIndexRow")>();
		indexRow.spacing = fs * 0.5f;
		indexRow.at<Id("trainIndexLabel")>().text = "训练后构建 faiss index";
		indexRow.at<Id("trainIndexLabel")>().textColor = mk::Col::TextDisabled;
		setStretch(indexRow.at<Id("trainIndexGrow")>(), 1.0f);
		indexRow.at<Id("trainIndexToggle")>().onClick = [&a] {
			a.cfg.rvc_train_build_index = !a.cfg.rvc_train_build_index;
			a.dirty_settings = true;
		};
		auto& hfRow = col.at<Id("trainHfRow")>();
		hfRow.spacing = fs * 0.5f;
		hfRow.at<Id("trainHfLabel")>().text = "高频保持（冻结底模蒸馏）";
		hfRow.at<Id("trainHfLabel")>().textColor = mk::Col::TextDisabled;
		setStretch(hfRow.at<Id("trainHfGrow")>(), 1.0f);
		hfRow.at<Id("trainHfToggle")>().onClick = [&a] {
			a.cfg.rvc_train_hf_teacher = !a.cfg.rvc_train_hf_teacher;
			a.dirty_settings = true;
		};
		auto& slicerRow = col.at<Id("trainSlicerRow")>();
		slicerRow.spacing = fs * 0.5f;
		slicerRow.at<Id("trainSlicerLabel")>().text = "官方 Slicer2 + 每切片归一化";
		slicerRow.at<Id("trainSlicerLabel")>().textColor = mk::Col::TextDisabled;
		setStretch(slicerRow.at<Id("trainSlicerGrow")>(), 1.0f);
		slicerRow.at<Id("trainSlicerToggle")>().onClick = [&a] {
			a.cfg.rvc_train_official_slicer = !a.cfg.rvc_train_official_slicer;
			a.dirty_settings = true;
		};

		auto& resumeRow = col.at<Id("trainResumeRow")>();
		resumeRow.spacing = fs * 0.5f;
		resumeRow.at<Id("trainResumeLabel")>().text = "断点续训（中断后自动从最近 epoch 继续）";
		resumeRow.at<Id("trainResumeLabel")>().textColor = mk::Col::TextDisabled;
		setStretch(resumeRow.at<Id("trainResumeGrow")>(), 1.0f);
		resumeRow.at<Id("trainResumeToggle")>().onClick = [&a] {
			a.cfg.rvc_train_resume = !a.cfg.rvc_train_resume;
			set_rvc_train_resume_enabled(a.cfg.rvc_train_resume);
			a.dirty_settings = true;
		};

		auto& gradClipRow = col.at<Id("trainGradClipRow")>();
		gradClipRow.spacing = fs * 0.5f;
		gradClipRow.at<Id("trainGradClipLabel")>().text = "梯度裁剪（官方口径：默认关，只统计 norm）";
		gradClipRow.at<Id("trainGradClipLabel")>().textColor = mk::Col::TextDisabled;
		setStretch(gradClipRow.at<Id("trainGradClipGrow")>(), 1.0f);
		gradClipRow.at<Id("trainGradClipToggle")>().onClick = [&a] {
			a.cfg.rvc_train_grad_clip = !a.cfg.rvc_train_grad_clip;
			set_rvc_train_grad_clip_enabled(a.cfg.rvc_train_grad_clip);
			a.dirty_settings = true;
		};

		// P1-8 训练性能（task-27）：AMP / GPU 数据缓存 + 预算（默认关；仅 CUDA 训练可用）
		auto& ampRow = col.at<Id("trainAmpRow")>();
		ampRow.spacing = fs * 0.5f;
		ampRow.at<Id("trainAmpLabel")>().text = "AMP（CUDA fp16 自动混合精度）";
		ampRow.at<Id("trainAmpLabel")>().textColor = mk::Col::TextDisabled;
		setStretch(ampRow.at<Id("trainAmpGrow")>(), 1.0f);
		// AMP 三态（官方 train.py get_training_dtype 规则：0=自动 / 1=强制开 / 2=强制关）
		auto& ampMode = ampRow.at<Id("trainAmpMode")>();
		ampMode.name = "";
		ampMode.current = &amp_mode_index;
		ampMode.items = kAmpModeItems;
		ampMode.count = 3;

		// AMP 初始 GradScaler scale（官方 65536；极短训练可调低避免连续跳过）
		auto& ampInitHead = col.at<Id("trainAmpInitHead")>();
		ampInitHead.at<Id("trainAmpInitLabel")>().text = "AMP 初始缩放 amp_init_scale（默认 65536）";
		ampInitHead.at<Id("trainAmpInitLabel")>().textColor = mk::Col::TextDisabled;
		setStretch(ampInitHead.at<Id("trainAmpInitGrow")>(), 1.0f);
		ampInitHead.at<Id("trainAmpInitValue")>().textFn = [&a] {
			return std::format("{:.0f}", static_cast<double>(a.cfg.rvc_train_amp_init_scale));
		};
		auto& ampInit = col.at<Id("trainAmpInitScale")>();
		ampInit.name = "";
		ampInit.hideValue = true;
		ampInit.value = &a.cfg.rvc_train_amp_init_scale;
		ampInit.mn = 256.0f;
		ampInit.mx = 1048576.0f;
		ampInit.format = "%.0f";
		ampInit.onChange = [&a](const float&) { a.dirty_settings = true; };

		auto& cacheRow = col.at<Id("trainCacheRow")>();
		cacheRow.spacing = fs * 0.5f;
		cacheRow.at<Id("trainCacheLabel")>().text = "GPU 数据缓存（数据集常驻显存，提速）";
		cacheRow.at<Id("trainCacheLabel")>().textColor = mk::Col::TextDisabled;
		setStretch(cacheRow.at<Id("trainCacheGrow")>(), 1.0f);
		cacheRow.at<Id("trainCacheToggle")>().onClick = [&a] {
			a.cfg.rvc_train_cache_device = !a.cfg.rvc_train_cache_device;
			a.dirty_settings = true;
		};

		auto& budgetRow = col.at<Id("trainCacheBudgetRow")>();
		budgetRow.spacing = fs * 0.5f;
		budgetRow.at<Id("trainCacheBudgetLabel")>().text = "GPU 数据缓存预算（MB，0=不限）";
		budgetRow.at<Id("trainCacheBudgetLabel")>().textColor = mk::Col::TextDisabled;
		sizeOf(budgetRow.at<Id("trainCacheBudgetLabel")>()).fixedWEm = 13.0f;
		auto& cacheMb = budgetRow.at<Id("trainCacheMaxMb")>();
		cacheMb.name = "";
		cacheMb.value = &a.cfg.rvc_train_cache_max_mb;
		cacheMb.mn = 0;
		cacheMb.mx = 16384;
		cacheMb.format = "%d";
		cacheMb.hideValue = false;
		setStretch(cacheMb, 1.0f);
		cacheMb.onChange = [&a](const std::int32_t&) { a.dirty_settings = true; };

		auto& deviceHead = col.at<Id("trainDeviceHead")>();
		deviceHead.at<Id("trainDeviceLabel")>().text = "训练设备";
		deviceHead.at<Id("trainDeviceLabel")>().textColor = mk::Col::TextDisabled;
		auto& device = col.at<Id("trainDevice")>();
		device.name = "";
		device.current = &device_index;
		device.items = kTrainDeviceItems;
		device.count = static_cast<int>(std::size(kTrainDeviceItems));
		col.at<Id("trainDeviceInfo")>().text = rvc_train_device_info();

		col.at<Id("trainF0MethodLabel")>().text = "训练音高提取";
		auto& f0_method = col.at<Id("trainF0Method")>();
		static const char* const f0_methods[] = {"RMVPE", "PM（Praat）"};
		f0_method.current = &a.cfg.rvc_train_f0_method;
		f0_method.items = f0_methods;
		f0_method.count = 2;
		col.at<Id("trainShardLabel")>().text = "特征提取设备（按顺序分片）";
		auto& feature_devices = col.at<Id("trainFeatureDevices")>();
		feature_devices.placeholder = "HuBERT 与 F0：例如 0-1 或 cuda:0,dml:1；留空使用训练设备";
		feature_devices.setText(a.cfg.rvc_train_feature_devices);
		feature_devices.onChange = [&a](const std::string& value) {
			a.cfg.rvc_train_feature_devices = value;
			a.dirty_settings = true;
		};
		auto& pitch_devices = col.at<Id("trainPitchDevices")>();
		pitch_devices.placeholder = "RMVPE 单独选卡：留空沿用上面设置";
		pitch_devices.setText(a.cfg.rvc_train_pitch_devices);
		pitch_devices.onChange = [&a](const std::string& value) {
			a.cfg.rvc_train_pitch_devices = value;
			a.dirty_settings = true;
		};

		auto& hint = col.at<Id("trainHint")>();
		hint.text = "默认使用 RVC v2 40 kHz 的 G 和 D 权重。可分别选择官方训练底模。"
			"训练集类型：自动 = 先按多说话人目录（名称_ID_重复次数）识别，否则整目录当单说话人；"
			"多说话人按官方口径 emb_g 常量 110 行。保存频率 save_every_epoch 控制检查点间隔（G≈431MB + D≈817MB @48k）。"
			"AMP 默认 auto（官方 dtype 规则），仅 CUDA 训练可用；GPU 数据缓存预算 0=不限，超出显存自动回退。";
		hint.textColor = mk::Col::TextDisabled;

		setStretch(col.at<Id("trainFill")>(), 1.0f);
		static const char* const stages[] = {"一键训练", "1. 预处理", "2. 提取特征", "3. 训练模型", "4. 构建索引"};
		auto& stage = col.at<Id("trainStage")>();
		stage.current = &stage_index;
		stage.items = stages;
		stage.count = static_cast<int>(std::size(stages));

		auto& actions = card.child.at<Id("trainActions")>();
		actions.spacing = fs * 0.55f;
		actions.at<Id("trainRun")>().label = "开始训练";
		actions.at<Id("trainRun")>().onClick = [this, &a] { a.start_rvc_train(static_cast<RvcTrainStage>(stage_index)); };
		actions.at<Id("trainCancel")>().label = "取消";
		actions.at<Id("trainCancel")>().onClick = [&a] { a.cancel_rvc_train(); };
		actions.at<Id("trainOpenOut")>().label = "输出目录";
		actions.at<Id("trainOpenOut")>().onClick = [&a] { a.open_path(a.cfg.rvc_train_output); };
		actions.at<Id("trainOpenLogs")>().label = "训练日志";
		actions.at<Id("trainOpenLogs")>().onClick = [&a] { a.open_path(a.rvc_train.checkpoint_dir); };
		actions.at<Id("trainUseModel")>().label = "用此模型";
		actions.at<Id("trainUseModel")>().onClick = [&a] {
			if (a.rvc_train.model_path.empty() || !path_exists(a.rvc_train.model_path)) {
				a.toast("还没有可用的训练产物");
				return;
			}
			a.cfg.rvc_model = a.rvc_train.model_path;
			a.cfg.rvc_index = a.rvc_train.index_path;   // 若本次训练构建了 index 一并启用
			a.cfg.save();
			a.page = 6;
			a.toast(a.cfg.rvc_index.empty() ? "已把训练产物设为变声模型" : "已把训练产物与 index 设为变声模型");
		};
	}

}

void TrainPage::save_speaker_rows() {
	const auto number = [](std::string_view value) -> int64_t {
		int64_t parsed = 0;
		const auto end = value.data() + value.size();
		const auto result = std::from_chars(value.data(), end, parsed);
		return result.ec == std::errc{} && result.ptr == end ? parsed : -2;
	};
	std::vector<rvc::train::MultispeakerRow> rows;
	for (const auto& draft : speaker_rows_) {
		const auto path = trim_copy(draft.path);
		const auto name = trim_copy(draft.name);
		const auto id = trim_copy(draft.id);
		const auto repeat = trim_copy(draft.repeat);
		if (path.empty() && name.empty() && id.empty() && repeat.empty()) {
			rows.emplace_back();
		} else {
			rows.push_back({path, name, number(id), number(repeat)});
		}
	}
	const auto built = rvc::train::build_multispeaker_rows(rows);
	if (!built) {
		speaker_status_ = built.error();
		return;
	}
	std::string invalid;
	for (const auto row : built->invalid_rows) {
		if (!invalid.empty()) invalid += "、";
		invalid += std::to_string(row);
	}
	if (built->manifest.entries.empty()) {
		speaker_status_ = "清单没有有效音频。";
		if (!invalid.empty()) speaker_status_ += " 请检查第 " + invalid + " 行。";
		return;
	}
	const auto written = rvc::train::write_multispeaker_manifest(speaker_source_, built->manifest);
	if (!written) {
		speaker_status_ = written.error();
		return;
	}
	speaker_status_ = std::format("已保存清单，共 {} 个说话人、{} 个音频。", built->manifest.speakers.size(),
		built->manifest.entries.size());
	if (!invalid.empty()) speaker_status_ += " 已忽略无效的第 " + invalid + " 行。";
	app->toast(speaker_status_);
}

void TrainPage::draw_speaker_editor(SpeakerEditor& editor, float fs) {
	const auto& dataset_dir = app->cfg.rvc_train_dataset;
	const auto source = dataset_dir.empty() ? std::string{} : rvc_speaker_source_path(dataset_dir);
	if (source != speaker_source_) {
		if (!speaker_source_.empty()) {
			speaker_rows_.assign(2, {});
			speaker_row_ = 0;
		}
		speaker_source_ = source;
		speaker_status_.clear();
		if (path_exists(source)) {
			const auto saved = rvc::train::read_multispeaker_manifest(source);
			if (!saved) {
				speaker_status_ = saved.error();
			} else if (!saved->rows.empty()) {
				speaker_rows_.clear();
				for (const auto& row : saved->rows) {
					speaker_rows_.push_back({row.path, row.speaker_name, std::to_string(row.speaker_id),
						std::to_string(row.repeat)});
				}
				speaker_row_ = 0;
				speaker_status_ = std::format("已载入清单，共 {} 个音频。", saved->entries.size());
			}
		}
	}
	const auto& row = speaker_rows_[speaker_row_];
	auto& path_row = editor.at<Id("trainSpeakerPathRow")>();
	auto sync_text = [](auto& input, const std::string& value) {
		if (input.text != value) input.setText(value);
	};
	sync_text(path_row.at<Id("trainSpeakerPath")>(), row.path);
	sync_text(editor.at<Id("trainSpeakerName")>(), row.name);
	sync_text(editor.at<Id("trainSpeakerId")>(), row.id);
	sync_text(editor.at<Id("trainSpeakerRepeat")>(), row.repeat);
	editor.at<Id("trainSpeakerPosition")>().text = std::format("第 {} 行 / 共 {} 行", speaker_row_ + 1, speaker_rows_.size());

	const bool ready = !app->rvc_train.running && !dialogs().busy();
	auto& nav = editor.at<Id("trainSpeakerNav")>();
	setEnabled(path_row.at<Id("trainSpeakerBrowse")>(), ready);
	setEnabled(nav.at<Id("trainSpeakerPrev")>(), ready && speaker_row_ > 0);
	setEnabled(nav.at<Id("trainSpeakerNext")>(), ready && speaker_row_ + 1 < speaker_rows_.size());
	setEnabled(nav.at<Id("trainSpeakerAdd")>(), ready);
	setEnabled(nav.at<Id("trainSpeakerRemove")>(), ready && speaker_rows_.size() > 1);
	auto& save = editor.at<Id("trainSpeakerSave")>();
	setEnabled(save, ready && !speaker_source_.empty());
	apply_button_style(save, style_secondary(pal(), fs), fs);
	auto& status = editor.at<Id("trainSpeakerStatus")>();
	status.text = speaker_source_.empty() ? "先选择数据集目录。" : speaker_status_;
	setVisible(status, !status.text.empty());
}

void TrainPage::draw(const Rect& r) {
	if (!app) return;
	App& a = *app;
	const float fs = metrics::fontSize();
	const Palette& p = pal();

	root.spacing = fs * 0.90f;
	auto& paramsCard = root.at<Id("trainParamsCard")>();
	style_card(paramsCard, fs);

	auto& params_scroll = paramsCard.child.at<Id("trainParamsScroll")>();
	{
		// 参数卡内容超出时页内滚动（与变声页/语音合成页一致）
		const float pad = fs * 0.45f;
		params_scroll.height = std::max(240.0f, r.h - fs * 6.0f);
		params_scroll.border = false;
		params_scroll.padding = Vec2{pad, pad};
		params_scroll.spacing = fs * 0.30f;
	}
	auto& params = params_scroll.at<Id("trainParamsCol")>();
	params.spacing = fs * 0.42f;
	const bool edit_speakers = dataset_mode_index == 3;
	setVisible(params.at<Id("trainMedia")>(), !edit_speakers);
	setVisible(params.at<Id("trainMediaDirRow")>(), !edit_speakers);
	auto& speaker_editor = params.at<Id("trainSpeakerEditor")>();
	setVisible(speaker_editor, edit_speakers);
	if (edit_speakers) draw_speaker_editor(speaker_editor, fs);
	{
		const WidgetStyle path_style = path_button_style(fs);
		mk::styleOf(params.at<Id("trainMedia")>().browse_) = path_style;
		mk::styleOf(params.at<Id("trainDataset")>().browse_) = path_style;
		mk::styleOf(params.at<Id("trainOutput")>().browse_) = path_style;
		mk::styleOf(params.at<Id("trainBase")>().browse_) = path_style;
		sizeOf(params.at<Id("trainMedia")>()).fixedHEm = 3.15f;
		sizeOf(params.at<Id("trainDataset")>()).fixedHEm = 3.15f;
		sizeOf(params.at<Id("trainOutput")>()).fixedHEm = 3.15f;
		sizeOf(params.at<Id("trainBase")>()).fixedHEm = 3.15f;
	}

	{
		auto& baseInfo = params.at<Id("trainBaseInfo")>();
		const auto base = a.rvc_train_base_path();
		params.at<Id("trainBase")>().showOpen = !a.cfg.rvc_train_base_model.empty();
		params.at<Id("trainDiscriminatorBase")>().showOpen = !a.cfg.rvc_train_discriminator_base.empty();
		baseInfo.text = base.empty() ? std::string("初始模型：未设置") : ("初始模型：" + path_filename(base));
		set_text_color(baseInfo, p.text_dim);
	}

	{
		auto& actions = paramsCard.child.at<Id("trainActions")>();
		auto& run = actions.at<Id("trainRun")>();
		const auto stage = static_cast<RvcTrainStage>(stage_index);
		run.label = a.rvc_train.running ? "处理中…" : std::string("开始") + rvc_train_stage_name(stage);
		setEnabled(params.at<Id("trainStage")>(), !a.rvc_train.running);
		setEnabled(params.at<Id("trainSaveLatest")>(), !a.rvc_train.running);
		setEnabled(params.at<Id("trainSaveWeights")>(), !a.rvc_train.running);
		setEnabled(run, a.rvc_train_can_run(stage));
		apply_button_style(run, style_primary(p, fs), fs);

		auto& cancel = actions.at<Id("trainCancel")>();
		cancel.label = "取消";
		setEnabled(cancel, a.rvc_train.running);
		apply_button_style(cancel, style_secondary(p, fs), fs);

		auto& open = actions.at<Id("trainOpenOut")>();
		open.label = "输出目录";
		apply_button_style(open, soft_button_style(fs, p.hover, rgba(p.text_muted)), fs);
		auto& logs = actions.at<Id("trainOpenLogs")>();
		setVisible(logs, is_directory(a.rvc_train.checkpoint_dir));
		apply_button_style(logs, soft_button_style(fs, p.hover, rgba(p.text_muted)), fs);

		auto& use = actions.at<Id("trainUseModel")>();
		use.label = "用此模型";
		setEnabled(use, !a.rvc_train.running && a.rvc_train.done && !a.rvc_train.model_path.empty());
		apply_button_style(use, soft_button_style(fs, p.hover, rgba(p.text_muted)), fs);

	}

	{
		auto& ganRow = params.at<Id("trainGanRow")>();
		auto& ganToggle = ganRow.at<Id("trainGanToggle")>();
		ganToggle.label = a.cfg.rvc_train_use_gan ? "已开启" : "已关闭";
		apply_button_style(ganToggle,
			soft_button_style(fs, a.cfg.rvc_train_use_gan ? p.accent_soft : p.hover,
				rgba(a.cfg.rvc_train_use_gan ? p.accent : p.text_muted)), fs);
		setEnabled(ganToggle, !a.rvc_train.running);

		auto& indexRow = params.at<Id("trainIndexRow")>();
		auto& indexToggle = indexRow.at<Id("trainIndexToggle")>();
		indexToggle.label = a.cfg.rvc_train_build_index ? "已开启" : "已关闭";
		apply_button_style(indexToggle,
			soft_button_style(fs, a.cfg.rvc_train_build_index ? p.accent_soft : p.hover,
				rgba(a.cfg.rvc_train_build_index ? p.accent : p.text_muted)), fs);
		setEnabled(indexToggle, !a.rvc_train.running);

		auto& hfRow = params.at<Id("trainHfRow")>();
		auto& hfToggle = hfRow.at<Id("trainHfToggle")>();
		hfToggle.label = a.cfg.rvc_train_hf_teacher ? "已开启" : "已关闭";
		apply_button_style(hfToggle,
			soft_button_style(fs, a.cfg.rvc_train_hf_teacher ? p.accent_soft : p.hover,
				rgba(a.cfg.rvc_train_hf_teacher ? p.accent : p.text_muted)), fs);
		setEnabled(hfToggle, !a.rvc_train.running);

		auto& slicerRow = params.at<Id("trainSlicerRow")>();
		auto& slicerToggle = slicerRow.at<Id("trainSlicerToggle")>();
		slicerToggle.label = a.cfg.rvc_train_official_slicer ? "已开启" : "已关闭";
		apply_button_style(slicerToggle,
			soft_button_style(fs, a.cfg.rvc_train_official_slicer ? p.accent_soft : p.hover,
				rgba(a.cfg.rvc_train_official_slicer ? p.accent : p.text_muted)), fs);
		setEnabled(slicerToggle, !a.rvc_train.running);

		// 断点续训 / 梯度裁剪：持久化开关（cfg.rvc_train_resume / rvc_train_grad_clip；默认 开/关）。
		auto& resumeRow = params.at<Id("trainResumeRow")>();
		auto& resumeToggle = resumeRow.at<Id("trainResumeToggle")>();
		const bool resume_on = a.cfg.rvc_train_resume;
		resumeToggle.label = resume_on ? "已开启" : "已关闭";
		apply_button_style(resumeToggle,
			soft_button_style(fs, resume_on ? p.accent_soft : p.hover,
				rgba(resume_on ? p.accent : p.text_muted)), fs);
		setEnabled(resumeToggle, !a.rvc_train.running);

		auto& gradClipRow = params.at<Id("trainGradClipRow")>();
		auto& gradClipToggle = gradClipRow.at<Id("trainGradClipToggle")>();
		const bool clip_on = a.cfg.rvc_train_grad_clip;
		char clip_buf[32];
		std::snprintf(clip_buf, sizeof(clip_buf), "%.2f", static_cast<double>(a.cfg.rvc_train_grad_clip_value));
		gradClipToggle.label = clip_on ? (std::string("已开启（") + clip_buf + "）") : std::string("已关闭");
		apply_button_style(gradClipToggle,
			soft_button_style(fs, clip_on ? p.accent_soft : p.hover,
				rgba(clip_on ? p.accent : p.text_muted)), fs);
		setEnabled(gradClipToggle, !a.rvc_train.running);

		// —— P1-8 训练性能（AMP / GPU 数据缓存）：仅 CUDA 训练可启用；CPU 或 CPU-only 构建置灰 ——
		const bool train_cuda_ok = rvc_train_cuda_available();
		const bool perf_available = train_cuda_ok && device_index != 0;
		const std::string perf_suffix = !train_cuda_ok
			? std::string("（CPU-only 构建：不可用）")
			: (!perf_available ? std::string("（设备选 CUDA 后可用）") : std::string());
		auto& ampRow = params.at<Id("trainAmpRow")>();
		auto& ampMode = ampRow.at<Id("trainAmpMode")>();
		ampRow.at<Id("trainAmpLabel")>().text = "AMP（CUDA fp16 自动混合精度）" + perf_suffix;
		setEnabled(ampMode, perf_available && !a.rvc_train.running);
		// amp_init_scale 仅在 AMP 非强制关闭时可用（默认 65536）
		setEnabled(params.at<Id("trainAmpInitScale")>(),
			perf_available && amp_mode_index != 2 && !a.rvc_train.running);
		set_text_color(params.at<Id("trainAmpInitHead")>().at<Id("trainAmpInitLabel")>(), p.text_dim);

		auto& cacheRow = params.at<Id("trainCacheRow")>();
		auto& cacheToggle = cacheRow.at<Id("trainCacheToggle")>();
		const bool cache_on = a.cfg.rvc_train_cache_device;
		cacheRow.at<Id("trainCacheLabel")>().text = "GPU 数据缓存（数据集常驻显存，提速）" + perf_suffix;
		cacheToggle.label = cache_on ? "已开启" : "已关闭";
		apply_button_style(cacheToggle,
			soft_button_style(fs, cache_on && perf_available ? p.accent_soft : p.hover,
				rgba(cache_on && perf_available ? p.accent : p.text_muted)), fs);
		setEnabled(cacheToggle, perf_available && !a.rvc_train.running);

		auto& budgetRow = params.at<Id("trainCacheBudgetRow")>();
		auto& cacheMb = budgetRow.at<Id("trainCacheMaxMb")>();
		setEnabled(cacheMb, perf_available && cache_on && !a.rvc_train.running);
		set_text_color(budgetRow.at<Id("trainCacheBudgetLabel")>(), p.text_dim);
	}

	layout(root, r);

	if (device_index != applied_device_index_) {
		a.cfg.rvc_train_device = device_index;
		applied_device_index_ = device_index;
		a.dirty_settings = true;
	}
	if (a.cfg.rvc_train_f0_method != applied_f0_method_) {
		applied_f0_method_ = a.cfg.rvc_train_f0_method;
		a.dirty_settings = true;
	}
	// 训练集类型（单说话人目录 / 多说话人根 / 自动）→ cfg + runner
	if (dataset_mode_index != applied_dataset_mode_index_) {
		a.cfg.rvc_train_dataset_mode = std::clamp(dataset_mode_index, 0, 3);
		applied_dataset_mode_index_ = dataset_mode_index;
		a.dirty_settings = true;
	}
	// AMP 三态 → cfg（旧 bool 字段同步镜像，兼容既有存档/runner 回退路径）
	if (amp_mode_index != applied_amp_mode_index_) {
		a.cfg.rvc_train_amp_mode = std::clamp(amp_mode_index, 0, 2);
		a.cfg.rvc_train_use_amp = a.cfg.rvc_train_amp_mode == 1;
		applied_amp_mode_index_ = amp_mode_index;
		a.dirty_settings = true;
	}
}

} // namespace voc::ui
