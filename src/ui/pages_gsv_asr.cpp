#include "ui/gsv_i18n.h"
#include "ui/page_gsv_asr.h"

#include "core/fsutil.h"
#include "tools/vocsp/asr_ct2.h"
#include "tools/vocsp/asr_whisper.h"
#include "tools/vocsp/gsv_asr.h"
#include "ui/dialog_service.h"
#include "ui/theme.h"
#include "ui/widgets.h"

#include <algorithm>
#include <exception>
#include <format>

namespace voc::ui {

using namespace Mk::wg2;

namespace {

const char* const kDeviceLabels[] = {gsv_caption("自动"), "CPU", "CUDA"};
constexpr const char* kDeviceValues[] = {"auto", "cpu", "cuda"};
const char* const kBackendLabels[] = {"Whisper (GGML)", "Faster-Whisper (CTranslate2)", gsv_caption("Fun-ASR-Nano / 粤语 UniASR"), gsv_caption("达摩 Paraformer")};
const char* const kSizeLabels[] = {gsv_caption("自选"), "medium", "medium.en", "large-v2", "large-v3", "large-v3-turbo"};
const char* const kPrecisionLabels[] = {gsv_caption("自动"), "FP32", "FP16", "INT8"};
constexpr const char* kPrecisionValues[] = {"auto", "float32", "float16", "int8"};

void folder_row(auto& row, App& app, const char* title, std::string& path, bool open) {
    row.label = title;
    row.valueFn = [&path] { return path; };
    row.showOpen = open;
    row.onOpen = [&app, &path] { app.open_path(path); };
    row.onBrowse = [title, &path] {
        dialogs().pick_folder([&path](const std::string& value) { if (!value.empty()) path = value; }, title);
    };
}

void model_row(auto& row, const char* title, std::string& path, const char* pattern) {
    row.label = title;
    row.valueFn = [&path] { return path; };
    row.showOpen = false;
    row.onBrowse = [title, pattern, &path] {
        dialogs().pick_file([&path](const std::string& value) { if (!value.empty()) path = value; },
                            title, {{title, pattern}, {gsv_caption("所有文件"), "*.*"}});
    };
}

} // namespace

GsvAsrPanel::GsvAsrPanel(App& app) : app_(app), model_(app.cfg.whisper_model),
    funasr_models_(vocsp::default_gsv_asr_options().funasr_models),
    output_(path_join(path_join(app.cfg.output_dir, "gsv"), "asr")), vad_(app.cfg.vad_model),
    languages_(vocsp::whisper_languages()), use_vad_(!vad_.empty()) {
    auto& form = panel_.child.at<Id("asrForm")>();
    auto& title = form.at<Id("title")>();
    title.title = gsv_caption("语音识别", "语音识别");
    title.subtitle = gsv_caption("转写目录中的音频并生成 GPT-SoVITS .list 标注清单。");
    folder_row(form.at<Id("input")>(), app_, gsv_caption("输入音频目录", "输入待处理音频文件夹路径"), input_, false);
    folder_row(form.at<Id("output")>(), app_, gsv_caption("清单输出目录", "输出文件夹路径"), output_, true);
    folder_row(form.at<Id("funasrModel")>(), app_, gsv_caption("FunASR GGUF 权重目录"), funasr_models_, false);
    model_row(form.at<Id("model")>(), gsv_caption("Whisper GGML 权重"), model_, "*.bin");
    auto& ct2 = form.at<Id("ct2Model")>();
    ct2.label = gsv_caption("CTranslate2 权重目录");
    ct2.valueFn = [this] { return ct2_path(); };
    ct2.showOpen = false;
    ct2.onBrowse = [this] {
        dialogs().pick_folder([this](const std::string& value) {
            if (value.empty()) return;
            ct2_model_ = value;
            size_ = 0;
        }, gsv_caption("选择 CTranslate2 权重目录"));
    };
    auto& backends = form.at<Id("asrBackends")>();
    backends.at<Id("backendLabel")>().text = gsv_caption("引擎", "ASR 模型");
    backends.at<Id("sizeLabel")>().text = gsv_caption("模型", "ASR 模型尺寸");
    backends.at<Id("precisionLabel")>().text = gsv_caption("精度", "数据类型精度");
    auto assign_combo = [](auto& combo, const auto& names, int& selected) {
        combo.items = names;
        combo.count = static_cast<int>(std::size(names));
        combo.current = &selected;
        setStretch(combo, 1.0f);
    };
    assign_combo(backends.at<Id("backend")>(), kBackendLabels, backend_);
    assign_combo(backends.at<Id("size")>(), kSizeLabels, size_);
    assign_combo(backends.at<Id("precision")>(), kPrecisionLabels, precision_);
    model_row(form.at<Id("vad")>(), gsv_caption("Silero VAD 权重"), vad_, "*.jit;*.pt");
    auto& params = form.at<Id("asrParameters")>();
    params.at<Id("languageLabel")>().text = gsv_caption("语言", "ASR 语言设置");
    language_labels_.reserve(languages_.size());
    for (const auto& code : languages_) language_labels_.push_back(code == "auto" ? gsv_caption("自动识别") : code.c_str());
    for (const auto code : vocsp::funasr_nano_languages()) {
        nano_language_labels_.push_back(code == "auto" ? gsv_caption("自动识别") : code.data());
    }
    auto& language = params.at<Id("language")>();
    language.popupMaxHeightInItems = 12;
    setStretch(language, 1.0f);
    params.at<Id("deviceLabel")>().text = gsv_caption("设备");
    auto& device = params.at<Id("device")>();
    device.items = kDeviceLabels;
    device.count = static_cast<int>(std::size(kDeviceLabels));
    device.current = &device_;
    setStretch(device, 1.0f);
    auto& use_vad = params.at<Id("vadEnabled")>();
    use_vad.name = gsv_caption("过滤静音");
    use_vad.checked = &use_vad_;
    auto& actions = form.at<Id("asrActions")>();
    actions.at<Id("run")>().label = gsv_caption("开始识别", "语音识别");
    actions.at<Id("run")>().onClick = [this] { start(); };
    actions.at<Id("cancel")>().label = gsv_caption("取消");
    actions.at<Id("cancel")>().onClick = [this] { cancel(); };
    auto& manifest = form.at<Id("manifest")>();
    manifest.label = gsv_caption("最近生成的清单");
    manifest.valueFn = [this] { return last_manifest(); };
    manifest.showBrowse = false;
    manifest.onOpen = [this] { app_.open_path(path_parent(last_manifest())); };
}

std::string GsvAsrPanel::last_manifest() const {
    std::scoped_lock lock(mutex_);
    return status_.manifest;
}

std::string GsvAsrPanel::ct2_path() const {
    if (size_ == 0) return ct2_model_;
    return vocsp::ct2_preset_path(kSizeLabels[size_]);
}

void GsvAsrPanel::start() {
    if (worker_.joinable()) worker_.join();
    const bool use_funasr = backend_ >= 2;
    std::string language = languages_[language_];
    if (backend_ == 2) language = vocsp::funasr_nano_languages()[nano_language_];
    else if (backend_ == 3) language = "zh";
    vocsp::GsvAsrOptions request{.input_dir = input_, .output_dir = output_, .whisper_model = model_,
        .vad_model = use_vad_ ? vad_ : "", .language = std::move(language),
        .device = use_funasr ? "cpu" : kDeviceValues[device_],
        .ct2_model = backend_ == 1 ? ct2_path() : "", .precision = kPrecisionValues[backend_ == 1 ? precision_ : 0],
        .ct2_preset = backend_ == 1 && size_ > 0 ? kSizeLabels[size_] : "",
        .funasr_variant = use_funasr ? (backend_ == 2 ? "nano" : "paraformer") : "", .funasr_models = funasr_models_};
    {
        std::scoped_lock lock(mutex_);
        auto previous = std::move(status_.manifest);
        status_ = {.running = true, .message = gsv_caption("正在扫描输入"), .manifest = std::move(previous)};
    }
    try {
        worker_ = std::jthread([this, request = std::move(request)](std::stop_token stop) {
            try {
                const auto result = vocsp::run_gsv_asr(request, stop, [this](const vocsp::GsvAsrProgress& update) {
                    std::scoped_lock lock(mutex_);
                    status_.finished = update.finished;
                    status_.total = update.total;
                    status_.backend = update.backend;
                    status_.message = !update.file.empty() ? update.file
                        : (!update.note.empty() ? update.note : (update.backend.empty() ? gsv_caption("正在加载模型") : gsv_caption("正在识别")));
                    if (!update.error.empty()) status_.last_error = update.file + "  " + update.error;
                    else if (!update.file.empty() && !update.note.empty()) status_.last_error = update.file + "  " + update.note;
                });
                std::scoped_lock lock(mutex_);
                status_.running = false;
                status_.message = gsv_format("{} · 成功 {} 个文件 · 失败 {} 个文件",
                    result.cancelled ? gsv_caption("已取消") : (result.manifest.empty() ? gsv_caption("未生成清单") : gsv_caption("识别完成")),
                    result.succeeded, result.failed);
                if (!result.manifest.empty()) status_.manifest = result.manifest;
            } catch (const std::exception& error) {
                std::scoped_lock lock(mutex_);
                status_.running = false;
                status_.message = gsv_caption("识别失败");
                status_.last_error = error.what();
            }
        });
    } catch (const std::exception& error) {
        std::scoped_lock lock(mutex_);
        status_.running = false;
        status_.message = gsv_caption("无法启动识别任务");
        status_.last_error = error.what();
    }
}

void GsvAsrPanel::cancel() {
    std::scoped_lock lock(mutex_);
    if (!status_.running) return;
    status_.cancelling = true;
    worker_.request_stop();
}

void GsvAsrPanel::draw(const Rect& rect) {
    Status state;
    {
        std::scoped_lock lock(mutex_);
        state = status_;
    }
    if (state.running) requestFrame();
    const float fs = metrics::fontSize();
    style_card(panel_, fs);
    auto& scroll = panel_.child;
    scroll.height = std::max(0.0f, rect.h - 2.0f * fs);
    scroll.border = false;   // 外层已有 Card，避免卡片里再套一圈边框
    scroll.padding = {fs * 0.6f, fs * 0.4f};
    auto& form = scroll.at<Id("asrForm")>();
    form.spacing = fs * 0.45f;
    setEnabled(form.at<Id("input")>(), !state.running);
    setEnabled(form.at<Id("output")>(), !state.running);
    setEnabled(form.at<Id("model")>(), !state.running);
    setEnabled(form.at<Id("ct2Model")>(), !state.running);
    setEnabled(form.at<Id("funasrModel")>(), !state.running);
    auto& backends = form.at<Id("asrBackends")>();
    setEnabled(backends, !state.running);
    const bool use_ct2 = backend_ == 1;
    const bool use_funasr = backend_ >= 2;
    setVisible(backends.at<Id("sizeLabel")>(), use_ct2);
    setVisible(backends.at<Id("size")>(), use_ct2);
    setVisible(backends.at<Id("precisionLabel")>(), use_ct2);
    setVisible(backends.at<Id("precision")>(), use_ct2);
    setVisible(form.at<Id("model")>(), backend_ == 0);
    setVisible(form.at<Id("ct2Model")>(), use_ct2);
    setVisible(form.at<Id("funasrModel")>(), use_funasr);
    auto& params = form.at<Id("asrParameters")>();
    setEnabled(params, !state.running);
    setVisible(params, backend_ != 3);
    auto& language = params.at<Id("language")>();
    auto& labels = backend_ == 2 ? nano_language_labels_ : language_labels_;
    language.items = labels.data();
    language.count = static_cast<int>(labels.size());
    language.current = backend_ == 2 ? &nano_language_ : &language_;
    setVisible(params.at<Id("deviceLabel")>(), !use_funasr);
    setVisible(params.at<Id("device")>(), !use_funasr);
    setVisible(params.at<Id("vadEnabled")>(), !use_funasr);
    setEnabled(form.at<Id("vad")>(), !state.running);
    setVisible(form.at<Id("vad")>(), !use_funasr && use_vad_);
    auto& actions = form.at<Id("asrActions")>();
    const bool model_ready = use_funasr ? !funasr_models_.empty()
        : !(use_ct2 ? ct2_path() : model_).empty() && (!use_vad_ || !vad_.empty());
    const bool ready = !input_.empty() && !output_.empty() && model_ready;
    setEnabled(actions.at<Id("run")>(), ready && !state.running);
    setEnabled(actions.at<Id("cancel")>(), state.running && !state.cancelling);
    auto& progress = form.at<Id("progress")>();
    const float fraction = state.total ? static_cast<float>(state.finished) / static_cast<float>(state.total) : 0;
    progress.fractionFn = [fraction] { return fraction; };
    progress.overlay = std::format("{} / {}", state.finished, state.total);
    setVisible(progress, state.total != 0);
    auto& status = form.at<Id("status")>();
    status.text = state.running && state.cancelling ? gsv_caption("正在取消") : state.message;
    if (!state.backend.empty()) status.text += "  ·  " + state.backend;
    if (!state.last_error.empty()) status.text += "\n" + state.last_error;
    setVisible(form.at<Id("manifest")>(), !state.manifest.empty());
    layout(panel_, rect);
}

} // namespace voc::ui
