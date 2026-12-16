import std;
import mkui;
import voc.gui.components;
import voc.gui.pages.gsv.data_tools.transcription.page_gsv_asr;
import voc.gui.pages.gsv.gsv_i18n;
import voc.gui.platform;
import voc.gui.theme;
import voc.workflows.transcription.gsv_asr;
import voc.assets.whisper_weights;

import voc.inference.whisper;
import voc.foundation.paths;

namespace voc::ui {
using Mk::ui::operator""_id;

using namespace Mk::wg2;

namespace {

const char* const kDeviceLabels[] = {gsv_caption("自动"), "CPU", "CUDA"};
constexpr const char* kDeviceValues[] = {"auto", "cpu", "cuda"};
const char* const kBackendLabels[] = {"Whisper (GGML)", "Faster-Whisper (CTranslate2)", gsv_caption("Fun-ASR-Nano / 粤语 UniASR"), gsv_caption("达摩 Paraformer")};
const char* const kSizeLabels[] = {gsv_caption("自选"), "medium", "medium.en", "large-v2", "large-v3", "large-v3-turbo"};
const char* const kPrecisionLabels[] = {gsv_caption("自动"), "FP32", "FP16", "INT8"};
constexpr const char* kPrecisionValues[] = {"auto", "float32", "float16", "int8"};

void folder_row(auto& row, voc::WorkspaceSettings& app, DialogService& dialogs, const char* title, std::string& path, bool open) {
    row.label = title;
    row.valueFn = [&path] { return path; };
    row.showOpen = open;
    row.onOpen = [&app, &path] { open_path(app.log, app.feedback, path); };
    row.onBrowse = [&dialogs, title, &path] {
        dialogs.pick_folder([&path](const std::string& value) { if (!value.empty()) path = value; }, title);
    };
}

void model_row(voc::WorkspaceSettings& app, DialogService& dialogs, auto& row, const char* title, std::string& path, const char* pattern) {
    row.label = title;
    row.valueFn = [&path] { return path; };
    row.showOpen = false;
    row.onBrowse = [&dialogs, title, pattern, &path] {
        dialogs.pick_file([&path](const std::string& value) { if (!value.empty()) path = value; },
                            title, {{title, pattern}, {gsv_caption("所有文件"), "*.*"}});
    };
}

} // namespace

void GsvAsrPanel::load_defaults() {
    auto& app = prefs_;
    model_ = app.cfg.whisper_model;
    funasr_models_ = vocsp::default_gsv_asr_options().funasr_models;
    output_ = path_join(path_join(app.cfg.output_dir, "gsv"), "asr");
    vad_ = app.cfg.vad_model;
    use_vad_ = !vad_.empty();
}

void GsvAsrPanel::connect(DialogService& dialogs) {
    ready_ = ui.events().on<WorkspaceReady>([this](const auto&) { load_defaults(); });
    auto& app = prefs_;
    languages_ = vocsp::whisper_languages();
    auto& form = ui["asrScroll"_id]["asrForm"_id];
    auto& title = form["title"_id];
    title.title = gsv_caption("语音识别", "语音识别");
    title.subtitle = gsv_caption("转写目录中的音频并生成 GPT-SoVITS .list 标注清单。");
    folder_row(form["input"_id], app, dialogs, gsv_caption("输入音频目录", "输入待处理音频文件夹路径"), input_, false);
    folder_row(form["output"_id], app, dialogs, gsv_caption("清单输出目录", "输出文件夹路径"), output_, true);
    folder_row(form["funasrModel"_id], app, dialogs, gsv_caption("FunASR GGUF 权重目录"), funasr_models_, false);
    model_row(app, dialogs, form["model"_id], gsv_caption("Whisper GGML 权重"), model_, "*.bin");
    auto& ct2 = form["ct2Model"_id];
    ct2.label = gsv_caption("CTranslate2 权重目录");
    ct2.valueFn = [this] { return ct2_path(); };
    ct2.showOpen = false;
    ct2.onBrowse = [this, &dialogs] {
        dialogs.pick_folder([this](const std::string& value) {
            if (value.empty()) return;
            ct2_model_ = value;
            size_ = 0;
        }, gsv_caption("选择 CTranslate2 权重目录"));
    };
    auto& backends = form["asrBackends"_id];
    auto assign_combo = [](auto& combo, const auto& names, int& selected) {
        combo.items = names;
        combo.count = static_cast<int>(std::size(names));
        combo.current = &selected;
        setStretch(combo, 1.0f);
    };
    assign_combo(backends["backend"_id], kBackendLabels, backend_);
    assign_combo(backends["size"_id], kSizeLabels, size_);
    assign_combo(backends["precision"_id], kPrecisionLabels, precision_);
    model_row(app, dialogs, form["vad"_id], gsv_caption("Silero VAD 权重"), vad_, "*.jit;*.pt");
    auto& params = form["asrParameters"_id];
    language_labels_.reserve(languages_.size());
    for (const auto& code : languages_) language_labels_.push_back(code == "auto" ? gsv_caption("自动识别") : code.c_str());
    for (const auto code : vocsp::funasr_nano_languages()) {
        nano_language_labels_.push_back(code == "auto" ? gsv_caption("自动识别") : code.data());
    }
    auto& language = params["language"_id];
    language.popupMaxHeightInItems = 12;
    setStretch(language, 1.0f);
    auto& device = params["device"_id];
    device.items = kDeviceLabels;
    device.count = static_cast<int>(std::size(kDeviceLabels));
    device.current = &device_;
    setStretch(device, 1.0f);
    auto& use_vad = params["vadEnabled"_id];
    use_vad.name = gsv_caption("过滤静音");
    use_vad.checked = &use_vad_;
    auto& actions = form["asrActions"_id];
    actions["run"_id].onClick([this] { start(); });
    actions["cancel"_id].onClick([this] { cancel(); });
    auto& manifest = form["manifest"_id];
    manifest.label = gsv_caption("最近生成的清单");
    manifest.valueFn = [this] { return last_manifest(); };
    manifest.showBrowse = false;
    manifest.onOpen = [this] { open_path(prefs_.log, prefs_.feedback, path_parent(last_manifest())); };
}

std::string GsvAsrPanel::last_manifest() const {
    return job_->snapshot().manifest;
}

std::string GsvAsrPanel::ct2_path() const {
    if (size_ == 0) return ct2_model_;
    return vocsp::ct2_preset_path(kSizeLabels[size_]);
}

void GsvAsrPanel::start() {
    const bool use_funasr = backend_ >= 2;
    std::string language = languages_[language_];
    if (backend_ == 2) language = vocsp::funasr_nano_languages()[nano_language_];
    else if (backend_ == 3) language = "zh";
    vocsp::GsvAsrOptions request{.input_dir = input_, .output_dir = output_, .whisper_model = model_,
        .vad_model = use_vad_ ? vad_ : "", .language = std::move(language),
        .device = kDeviceValues[device_],
        .ct2_model = backend_ == 1 ? ct2_path() : "", .precision = kPrecisionValues[backend_ == 1 ? precision_ : 0],
        .ct2_preset = backend_ == 1 && size_ > 0 ? kSizeLabels[size_] : "",
        .funasr_variant = use_funasr ? (backend_ == 2 ? "nano" : "paraformer") : "", .funasr_models = funasr_models_};
    job_->start(std::move(request));
}

void GsvAsrPanel::cancel() { job_->cancel(); }

void GsvAsrPanel::refresh(const Rect& rect) {
    const auto state = job_->snapshot();
    if (state.running) requestFrame();
    const float fs = metrics::fontSize();
    style_card(ui.root(), fs);
    auto& scroll = ui["asrScroll"_id];
    scroll.height = std::max(0.0f, rect.h - 2.0f * fs);
    scroll.border = false;   // 外层已有 Card，避免卡片里再套一圈边框
    scroll.padding = {fs * 0.6f, fs * 0.4f};
    auto& form = scroll["asrForm"_id];
    form.spacing = fs * 0.45f;
    setEnabled(form["input"_id], !state.running);
    setEnabled(form["output"_id], !state.running);
    setEnabled(form["model"_id], !state.running);
    setEnabled(form["ct2Model"_id], !state.running);
    setEnabled(form["funasrModel"_id], !state.running);
    auto& backends = form["asrBackends"_id];
    setEnabled(backends, !state.running);
    const bool use_ct2 = backend_ == 1;
    const bool use_funasr = backend_ >= 2;
    setVisible(backends["sizeLabel"_id], use_ct2);
    setVisible(backends["size"_id], use_ct2);
    setVisible(backends["precisionLabel"_id], use_ct2);
    setVisible(backends["precision"_id], use_ct2);
    setVisible(form["model"_id], backend_ == 0);
    setVisible(form["ct2Model"_id], use_ct2);
    setVisible(form["funasrModel"_id], use_funasr);
    auto& params = form["asrParameters"_id];
    setEnabled(params, !state.running);
    setVisible(params, true);
    setVisible(params["languageLabel"_id], backend_ != 3);
    setVisible(params["language"_id], backend_ != 3);
    auto& language = params["language"_id];
    auto& labels = backend_ == 2 ? nano_language_labels_ : language_labels_;
    language.items = labels.data();
    language.count = static_cast<int>(labels.size());
    language.current = backend_ == 2 ? &nano_language_ : &language_;
    setVisible(params["vadEnabled"_id], !use_funasr);
    setEnabled(form["vad"_id], !state.running);
    setVisible(form["vad"_id], !use_funasr && use_vad_);
    auto& actions = form["asrActions"_id];
    const bool model_ready = use_funasr ? !funasr_models_.empty()
        : !(use_ct2 ? ct2_path() : model_).empty() && (!use_vad_ || !vad_.empty());
    const bool ready = !input_.empty() && !output_.empty() && model_ready;
    setEnabled(actions["run"_id], ready && !state.running);
    setEnabled(actions["cancel"_id], state.running && !state.cancelling);
    auto& progress = form["progress"_id];
    const float fraction = state.total ? static_cast<float>(state.finished) / static_cast<float>(state.total) : 0;
    progress.value = fraction;
    progress.overlay = std::format("{} / {}", state.finished, state.total);
    setVisible(progress, state.total != 0);
    auto& status = form["status"_id];
    std::string message = state.running && state.cancelling ? gsv_caption("正在取消") : state.message;
    if (!state.backend.empty()) message += "  ·  " + state.backend;
    if (!state.last_error.empty()) message += "\n" + state.last_error;
    status.text = std::move(message);
    setVisible(form["manifest"_id], !state.manifest.empty());
}

} // namespace voc::ui
