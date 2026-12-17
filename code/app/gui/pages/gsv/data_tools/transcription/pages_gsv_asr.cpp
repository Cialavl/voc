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

} // namespace

void GsvAsrPanel::connect(DialogService& dialogs) {
    auto& app = prefs_;
    ready_ = ui.events().on<WorkspaceReady>([this](const auto&) { use_vad_ = !prefs_.cfg.vad_model.empty(); resolve_preset(); });
    languages_ = vocsp::whisper_languages();
    auto& form = ui["asrScroll"_id]["asrForm"_id];
    field_ui::heading(form["title"_id], gsv_caption("语音识别", "语音识别"), gsv_caption("转写目录中的音频并生成 GPT-SoVITS .list 标注清单。"));
    form["input"_id].folder(dialogs, gsv_caption("输入音频目录", "输入待处理音频文件夹路径"));
    auto& output = form["output"_id];
    output.folder(dialogs, app.log, app.feedback, gsv_caption("清单输出目录", "输出文件夹路径"));
    output.defaultPath = [this] { return path_join(prefs_.cfg.output_dir, "gsv/asr"); };
    auto& funasr = form["funasrModel"_id];
    funasr.folder(dialogs, gsv_caption("FunASR GGUF 权重目录"));
    funasr.defaultPath = [this] { return prefs_.models.funasr; };
    auto& whisper = form["model"_id];
    whisper.file(dialogs, gsv_caption("Whisper GGML 权重"), "*.bin");
    whisper.defaultPath = [this] { return prefs_.cfg.whisper_model; };
    auto& ct2 = form["ct2Model"_id];
    field_ui::title(ct2) = gsv_caption("CTranslate2 权重目录");
    field_ui::value(ct2).valueFn = [this] { return ct2_path(); };
    field_ui::browse(ct2).onClick = [this, &dialogs, &ct2] {
        dialogs.pick_folder([this, &ct2](const std::string& value) {
            if (value.empty()) return;
            ct2.override_path = value;
            ui.find("size"_id).index = 0;
            resolve_preset();
        }, gsv_caption("选择 CTranslate2 权重目录"));
    };
    auto& backends = form["asrBackends"_id];
    auto assign_combo = [](auto& combo, const auto& names) {
        combo.items = names;
        combo.count = static_cast<int>(std::size(names));
        setStretch(combo, 1.0f);
    };
    assign_combo(backends["backend"_id], kBackendLabels);
    assign_combo(backends["size"_id], kSizeLabels);
    backends["size"_id].index = 5;
    backends["size"_id].onChange = [this](int) { resolve_preset(); };
    assign_combo(backends["precision"_id], kPrecisionLabels);
    auto& vad = form["vad"_id];
    vad.file(dialogs, gsv_caption("Silero VAD 权重"), "*.jit;*.pt");
    vad.defaultPath = [this] { return prefs_.cfg.vad_model; };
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
    setStretch(device, 1.0f);
    auto& use_vad = params["vadEnabled"_id];
    use_vad.name = gsv_caption("过滤静音");
    use_vad.checked = &use_vad_;
    auto& actions = form["asrActions"_id];
    actions["run"_id].onClick([this] { start(); });
    actions["cancel"_id].onClick([this] { cancel(); });
    auto& manifest = form["manifest"_id];
    field_ui::configure(manifest, gsv_caption("最近生成的清单"));
    field_ui::open(manifest).onClick = [this] { open_path(prefs_.log, prefs_.feedback, path_parent(last_manifest())); };
}

const std::string& GsvAsrPanel::last_manifest() const {
    return field_ui::value(ui["asrScroll"_id]["asrForm"_id]["manifest"_id]).text.get();
}

void GsvAsrPanel::resolve_preset() {
    preset_path_.clear();
    const int size = ui.find("size"_id).selection();
    if (size == 0) lookup_->cancel();
    else lookup_->submit([size](std::stop_token) { return vocsp::ct2_preset_path(kSizeLabels[size]); });
}

void GsvAsrPanel::collect() {
    if (auto result = lookup_->poll()) {
        if (result->first) preset_path_ = std::move(*result->first);
        else prefs_.feedback.toast("无法定位 Faster-Whisper 模型目录");
    }
    if (auto path = job_->take_output(); !path.empty())
        field_ui::value(ui["asrScroll"_id]["asrForm"_id]["manifest"_id]).text = std::move(path);
}

std::string GsvAsrPanel::ct2_path() const {
    return ui.find("size"_id).selection() == 0 ? ui["asrScroll"_id]["asrForm"_id]["ct2Model"_id].path() : preset_path_;
}

void GsvAsrPanel::start() {
    const int backend = ui.find("backend"_id).selection();
    const int size = ui.find("size"_id).selection();
    if (backend == 1 && ct2_path().empty()) return;
    auto& form = ui["asrScroll"_id]["asrForm"_id];
    const bool use_funasr = backend >= 2;
    std::string language = languages_[language_];
    if (backend == 2) language = vocsp::funasr_nano_languages()[nano_language_];
    else if (backend == 3) language = "zh";
    vocsp::GsvAsrOptions request{.input_dir = form["input"_id].path(), .output_dir = form["output"_id].path(), .whisper_model = form["model"_id].path(),
        .vad_model = use_vad_ ? form["vad"_id].path() : "", .language = std::move(language),
        .device = kDeviceValues[ui.find("device"_id).selection()],
        .ct2_model = backend == 1 ? ct2_path() : "", .precision = kPrecisionValues[backend == 1 ? ui.find("precision"_id).selection() : 0],
        .ct2_preset = backend == 1 && size > 0 ? kSizeLabels[size] : "",
        .funasr_variant = use_funasr ? (backend == 2 ? "nano" : "paraformer") : "", .funasr_models = form["funasrModel"_id].path()};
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
    setEnabled(form.at<mk::Id("input")>(), !state.running);
    setEnabled(form.at<mk::Id("output")>(), !state.running);
    setEnabled(form.at<mk::Id("model")>(), !state.running);
    setEnabled(form.at<mk::Id("ct2Model")>(), !state.running);
    setEnabled(form.at<mk::Id("funasrModel")>(), !state.running);
    auto& backends = form["asrBackends"_id];
    setEnabled(backends, !state.running);
    const int backend = backends["backend"_id].selection();
    const bool use_ct2 = backend == 1;
    const bool use_funasr = backend >= 2;
    setVisible(backends["sizeLabel"_id], use_ct2);
    setVisible(backends["size"_id], use_ct2);
    setVisible(backends["precisionLabel"_id], use_ct2);
    setVisible(backends["precision"_id], use_ct2);
    setVisible(form.at<mk::Id("model")>(), backend == 0);
    setVisible(form.at<mk::Id("ct2Model")>(), use_ct2);
    setVisible(form.at<mk::Id("funasrModel")>(), use_funasr);
    auto& params = form["asrParameters"_id];
    setEnabled(params, !state.running);
    setVisible(params, true);
    setVisible(params["languageLabel"_id], backend != 3);
    setVisible(params["language"_id], backend != 3);
    auto& language = params["language"_id];
    auto& labels = backend == 2 ? nano_language_labels_ : language_labels_;
    language.items = labels.data();
    language.count = static_cast<int>(labels.size());
    language.current = backend == 2 ? &nano_language_ : &language_;
    setVisible(params["vadEnabled"_id], !use_funasr);
    setEnabled(form.at<mk::Id("vad")>(), !state.running);
    setVisible(form.at<mk::Id("vad")>(), !use_funasr && use_vad_);
    auto& actions = form["asrActions"_id];
    const bool model_ready = use_funasr ? !form["funasrModel"_id].path().empty()
        : !(use_ct2 ? ct2_path() : form["model"_id].path()).empty() && (!use_vad_ || !form["vad"_id].path().empty());
    const bool ready = !form["input"_id].path().empty() && !form["output"_id].path().empty() && model_ready;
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
    setVisible(form["manifest"_id], !last_manifest().empty());
}

} // namespace voc::ui
