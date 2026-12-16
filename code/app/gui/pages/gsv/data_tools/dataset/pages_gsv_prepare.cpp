import std;
import mkui;
import gsv;
import voc.gui.pages.gsv.data_tools.dataset.page_gsv_prepare;
import voc.gui.pages.gsv.gsv_i18n;
import voc.gui.platform;
import voc.gui.theme;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc::ui {
using Mk::ui::operator""_id;

using namespace Mk::wg2;

namespace {

constexpr const char* kDevices[] = {"CPU", "CUDA"};

void dataset_folder(voc::WorkspaceSettings& app, DialogService& dialogs, auto& row, const char* title, std::string& path) {
    row.label = title;
    row.valueFn = [&path] { return path; };
    row.showOpen = false;
    row.onBrowse = [&dialogs, title, &path] {
        dialogs.pick_folder([&path](const std::string& value) { if (!value.empty()) path = value; }, title);
    };
}

} // namespace

void GsvPreparePanel::load_defaults() {
    auto& app = prefs_;
    output_ = path_join(app.cfg.root, "training/gsv/datasets");
    models_ = app.cfg.gsv_models;
    frontend_ = app.cfg.gsv_frontend.empty() ? AppConfig::auto_gsv_frontend()
        : app.cfg.gsv_frontend;
}

void GsvPreparePanel::connect(DialogService& dialogs) {
    ready_ = ui.events().on<WorkspaceReady>([this](const auto&) { load_defaults(); });
    auto& app = prefs_;
    auto& form = ui["prepareScroll"_id]["prepareForm"_id];
    form["title"_id].title = gsv_caption("V5 数据集准备", "训练集格式化工具");
    form["title"_id].subtitle = gsv_caption("从标注清单生成音素、BERT、HuBERT、32 kHz 音频和语义 token。");
    auto& input = form["input"_id];
    input.label = gsv_caption("输入标注清单", "标注文件路径 (含文件后缀 *.list)");
    input.openLabel = gsv_caption("用最近");
    input.valueFn = [this] { return input_; };
    input.onOpen = [this] { manual_input_ = false; };
    input.onBrowse = [this, &dialogs] {
        dialogs.pick_file([this](const std::string& value) {
            if (value.empty()) return;
            manual_input_ = true;
            input_ = value;
        }, gsv_caption("选择训练标注清单"), {{gsv_caption("GPT-SoVITS 标注清单"), "*.list"}});
    };
    auto& root = form["audioRoot"_id];
    dataset_folder(app, dialogs, root, gsv_caption("音频根目录（可选）"), audio_root_);
    root.openLabel = gsv_caption("清空");
    root.onOpen = [this] { audio_root_.clear(); };
    auto& output = form["output"_id];
    dataset_folder(app, dialogs, output, gsv_caption("实验输出根目录"), output_);
    output.showOpen = true;
    output.onOpen = [this] { open_path(prefs_.log, prefs_.feedback, output_); };
    auto& experiment = form["experiment"_id];
    setStretch(experiment["name"_id], 1.0f);
    dataset_folder(app, dialogs, form["models"_id], gsv_caption("V5 模型目录"), models_);
    dataset_folder(app, dialogs, form["frontend"_id], gsv_caption("文本前端目录"), frontend_);
    auto& parameters = form["prepareParameters"_id];
    auto& device = parameters["device"_id];
    device.items = kDevices;
    device.count = 2;
    device.current = &device_;
    setStretch(device, 1.0f);
    auto& workers = parameters["workers"_id];
    workers.value = &workers_;
    workers.mn = 1;
    workers.mx = 16;
    setStretch(workers, 1.0f);
    form["shards"_id].placeholder = gsv_caption("分片设备（可选），例如 0-1 或 cpu,cuda:0");
    auto& actions = form["prepareActions"_id];
    actions["run"_id].onClick([this] { start(); });
    actions["cancel"_id].onClick([this] { cancel(); });
    auto& dataset = form["dataset"_id];
    dataset.label = gsv_caption("已发布的训练数据集");
    dataset.showBrowse = false;
    dataset.valueFn = [this] { return latest_dataset(); };
    dataset.onOpen = [this] { open_path(prefs_.log, prefs_.feedback, latest_dataset()); };
}

std::string GsvPreparePanel::latest_dataset() {
    return job_->snapshot().dataset;
}

void GsvPreparePanel::start() {
    try {
        const auto& field = ui["prepareScroll"_id]["prepareForm"_id]["experiment"_id]["name"_id];
        auto experiment = trim_copy(field.text);
        if (experiment.empty()) experiment = path_stem(input_);
        const auto name = to_path(experiment);
        if (name.empty() || name.has_root_path() || name.filename() != name || name == L"." || name == L".." ||
            experiment.find_first_of("/\\:*?\"<>|") != std::string::npos || experiment.back() == '.') {
            throw std::invalid_argument(gsv_caption("实验名称必须是一个有效的目录名"));
        }
        gsv::train::PrepareDatasetOptions request{.input = to_path(input_), .output = to_path(output_) / name,
            .audio_root = to_path(audio_root_), .models = to_path(models_), .data = to_path(frontend_),
            .device = device_ == 0 ? "cpu" : "cuda",
            .shard_devices = trim_copy(ui["prepareScroll"_id]["prepareForm"_id]["shards"_id].text),
            .n_process = workers_, .reuse_existing = true, .cuda_half = prefs_.cfg.gsv_use_fp16 != "off"};
        job_->start(std::move(request));
    } catch (const std::exception& error) { job_->fail(error.what()); }
}

void GsvPreparePanel::cancel() { job_->cancel(); }

void GsvPreparePanel::refresh(const Rect& rect, const std::string& suggested_manifest) {
    const auto state = job_->snapshot();
    if (!state.running && !manual_input_ && input_ != suggested_manifest) {
        input_ = suggested_manifest;
        requestFrame();
    }
    if (state.running) requestFrame();
    const float fs = metrics::fontSize();
    style_card(ui.root(), fs);
    auto& scroll = ui["prepareScroll"_id];
    scroll.height = std::max(0.0f, rect.h - 2.0f * fs);
    scroll.border = false;   // 外层已有 Card，避免卡片里再套一圈边框
    scroll.padding = {fs * 0.6f, fs * 0.4f};
    auto& form = scroll["prepareForm"_id];
    form.spacing = fs * 0.45f;
    form["input"_id].showOpen = manual_input_ && !suggested_manifest.empty();
    form["audioRoot"_id].showOpen = !audio_root_.empty();
    auto& experiment = form["experiment"_id];
    experiment["name"_id].placeholder = input_.empty() ? gsv_caption("默认使用清单名称") : path_stem(input_);
    setEnabled(form["input"_id], !state.running);
    setEnabled(form["audioRoot"_id], !state.running);
    setEnabled(form["output"_id], !state.running);
    setEnabled(form["models"_id], !state.running);
    setEnabled(form["frontend"_id], !state.running);
    setEnabled(form["prepareParameters"_id], !state.running);
    setEnabled(form["shards"_id], !state.running);
    setEnabled(experiment, !state.running);
    auto& actions = form["prepareActions"_id];
    const bool ready = !input_.empty() && !output_.empty() && !models_.empty() && !frontend_.empty();
    setEnabled(actions["run"_id], ready && !state.running);
    setEnabled(actions["cancel"_id], state.running && !state.cancelling);
    auto& progress = form["progress"_id];
    const float fraction = state.total ? static_cast<float>(state.finished) / static_cast<float>(state.total) : 0;
    progress.value = fraction;
    progress.overlay = std::format("{} / {}", state.finished, state.total);
    setVisible(progress, state.total != 0);
    auto& status = form["status"_id];
    std::string message = state.running && state.cancelling ? gsv_caption("正在取消") : state.message;
    if (!state.last_error.empty()) message += "\n" + state.last_error;
    status.text = std::move(message);
    setVisible(form["dataset"_id], !state.dataset.empty());
}

} // namespace voc::ui
