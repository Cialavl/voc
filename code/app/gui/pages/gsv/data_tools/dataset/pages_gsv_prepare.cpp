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

} // namespace

void GsvPreparePanel::default_manifest(std::function<std::string()> source) {
    ui.find("input"_id).defaultPath = std::move(source);
}

void GsvPreparePanel::connect(DialogService& dialogs) {
    auto& app = prefs_;
    auto& form = ui["prepareScroll"_id]["prepareForm"_id];
    field_ui::heading(form["title"_id], gsv_caption("V5 数据集准备", "训练集格式化工具"), gsv_caption("从标注清单生成音素、BERT、HuBERT、32 kHz 音频和语义 token。"));
    auto& input = form["input"_id];
    input.file(dialogs, gsv_caption("输入标注清单", "标注文件路径 (含文件后缀 *.list)"), "*.list");
    field_ui::reset(input).label = gsv_caption("用最近");
    auto& root = form["audioRoot"_id];
    root.folder(dialogs, gsv_caption("音频根目录（可选）"));
    root.allow_clear(gsv_caption("清空"));
    auto& output = form["output"_id];
    output.folder(dialogs, app.log, app.feedback, gsv_caption("实验输出根目录"));
    output.defaultPath = [this] { return path_join(prefs_.cfg.root, "training/gsv/datasets"); };
    auto& experiment = form["experiment"_id];
    setStretch(experiment["name"_id], 1.0f);
    auto& models = form["models"_id];
    models.folder(dialogs, gsv_caption("V5 模型目录"));
    models.defaultPath = [this] { return prefs_.cfg.gsv_models; };
    auto& frontend = form["frontend"_id];
    frontend.folder(dialogs, gsv_caption("文本前端目录"));
    frontend.defaultPath = [this] {
        return prefs_.cfg.gsv_frontend.empty() ? prefs_.models.automatic.gsv_frontend : prefs_.cfg.gsv_frontend;
    };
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
    field_ui::configure(dataset, gsv_caption("已发布的训练数据集"));
    field_ui::open(dataset).onClick = [this] { open_path(prefs_.log, prefs_.feedback, latest_dataset()); };
}

const std::string& GsvPreparePanel::latest_dataset() const {
    return field_ui::value(ui["prepareScroll"_id]["prepareForm"_id]["dataset"_id]).text.get();
}

void GsvPreparePanel::collect() {
    if (auto path = job_->take_output(); !path.empty())
        field_ui::value(ui["prepareScroll"_id]["prepareForm"_id]["dataset"_id]).text = std::move(path);
}

void GsvPreparePanel::start() {
    try {
        auto& form = ui["prepareScroll"_id]["prepareForm"_id];
        const auto input = form["input"_id].path();
        const auto& field = form["experiment"_id]["name"_id];
        auto experiment = trim_copy(field.text);
        if (experiment.empty()) experiment = path_stem(input);
        const auto name = to_path(experiment);
        if (name.empty() || name.has_root_path() || name.filename() != name || name == L"." || name == L".." ||
            experiment.find_first_of("/\\:*?\"<>|") != std::string::npos || experiment.back() == '.') {
            throw std::invalid_argument(gsv_caption("实验名称必须是一个有效的目录名"));
        }
        gsv::train::PrepareDatasetOptions request{.input = to_path(input), .output = to_path(form["output"_id].path()) / name,
            .audio_root = to_path(form["audioRoot"_id].path()), .models = to_path(form["models"_id].path()), .data = to_path(form["frontend"_id].path()),
            .device = device_ == 0 ? "cpu" : "cuda",
            .shard_devices = trim_copy(form["shards"_id].text),
            .n_process = workers_, .reuse_existing = true, .cuda_half = prefs_.cfg.gsv_use_fp16 != "off"};
        job_->start(std::move(request));
    } catch (const std::exception& error) { job_->fail(error.what()); }
}

void GsvPreparePanel::cancel() { job_->cancel(); }

void GsvPreparePanel::refresh(const Rect& rect) {
    const auto state = job_->snapshot();
    if (state.running) requestFrame();
    const float fs = metrics::fontSize();
    style_card(ui.root(), fs);
    auto& scroll = ui["prepareScroll"_id];
    scroll.height = std::max(0.0f, rect.h - 2.0f * fs);
    scroll.border = false;   // 外层已有 Card，避免卡片里再套一圈边框
    scroll.padding = {fs * 0.6f, fs * 0.4f};
    auto& form = scroll["prepareForm"_id];
    form.spacing = fs * 0.45f;
    const auto input = form["input"_id].path();
    auto& experiment = form["experiment"_id];
    experiment["name"_id].placeholder = input.empty() ? gsv_caption("默认使用清单名称") : path_stem(input);
    setEnabled(form.at<mk::Id("input")>(), !state.running);
    setEnabled(form.at<mk::Id("audioRoot")>(), !state.running);
    setEnabled(form.at<mk::Id("output")>(), !state.running);
    setEnabled(form.at<mk::Id("models")>(), !state.running);
    setEnabled(form.at<mk::Id("frontend")>(), !state.running);
    setEnabled(form["prepareParameters"_id], !state.running);
    setEnabled(form["shards"_id], !state.running);
    setEnabled(experiment, !state.running);
    auto& actions = form["prepareActions"_id];
    const bool ready = !input.empty() && !form["output"_id].path().empty() && !form["models"_id].path().empty() && !form["frontend"_id].path().empty();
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
    setVisible(form["dataset"_id], !latest_dataset().empty());
}

} // namespace voc::ui
