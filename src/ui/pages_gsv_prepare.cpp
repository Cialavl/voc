#include "ui/gsv_i18n.h"
#include "ui/page_gsv_prepare.h"

#include "core/fsutil.h"
#include "core/text.h"
#include "ui/dialog_service.h"
#include "ui/theme.h"

#include <gsv/data_tools.h>

#include <algorithm>
#include <exception>
#include <format>
#include <stdexcept>

namespace voc::ui {

using namespace Mk::wg2;

namespace {

constexpr const char* kDevices[] = {"CPU", "CUDA"};

void dataset_folder(auto& row, const char* title, std::string& path) {
    row.label = title;
    row.valueFn = [&path] { return path; };
    row.showOpen = false;
    row.onBrowse = [title, &path] {
        dialogs().pick_folder([&path](const std::string& value) { if (!value.empty()) path = value; }, title);
    };
}

} // namespace

GsvPreparePanel::GsvPreparePanel(App& app) : app_(app),
    output_(path_join(path_join(app.cfg.output_dir, "gsv"), "datasets")), models_(app.cfg.gsv_models),
    frontend_(app.cfg.gsv_frontend.empty() ? path_join(app.cfg.gsv_root, "out/models/frontend")
        : app.cfg.gsv_frontend) {
    auto& form = panel_.child.at<Id("prepareForm")>();
    form.at<Id("title")>().title = gsv_caption("V5 数据集准备", "训练集格式化工具");
    form.at<Id("title")>().subtitle = gsv_caption("从标注清单生成音素、BERT、HuBERT、32 kHz 音频和语义 token。");
    auto& input = form.at<Id("input")>();
    input.label = gsv_caption("输入标注清单", "标注文件路径 (含文件后缀 *.list)");
    input.openLabel = gsv_caption("用最近");
    input.valueFn = [this] { return input_; };
    input.onOpen = [this] { manual_input_ = false; };
    input.onBrowse = [this] {
        dialogs().pick_file([this](const std::string& value) {
            if (value.empty()) return;
            manual_input_ = true;
            input_ = value;
        }, gsv_caption("选择训练标注清单"), {{gsv_caption("GPT-SoVITS 标注清单"), "*.list"}});
    };
    auto& root = form.at<Id("audioRoot")>();
    dataset_folder(root, gsv_caption("音频根目录（可选）"), audio_root_);
    root.openLabel = gsv_caption("清空");
    root.onOpen = [this] { audio_root_.clear(); };
    auto& output = form.at<Id("output")>();
    dataset_folder(output, gsv_caption("实验输出根目录"), output_);
    output.showOpen = true;
    output.onOpen = [this] { app_.open_path(output_); };
    auto& experiment = form.at<Id("experiment")>();
    experiment.at<Id("label")>().text = gsv_caption("实验名称", "*实验/模型名");
    setStretch(experiment.at<Id("name")>(), 1.0f);
    dataset_folder(form.at<Id("models")>(), gsv_caption("V5 模型目录"), models_);
    dataset_folder(form.at<Id("frontend")>(), gsv_caption("文本前端目录"), frontend_);
    auto& parameters = form.at<Id("prepareParameters")>();
    parameters.at<Id("deviceLabel")>().text = gsv_caption("设备");
    auto& device = parameters.at<Id("device")>();
    device.items = kDevices;
    device.count = 2;
    device.current = &device_;
    setStretch(device, 1.0f);
    parameters.at<Id("workersLabel")>().text = gsv_caption("并行线程");
    auto& workers = parameters.at<Id("workers")>();
    workers.value = &workers_;
    workers.mn = 1;
    workers.mx = 16;
    setStretch(workers, 1.0f);
    form.at<Id("shards")>().placeholder = gsv_caption("分片设备（可选），例如 0-1 或 cpu,cuda:0");
    auto& actions = form.at<Id("prepareActions")>();
    actions.at<Id("run")>().label = gsv_caption("开始准备");
    actions.at<Id("run")>().onClick = [this] { start(); };
    actions.at<Id("cancel")>().label = gsv_caption("取消");
    actions.at<Id("cancel")>().onClick = [this] { cancel(); };
    auto& dataset = form.at<Id("dataset")>();
    dataset.label = gsv_caption("已发布的训练数据集");
    dataset.showBrowse = false;
    dataset.valueFn = [this] { return latest_dataset(); };
    dataset.onOpen = [this] { app_.open_path(latest_dataset()); };
}

std::string GsvPreparePanel::latest_dataset() {
    std::scoped_lock lock(mutex_);
    return status_.dataset;
}

void GsvPreparePanel::start() {
    if (worker_.joinable()) worker_.join();
    {
        std::scoped_lock lock(mutex_);
        auto last_dataset = std::move(status_.dataset);
        status_ = {.running = true, .message = gsv_caption("正在加载 V5 模型与文本前端"), .dataset = std::move(last_dataset)};
    }
    try {
        const auto& field = panel_.child.at<Id("prepareForm")>().at<Id("experiment")>().at<Id("name")>();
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
            .shard_devices = trim_copy(panel_.child.at<Id("prepareForm")>().at<Id("shards")>().text),
            .n_process = workers_, .reuse_existing = true, .cuda_half = app_.cfg.gsv_use_fp16 != "off"};
        worker_ = std::jthread([this, request = std::move(request)](std::stop_token stop) {
            try {
                const auto result = gsv::train::run_prepare_dataset(request, stop, [this](const gsv::train::DatasetProgress& update) {
                    std::scoped_lock lock(mutex_);
                    status_.finished = update.finished;
                    status_.total = update.total;
                    status_.message = update.file.empty() ? gsv_caption("正在准备训练数据") : update.file;
                    if (!update.error.empty()) status_.last_error = gsv_format("清单第 {} 行  {}", update.line, update.error);
                });
                std::scoped_lock lock(mutex_);
                status_.running = false;
                if (result.reused) status_.finished = result.succeeded;
                status_.message = gsv_format("{} · 成功 {} 条 · 失败 {} 条",
                    result.cancelled ? gsv_caption("已取消") : result.reused ? gsv_caption("已复用完整数据集") : gsv_caption("准备完成"),
                    result.succeeded, result.failed);
                if (!result.output.empty()) status_.dataset = wide_to_utf8(result.output.wstring());
            } catch (const std::exception& error) {
                std::scoped_lock lock(mutex_);
                status_.running = false;
                status_.message = gsv_caption("数据集准备失败");
                status_.last_error = error.what();
            }
        });
    } catch (const std::exception& error) {
        std::scoped_lock lock(mutex_);
        status_.running = false;
        status_.message = gsv_caption("无法启动数据集准备");
        status_.last_error = error.what();
    }
}

void GsvPreparePanel::cancel() {
    std::scoped_lock lock(mutex_);
    if (!status_.running) return;
    status_.cancelling = true;
    worker_.request_stop();
}

void GsvPreparePanel::draw(const Rect& rect, const std::string& suggested_manifest) {
    Status state;
    {
        std::scoped_lock lock(mutex_);
        state = status_;
    }
    if (!state.running && !manual_input_ && input_ != suggested_manifest) {
        input_ = suggested_manifest;
        requestFrame();
    }
    if (state.running) requestFrame();
    const float fs = metrics::fontSize();
    style_card(panel_, fs);
    auto& scroll = panel_.child;
    scroll.height = std::max(0.0f, rect.h - 2.0f * fs);
    scroll.border = false;   // 外层已有 Card，避免卡片里再套一圈边框
    scroll.padding = {fs * 0.6f, fs * 0.4f};
    auto& form = scroll.at<Id("prepareForm")>();
    form.spacing = fs * 0.45f;
    form.at<Id("input")>().showOpen = manual_input_ && !suggested_manifest.empty();
    form.at<Id("audioRoot")>().showOpen = !audio_root_.empty();
    auto& experiment = form.at<Id("experiment")>();
    experiment.at<Id("name")>().placeholder = input_.empty() ? gsv_caption("默认使用清单名称") : path_stem(input_);
    setEnabled(form.at<Id("input")>(), !state.running);
    setEnabled(form.at<Id("audioRoot")>(), !state.running);
    setEnabled(form.at<Id("output")>(), !state.running);
    setEnabled(form.at<Id("models")>(), !state.running);
    setEnabled(form.at<Id("frontend")>(), !state.running);
    setEnabled(form.at<Id("prepareParameters")>(), !state.running);
    setEnabled(form.at<Id("shards")>(), !state.running);
    setEnabled(experiment, !state.running);
    auto& actions = form.at<Id("prepareActions")>();
    const bool ready = !input_.empty() && !output_.empty() && !models_.empty() && !frontend_.empty();
    setEnabled(actions.at<Id("run")>(), ready && !state.running);
    setEnabled(actions.at<Id("cancel")>(), state.running && !state.cancelling);
    auto& progress = form.at<Id("progress")>();
    const float fraction = state.total ? static_cast<float>(state.finished) / static_cast<float>(state.total) : 0;
    progress.fractionFn = [fraction] { return fraction; };
    progress.overlay = std::format("{} / {}", state.finished, state.total);
    setVisible(progress, state.total != 0);
    auto& status = form.at<Id("status")>();
    status.text = state.running && state.cancelling ? gsv_caption("正在取消") : state.message;
    if (!state.last_error.empty()) status.text += "\n" + state.last_error;
    setVisible(form.at<Id("dataset")>(), !state.dataset.empty());
    layout(panel_, rect);
}

} // namespace voc::ui
