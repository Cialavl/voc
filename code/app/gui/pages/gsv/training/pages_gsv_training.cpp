#include "app/gui/pages/gsv/gsv_i18n.h"
#include "app/gui/pages/gsv/training/page_gsv_training.h"


#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"
#include "app/gui/platform/dialog_service.h"
#include "app/gui/theme/theme.h"

#include <algorithm>
#include <exception>
#include <format>

namespace voc::ui {

using namespace Mk::wg2;

namespace {

const char* const kKinds[] = {"S1 · GPT", "S2 · SoVITS LoRA", gsv_caption("S2 · SoVITS 全参")};
constexpr const char* kVersions[] = {"V5 Turbo", "V5 Dev"};
constexpr const char* kRanks[] = {"16", "32", "64", "128"};
constexpr int kRankValues[] = {16, 32, 64, 128};
const char* const kDevicesCpu[] = {"CPU（基础包训练）"};
const char* const kDevicesGpu[] = {"CPU", "CUDA（GPU 训练模块）"};
const char* const kAmp[] = {gsv_caption("自动"), gsv_caption("FP16 混合精度"), "FP32"};

std::string display_path(const std::filesystem::path& path) {
    return wide_to_utf8(path.wstring());
}

void configure_folder(auto& row, const char* label, std::string& value) {
    row.label = label;
    row.valueFn = [&value] { return value; };
    row.showOpen = false;
    row.onBrowse = [label, &value] {
        dialogs().pick_folder([&value](const std::string& path) { if (!path.empty()) value = path; }, label);
    };
}

template<class Widget, std::size_t N>
void configure_combo(Widget& combo, const char* const (&items)[N], int& selection) {
    combo.items = items;
    combo.count = static_cast<int>(N);
    combo.current = &selection;
    setStretch(combo, 1.0f);
}

void configure_slider(auto& slider, int min, int max) {
    slider.mn = min;
    slider.mx = max;
    setStretch(slider, 1.0f);
}

} // namespace

GsvTrainingPanel::GsvTrainingPanel(App& app) : app_(app),
    graphs_(AppConfig::auto_gsv_train_graphs()),
    frontend_(app.cfg.gsv_frontend.empty() ? path_join(app.cfg.gsv_root, "out/models/frontend")
        : app.cfg.gsv_frontend),
    version_(std::clamp(app.cfg.gsv_version, 0, 1)),
    device_(0) {
    const auto base_root = app.cfg.gsv_training_base.empty()
        ? to_path(app.cfg.gsv_root).parent_path() / "GPT-SoVITS/GPT_SoVITS/pretrained_models/gsv-v5-pretrained"
        : to_path(app.cfg.gsv_training_base);
    bases_ = {display_path(base_root / "s2Gv5turbo.pth"), display_path(base_root / "s2Gv5dev.pth")};

    auto& form = panel_.child.at<Id("trainingForm")>();
    auto& mode = form.at<Id("trainMode")>();
    mode.at<Id("kindLabel")>().text = gsv_caption("阶段");
    configure_combo(mode.at<Id("kind")>(), kKinds, kind_);
    mode.at<Id("versionLabel")>().text = gsv_caption("模型版本", "训练模型的版本");
    configure_combo(mode.at<Id("version")>(), kVersions, version_);
    mode.at<Id("rankLabel")>().text = gsv_caption("LoRA 秩", "LoRA秩");
    configure_combo(mode.at<Id("rank")>(), kRanks, rank_);

    auto& dataset = form.at<Id("dataset")>();
    dataset.label = gsv_caption("已准备的 V5 数据集");
    dataset.valueFn = [this] { return dataset_; };
    dataset.openLabel = gsv_caption("用最近");
    dataset.onOpen = [this] { manual_dataset_ = false; };
    dataset.onBrowse = [this] {
        dialogs().pick_folder([this](const std::string& path) {
            if (path.empty()) return;
            manual_dataset_ = true;
            dataset_ = path;
        }, gsv_caption("选择已准备的 V5 数据集"));
    };
    auto& base = form.at<Id("base")>();
    base.label = gsv_caption("S2 基础权重");
    base.valueFn = [this] { return bases_[version_]; };
    base.showOpen = false;
    base.onBrowse = [this] {
        dialogs().pick_file([this, version = version_](const std::string& path) {
            if (!path.empty()) bases_[version] = path;
        }, gsv_caption("选择当前 V5 版本的 S2 基础权重"), {{gsv_caption("SoVITS 权重"), "*.pth;*.ckpt"}});
    };
    auto& output = form.at<Id("output")>();
    configure_folder(output, gsv_caption("训练输出根目录", "输出文件夹路径"), output_);
    output.valueFn = [this] { return output_.empty() ? dataset_ : output_; };
    output.showOpen = true;
    output.onOpen = [this] { open_path(app_, output_.empty() ? dataset_ : output_); };

    auto& schedule = form.at<Id("trainSchedule")>();
    schedule.at<Id("epochsLabel")>().text = gsv_caption("总轮次", "总训练轮数total_epoch");
    configure_slider(schedule.at<Id("epochs")>(), 1, 50);
    schedule.at<Id("batchLabel")>().text = gsv_caption("批量", "batch_size");
    configure_slider(schedule.at<Id("batch")>(), 1, 40);
    schedule.at<Id("saveLabel")>().text = gsv_caption("保存间隔", "保存频率save_every_epoch");
    configure_slider(schedule.at<Id("save")>(), 1, 50);

    auto& device = form.at<Id("trainDevice")>();
    device.at<Id("deviceLabel")>().text = gsv_caption("设备");
    configure_combo(device.at<Id("device")>(), kDevicesCpu, device_);
    device.at<Id("ampLabel")>().text = gsv_caption("精度", "数据类型精度");
    configure_combo(device.at<Id("amp")>(), kAmp, amp_);
    device.at<Id("grad")>().name = gsv_caption("梯度检查点");
    device.at<Id("grad")>().checked = &grad_checkpointing_;
    device.at<Id("dpo")>().name = gsv_caption("DPO 训练", "是否开启DPO训练选项(实验性)");
    device.at<Id("dpo")>().checked = &dpo_;

    auto& save = form.at<Id("trainSave")>();
    save.at<Id("resume")>().name = gsv_caption("自动续训");
    save.at<Id("latest")>().name = gsv_caption("仅保留最新断点", "是否仅保存最新的权重文件以节省硬盘空间");
    save.at<Id("weights")>().name = gsv_caption("保存合成权重", "是否在每次保存时间点将最终小模型保存至weights文件夹");

    auto& actions = form.at<Id("trainActions")>();
    actions.at<Id("run")>().label = gsv_caption("开始训练");
    actions.at<Id("run")>().onClick = [this] { start(); };
    actions.at<Id("cancel")>().label = gsv_caption("取消");
    actions.at<Id("cancel")>().onClick = [this] { cancel(); };
    actions.at<Id("report")>().label = gsv_caption("定位训练报告");
    actions.at<Id("report")>().onClick = [this] {
        std::string output_path;
        output_path = app_.training_job.snapshot().output;
        open_path(app_, path_join(output_path, "train_report.txt"));
    };
    auto& checkpoint = form.at<Id("checkpoint")>();
    checkpoint.label = gsv_caption("续训断点");
    checkpoint.showBrowse = false;
    checkpoint.onOpen = [this] {
        std::string path;
        path = app_.training_job.snapshot().output;
        open_path(app_, path);
    };
    auto& weights = form.at<Id("weights")>();
    weights.label = gsv_caption("合成权重");
    weights.showBrowse = false;
    weights.onOpen = checkpoint.onOpen;
    auto& advanced = form.at<Id("trainAdvanced")>();
    advanced.title = gsv_caption("进阶设置");
    auto& extra = advanced.at<Id("trainExtra")>();
    configure_folder(extra.at<Id("graphs")>(), gsv_caption("训练计算图目录"), graphs_);
    configure_folder(extra.at<Id("frontend")>(), gsv_caption("文本前端目录"), frontend_);
    auto& resume = extra.at<Id("resumeFrom")>();
    resume.label = gsv_caption("指定续训断点");
    resume.openLabel = gsv_caption("清空");
    resume.valueFn = [this] { return params_[kind_].resume_from; };
    resume.onOpen = [this] { params_[kind_].resume_from.clear(); };
    resume.onBrowse = [this] {
        dialogs().pick_file([this, kind = kind_](const std::string& path) {
            if (!path.empty()) params_[kind].resume_from = path;
        }, gsv_caption("选择续训断点"), {{gsv_caption("训练检查点"), "*.pt;*.pth"}});
    };
    auto& limit = extra.at<Id("limitRow")>();
    limit.at<Id("limitLabel")>().text = gsv_caption("累计批次上限（0 为不限）");
    configure_slider(limit.at<Id("limit")>(), 0, 100);
}

void GsvTrainingPanel::start() {
    if (app_.gsv.active() || app_.gsv_runner.busy()) return;
    if (app_.training_job.busy()) return;
    using namespace gsv::train;
    const auto& params = params_[kind_];
    const bool s1 = kind_ == 0;
    const int rank = kRankValues[rank_];
    const auto dataset = to_path(dataset_);
    const auto kind = static_cast<TrainingKind>(kind_);
    const auto version = static_cast<TrainingVersion>(version_);
    const auto root = output_.empty() ? dataset : to_path(output_) / dataset.filename();
    auto log_dir = training_log_directory(root,kind,version,rank);
    if (params.resume) {
        const auto previous_root = output_.empty() ? to_path(path_join(app_.cfg.output_dir,"gsv_training")) : to_path(output_);
        const auto previous = previous_root / dataset.filename() / (version_ == 0 ? "v5turbo" : "v5dev") /
            (s1 ? "s1" : kind_ == 1 ? std::format("s2-lora-r{}",rank) : "s2-full");
        std::error_code ec;
        if (!std::filesystem::exists(log_dir,ec) && std::filesystem::is_directory(previous,ec)) log_dir = previous;
    }
    TrainingJobOptions options{
        .kind = kind, .version = version,
        .dataset = dataset, .frontend = to_path(frontend_), .train_models = to_path(graphs_),
        .sovits_base = to_path(bases_[version_]),
        .output = log_dir,
        .resume_from = to_path(params.resume_from), .epochs = params.epochs, .batch = params.batch,
        .save_every = params.save_every, .lora_rank = rank, .max_steps = params.max_steps, .cuda = device_ != 0,
        .amp = static_cast<AmpMode>(amp_), .resume = params.resume, .keep_latest = params.keep_latest,
        .save_weights = params.save_weights, .grad_checkpointing = !s1 && grad_checkpointing_,
        .dpo = s1 && dpo_, .devices = device_ == 2 ? "all" : ""};
    app_.training_job.start(std::move(options), std::format("{} · {}", kVersions[version_], kKinds[kind_]),
                            gpu_train_available_ && device_ != 0);
}

void GsvTrainingPanel::cancel() { app_.training_job.cancel(); }

void GsvTrainingPanel::draw(const Rect& rect, const std::string& suggested_dataset) {
    const auto state = app_.training_job.snapshot();
    if (!state.running && !manual_dataset_ && dataset_ != suggested_dataset) {
        dataset_ = suggested_dataset;
        requestFrame();
    }
    if (state.running) requestFrame();
    const float fs = metrics::fontSize();
    style_card(panel_, fs);
    auto& scroll = panel_.child;
    scroll.height = std::max(0.0f, rect.h - 2.0f * fs);
    scroll.border = false;   // 外层已有 Card，避免卡片里再套一圈边框
    scroll.padding = {fs * 0.6f, fs * 0.4f};
    auto& form = scroll.at<Id("trainingForm")>();
    app_.probe_gsv_device();
    if (!state.running && app_.gsv_support && app_.gsv_support->train && !gpu_train_available_) {
        gpu_train_available_ = true;
        device_ = 1;
        configure_combo(form.at<Id("trainDevice"), Id("device")>(), kDevicesGpu, device_);
    }
    form.spacing = fs * 0.45f;

    auto& mode = form.at<Id("trainMode")>();
    mode.spacing = fs * 0.55f;
    setVisible(mode.at<Id("rankLabel")>(), kind_ == 1);
    setVisible(mode.at<Id("rank")>(), kind_ == 1);
    setVisible(form.at<Id("base")>(), kind_ != 0);
    form.at<Id("dataset")>().showOpen = manual_dataset_ && !suggested_dataset.empty();
    auto& params = params_[kind_];
    auto& schedule = form.at<Id("trainSchedule")>();
    schedule.spacing = fs * 0.55f;
    schedule.at<Id("epochs")>().value = &params.epochs;
    schedule.at<Id("batch")>().value = &params.batch;
    schedule.at<Id("save")>().value = &params.save_every;
    auto& device = form.at<Id("trainDevice")>();
    device.spacing = fs * 0.55f;
    setVisible(device.at<Id("grad")>(), kind_ != 0);
    setVisible(device.at<Id("dpo")>(), kind_ == 0);
    auto& save = form.at<Id("trainSave")>();
    save.spacing = fs * 0.55f;
    save.at<Id("resume")>().checked = &params.resume;
    save.at<Id("latest")>().checked = &params.keep_latest;
    save.at<Id("weights")>().checked = &params.save_weights;
    auto& advanced = form.at<Id("trainAdvanced")>();
    auto& extra = advanced.at<Id("trainExtra")>();
    extra.spacing = fs * 0.4f;
    extra.at<Id("limitRow")>().at<Id("limit")>().value = &params.max_steps;
    extra.at<Id("resumeFrom")>().showOpen = !params.resume_from.empty();

    setEnabled(mode, !state.running);
    setEnabled(form.at<Id("dataset")>(), !state.running);
    setEnabled(form.at<Id("base")>(), !state.running);
    setEnabled(form.at<Id("output")>(), !state.running);
    setEnabled(schedule, !state.running);
    setEnabled(device, !state.running);
    setEnabled(save, !state.running);
    setEnabled(advanced, !state.running);
    auto& actions = form.at<Id("trainActions")>();
    actions.spacing = fs * 0.55f;
    const bool ready = !dataset_.empty() && (kind_ == 0 || !bases_[version_].empty());
    setEnabled(actions.at<Id("run")>(), ready && !state.running && !app_.gsv.active() && !app_.gsv_runner.busy());
    setEnabled(actions.at<Id("cancel")>(), state.running && !state.cancelling);
    std::error_code error;
    setEnabled(actions.at<Id("report")>(), !state.output.empty() &&
        std::filesystem::is_regular_file(to_path(state.output) / "train_report.txt", error));
    auto& progress = form.at<Id("progress")>();
    progress.fractionFn = [fraction = state.fraction] { return fraction; };
    setVisible(progress, state.running || state.completed);
    const auto message = state.cancelling && state.running ? gsv_caption("正在取消 · 等待当前操作结束") : state.message;
    form.at<Id("status")>().text = state.job.empty() ? message : state.job + " · " + message;
    form.at<Id("checkpoint")>().valueFn = [name = path_filename(state.checkpoint)] { return name; };
    setVisible(form.at<Id("checkpoint")>(), !state.checkpoint.empty());
    form.at<Id("weights")>().valueFn = [name = path_filename(state.weights)] { return name; };
    setVisible(form.at<Id("weights")>(), !state.weights.empty());
    layout(panel_, rect);
}

} // namespace voc::ui
