import std;
import mkui;
import voc.gui.pages.gsv.gsv_i18n;
import voc.gui.pages.gsv.training.page_gsv_training;
import voc.gui.platform;
import voc.workflows.assets.models;
import voc.gui.theme;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc::ui {
using Mk::ui::operator""_id;

using namespace Mk::wg2;

namespace {

const char* const kKinds[] = {"S1 · GPT", "S2 · SoVITS LoRA", gsv_caption("S2 · SoVITS 全参")};
constexpr const char* kVersions[] = {"V5 Turbo", "V5 Dev"};
constexpr const char* kRanks[] = {"16", "32", "64", "128"};
constexpr int kRankValues[] = {16, 32, 64, 128};
const char* const kDevicesCpu[] = {"CPU（基础包训练）"};
const char* const kDevicesGpu[] = {"CPU", "CUDA（GPU 训练模块）"};
const char* const kAmp[] = {gsv_caption("自动"), gsv_caption("FP16 混合精度"), "FP32"};
constexpr const char* kDeviceShort[] = {"CPU", "CUDA"};
const char* const kAmpShort[] = {gsv_caption("自动"), "FP16", "FP32"};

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

// 直接测量完整选项，避免上帧已选用缩写时低估所需宽度。
void fit_device_row(auto& row, float width, std::span<const char* const> devices) {
    auto& device = row["device"_id];
    auto& amp = row["amp"_id];
    const auto widest = [](const auto& combo, std::span<const char* const> items) {
        float required = 0.f;
        for (const auto* text : items) required = std::max(required, combo.requiredWidth(text));
        return required;
    };
    const float required = std::max(widest(device, devices), widest(amp, kAmp));
    LayoutCandidate full;
    full.setFixedWidth(device, required);
    full.setFixedWidth(amp, required);
    const bool abbreviated = full.measureAtWidth(row, width).w > width;
    device.items = abbreviated ? kDeviceShort : devices.data();
    amp.items = abbreviated ? kAmpShort : kAmp;
}

} // namespace

std::string gsv_training_ui::BaseWeight::path(const WorkspaceSettings& settings, int version) const {
    if (!overrides[version].empty()) return overrides[version];
    const auto& cfg = settings.cfg.gsv_training_base.empty() ? settings.models.automatic : settings.cfg;
    return cfg.gsv_training_base.empty() ? std::string{} : assets::pretrained_s2_path(cfg, version);
}

void GsvTrainingPanel::connect(DialogService& dialogs) {
    auto& app = synthesis_;
    auto& scroll = ui["trainingScroll"_id];
    auto& form = scroll["trainingForm"_id];
    form.marginX = 0.f;
    auto& mode = form["trainMode"_id];
    configure_combo(mode["kind"_id], kKinds, kind_);
    auto& version = mode["version"_id];
    configure_combo(version, kVersions, version.index);
    version.onChange = [&version](int) { version.manual = true; };
    configure_combo(mode["rank"_id], kRanks, rank_);

    auto& dataset = form["dataset"_id];
    auto& settings = app.settings;
    dataset.folder(dialogs, settings.log, settings.feedback, gsv_caption("已准备的 V5 数据集"), false);
    field_ui::reset(dataset).label = gsv_caption("用最近");
    auto& base = form["base"_id];
    field_ui::title(base) = gsv_caption("S2 基础权重");
    field_ui::value(base).valueFn = [&base, &version, &settings] { return base.path(settings, version.index); };
    field_ui::open(base).label = gsv_caption("默认");
    field_ui::open(base).onClick = [&base, &version] { base.overrides[version.index].clear(); };
    field_ui::browse(base).onClick = [&base, &version, &dialogs] {
        dialogs.pick_file([&base, index = version.index](const std::string& path) {
            if (!path.empty()) base.overrides[index] = path;
        }, gsv_caption("选择当前 V5 版本的 S2 基础权重"), {{gsv_caption("SoVITS 权重"), "*.pth;*.ckpt"}});
    };
    auto& output = form["output"_id];
    output.folder(dialogs, settings.log, settings.feedback, gsv_caption("训练输出根目录", "输出文件夹路径"));
    output.defaultPath = [&settings] { return path_join(settings.cfg.root, "training/gsv"); };

    auto& schedule = form["trainSchedule"_id];
    configure_slider(schedule["epochs"_id], 1, 50);
    configure_slider(schedule["batch"_id], 1, 40);
    configure_slider(schedule["save"_id], 1, 50);

    auto& device = form["trainDevice"_id];
    configure_combo(device["device"_id], kDevicesCpu, device_);
    configure_combo(device["amp"_id], kAmp, amp_);
    setRequireFullText(device["device"_id]);
    setRequireFullText(device["amp"_id]);
    scroll.onContentWidth = [this](float width) {
        auto& row = ui["trainingScroll"_id]["trainingForm"_id]["trainDevice"_id];
        if (gpu_train_available_) fit_device_row(row, width, kDevicesGpu);
        else fit_device_row(row, width, kDevicesCpu);
    };
    device["grad"_id].name = gsv_caption("梯度检查点");
    device["grad"_id].checked = &grad_checkpointing_;
    device["dpo"_id].name = gsv_caption("DPO 训练", "是否开启DPO训练选项(实验性)");
    device["dpo"_id].checked = &dpo_;

    auto& save = form["trainSave"_id];
    save["resume"_id].name = gsv_caption("自动续训");
    save["latest"_id].name = gsv_caption("仅保留最新断点", "是否仅保存最新的权重文件以节省硬盘空间");
    save["weights"_id].name = gsv_caption("保存合成权重", "是否在每次保存时间点将最终小模型保存至weights文件夹");

    auto& actions = form["trainActions"_id];
    actions["run"_id].onClick([this] { start(); });
    actions["cancel"_id].onClick([this] { cancel(); });
    actions["report"_id].onClick([this] {
        const auto path = path_join(synthesis_.gsv_training_status().output, "train_report.txt");
        if (path_exists(path)) open_path(synthesis_.settings.log, synthesis_.settings.feedback, path);
        else synthesis_.settings.feedback.toast("未找到训练报告");
    });
    auto& checkpoint = form["checkpoint"_id];
    field_ui::configure(checkpoint, gsv_caption("续训断点"));
    mk::setVisible(field_ui::browse(checkpoint), false);
    field_ui::open(checkpoint).onClick = [this] {
        const auto path = synthesis_.gsv_training_status().output;
        open_path(synthesis_.settings.log, synthesis_.settings.feedback, path);
    };
    auto& weights = form["weights"_id];
    field_ui::configure(weights, gsv_caption("合成权重"));
    mk::setVisible(field_ui::browse(weights), false);
    field_ui::open(weights).onClick = field_ui::open(checkpoint).onClick;
    auto& advanced = form["trainAdvanced"_id];
    advanced.title = gsv_caption("进阶设置");
    auto& extra = advanced["trainExtra"_id];
    auto& graphs = extra["graphs"_id];
    graphs.folder(dialogs, settings.log, settings.feedback, gsv_caption("训练计算图目录"), false);
    graphs.defaultPath = [&settings] { return settings.models.train_graphs; };
    auto& frontend = extra["frontend"_id];
    frontend.folder(dialogs, settings.log, settings.feedback, gsv_caption("文本前端目录"), false);
    frontend.defaultPath = [&settings] {
        return settings.cfg.gsv_frontend.empty() ? settings.models.automatic.gsv_frontend : settings.cfg.gsv_frontend;
    };
    auto& resume = extra["resumeFrom"_id];
    field_ui::configure(resume, gsv_caption("指定续训断点"));
    field_ui::open(resume).label = gsv_caption("清空");
    field_ui::value(resume).valueFn = [this] { return params_[kind_].resume_from; };
    field_ui::open(resume).onClick = [this] { params_[kind_].resume_from.clear(); };
    field_ui::browse(resume).onClick = [this, &dialogs] {
        dialogs.pick_file([this, kind = kind_](const std::string& path) {
            if (!path.empty()) params_[kind].resume_from = path;
        }, gsv_caption("选择续训断点"), {{gsv_caption("训练检查点"), "*.pt;*.pth"}});
    };
    auto& limit = extra["limitRow"_id];
    configure_slider(limit["limit"_id], 0, 100);
}

void GsvTrainingPanel::start() {
    if (synthesis_.gsv_busy()) return;
    if (synthesis_.gsv_training_busy()) return;
    using namespace gsv::train;
    const auto& params = params_[kind_];
    const bool s1 = kind_ == 0;
    const int rank = kRankValues[rank_];
    auto& form = ui["trainingScroll"_id]["trainingForm"_id];
    auto& extra = form["trainAdvanced"_id]["trainExtra"_id];
    const int version_index = form["trainMode"_id]["version"_id].index;
    const auto dataset = to_path(form["dataset"_id].path());
    const auto kind = static_cast<TrainingKind>(kind_);
    const auto version = static_cast<TrainingVersion>(version_index);
    TrainingJobOptions options{
        .kind = kind, .version = version,
        .dataset = dataset, .frontend = to_path(extra["frontend"_id].path()), .train_models = to_path(extra["graphs"_id].path()),
        .sovits_base = to_path(form["base"_id].path(synthesis_.settings, version_index)),
        .output = to_path(form["output"_id].path()),
        .resume_from = to_path(params.resume_from), .epochs = params.epochs, .batch = params.batch,
        .save_every = params.save_every, .lora_rank = rank, .max_steps = params.max_steps, .cuda = device_ != 0,
        .amp = static_cast<AmpMode>(amp_), .resume = params.resume, .keep_latest = params.keep_latest,
        .save_weights = params.save_weights, .grad_checkpointing = !s1 && grad_checkpointing_,
        .dpo = s1 && dpo_, .devices = device_ == 2 ? "all" : ""};
    synthesis_.start_gsv_training(std::move(options), std::format("{} · {}", kVersions[version_index], kKinds[kind_]),
                            gpu_train_available_);
}

void GsvTrainingPanel::cancel() { synthesis_.cancel_gsv_training(); }

void GsvTrainingPanel::refresh(const Rect& rect) {
    const auto state = synthesis_.gsv_training_status();
    if (state.running) requestFrame();
    const float fs = metrics::fontSize();
    style_card(ui.root(), fs);
    auto& scroll = ui["trainingScroll"_id];
    scroll.height = std::max(0.0f, rect.h - 2.0f * fs);
    scroll.border = false;   // 外层已有 Card，避免卡片里再套一圈边框
    // 水平留白统一交给滚动区，回调的净宽就是表单各行的实际宽度。
    scroll.padding = {fs * 0.6f + metrics::windowPadding().x, fs * 0.4f};
    auto& form = scroll["trainingForm"_id];
    synthesis_.probe_gsv_device();
    if (!state.running && synthesis_.gsv_support && synthesis_.gsv_support->train && !gpu_train_available_) {
        gpu_train_available_ = true;
        device_ = 1;
        configure_combo(form["trainDevice"_id]["device"_id], kDevicesGpu, device_);
    }
    form.spacing = fs * 0.45f;

    auto& mode = form["trainMode"_id];
    mode.spacing = fs * 0.55f;
    setVisible(mode["rankLabel"_id], kind_ == 1);
    setVisible(mode["rank"_id], kind_ == 1);
    setVisible(form["base"_id], kind_ != 0);
    auto& version = mode["version"_id];
    if (!state.running) {
        if (!version.manual) version.index = std::clamp(synthesis_.settings.cfg.gsv_version, 0, 1);
    }
    auto& base = form["base"_id];
    mk::setVisible(field_ui::open(base), !base.overrides[version.index].empty());
    auto& params = params_[kind_];
    auto& schedule = form["trainSchedule"_id];
    schedule.spacing = fs * 0.55f;
    schedule["epochs"_id].value = &params.epochs;
    schedule["batch"_id].value = &params.batch;
    schedule["save"_id].value = &params.save_every;
    auto& device = form["trainDevice"_id];
    device.spacing = fs * 0.55f;
    // 标签按文案自身宽度占位；窄窗让组合框/滑条分享剩余空间，不能把“总轮次/批量/保存间隔/设备/精度”压成省略号。
    const auto pin_label = [fs](auto& caption) {
        setFixedWidth(caption, metrics::textSize(caption.text.get()).x + fs * 0.30f);
        setRequireFullText(caption);
    };
    pin_label(mode["kindLabel"_id]);
    pin_label(mode["versionLabel"_id]);
    pin_label(mode["rankLabel"_id]);
    pin_label(schedule["epochsLabel"_id]);
    pin_label(schedule["batchLabel"_id]);
    pin_label(schedule["saveLabel"_id]);
    pin_label(device["deviceLabel"_id]);
    pin_label(device["ampLabel"_id]);
    setVisible(device["grad"_id], kind_ != 0);
    setVisible(device["dpo"_id], kind_ == 0);
    // 复选框的文本不支持省略，先为它留足宽度，再试排两个等宽下拉框。
    const auto pin_toggle = [](auto& toggle) {
        setFixedWidth(toggle, std::ceil(hintOf(toggle, {}).w));
        setRequireFullText(toggle);
    };
    if (kind_ == 0) pin_toggle(device["dpo"_id]);
    else pin_toggle(device["grad"_id]);
    auto& save = form["trainSave"_id];
    save.spacing = fs * 0.55f;
    save["resume"_id].checked = &params.resume;
    save["latest"_id].checked = &params.keep_latest;
    save["weights"_id].checked = &params.save_weights;
    auto& advanced = form["trainAdvanced"_id];
    auto& extra = advanced["trainExtra"_id];
    extra.spacing = fs * 0.4f;
    extra["limitRow"_id]["limit"_id].value = &params.max_steps;
    mk::setVisible(field_ui::open(extra["resumeFrom"_id]), !params.resume_from.empty());

    setEnabled(mode, !state.running);
    setEnabled(form["dataset"_id], !state.running);
    setEnabled(form["base"_id], !state.running);
    setEnabled(form["output"_id], !state.running);
    setEnabled(schedule, !state.running);
    setEnabled(device, !state.running);
    setEnabled(save, !state.running);
    setEnabled(advanced, !state.running);
    auto& actions = form["trainActions"_id];
    actions.spacing = fs * 0.55f;
    const bool ready = !form["dataset"_id].path().empty() && !extra["graphs"_id].path().empty() &&
        !extra["frontend"_id].path().empty() && (kind_ == 0 || !base.path(synthesis_.settings, version.index).empty());
    setEnabled(actions["run"_id], ready && !state.running && !synthesis_.gsv_busy());
    setEnabled(actions["cancel"_id], state.running && !state.cancelling);
    setEnabled(actions["report"_id], state.completed && !state.output.empty());
    auto& progress = form["progress"_id];
    progress.value = state.fraction;
    setVisible(progress, state.running || state.completed);
    const auto message = state.cancelling && state.running ? gsv_caption("正在取消 · 等待当前操作结束") : state.message;
    form["status"_id].text = state.job.empty() ? message : state.job + " · " + message;
    field_ui::value(form["checkpoint"_id]).text = path_filename(state.checkpoint);
    setVisible(form["checkpoint"_id], !state.checkpoint.empty());
    field_ui::value(form["weights"_id]).text = path_filename(state.weights);
    setVisible(form["weights"_id], !state.weights.empty());
}

} // namespace voc::ui
