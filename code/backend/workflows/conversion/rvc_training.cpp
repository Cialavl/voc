#include <cmath>
import std;
import voc.workflows.conversion;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc {

std::string RvcTraining::rvc_train_base_path() const {
    if (!settings.cfg.rvc_train_base_model.empty())
        return settings.cfg.rvc_train_base_model;
    if (settings.cfg.rvc_root.empty())
        return {};
    return path_join(settings.cfg.rvc_root, "assets/pretrained_v2/f0G40k.pth");
}

RvcInputs RvcTraining::inputs(RvcTrainStage stage) const {
    const auto& cfg = settings.cfg;
    RvcInputs input;
    input.complete = !cfg.rvc_train_dataset.empty();
    input.files.push_back(rvc_train_base_path());
    if (stage == RvcTrainStage::All || stage == RvcTrainStage::Preprocess)
        input.files.push_back(cfg.rvc_train_dataset_mode == 3 ?
            rvc_speaker_source_path(cfg.rvc_train_dataset) : cfg.rvc_train_media);
    if (stage == RvcTrainStage::All || stage == RvcTrainStage::Features) {
        input.root = cfg.rvc_root;
        input.complete &= !input.root.empty();
    }
    if (stage == RvcTrainStage::Features)
        input.files.push_back(path_join(cfg.rvc_train_dataset, "preprocessed/manifest.json"));
    if (stage == RvcTrainStage::Model || stage == RvcTrainStage::Index)
        input.prepared_dataset = cfg.rvc_train_dataset;
    if (stage == RvcTrainStage::All || !input.prepared_dataset.empty())
        input.complete &= !cfg.rvc_train_output.empty();
    return input;
}

bool RvcTraining::available(RvcTrainStage stage) {
    return !rvc_train.running && !rvc_train_runner.busy() && validation.available(inputs(stage));
}

bool RvcTraining::rvc_train_can_run(RvcTrainStage stage) const {
    return !rvc_train.running && !rvc_train_runner.busy() && inputs(stage).valid();
}

std::string RvcTraining::rvc_train_discriminator_path() const {
    if (!settings.cfg.rvc_train_discriminator_base.empty())
        return settings.cfg.rvc_train_discriminator_base;
    if (settings.cfg.rvc_train_base_model.empty() && !settings.cfg.rvc_root.empty())
        return path_join(settings.cfg.rvc_root, "assets/pretrained_v2/f0D40k.pth");
    return {};
}

bool RvcTraining::start_rvc_train(RvcTrainStage stage) {
    if (!rvc_train_can_run(stage)) {
        if ((stage == RvcTrainStage::All || stage == RvcTrainStage::Preprocess) &&
            settings.cfg.rvc_train_dataset_mode == 3 &&
            (settings.cfg.rvc_train_dataset.empty() || !path_exists(rvc_speaker_source_path(settings.cfg.rvc_train_dataset)))) {
            settings.feedback.toast("请先设置数据集目录并保存多说话人清单");
            return false;
        }
        if (stage != RvcTrainStage::All) {
            settings.feedback.toast("请检查当前阶段所需的目录、底模及前一阶段产物");
            return false;
        }
        if (settings.cfg.rvc_train_dataset_mode != 3 &&
            (settings.cfg.rvc_train_media.empty() || !path_exists(settings.cfg.rvc_train_media)))
            settings.feedback.toast("请先选择训练素材（mp4/wav）");
        else if (settings.cfg.rvc_root.empty() || !is_directory(settings.cfg.rvc_root))
            settings.feedback.toast("请先在「变声」页设置 RVC 包根目录");
        else if (const auto base = rvc_train_base_path(); base.empty() || !path_exists(base))
            settings.feedback.toast("训练底模不存在：" + base);
        else
            settings.feedback.toast("训练参数不完整");
        return false;
    }
    ensure_directory(settings.cfg.rvc_train_dataset);
    if (!settings.cfg.rvc_train_output.empty())
        ensure_directory(settings.cfg.rvc_train_output);

    const auto stamp = format_stamp(std::time(nullptr), "%Y%m%d_%H%M%S");
    std::string out_path;
    if (stage == RvcTrainStage::Index) {
        out_path = path_join(settings.cfg.rvc_train_output, path_filename(settings.cfg.rvc_train_dataset) + ".pth");
    } else if (stage == RvcTrainStage::All || stage == RvcTrainStage::Model) {
        out_path = path_join(settings.cfg.rvc_train_output, std::string("rvc_") + stamp + ".pth");
    }

    RvcTrainOptions options;
    options.stage = stage;
    options.media_path =
        settings.cfg.rvc_train_dataset_mode == 3 ? rvc_speaker_source_path(settings.cfg.rvc_train_dataset) : settings.cfg.rvc_train_media;
    options.dataset_dir = settings.cfg.rvc_train_dataset;
    options.assets_root = settings.cfg.rvc_root;
    options.base_model = rvc_train_base_path();
    options.discriminator_base = rvc_train_discriminator_path();
    options.output_model = out_path;
    options.epochs = settings.cfg.rvc_train_epochs;
    options.batch_size = settings.cfg.rvc_train_batch;
    options.learning_rate = settings.cfg.rvc_train_lr;
    options.max_segments = settings.cfg.rvc_train_max_segments;
    options.max_minutes = settings.cfg.rvc_train_max_minutes;
    options.use_cuda = settings.cfg.rvc_train_device != 0;
    options.all_cuda_devices = settings.cfg.rvc_train_device == 2;
    options.f0_method = settings.cfg.rvc_train_f0_method == 1 ? "pm" : "rmvpe";
    options.feature_devices = settings.cfg.rvc_train_feature_devices;
    options.pitch_devices = settings.cfg.rvc_train_pitch_devices;
    options.use_gan = settings.cfg.rvc_train_use_gan;
    options.build_index = settings.cfg.rvc_train_build_index;
    options.hf_teacher = settings.cfg.rvc_train_hf_teacher;
    options.hf_weight = settings.cfg.rvc_train_hf_weight;
    options.official_slicer = settings.cfg.rvc_train_official_slicer;
    options.resume = settings.cfg.rvc_train_resume;
    options.grad_clip = settings.cfg.rvc_train_grad_clip ? settings.cfg.rvc_train_grad_clip_value : 0.0;
    // —— 官方 webui 训练高级参数（R30/R39 + audit #80/#86/#90）：GUI 滑条/下拉持久化值 ——
    options.save_every_epoch = settings.cfg.rvc_train_save_every;
    options.save_latest = settings.cfg.rvc_train_save_latest;
    options.save_weights = settings.cfg.rvc_train_save_weights;
    options.amp_init_scale = settings.cfg.rvc_train_amp_init_scale;
    options.amp_mode = settings.cfg.rvc_train_amp_mode;
    options.dataset_mode = settings.cfg.rvc_train_dataset_mode;
    options.single_speaker_id = settings.cfg.rvc_train_speaker_id;
    // P1-8 训练性能（task-27）：默认关 = 旧行为；runner 会在非 CUDA 时自动回退并审计
    options.use_amp = settings.cfg.rvc_train_use_amp;
    options.cache_data_on_device = settings.cfg.rvc_train_cache_device;
    options.cache_data_max_mb = settings.cfg.rvc_train_cache_max_mb;

    // R11：仅当记录的清单路径与真实修改时间都与当前候选清单一致，才把上次训练的模型与诊断
    // 关联到本次“构建索引”；清单被替换/切换（或 GPU 训练未回传身份导致记录为空）时拒绝复用。
    RvcTrainDiagnostics previous_diagnostics;
    std::string previous_model;
    std::string previous_manifest;
    std::filesystem::file_time_type previous_modified{};
    if (stage == RvcTrainStage::Index) {
        const std::string candidate_manifest = rvc_prepared_manifest(settings.cfg.rvc_train_dataset);
        const RvcManifestIdentity recorded{rvc_train.dataset_manifest, rvc_train.dataset_modified};
        if (rvc_manifest_identity_matches(recorded, candidate_manifest)) {
            previous_diagnostics = std::move(rvc_train.diagnostics);
            previous_model = std::move(rvc_train.model_path);
            previous_manifest = std::move(rvc_train.dataset_manifest);
            previous_modified = rvc_train.dataset_modified;
        } else if (recorded.valid() || !rvc_train.model_path.empty()) {
            settings.log.append_log("数据集清单已变化或被替换：不复用上次训练的模型与诊断（拒绝过期关联）", 3);
            settings.log.append_audit(std::string("RVC 索引关联：清单身份不匹配（记录=") +
                         (rvc_train.dataset_manifest.empty() ? std::string("无") : rvc_train.dataset_manifest) +
                         "），拒绝复用上次模型，需重新训练或重新选择");
        }
    }
    rvc_train = RvcTrainState{};
    rvc_train.diagnostics = std::move(previous_diagnostics);
    rvc_train.model_path = std::move(previous_model);
    rvc_train.dataset_manifest = std::move(previous_manifest);
    rvc_train.dataset_modified = previous_modified;
    rvc_train.running = true;
    rvc_train.phase = "准备";
    rvc_train.progress = 0.01F;
    rvc_train.epochs = options.epochs;
    settings.log.append_log(std::string("--- RVC ") + rvc_train_stage_name(stage) + "开始 ---", 1);
    settings.log.append_log("素材：" + options.media_path, 0);
    settings.log.append_log("底模：" + rvc_train_base_path(), 0);
    settings.log.append_log("输出：" + (out_path.empty() ? settings.cfg.rvc_train_dataset : out_path), 0);
    settings.log.append_audit(
        std::string("RVC 训练参数：断点续训=") + (settings.cfg.rvc_train_resume ? "开" : "关") + " · 梯度裁剪=" +
        (settings.cfg.rvc_train_grad_clip
             ? "开（" + std::format("{:.2f}", static_cast<double>(settings.cfg.rvc_train_grad_clip_value)) + "）"
             : std::string("关")));
    settings.log.append_audit("RVC 训练夹带检查：设备 " + std::string(settings.cfg.rvc_train_device != 0 ? "CUDA" : "CPU") +
                 " · GAN=" + (settings.cfg.rvc_train_use_gan ? "开" : "关") +
                 " · index=" + (settings.cfg.rvc_train_build_index ? "开" : "关"));
    settings.log.append_audit(
        std::string("RVC 训练性能：AMP=") +
        (settings.cfg.rvc_train_amp_mode == 1 ? "强制开"
                                     : (settings.cfg.rvc_train_amp_mode == 2 ? "强制关" : "自动（官方 dtype 规则）")) +
        " · amp_init_scale=" + std::format("{:.0f}", static_cast<double>(settings.cfg.rvc_train_amp_init_scale)) +
        " · GPU数据缓存=" + (settings.cfg.rvc_train_cache_device ? "开" : "关") + "（预算 " +
        std::to_string(settings.cfg.rvc_train_cache_max_mb) + " MB）");
    settings.log.append_audit("RVC 训练工作流：save_every_epoch=" + std::to_string(settings.cfg.rvc_train_save_every) +
                 " · 仅最新检查点=" + (options.save_latest ? "开" : "关") +
                 " · 保存小模型=" + (options.save_weights ? "开" : "关") + " · 训练集类型=" +
                 (settings.cfg.rvc_train_dataset_mode == 1   ? "单说话人目录"
                  : settings.cfg.rvc_train_dataset_mode == 2 ? "多说话人根目录"
                  : settings.cfg.rvc_train_dataset_mode == 3 ? "多说话人清单"
                                                    : "自动识别") +
                 " · 素材=" + options.media_path);
    if (((settings.cfg.rvc_train_amp_mode != 2) || settings.cfg.rvc_train_use_amp || settings.cfg.rvc_train_cache_device) &&
        (settings.cfg.rvc_train_device == 0 || !rvc_train_cuda_available())) {
        settings.log.append_audit("RVC 训练性能：训练设备非 CUDA（或构建无 CUDA），AMP/GPU 缓存将回退 fp32/不缓存");
    }
    if (!rvc_train_runner.start(std::move(options))) {
        rvc_train.running = false;
        rvc_train.failed = true;
        rvc_train.error = "训练线程启动失败";
        settings.feedback.toast("训练线程启动失败");
        return false;
    }
    settings.save_settings();
    settings.feedback.set_status("RVC 训练中 · " + path_filename(settings.cfg.rvc_train_media));
    return true;
}

void RvcTraining::cancel_rvc_train() {
    if (!rvc_train.running)
        return;
    rvc_train_runner.cancel();
    rvc_train.phase = "正在取消…（等待当前操作结束）";
    settings.log.append_log("已请求取消 RVC 训练", 3);
    settings.feedback.set_status("正在取消 RVC 训练");
}

void RvcTraining::poll_rvc_train() {
    for (const auto &line : rvc_train_runner.drain_lines()) {
        LogLine entry;
        entry.text = line.text;
        entry.level = line.level;
        entry.at = now_since_start();
        rvc_train.lines.push_back(std::move(entry));
        while (rvc_train.lines.size() > 300)
            rvc_train.lines.pop_front();
        if (line.level >= 3)
            settings.log.append_log(line.text, line.level);
    }

    if (RvcTrainProgress progress; rvc_train_runner.take_progress(progress)) {
        rvc_train.progress = progress.fraction;
        rvc_train.phase = progress.stage;
        if (progress.epochs > 0) {
            rvc_train.epoch = progress.epoch;
            rvc_train.epochs = progress.epochs;
        }
    }
    RvcTrainOutcome outcome;
    const bool finished = rvc_train_runner.take_outcome(outcome);
    auto diagnostics = rvc_train_runner.drain_diagnostics();
    if (!diagnostics.points.empty()) {
        const auto &last = diagnostics.points.back();
        rvc_train.loss = last.loss;
        rvc_train.mel_loss = last.mel_loss;
        auto &history = rvc_train.diagnostics.points;
        history.insert(history.end(), diagnostics.points.begin(), diagnostics.points.end());
        while (history.size() > kRvcLossHistory)
            history.pop_front();
    }
    if (diagnostics.mel)
        rvc_train.diagnostics.mel = std::move(diagnostics.mel);

    if (finished) {
        rvc_train.running = false;
        rvc_train.elapsed_seconds = outcome.seconds;
        // R07/R11/R13/R22：终态、有效更新计数、实际设备/回退原因与清单身份映射到页面状态。
        rvc_train.device = outcome.device;
        rvc_train.device_index = outcome.device_index;
        rvc_train.device_fallback_reason = outcome.device_fallback_reason;
        rvc_train.effective_updates = outcome.effective_updates;
        rvc_train.skipped_updates = outcome.skipped_updates;
        rvc_train.pending_gradients = outcome.pending_gradients;
        rvc_train.deliverable = outcome.deliverable;
        rvc_train.no_effective_update = outcome.no_effective_update;
        rvc_train.cancel_requested = outcome.cancel_requested;
        rvc_train.terminal = static_cast<int>(outcome.terminal);
        if (outcome.stage != RvcTrainStage::Index)
            rvc_train.model_path = outcome.deliverable ? outcome.model_path : std::string{};
        rvc_train.index_path = outcome.index_path;
        rvc_train.dataset_manifest = outcome.dataset_manifest;
        rvc_train.checkpoint_dir = outcome.checkpoint_dir;
        rvc_train.dataset_modified = outcome.dataset_modified;
        rvc_train.segments = outcome.segments;
        if (outcome.cancelled) {
            rvc_train.cancelled = true;
            rvc_train.phase = outcome.cancel_requested ? "已取消（已停止）" : "已取消";
            settings.feedback.toast("RVC 训练已取消");
            settings.log.append_log("RVC 训练已取消", 3);
            return;
        }
        if (!outcome.ok) {
            rvc_train.failed = true;
            rvc_train.error = outcome.error.empty() ? "未知错误" : outcome.error;
            rvc_train.progress = 0.0F;
            if (outcome.no_effective_update) {
                // R07：零有效参数更新：不发布可交付权重；已写出的检查点只是诊断断点。
                rvc_train.phase = "无有效更新（未发布模型）";
                settings.feedback.toast("RVC 训练未产生有效更新，未发布模型");
                settings.log.append_log("RVC 训练未产生有效参数更新：" + rvc_train.error, 4);
                settings.log.append_audit("RVC 训练无有效更新：有效=" + std::to_string(outcome.effective_updates) +
                             " · 跳过=" + std::to_string(outcome.skipped_updates) +
                             " · 待累积=" + std::to_string(outcome.pending_gradients) +
                             " · 设备=" + (outcome.device.empty() ? std::string("未知") : outcome.device) +
                             " · 检查点（仅诊断）=" + outcome.checkpoint_dir);
            } else {
                rvc_train.phase = "失败";
                settings.feedback.toast("RVC 训练失败：" + rvc_train.error);
                settings.log.append_log("RVC 训练失败：" + rvc_train.error, 4);
            }
            return;
        }
        rvc_train.done = true;
        rvc_train.failed = false;
        rvc_train.progress = 1.0F;
        rvc_train.phase = "完成";
        if (!outcome.device_fallback_reason.empty())
            settings.log.append_audit("RVC 训练设备回退：" + outcome.device_fallback_reason);
        settings.log.append_audit("RVC 训练终态：设备=" +
                     (outcome.device.empty() ? std::string("未知") : outcome.device) +
                     " · 有效更新=" + std::to_string(outcome.effective_updates) +
                     " · 跳过=" + std::to_string(outcome.skipped_updates) +
                     " · 待累积=" + std::to_string(outcome.pending_gradients) +
                     " · 可交付=" + (outcome.deliverable ? "是" : "否") +
                     " · 取消请求=" + (outcome.cancel_requested ? "是" : "否"));
        char line[256];
        const auto &artifact = !outcome.model_path.empty()   ? outcome.model_path
                               : !outcome.index_path.empty() ? outcome.index_path
                                                             : outcome.dataset_manifest;
        const auto stage_name =
            outcome.stage == RvcTrainStage::All ? "训练" : rvc_train_stage_name(outcome.stage);
        std::snprintf(line, sizeof(line), "RVC %s完成 · %d 段 · %s · 用时 %s", stage_name, outcome.segments,
                      path_filename(artifact).c_str(), format_clock(outcome.seconds).c_str());
        settings.feedback.toast(line);
        settings.log.append_log(line, 5);
    }
}

} // namespace voc
