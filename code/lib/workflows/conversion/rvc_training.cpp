#include "lib/workflows/application.h"
#include "lib/workflows/support.h"
#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"
#include <algorithm>
#include <cmath>
#include <format>

namespace voc {

std::string App::rvc_train_base_path() const {
    if (!cfg.rvc_train_base_model.empty())
        return cfg.rvc_train_base_model;
    if (cfg.rvc_root.empty())
        return {};
    return path_join(cfg.rvc_root, "assets/pretrained_v2/f0G40k.pth");
}

bool App::rvc_train_can_run(RvcTrainStage stage) const {
    if (rvc_train.running || rvc_train_runner.busy())
        return false;
    if (cfg.rvc_train_dataset.empty())
        return false;
    const bool raw_input = stage == RvcTrainStage::All || stage == RvcTrainStage::Preprocess;
    const auto input =
        cfg.rvc_train_dataset_mode == 3 ? rvc_speaker_source_path(cfg.rvc_train_dataset) : cfg.rvc_train_media;
    if (raw_input && (input.empty() || !path_exists(input)))
        return false;
    if ((stage == RvcTrainStage::All || stage == RvcTrainStage::Features) &&
        (cfg.rvc_root.empty() || !is_directory(cfg.rvc_root)))
        return false;
    const std::string base = rvc_train_base_path();
    if (base.empty() || !path_exists(base))
        return false;
    if (stage == RvcTrainStage::Features)
        return path_exists(path_join(cfg.rvc_train_dataset, "preprocessed/manifest.json"));
    if (stage == RvcTrainStage::Model || stage == RvcTrainStage::Index)
        return !cfg.rvc_train_output.empty() && path_exists(rvc_prepared_manifest(cfg.rvc_train_dataset));
    if (stage == RvcTrainStage::All && cfg.rvc_train_output.empty())
        return false;
    return true;
}

std::string App::rvc_train_discriminator_path() const {
    if (!cfg.rvc_train_discriminator_base.empty())
        return cfg.rvc_train_discriminator_base;
    if (cfg.rvc_train_base_model.empty() && !cfg.rvc_root.empty())
        return path_join(cfg.rvc_root, "assets/pretrained_v2/f0D40k.pth");
    return {};
}

bool App::start_rvc_train(RvcTrainStage stage) {
    if (!rvc_train_can_run(stage)) {
        if ((stage == RvcTrainStage::All || stage == RvcTrainStage::Preprocess) &&
            cfg.rvc_train_dataset_mode == 3 &&
            (cfg.rvc_train_dataset.empty() || !path_exists(rvc_speaker_source_path(cfg.rvc_train_dataset)))) {
            toast("请先设置数据集目录并保存多说话人清单");
            return false;
        }
        if (stage != RvcTrainStage::All) {
            toast("请检查当前阶段所需的目录、底模及前一阶段产物");
            return false;
        }
        if (cfg.rvc_train_dataset_mode != 3 &&
            (cfg.rvc_train_media.empty() || !path_exists(cfg.rvc_train_media)))
            toast("请先选择训练素材（mp4/wav）");
        else if (cfg.rvc_root.empty() || !is_directory(cfg.rvc_root))
            toast("请先在「变声」页设置 RVC 包根目录");
        else if (const auto base = rvc_train_base_path(); base.empty() || !path_exists(base))
            toast("训练底模不存在：" + base);
        else
            toast("训练参数不完整");
        return false;
    }
    ensure_directory(cfg.rvc_train_dataset);
    if (!cfg.rvc_train_output.empty())
        ensure_directory(cfg.rvc_train_output);

    char stamp[64] = {};
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_s(&local, &now);
    std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", &local);
    std::string out_path;
    if (stage == RvcTrainStage::Index) {
        out_path = path_join(cfg.rvc_train_output, path_filename(cfg.rvc_train_dataset) + ".pth");
    } else if (stage == RvcTrainStage::All || stage == RvcTrainStage::Model) {
        out_path = path_join(cfg.rvc_train_output, std::string("rvc_") + stamp + ".pth");
    }

    RvcTrainOptions options;
    options.stage = stage;
    options.media_path =
        cfg.rvc_train_dataset_mode == 3 ? rvc_speaker_source_path(cfg.rvc_train_dataset) : cfg.rvc_train_media;
    options.dataset_dir = cfg.rvc_train_dataset;
    options.assets_root = cfg.rvc_root;
    options.base_model = rvc_train_base_path();
    options.discriminator_base = rvc_train_discriminator_path();
    options.output_model = out_path;
    options.epochs = cfg.rvc_train_epochs;
    options.batch_size = cfg.rvc_train_batch;
    options.learning_rate = cfg.rvc_train_lr;
    options.max_segments = cfg.rvc_train_max_segments;
    options.max_minutes = cfg.rvc_train_max_minutes;
    options.use_cuda = cfg.rvc_train_device != 0;
    options.all_cuda_devices = cfg.rvc_train_device == 2;
    options.f0_method = cfg.rvc_train_f0_method == 1 ? "pm" : "rmvpe";
    options.feature_devices = cfg.rvc_train_feature_devices;
    options.pitch_devices = cfg.rvc_train_pitch_devices;
    options.use_gan = cfg.rvc_train_use_gan;
    options.build_index = cfg.rvc_train_build_index;
    options.hf_teacher = cfg.rvc_train_hf_teacher;
    options.hf_weight = cfg.rvc_train_hf_weight;
    options.official_slicer = cfg.rvc_train_official_slicer;
    options.resume = cfg.rvc_train_resume;
    options.grad_clip = cfg.rvc_train_grad_clip ? cfg.rvc_train_grad_clip_value : 0.0;
    // —— 官方 webui 训练高级参数（R30/R39 + audit #80/#86/#90）：GUI 滑条/下拉持久化值 ——
    options.save_every_epoch = cfg.rvc_train_save_every;
    options.save_latest = cfg.rvc_train_save_latest;
    options.save_weights = cfg.rvc_train_save_weights;
    options.amp_init_scale = cfg.rvc_train_amp_init_scale;
    options.amp_mode = cfg.rvc_train_amp_mode;
    options.dataset_mode = cfg.rvc_train_dataset_mode;
    options.single_speaker_id = cfg.rvc_train_speaker_id;
    // P1-8 训练性能（task-27）：默认关 = 旧行为；runner 会在非 CUDA 时自动回退并审计
    options.use_amp = cfg.rvc_train_use_amp;
    options.cache_data_on_device = cfg.rvc_train_cache_device;
    options.cache_data_max_mb = cfg.rvc_train_cache_max_mb;
    // 会话级镜像同步（runner 内部仍做一次守卫；页面切换也会更新）
    set_rvc_train_resume_enabled(cfg.rvc_train_resume);
    set_rvc_train_grad_clip_enabled(cfg.rvc_train_grad_clip);

    RvcTrainDiagnostics previous_diagnostics;
    std::string previous_model;
    if (stage == RvcTrainStage::Index &&
        rvc_train.dataset_manifest == rvc_prepared_manifest(cfg.rvc_train_dataset)) {
        std::error_code error;
        const auto modified = std::filesystem::last_write_time(to_path(rvc_train.dataset_manifest), error);
        if (!error && modified == rvc_train.dataset_modified) {
            previous_diagnostics = std::move(rvc_train.diagnostics);
            previous_model = std::move(rvc_train.model_path);
        }
    }
    rvc_train = RvcTrainState{};
    rvc_train.diagnostics = std::move(previous_diagnostics);
    rvc_train.model_path = std::move(previous_model);
    rvc_train.running = true;
    rvc_train.phase = "准备";
    rvc_train.progress = 0.01F;
    rvc_train.epochs = options.epochs;
    append_log(std::string("--- RVC ") + rvc_train_stage_name(stage) + "开始 ---", 1);
    append_log("素材：" + options.media_path, 0);
    append_log("底模：" + rvc_train_base_path(), 0);
    append_log("输出：" + (out_path.empty() ? cfg.rvc_train_dataset : out_path), 0);
    append_audit(
        std::string("RVC 训练参数：断点续训=") + (cfg.rvc_train_resume ? "开" : "关") + " · 梯度裁剪=" +
        (cfg.rvc_train_grad_clip
             ? "开（" + std::format("{:.2f}", static_cast<double>(cfg.rvc_train_grad_clip_value)) + "）"
             : std::string("关")));
    append_audit("RVC 训练夹带检查：设备 " + std::string(cfg.rvc_train_device != 0 ? "CUDA" : "CPU") +
                 " · GAN=" + (cfg.rvc_train_use_gan ? "开" : "关") +
                 " · index=" + (cfg.rvc_train_build_index ? "开" : "关"));
    append_audit(
        std::string("RVC 训练性能：AMP=") +
        (cfg.rvc_train_amp_mode == 1 ? "强制开"
                                     : (cfg.rvc_train_amp_mode == 2 ? "强制关" : "自动（官方 dtype 规则）")) +
        " · amp_init_scale=" + std::format("{:.0f}", static_cast<double>(cfg.rvc_train_amp_init_scale)) +
        " · GPU数据缓存=" + (cfg.rvc_train_cache_device ? "开" : "关") + "（预算 " +
        std::to_string(cfg.rvc_train_cache_max_mb) + " MB）");
    append_audit("RVC 训练工作流：save_every_epoch=" + std::to_string(cfg.rvc_train_save_every) +
                 " · 仅最新检查点=" + (options.save_latest ? "开" : "关") +
                 " · 保存小模型=" + (options.save_weights ? "开" : "关") + " · 训练集类型=" +
                 (cfg.rvc_train_dataset_mode == 1   ? "单说话人目录"
                  : cfg.rvc_train_dataset_mode == 2 ? "多说话人根目录"
                  : cfg.rvc_train_dataset_mode == 3 ? "多说话人清单"
                                                    : "自动识别") +
                 " · 素材=" + options.media_path);
    if (((cfg.rvc_train_amp_mode != 2) || cfg.rvc_train_use_amp || cfg.rvc_train_cache_device) &&
        (cfg.rvc_train_device == 0 || !rvc_train_cuda_available())) {
        append_audit("RVC 训练性能：训练设备非 CUDA（或构建无 CUDA），AMP/GPU 缓存将回退 fp32/不缓存");
    }
    if (!rvc_train_runner.start(std::move(options))) {
        rvc_train.running = false;
        rvc_train.failed = true;
        rvc_train.error = "训练线程启动失败";
        toast("训练线程启动失败");
        return false;
    }
    cfg.save();
    set_status("RVC 训练中 · " + path_filename(cfg.rvc_train_media));
    return true;
}

void App::cancel_rvc_train() {
    if (!rvc_train.running)
        return;
    rvc_train_runner.cancel();
    rvc_train.phase = "正在取消…（等待当前操作结束）";
    append_log("已请求取消 RVC 训练", 3);
    set_status("正在取消 RVC 训练");
}

void App::poll_rvc_train() {
    for (const auto &line : rvc_train_runner.drain_lines()) {
        LogLine entry;
        entry.text = line.text;
        entry.level = line.level;
        entry.at = now_since_start();
        rvc_train.lines.push_back(std::move(entry));
        while (rvc_train.lines.size() > 300)
            rvc_train.lines.pop_front();
        if (line.level >= 3)
            append_log(line.text, line.level);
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
        if (outcome.stage != RvcTrainStage::Index)
            rvc_train.model_path = outcome.model_path;
        rvc_train.index_path = outcome.index_path;
        rvc_train.dataset_manifest = outcome.dataset_manifest;
        rvc_train.checkpoint_dir = outcome.checkpoint_dir;
        rvc_train.dataset_modified = outcome.dataset_modified;
        rvc_train.segments = outcome.segments;
        if (!outcome.ok || outcome.cancelled)
            rvc_train_autorun_stages.clear();
        if (outcome.cancelled) {
            rvc_train.cancelled = true;
            rvc_train.phase = "已取消";
            toast("RVC 训练已取消");
            append_log("RVC 训练已取消", 3);
            return;
        }
        if (!outcome.ok) {
            rvc_train.failed = true;
            rvc_train.error = outcome.error.empty() ? "未知错误" : outcome.error;
            rvc_train.phase = "失败";
            rvc_train.progress = 0.0F;
            toast("RVC 训练失败：" + rvc_train.error);
            append_log("RVC 训练失败：" + rvc_train.error, 4);
            return;
        }
        rvc_train.done = true;
        rvc_train.failed = false;
        rvc_train.progress = 1.0F;
        rvc_train.phase = "完成";
        char line[256];
        const auto &artifact = !outcome.model_path.empty()   ? outcome.model_path
                               : !outcome.index_path.empty() ? outcome.index_path
                                                             : outcome.dataset_manifest;
        const auto stage_name =
            outcome.stage == RvcTrainStage::All ? "训练" : rvc_train_stage_name(outcome.stage);
        std::snprintf(line, sizeof(line), "RVC %s完成 · %d 段 · %s · 用时 %s", stage_name, outcome.segments,
                      path_filename(artifact).c_str(), format_clock(outcome.seconds).c_str());
        toast(line);
        append_log(line, 5);
    }
}

} // namespace voc
