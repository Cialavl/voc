#include <cmath>

import std;
import voc.workflows.workspace;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc {

void WorkspaceSettings::load() {
    load_state_ = State::Loading;
    config_job_.submit([](std::stop_token) {
        auto cfg = AppConfig::load();
        if (cfg.root.empty()) throw std::runtime_error("工作区路径为空");
        if (cfg.encoder == 1 && !path_exists(path_join(cfg.models_dir, AppConfig::encoder_file(1))))
            cfg.encoder = 0;
        if (!cfg.selected_voice.empty() && !path_exists(cfg.selected_voice)) cfg.selected_voice.clear();
        if (cfg.gsv_ref_text.empty()) {
            const auto path = path_join(cfg.gsv_root, "input/ref/ref_text.txt");
            if (path_exists(path)) cfg.gsv_ref_text = trim_copy(read_text_file(path));
        }
        return cfg;
    });
    feedback.set_status("正在读取工作区");
}

bool WorkspaceSettings::poll_config() {
    if (!config_loading()) return false;
    auto update = config_job_.poll();
    if (!update) return false;
    if (!update->first) {
        load_state_ = State::Failed;
        std::string message = "读取工作区配置失败";
        try { std::rethrow_exception(update->second); }
        catch (const std::exception& e) { message += std::string(" · ") + e.what(); }
        catch (...) {}
        log.append_log(message, 4);
        feedback.set_status(message);
        return false;
    }
    cfg = std::move(*update->first);
    load_state_ = State::Ready;
    log.append_log("GPT-SoVITS：模型 " + cfg.gsv_models, 0);
    log.append_log("GPT-SoVITS：参考音 " + cfg.gsv_ref_wav, 0);
    log.append_log(std::string("GPT-SoVITS：设备 ") + (cfg.gsv_device == 1 ? "CUDA" : "CPU"), 0);
    log.append_audit("开关回读（settings.ini）：RVC fp16=" + cfg.rvc_use_fp16 +
        " · 训练续训=" + (cfg.rvc_train_resume ? "开" : "关") +
        " · 梯度裁剪=" + (cfg.rvc_train_grad_clip ? "开" : "关") +
        " · GSV fp16=" + cfg.gsv_use_fp16);
    log.append_log("工作区：" + cfg.root, 0);
    log.append_log("推理引擎：进程内 LibTorch（无需子进程）", 0);
    log.append_log("正在检查模型目录：" + cfg.models_dir, 0);
    return true;
}

// 同一条写入队列只保留最新快照。排队之后编辑的内容仍保持未保存标记。
void WorkspaceSettings::save_settings(bool announce) {
    if (!ready() || cfg.root.empty()) return;
    if (!writes_) writes_.emplace();
    announce_ |= announce;
    saving_ = true;
    dirty_settings = false;
    writes_->submit([snapshot = cfg](std::stop_token) { return snapshot.save(); });
}

void WorkspaceSettings::poll_save() {
    if (!writes_) return;
    if (auto result = writes_->poll()) {
        saving_ = false;
        const bool saved = result->first.value_or(false);
        dirty_settings |= !saved;
        if (!saved) log.append_log("保存配置失败：" + cfg.settings_path(), 4);
        if (!saved || announce_) feedback.toast((saved ? "已保存配置：" : "写入设置失败，请检查路径与权限 ") + cfg.settings_path());
        announce_ = false;
    }
}

void WorkspaceSettings::finish() {
    writes_.reset();
    if (ready() && !cfg.root.empty() && !cfg.save())
        log.append_log("退出时保存配置失败：" + cfg.settings_path(), 4);
}

void WorkspaceSettings::refresh_models() {
    scanning_models_ = true;
    model_job_.submit([config = cfg](std::stop_token) { return scan_models(config); });
}

void WorkspaceSettings::poll_models(bool refresh_model_catalog) {
    // 每帧只比较路径视图。仅在扫描输入改变时保存一份路径副本。
    const std::array<std::string_view, 14> paths{
        cfg.models_dir, cfg.gsv_models, cfg.gsv_frontend, cfg.gsv_uvr, cfg.gsv_root, cfg.rvc_root,
        cfg.rvc_model, cfg.whisper_model, cfg.vad_model, cfg.ctc_model, cfg.gsv_training_base,
        cfg.rvc_index, cfg.ctc_vocab, cfg.gsv_ref_wav};
    if (encoder_ != cfg.encoder || gsv_version_ != cfg.gsv_version || rvc_f0_ != cfg.rvc_f0_method ||
        rvc_device_ != cfg.rvc_device || !std::ranges::equal(paths, model_paths_)) {
        std::ranges::copy(paths, model_paths_.begin());
        encoder_ = cfg.encoder;
        rvc_f0_ = cfg.rvc_f0_method;
        rvc_device_ = cfg.rvc_device;
        gsv_version_ = cfg.gsv_version;
        // 重新扫描期间只清空依赖用户选择的结果，保留工作区默认目录。
        ModelCatalog pending;
        pending.automatic = std::move(models.automatic);
        pending.other_gsv_models = std::move(models.other_gsv_models);
        pending.train_graphs = std::move(models.train_graphs);
        pending.funasr = std::move(models.funasr);
        models = std::move(pending);
        ++models_revision;
        refresh_models();
    }
    if (auto result = model_job_.poll()) {
        scanning_models_ = false;
        next_model_scan_ = now_since_start() + 4.0;
        if (result->first) {
            models = std::move(*result->first);
            ++models_revision;
        } else log.append_log("模型目录扫描失败", 4);
    }
    if (refresh_model_catalog && !scanning_models_ && now_since_start() >= next_model_scan_)
        refresh_models();
}

} // namespace voc
