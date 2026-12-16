// Environment-driven integration hooks for GUI smoke tests.


module voc.gui.startup_hooks;
import std;
import voc.workflows;
import voc.inference.service.rvc.model_tools;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc::ui {
int run_realtime_check() {
    voc::App workflows;
    StartupHooks hooks;
    workflows.init([&] { hooks.apply(workflows); });
    while (workflows.config_loading()) {
        workflows.poll();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const int result = workflows.run_realtime_selftest();
    workflows.shutdown();
    return result;
}

void StartupHooks::apply(voc::App& app) {
    // RVC 变声页的自动化钩子（与 VOC_GUI_AUTORUN 同思路，便于无人工 GUI 冒烟）
    if (const std::string input = env_utf8("VOC_RVC_INPUT"); !input.empty())
        app.rvc_input = input;
    if (const std::string files = env_utf8("VOC_RVC_INPUTS"); !files.empty()) {
        std::istringstream lines(files);
        for (std::string path; std::getline(lines, path);) {
            if (!path.empty())
                app.rvc_inputs.push_back(std::move(path));
        }
        if (!app.rvc_inputs.empty())
            app.rvc_input.clear();
    }
    if (!env_utf8("VOC_RVC_AUTORUN").empty()) {
        pending_rvc_autorun = true;
        app.log_ui("RVC 冒烟钩子：VOC_RVC_AUTORUN=1，参数齐备后自动转换", 1);
    }
    // 目录批量冒烟钩子：VOC_RVC_INPUT 指向目录时走批量（VOC_RVC_RECURSIVE / VOC_RVC_OVERWRITE 控制选项）
    if (!env_utf8("VOC_RVC_RECURSIVE").empty())
        app.rvc_batch_recursive = true;
    if (const auto overwrite = env_utf8("VOC_RVC_OVERWRITE"); !overwrite.empty())
        app.rvc_batch_overwrite = overwrite != "0";
    // 推理进阶参数冒烟钩子（仅测试用；正常使用走 settings.ini 持久化值）
    if (const std::string value = env_utf8("VOC_RVC_SEED"); !value.empty())
        app.cfg.rvc_seed = std::atoi(value.c_str());
    if (const std::string value = env_utf8("VOC_RVC_DEVICE_INDEX"); !value.empty())
        app.cfg.rvc_device_index = std::atoi(value.c_str());
    if (const std::string value = env_utf8("VOC_RVC_X_PAD"); !value.empty())
        app.cfg.rvc_x_pad = std::atoi(value.c_str());
    if (const std::string value = env_utf8("VOC_RVC_X_QUERY"); !value.empty())
        app.cfg.rvc_x_query = std::atoi(value.c_str());
    if (const std::string value = env_utf8("VOC_RVC_X_CENTER"); !value.empty())
        app.cfg.rvc_x_center = std::atoi(value.c_str());
    if (const std::string value = env_utf8("VOC_RVC_X_MAX"); !value.empty())
        app.cfg.rvc_x_max = std::atoi(value.c_str());
    // 模型工具冒烟钩子：VOC_RVC_TOOL_AUTORUN=merge|extract|show-info|change-info。
    if (const std::string tool = env_utf8("VOC_RVC_TOOL_AUTORUN"); !tool.empty()) {
        pending_rvc_tool_autorun = tool;
        app.log_ui("RVC 模型工具冒烟钩子：VOC_RVC_TOOL_AUTORUN=" + tool, 1);
    }
    // RVC 训练冒烟钩子（仅供自动化验证；正常使用不设置）
    if (const std::string media = env_utf8("VOC_TRAIN_MEDIA"); !media.empty())
        app.cfg.rvc_train_media = media;
    if (const std::string base = env_utf8("VOC_TRAIN_BASE"); !base.empty())
        app.cfg.rvc_train_base_model = base;
    // 自动化钩子：数据集/模型输出目录（避免测试改写用户 settings.ini）
    if (const std::string dataset = env_utf8("VOC_TRAIN_DATASET"); !dataset.empty())
        app.cfg.rvc_train_dataset = dataset;
    if (const std::string output = env_utf8("VOC_TRAIN_OUTPUT"); !output.empty())
        app.cfg.rvc_train_output = output;
    if (const std::string epochs = env_utf8("VOC_TRAIN_EPOCHS"); !epochs.empty())
        app.cfg.rvc_train_epochs = std::max(1, std::atoi(epochs.c_str()));
    if (const std::string minutes = env_utf8("VOC_TRAIN_MINUTES"); !minutes.empty())
        app.cfg.rvc_train_max_minutes = std::max(0, std::atoi(minutes.c_str()));
    if (const std::string segments = env_utf8("VOC_TRAIN_SEGMENTS"); !segments.empty())
        app.cfg.rvc_train_max_segments = std::max(0, std::atoi(segments.c_str()));
    if (const std::string device = env_utf8("VOC_TRAIN_DEVICE"); device == "cpu")
        app.cfg.rvc_train_device = 0;
    if (!env_utf8("VOC_TRAIN_HF").empty())
        app.cfg.rvc_train_hf_teacher = true;
    if (const std::string w = env_utf8("VOC_TRAIN_HF_WEIGHT"); !w.empty())
        app.cfg.rvc_train_hf_weight = static_cast<float>(std::atof(w.c_str()));
    if (const std::string slicer = env_utf8("VOC_TRAIN_OFFICIAL_SLICER"); !slicer.empty())
        app.cfg.rvc_train_official_slicer = std::atoi(slicer.c_str()) != 0;
    if (const std::string value = env_utf8("VOC_TRAIN_SAVE_EVERY"); !value.empty())
        app.cfg.rvc_train_save_every = std::max(1, std::atoi(value.c_str()));
    if (const std::string value = env_utf8("VOC_TRAIN_AMP_INIT_SCALE"); !value.empty())
        app.cfg.rvc_train_amp_init_scale = static_cast<float>(std::atof(value.c_str()));
    if (const std::string value = env_utf8("VOC_TRAIN_AMP_MODE"); !value.empty())
        app.cfg.rvc_train_amp_mode = std::atoi(value.c_str());
    if (const std::string value = env_utf8("VOC_TRAIN_DATASET_MODE"); !value.empty())
        app.cfg.rvc_train_dataset_mode = std::atoi(value.c_str());
    if (!env_utf8("VOC_TRAIN_AUTORUN").empty()) {
        std::istringstream stages(env_utf8("VOC_TRAIN_STAGE"));
        for (std::string stage; std::getline(stages, stage, ',');) {
            if (stage == "preprocess")
                rvc_train_autorun_stages.push_back(RvcTrainStage::Preprocess);
            else if (stage == "features")
                rvc_train_autorun_stages.push_back(RvcTrainStage::Features);
            else if (stage == "model")
                rvc_train_autorun_stages.push_back(RvcTrainStage::Model);
            else if (stage == "index")
                rvc_train_autorun_stages.push_back(RvcTrainStage::Index);
        }
        if (rvc_train_autorun_stages.empty())
            rvc_train_autorun_stages.push_back(RvcTrainStage::All);
        app.log_ui("RVC 训练冒烟钩子：VOC_TRAIN_AUTORUN=1，参数齐备后自动训练", 1);
    }
    // 实时变声 GUI 接线冒烟钩子：VOC_REALTIME_AUTORUN=1 → 应用启动后自动 start_realtime()
    if (!env_utf8("VOC_REALTIME_AUTORUN").empty()) {
        pending_realtime_autorun = true;
        app.log_ui("RVC 实时变声冒烟钩子：VOC_REALTIME_AUTORUN=1，参数齐备后自动启动", 1);
    }
    // —— GPT-SoVITS v5 合成页（gsv_engine）——
    // 冒烟钩子（仅供自动化验证）：VOC_GSV_* 覆盖参数；VOC_GSV_AUTORUN=1 启动后自动生成一次。
    if (const std::string value = env_utf8("VOC_GSV_MODELS"); !value.empty())
        app.cfg.gsv_models = value;
    if (const std::string value = env_utf8("VOC_GSV_GPT_WEIGHTS"); !value.empty())
        app.cfg.gsv_gpt_weights = value;
    if (const std::string value = env_utf8("VOC_GSV_SOVITS_WEIGHTS"); !value.empty())
        app.cfg.gsv_sovits_weights = value;
    if (const std::string value = env_utf8("VOC_GSV_SOVITS_BASE"); !value.empty())
        app.cfg.gsv_sovits_base = value;
    if (const std::string value = env_utf8("VOC_GSV_REF"); !value.empty())
        app.cfg.gsv_ref_wav = value;
    if (const std::string value = env_utf8("VOC_GSV_TEXT"); !value.empty())
        app.cfg.gsv_text = value;
    if (const std::string value = env_utf8("VOC_GSV_LANG"); !value.empty())
        app.cfg.gsv_lang = value;
    if (const std::string value = env_utf8("VOC_GSV_REF_LANG"); !value.empty())
        app.cfg.gsv_ref_lang = value;
    if (const std::string value = env_utf8("VOC_GSV_SPLIT"); !value.empty())
        app.cfg.gsv_split = value;
    if (const std::string value = env_utf8("VOC_GSV_SPEED"); !value.empty())
        app.cfg.gsv_speed = static_cast<float>(std::atof(value.c_str()));
    if (const std::string value = env_utf8("VOC_GSV_SEED"); !value.empty())
        app.cfg.gsv_seed = std::atoi(value.c_str());
    if (const std::string value = env_utf8("VOC_GSV_DEVICE"); !value.empty())
        app.cfg.gsv_device = value == "cuda" ? 1 : 0;
    // 官方 TTS.run / WebUI 高级参数冒烟钩子（仅测试用；正常使用走 settings.ini 持久化值）
    if (const std::string value = env_utf8("VOC_GSV_BATCH"); !value.empty())
        app.cfg.gsv_batch_size = std::max(1, std::atoi(value.c_str()));
    if (const std::string value = env_utf8("VOC_GSV_BATCH_THRESHOLD"); !value.empty())
        app.cfg.gsv_batch_threshold = static_cast<float>(std::atof(value.c_str()));
    if (!env_utf8("VOC_GSV_SPLIT_BUCKET_OFF").empty())
        app.cfg.gsv_split_bucket = false;
    if (!env_utf8("VOC_GSV_SEMANTIC_STREAMING").empty())
        app.cfg.gsv_semantic_streaming = true;
    if (!env_utf8("VOC_GSV_RETURN_FRAGMENT").empty())
        app.cfg.gsv_return_fragment = true;
    if (const std::string value = env_utf8("VOC_GSV_CACHE_DIT"); !value.empty())
        app.cfg.gsv_cache_dit_mode = value;
    if (const std::string value = env_utf8("VOC_GSV_CACHE_DIT_FN"); !value.empty())
        app.cfg.gsv_cache_dit_fn = std::atoi(value.c_str());
    if (const std::string value = env_utf8("VOC_GSV_CACHE_DIT_THR"); !value.empty())
        app.cfg.gsv_cache_dit_threshold = static_cast<float>(std::atof(value.c_str()));
    if (const std::string value = env_utf8("VOC_GSV_CACHE_DIT_WARMUP"); !value.empty())
        app.cfg.gsv_cache_dit_warmup = std::atoi(value.c_str());
    if (const std::string value = env_utf8("VOC_GSV_CACHE_DIT_DS"); !value.empty())
        app.cfg.gsv_cache_dit_downsample = std::atoi(value.c_str());
    if (!env_utf8("VOC_GSV_FLASH_OFF").empty())
        app.cfg.gsv_use_flash_attention = false;
    if (!env_utf8("VOC_GSV_GRAPH_OFF").empty())
        app.cfg.gsv_use_cuda_graph = false;
    if (const std::string value = env_utf8("VOC_GSV_AUTORUN"); !value.empty()) {
        gsv_autorun_remaining = std::max(1, std::atoi(value.c_str()));
        pending_gsv_autorun = true;
        app.log_ui("GPT-SoVITS 冒烟钩子：VOC_GSV_AUTORUN=" + std::to_string(gsv_autorun_remaining) +
                       "，参数齐备后自动生成",
                   1);
    }
    if (auto theme = env_utf8("VOC_GUI_THEME"); !theme.empty())
        app.cfg.light_theme = theme == "light";
    if (!env_utf8("VOC_GUI_AUTORUN").empty()) {
        app.script = "那天在钟塔下听见的风声，至今还留在耳边。如果时间真的可以倒流，我想我们会选择再次相遇吧。";
        pending_autorun = true;
    }
}

void StartupHooks::poll(voc::App& app, std::string_view results_filter) {
    if (run_initial_result_checks_ && !app.initial_results_loading()) {
        run_initial_result_checks_ = false;
        // 冒烟钩子：VOC_GUI_SELECT_RESULT=1 选中第一条输出；也可填文件名片段，选中匹配项
        if (const std::string pick = env_utf8("VOC_GUI_SELECT_RESULT"); !pick.empty()) {
            const auto matches_filter = [&](const ResultItem &item) {
                return results_filter.empty() || item.module == results_filter;
            };
            const ResultItem *target = nullptr;
            if (pick != "1") {
                for (const ResultItem &item : app.results)
                    if (matches_filter(item) && item.name.find(pick) != std::string::npos) {
                        target = &item;
                        break;
                    }
            }
            if (target == nullptr) {
                for (const ResultItem &item : app.results)
                    if (matches_filter(item)) {
                        target = &item;
                        break;
                    }
            }
            if (target != nullptr)
                app.select_result(target->path);
        }
        // 冒烟钩子：VOC_GUI_PLAY_RESULT=1 时对当前选中的结果走一次「试听」路径（校验非 WAV 解码 + 临时
        // WAV）
        if (!env_utf8("VOC_GUI_PLAY_RESULT").empty() && !app.selected_result.empty()) {
            std::string play_error;
            if (app.start_result_playback(play_error)) {
                app.log_ui("试听启动：" + path_filename(app.clip_path), 0);
            } else {
                app.log_ui("试听失败：" + play_error, 3);
            }
        }
    }
    if (app.engine.failed()) pending_autorun = false;
    if (app.rvc_train.failed || app.rvc_train.cancelled) rvc_train_autorun_stages.clear();
    // 冒烟钩子：模型加载完成后自动开始一次生成
    if (pending_autorun && !app.initial_voices_loading() && !app.model_catalog_scanning() && !app.engine.loading() && !app.engine.ready()) {
        if (!app.load_engine())
            pending_autorun = false;
    }
    if (pending_autorun && app.engine.ready() && !app.run.active()) {
        pending_autorun = false;
        app.start_run();
    }
    // 冒烟钩子：RVC 参数齐备后自动转换一次
    if (pending_rvc_autorun && !app.rvc.running && app.rvc_can_run()) {
        pending_rvc_autorun = false;
        app.start_rvc();
    } else if (pending_rvc_autorun && !app.rvc.running) {
        pending_rvc_autorun = false;
        app.log_ui("RVC 冒烟钩子：参数不齐，未启动转换", 4);
        app.log_ui("  input=" + app.rvc_input + " exists=" + (path_exists(app.rvc_input) ? "1" : "0"), 4);
        app.log_ui("  root=" + app.cfg.rvc_root + " dir=" + (is_directory(app.cfg.rvc_root) ? "1" : "0"), 4);
        app.log_ui("  model=" + app.cfg.rvc_model + " exists=" + (path_exists(app.cfg.rvc_model) ? "1" : "0"), 4);
        app.log_ui("  index=" + app.cfg.rvc_index + " rate=" + std::to_string(app.cfg.rvc_index_rate), 4);
        app.toast("RVC 冒烟钩子：参数不齐，未启动转换");
    }
    // 冒烟钩子：RVC 模型工具（merge / extract-small）——仅供自动化验证，正常使用不设置
    if (!pending_rvc_tool_autorun.empty() && !app.rvc_tool_runner.busy()) {
        const std::string tool = pending_rvc_tool_autorun;
        pending_rvc_tool_autorun.clear();
        RvcModelToolOptions options;
        options.kind = tool == "extract" ? RvcModelToolKind::ExtractSmall : RvcModelToolKind::Merge;
        if (tool == "show-info")
            options.kind = RvcModelToolKind::ShowInfo;
        if (tool == "change-info")
            options.kind = RvcModelToolKind::ChangeInfo;
        options.model_a = env_utf8("VOC_RVC_TOOL_A");
        options.model_b = env_utf8("VOC_RVC_TOOL_B");
        options.output = env_utf8("VOC_RVC_TOOL_OUT");
        options.info = env_utf8("VOC_RVC_TOOL_INFO");
        options.version = env_utf8("VOC_RVC_TOOL_VERSION");
        options.sr = env_utf8("VOC_RVC_TOOL_SR");
        if (const std::string alpha = env_utf8("VOC_RVC_TOOL_ALPHA"); !alpha.empty())
            options.alpha = std::atof(alpha.c_str());
        if (const std::string f0 = env_utf8("VOC_RVC_TOOL_F0"); !f0.empty())
            options.f0 = std::atoi(f0.c_str());
        options.force = !env_utf8("VOC_RVC_TOOL_FORCE").empty();
        app.log_ui("RVC 模型工具冒烟钩子：kind=" + tool, 1);
        if (!app.start_rvc_model_tool(std::move(options))) {
            app.log_ui("RVC 模型工具冒烟钩子：未启动（参数不齐或输出已存在）", 4);
        }
    }
    // 冒烟钩子：GPT-SoVITS 参数齐备后自动生成（可连续 N 次，验证热会话复用）
    if (!app.model_catalog_scanning() && pending_gsv_autorun && !app.gsv.active()) {
        pending_gsv_autorun = false;
        --gsv_autorun_remaining;
        if (app.gsv_can_run()) {
            app.start_gsv();
        } else {
            app.log_ui("GPT-SoVITS 冒烟钩子：参数不齐，未启动生成", 4);
            app.log_ui("  models=" + app.cfg.gsv_models + " ready=" + (app.gsv_models_ready() ? "1" : "0"), 4);
            app.log_ui("  ref=" + app.cfg.gsv_ref_wav + " exists=" + (path_exists(app.cfg.gsv_ref_wav) ? "1" : "0"), 4);
            app.toast("GPT-SoVITS 冒烟钩子：参数不齐");
        }
    }
    // 冒烟钩子：连续生成时，上一轮结束后继续下一轮（模型/参考音应命中热会话快速路径）
    if (!pending_gsv_autorun && gsv_autorun_remaining > 0 && !app.gsv.active() && app.gsv.done) {
        --gsv_autorun_remaining;
        if (app.gsv_can_run()) {
            app.log_ui("GPT-SoVITS 冒烟钩子：继续下一轮生成（热会话）", 1);
            app.start_gsv();
        }
    }
    // 冒烟钩子：实时变声参数齐备后自动启动（GUI 接线验证；主机线程自行加载/运行）
    if (pending_realtime_autorun && !app.realtime_transitioning() && !app.realtime_host.busy()) {
        pending_realtime_autorun = false;
        if (app.realtime_can_run()) {
            app.start_realtime();
        } else {
            app.log_ui("RVC 实时变声冒烟钩子：参数不齐，未启动", 4);
        }
    }
    // 冒烟钩子：RVC 训练参数齐备后自动训练一次
    if (!rvc_train_autorun_stages.empty() && !app.rvc_train.running) {
        const auto stage = rvc_train_autorun_stages.front();
        rvc_train_autorun_stages.pop_front();
        if (!app.rvc_train_can_run(stage) || !app.start_rvc_train(stage)) {
            rvc_train_autorun_stages.clear();
            app.log_ui("RVC 训练冒烟钩子：参数不齐，未启动训练", 4);
            app.log_ui("  media=" + app.cfg.rvc_train_media +
                           " exists=" + (path_exists(app.cfg.rvc_train_media) ? "1" : "0"),
                       4);
            app.log_ui("  root=" + app.cfg.rvc_root + " dir=" + (is_directory(app.cfg.rvc_root) ? "1" : "0"), 4);
            app.log_ui("  base=" + app.cfg.rvc_model + " exists=" + (path_exists(app.cfg.rvc_model) ? "1" : "0"), 4);
            app.log_ui("  dataset=" + app.cfg.rvc_train_dataset + " output=" + app.cfg.rvc_train_output, 4);
            app.toast("RVC 训练冒烟钩子：参数不齐，未启动训练");
        }
    }
}
} // namespace voc::ui
