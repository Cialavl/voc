// Environment-driven integration hooks used by the CLI and GUI smoke runs.
#include "lib/workflows/application.h"
#include "lib/workflows/support.h"
#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"
#include <cstdlib>
#include <sstream>

namespace voc {
void App::apply_startup_test_options() {
    // RVC 变声页的自动化钩子（与 VOC_GUI_AUTORUN 同思路，便于无人工 GUI 冒烟）
    if (const std::string input = env_utf8("VOC_RVC_INPUT"); !input.empty())
        rvc_input = input;
    if (const std::string files = env_utf8("VOC_RVC_INPUTS"); !files.empty()) {
        std::istringstream lines(files);
        for (std::string path; std::getline(lines, path);) {
            if (!path.empty())
                rvc_inputs.push_back(std::move(path));
        }
        if (!rvc_inputs.empty())
            rvc_input.clear();
    }
    if (!env_utf8("VOC_RVC_AUTORUN").empty()) {
        pending_rvc_autorun = true;
        append_log("RVC 冒烟钩子：VOC_RVC_AUTORUN=1，参数齐备后自动转换", 1);
    }
    // 目录批量冒烟钩子：VOC_RVC_INPUT 指向目录时走批量（VOC_RVC_RECURSIVE / VOC_RVC_OVERWRITE 控制选项）
    if (!env_utf8("VOC_RVC_RECURSIVE").empty())
        rvc_batch_recursive = true;
    if (const auto overwrite = env_utf8("VOC_RVC_OVERWRITE"); !overwrite.empty())
        rvc_batch_overwrite = overwrite != "0";
    // 推理进阶参数冒烟钩子（仅测试用；正常使用走 settings.ini 持久化值）
    if (const std::string value = env_utf8("VOC_RVC_SEED"); !value.empty())
        cfg.rvc_seed = std::atoi(value.c_str());
    if (const std::string value = env_utf8("VOC_RVC_DEVICE_INDEX"); !value.empty())
        cfg.rvc_device_index = std::atoi(value.c_str());
    if (const std::string value = env_utf8("VOC_RVC_X_PAD"); !value.empty())
        cfg.rvc_x_pad = std::atoi(value.c_str());
    if (const std::string value = env_utf8("VOC_RVC_X_QUERY"); !value.empty())
        cfg.rvc_x_query = std::atoi(value.c_str());
    if (const std::string value = env_utf8("VOC_RVC_X_CENTER"); !value.empty())
        cfg.rvc_x_center = std::atoi(value.c_str());
    if (const std::string value = env_utf8("VOC_RVC_X_MAX"); !value.empty())
        cfg.rvc_x_max = std::atoi(value.c_str());
    // 模型工具冒烟钩子：VOC_RVC_TOOL_AUTORUN=merge|extract|show-info|change-info。
    if (const std::string tool = env_utf8("VOC_RVC_TOOL_AUTORUN"); !tool.empty()) {
        pending_rvc_tool_autorun = tool;
        append_log("RVC 模型工具冒烟钩子：VOC_RVC_TOOL_AUTORUN=" + tool, 1);
    }
    // RVC 训练冒烟钩子（仅供自动化验证；正常使用不设置）
    if (const std::string media = env_utf8("VOC_TRAIN_MEDIA"); !media.empty())
        cfg.rvc_train_media = media;
    if (const std::string base = env_utf8("VOC_TRAIN_BASE"); !base.empty())
        cfg.rvc_train_base_model = base;
    // 自动化钩子：数据集/模型输出目录（避免测试改写用户 settings.ini）
    if (const std::string dataset = env_utf8("VOC_TRAIN_DATASET"); !dataset.empty())
        cfg.rvc_train_dataset = dataset;
    if (const std::string output = env_utf8("VOC_TRAIN_OUTPUT"); !output.empty())
        cfg.rvc_train_output = output;
    if (const std::string epochs = env_utf8("VOC_TRAIN_EPOCHS"); !epochs.empty())
        cfg.rvc_train_epochs = std::max(1, std::atoi(epochs.c_str()));
    if (const std::string minutes = env_utf8("VOC_TRAIN_MINUTES"); !minutes.empty())
        cfg.rvc_train_max_minutes = std::max(0, std::atoi(minutes.c_str()));
    if (const std::string segments = env_utf8("VOC_TRAIN_SEGMENTS"); !segments.empty())
        cfg.rvc_train_max_segments = std::max(0, std::atoi(segments.c_str()));
    if (const std::string device = env_utf8("VOC_TRAIN_DEVICE"); device == "cpu")
        cfg.rvc_train_device = 0;
    if (!env_utf8("VOC_TRAIN_HF").empty())
        cfg.rvc_train_hf_teacher = true;
    if (const std::string w = env_utf8("VOC_TRAIN_HF_WEIGHT"); !w.empty())
        cfg.rvc_train_hf_weight = static_cast<float>(std::atof(w.c_str()));
    if (const std::string slicer = env_utf8("VOC_TRAIN_OFFICIAL_SLICER"); !slicer.empty())
        cfg.rvc_train_official_slicer = std::atoi(slicer.c_str()) != 0;
    if (const std::string value = env_utf8("VOC_TRAIN_SAVE_EVERY"); !value.empty())
        cfg.rvc_train_save_every = std::max(1, std::atoi(value.c_str()));
    if (const std::string value = env_utf8("VOC_TRAIN_AMP_INIT_SCALE"); !value.empty())
        cfg.rvc_train_amp_init_scale = static_cast<float>(std::atof(value.c_str()));
    if (const std::string value = env_utf8("VOC_TRAIN_AMP_MODE"); !value.empty())
        cfg.rvc_train_amp_mode = std::atoi(value.c_str());
    if (const std::string value = env_utf8("VOC_TRAIN_DATASET_MODE"); !value.empty())
        cfg.rvc_train_dataset_mode = std::atoi(value.c_str());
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
        append_log("RVC 训练冒烟钩子：VOC_TRAIN_AUTORUN=1，参数齐备后自动训练", 1);
    }
    // 实时变声 GUI 接线冒烟钩子：VOC_REALTIME_AUTORUN=1 → 应用启动后自动 start_realtime()
    if (!env_utf8("VOC_REALTIME_AUTORUN").empty()) {
        pending_realtime_autorun = true;
        append_log("RVC 实时变声冒烟钩子：VOC_REALTIME_AUTORUN=1，参数齐备后自动启动", 1);
    }
    // —— GPT-SoVITS v5 合成页（gsv_engine）——
    // 冒烟钩子（仅供自动化验证）：VOC_GSV_* 覆盖参数；VOC_GSV_AUTORUN=1 启动后自动生成一次。
    if (const std::string value = env_utf8("VOC_GSV_MODELS"); !value.empty())
        cfg.gsv_models = value;
    if (const std::string value = env_utf8("VOC_GSV_GPT_WEIGHTS"); !value.empty())
        cfg.gsv_gpt_weights = value;
    if (const std::string value = env_utf8("VOC_GSV_SOVITS_WEIGHTS"); !value.empty())
        cfg.gsv_sovits_weights = value;
    if (const std::string value = env_utf8("VOC_GSV_SOVITS_BASE"); !value.empty())
        cfg.gsv_sovits_base = value;
    if (const std::string value = env_utf8("VOC_GSV_REF"); !value.empty())
        cfg.gsv_ref_wav = value;
    if (const std::string value = env_utf8("VOC_GSV_TEXT"); !value.empty())
        cfg.gsv_text = value;
    if (const std::string value = env_utf8("VOC_GSV_LANG"); !value.empty())
        cfg.gsv_lang = value;
    if (const std::string value = env_utf8("VOC_GSV_REF_LANG"); !value.empty())
        cfg.gsv_ref_lang = value;
    if (const std::string value = env_utf8("VOC_GSV_SPLIT"); !value.empty())
        cfg.gsv_split = value;
    if (const std::string value = env_utf8("VOC_GSV_SPEED"); !value.empty())
        cfg.gsv_speed = static_cast<float>(std::atof(value.c_str()));
    if (const std::string value = env_utf8("VOC_GSV_SEED"); !value.empty())
        cfg.gsv_seed = std::atoi(value.c_str());
    if (const std::string value = env_utf8("VOC_GSV_DEVICE"); !value.empty())
        cfg.gsv_device = value == "cuda" ? 1 : 0;
    // 官方 TTS.run / WebUI 高级参数冒烟钩子（仅测试用；正常使用走 settings.ini 持久化值）
    if (const std::string value = env_utf8("VOC_GSV_BATCH"); !value.empty())
        cfg.gsv_batch_size = std::max(1, std::atoi(value.c_str()));
    if (const std::string value = env_utf8("VOC_GSV_BATCH_THRESHOLD"); !value.empty())
        cfg.gsv_batch_threshold = static_cast<float>(std::atof(value.c_str()));
    if (!env_utf8("VOC_GSV_SPLIT_BUCKET_OFF").empty())
        cfg.gsv_split_bucket = false;
    if (!env_utf8("VOC_GSV_SEMANTIC_STREAMING").empty())
        cfg.gsv_semantic_streaming = true;
    if (!env_utf8("VOC_GSV_RETURN_FRAGMENT").empty())
        cfg.gsv_return_fragment = true;
    if (const std::string value = env_utf8("VOC_GSV_CACHE_DIT"); !value.empty())
        cfg.gsv_cache_dit_mode = value;
    if (const std::string value = env_utf8("VOC_GSV_CACHE_DIT_FN"); !value.empty())
        cfg.gsv_cache_dit_fn = std::atoi(value.c_str());
    if (const std::string value = env_utf8("VOC_GSV_CACHE_DIT_THR"); !value.empty())
        cfg.gsv_cache_dit_threshold = static_cast<float>(std::atof(value.c_str()));
    if (const std::string value = env_utf8("VOC_GSV_CACHE_DIT_WARMUP"); !value.empty())
        cfg.gsv_cache_dit_warmup = std::atoi(value.c_str());
    if (const std::string value = env_utf8("VOC_GSV_CACHE_DIT_DS"); !value.empty())
        cfg.gsv_cache_dit_downsample = std::atoi(value.c_str());
    if (!env_utf8("VOC_GSV_FLASH_OFF").empty())
        cfg.gsv_use_flash_attention = false;
    if (!env_utf8("VOC_GSV_GRAPH_OFF").empty())
        cfg.gsv_use_cuda_graph = false;
    if (const std::string value = env_utf8("VOC_GSV_AUTORUN"); !value.empty()) {
        gsv_autorun_remaining = std::max(1, std::atoi(value.c_str()));
        pending_gsv_autorun = true;
        append_log("GPT-SoVITS 冒烟钩子：VOC_GSV_AUTORUN=" + std::to_string(gsv_autorun_remaining) +
                       "，参数齐备后自动生成",
                   1);
    }
}

void App::poll_test_requests() {
    // 冒烟钩子：模型加载完成后自动开始一次生成
    if (pending_autorun && !initial_voice_scan_ && !scanning_models_ && !engine.loading() && !engine.ready()) {
        if (!load_engine())
            pending_autorun = false;
    }
    if (pending_autorun && engine.ready() && !run.active()) {
        pending_autorun = false;
        start_run();
    }
    // 冒烟钩子：RVC 参数齐备后自动转换一次
    if (pending_rvc_autorun && !rvc.running && rvc_can_run()) {
        pending_rvc_autorun = false;
        start_rvc();
    } else if (pending_rvc_autorun && !rvc.running) {
        pending_rvc_autorun = false;
        append_log("RVC 冒烟钩子：参数不齐，未启动转换", 4);
        append_log("  input=" + rvc_input + " exists=" + (path_exists(rvc_input) ? "1" : "0"), 4);
        append_log("  root=" + cfg.rvc_root + " dir=" + (is_directory(cfg.rvc_root) ? "1" : "0"), 4);
        append_log("  model=" + cfg.rvc_model + " exists=" + (path_exists(cfg.rvc_model) ? "1" : "0"), 4);
        append_log("  index=" + cfg.rvc_index + " rate=" + std::to_string(cfg.rvc_index_rate), 4);
        toast("RVC 冒烟钩子：参数不齐，未启动转换");
    }
    // 冒烟钩子：RVC 模型工具（merge / extract-small）——仅供自动化验证，正常使用不设置
    if (!pending_rvc_tool_autorun.empty() && !rvc_tool_runner.busy()) {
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
        append_log("RVC 模型工具冒烟钩子：kind=" + tool, 1);
        if (!start_rvc_model_tool(std::move(options))) {
            append_log("RVC 模型工具冒烟钩子：未启动（参数不齐或输出已存在）", 4);
        }
    }
    // 冒烟钩子：GPT-SoVITS 参数齐备后自动生成（可连续 N 次，验证热会话复用）
    if (!scanning_models_ && pending_gsv_autorun && !gsv.active()) {
        pending_gsv_autorun = false;
        --gsv_autorun_remaining;
        if (gsv_can_run()) {
            start_gsv();
        } else {
            append_log("GPT-SoVITS 冒烟钩子：参数不齐，未启动生成", 4);
            append_log("  models=" + cfg.gsv_models + " ready=" + (gsv_models_ready() ? "1" : "0"), 4);
            append_log("  ref=" + cfg.gsv_ref_wav + " exists=" + (path_exists(cfg.gsv_ref_wav) ? "1" : "0"), 4);
            toast("GPT-SoVITS 冒烟钩子：参数不齐");
        }
    }
    // 冒烟钩子：连续生成时，上一轮结束后继续下一轮（模型/参考音应命中热会话快速路径）
    if (!pending_gsv_autorun && gsv_autorun_remaining > 0 && !gsv.active() && gsv.done) {
        --gsv_autorun_remaining;
        if (gsv_can_run()) {
            append_log("GPT-SoVITS 冒烟钩子：继续下一轮生成（热会话）", 1);
            start_gsv();
        }
    }
    // 冒烟钩子：实时变声参数齐备后自动启动（GUI 接线验证；主机线程自行加载/运行）
    if (pending_realtime_autorun && !starting_realtime_ && !stopping_realtime_ && !realtime_host.busy()) {
        pending_realtime_autorun = false;
        if (realtime_can_run()) {
            start_realtime();
        } else {
            append_log("RVC 实时变声冒烟钩子：参数不齐，未启动", 4);
        }
    }
    // 冒烟钩子：RVC 训练参数齐备后自动训练一次
    if (!rvc_train_autorun_stages.empty() && !rvc_train.running) {
        const auto stage = rvc_train_autorun_stages.front();
        rvc_train_autorun_stages.pop_front();
        if (!rvc_train_can_run(stage) || !start_rvc_train(stage)) {
            rvc_train_autorun_stages.clear();
            append_log("RVC 训练冒烟钩子：参数不齐，未启动训练", 4);
            append_log("  media=" + cfg.rvc_train_media +
                           " exists=" + (path_exists(cfg.rvc_train_media) ? "1" : "0"),
                       4);
            append_log("  root=" + cfg.rvc_root + " dir=" + (is_directory(cfg.rvc_root) ? "1" : "0"), 4);
            append_log("  base=" + cfg.rvc_model + " exists=" + (path_exists(cfg.rvc_model) ? "1" : "0"), 4);
            append_log("  dataset=" + cfg.rvc_train_dataset + " output=" + cfg.rvc_train_output, 4);
            toast("RVC 训练冒烟钩子：参数不齐，未启动训练");
        }
    }
}
} // namespace voc
