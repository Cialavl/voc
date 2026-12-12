#include <cmath>

import std;
import gsv;
import voc.inference.service.gsv.synthesis_session;
import voc.training.service;
import voc.workflows;
import voc.workflows.assets.models;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc {

void App::start_gsv_training(gsv::train::TrainingJobOptions options, std::string label, bool gpu_available) {
    if (gsv_busy() || training_job.busy()) return;
    using namespace gsv::train;
    namespace fs = std::filesystem;
    const auto project = options.dataset.lexically_normal().filename();
    const bool automatic = options.output.empty();
    const auto root = automatic ? to_path(cfg.root) / "training/gsv" : options.output;
    auto logs = training_log_directory(root / project, options.kind, options.version, options.lora_rank);
    if (options.resume) {
        // Resume existing projects in place, including the two historical layouts.
        const auto old = automatic ? to_path(cfg.output_dir) / "gsv_training" : root;
        const auto previous = old / project / (options.version == TrainingVersion::Turbo ? "v5turbo" : "v5dev") /
            (options.kind == TrainingKind::S1 ? "s1" : options.kind == TrainingKind::S2Lora ?
                std::format("s2-lora-r{}", options.lora_rank) : "s2-full");
        std::error_code ec;
        const auto adjacent = training_log_directory(options.dataset, options.kind, options.version, options.lora_rank);
        if (!fs::exists(logs, ec)) {
            if (automatic && fs::is_directory(adjacent, ec)) logs = adjacent;
            else if (fs::is_directory(previous, ec)) logs = previous;
        }
    }
    options.output = std::move(logs);
    const bool gpu = options.cuda && gpu_available;
    training_job.start(std::move(options), std::move(label), gpu);
}

double GsvState::now_seconds() { return now_since_start(); }
// ---------------------------------------------------------------------------
// GPT-SoVITS v5 合成（gsv_engine）：状态机 = load → prepare_reference → generate
// ---------------------------------------------------------------------------
namespace {
using inference::GsvCpuMode;
using inference::GsvCpuPhase;

int gsv_level_value(gsv::Level level) {
    switch (level) {
    case gsv::Level::Stage:
        return 1;
    case gsv::Level::Warning:
        return 3;
    case gsv::Level::Error:
        return 4;
    case gsv::Level::Success:
        return 5;
    default:
        return 0;
    }
}

const char *gsv_phase_name(gsv::Stage stage) {
    switch (stage) {
    case gsv::Stage::Loading:
        return gsv::i18n::gsv_caption("加载模型");
    case gsv::Stage::PreparingReference:
        return gsv::i18n::gsv_caption("编码参考音");
    case gsv::Stage::Synthesizing:
        return gsv::i18n::gsv_caption("合成中");
    case gsv::Stage::Saving:
        return gsv::i18n::gsv_caption("保存结果");
    case gsv::Stage::Done:
        return gsv::i18n::gsv_caption("完成");
    case gsv::Stage::Failed:
        return gsv::i18n::gsv_caption("失败");
    case gsv::Stage::Cancelled:
        return gsv::i18n::gsv_caption("已取消");
    default:
        return gsv::i18n::gsv_caption("待命");
    }
}

gsv::WeightSources configured_gsv_weights(const AppConfig &cfg) {
    return {cfg.gsv_gpt_weights, cfg.gsv_sovits_weights, cfg.gsv_sovits_base};
}

std::string gsv_weight_path_error(const gsv::WeightSources &weights) {
    if (!weights.sovits_base.empty() && weights.sovits.empty())
        return gsv::i18n::gsv_caption("请先选择 SoVITS S2 适配器");
    for (const auto *path : {&weights.gpt, &weights.sovits, &weights.sovits_base}) {
        if (path->empty())
            continue;
        std::error_code error;
        if (!std::filesystem::is_regular_file(to_path(*path), error))
            return gsv::i18n::gsv_caption("权重文件不存在：") + *path;
    }
    return {};
}

// 持久化设置字符串（auto/on/off）→ gsv 引擎三态。
gsv::Fp16Mode gsv_fp16_mode_from_config(const std::string &value) {
    if (value == "on")
        return gsv::Fp16Mode::On;
    if (value == "off")
        return gsv::Fp16Mode::Off;
    return gsv::Fp16Mode::Auto;
}

// 旧版 DLL 只接收 top_k/speed/seed，记录用户设置中无法传入的选项。
std::string gsv_gpu_ignored_params(const AppConfig &cfg) {
    std::string ignored;
    auto add = [&ignored](const char *name) {
        if (!ignored.empty())
            ignored += "、";
        ignored += name;
    };
    if (cfg.gsv_top_p != 1.0f)
        add("top_p");
    if (cfg.gsv_temperature != 1.0f)
        add("temperature");
    if (cfg.gsv_repetition_penalty != 1.35f)
        add("repetition_penalty");
    if (cfg.gsv_fragment_interval != 0.3f)
        add("fragment_interval");
    if (cfg.gsv_sample_steps != 0)
        add("sample_steps");
    if (cfg.gsv_cfg_rate >= 0.0f)
        add("cfg_rate");
    if (cfg.gsv_use_fp16 != "auto")
        add("fp16");
    return ignored;
}

std::string gsv_output_name() {
    return format_stamp(std::time(nullptr), "gsv_%Y%m%d_%H%M%S.wav");
}

} // namespace
void App::poll_gsv_gpu() {
    auto update = gsv_session_.poll_cuda();
    if (!update) return;
    gsv.progress = std::max(gsv.progress, static_cast<float>(update->percent) / 100.0f);
    for (const auto& event : update->events) {
        switch (event.kind) {
        case gsv::Event::Kind::Log: {
            const int level = gsv_level_value(event.level);
            append_log(event.text, level);
            gsv.lines.push_back({event.text, level, now_since_start()});
            while (gsv.lines.size() > 200) gsv.lines.pop_front();
            break;
        }
        case gsv::Event::Kind::Stage:
            gsv.phase_text = gsv_phase_name(event.stage);
            break;
        case gsv::Event::Kind::Chunk:
            gsv.chunk = event.chunk_index;
            gsv.chunks = event.chunk_count;
            break;
        case gsv::Event::Kind::Audio:
            if (event.sample_rate > 0 && !event.samples.empty()) {
                ++gsv.semantic_blocks;
                gsv.audio_seconds += static_cast<double>(event.samples.size()) / event.sample_rate;
                gsv.phase_text = gsv::i18n::gsv_format("语义流式 {:.2f} 秒", gsv.audio_seconds);
            }
            break;
        default:
            break;
        }
    }

    if (!update->result) return;
    const auto& result = *update->result;
    gsv.running = false;
    gsv.ended_at = GsvState::now_seconds();
    if (gsv_preloading_) {
        gsv_preloading_ = false;
        if (result.ok) {
            finish_gsv_preload();
            return;
        }
    }
    if (result.cancelled) {
        gsv.phase = GsvState::Phase::Cancelled;
        gsv.phase_text = gsv::i18n::gsv_caption("已取消");
        append_log("GPT-SoVITS GPU 生成已取消", 3);
        set_status(gsv::i18n::gsv_caption("GPT-SoVITS：已取消"));
        return;
    }
    if (!result.ok) {
        gsv.phase = GsvState::Phase::Failed;
        gsv.failed = true;
        gsv.error = result.error.empty() ? gsv::i18n::gsv_caption("GPU 推理失败（详细见日志）") : result.error;
        gsv.progress = 1.0f;
        append_log("GPT-SoVITS GPU 失败：" + gsv.error, 4);
        toast(gsv::i18n::gsv_caption("GPT-SoVITS GPU 生成失败"));
        set_status(gsv::i18n::gsv_caption("GPT-SoVITS：失败"));
        return;
    }
    gsv.phase = GsvState::Phase::Done;
    gsv.phase_text = gsv::i18n::gsv_caption("完成");
    gsv.done = true;
    gsv.progress = 1.0f;
    gsv.out_path = result.out_wav;
    if (gsv.semantic_blocks)
        append_log(std::format("语义流式已返回 {} 个 PCM 块", gsv.semantic_blocks), 5);
    if (gsv.audio_seconds <= 0.0)
        gsv.audio_seconds = wav_duration(gsv.out_path);
    append_log("GPT-SoVITS 完成（GPU）：" + gsv.out_path, 5);
    toast(gsv::i18n::gsv_caption("GPT-SoVITS 合成完成"));
    set_status(gsv::i18n::gsv_caption("GPT-SoVITS：完成"));
    rescan_results();
    if (!gsv.out_path.empty())
        select_result(gsv.out_path);
}

bool App::gsv_models_ready() const { return models.gsv_ready; }

bool App::gsv_can_run() const {
    return gsv_models_ready() && path_exists(cfg.gsv_ref_wav) && !trim_copy(cfg.gsv_ref_text).empty() &&
           !trim_copy(cfg.gsv_text).empty();
}

gsv::Request App::make_gsv_request() const {
    gsv::Request req;
    req.models_dir = cfg.gsv_models;
    if (is_directory(cfg.gsv_frontend)) req.data_dir = cfg.gsv_frontend;
    req.ref_wav = cfg.gsv_ref_wav;
    req.ref_text = cfg.gsv_ref_text;
    req.text = cfg.gsv_text;
    req.ref_lang = cfg.gsv_ref_lang.empty() ? cfg.gsv_lang : cfg.gsv_ref_lang;
    req.text_lang = cfg.gsv_lang;
    req.split_method = cfg.gsv_split;
    // 采样参数（官方 WebUI/API 同名语义）
    req.top_k = cfg.gsv_top_k;
    req.top_p = static_cast<double>(cfg.gsv_top_p);
    req.temperature = static_cast<double>(cfg.gsv_temperature);
    req.repetition_penalty = static_cast<double>(cfg.gsv_repetition_penalty);
    req.speed = static_cast<double>(cfg.gsv_speed);
    req.fragment_interval = static_cast<double>(cfg.gsv_fragment_interval);
    req.seed = cfg.gsv_seed;
    // CFM 变体：0 / NaN = 用模型 meta.json 的默认变体；其余按导出期常量选择
    req.sample_steps = cfg.gsv_sample_steps;
    req.cfg_rate = cfg.gsv_cfg_rate < 0.0f ? std::numeric_limits<double>::quiet_NaN()
                                           : static_cast<double>(cfg.gsv_cfg_rate);
    // —— 官方 TTS.run / WebUI 高级参数（GUI 进阶区；CPU/Engine 路径生效，GPU DLL ABI 不携带）——
    req.batch_size = cfg.gsv_semantic_streaming ? 1 : cfg.gsv_batch_size;
    req.batch_threshold = static_cast<double>(cfg.gsv_batch_threshold);
    req.split_bucket = cfg.gsv_split_bucket;
    // cache-dit（DiT 推理缓存）：mode = off/auto/f4/f8/f16；fn/thr/warmup/ds 对应官方 dbcache 控件
    req.cache_dit.mode = cfg.gsv_cache_dit_mode;
    req.cache_dit.static_conditioning = false;
    req.cache_dit.front_blocks.reset();
    if (cfg.gsv_cache_dit_fn >= 0)
        req.cache_dit.front_blocks = static_cast<std::int64_t>(cfg.gsv_cache_dit_fn);
    req.cache_dit.threshold = static_cast<double>(cfg.gsv_cache_dit_threshold);
    req.cache_dit.warmup = cfg.gsv_cache_dit_warmup;
    req.cache_dit.downsample = cfg.gsv_cache_dit_downsample;
    req.use_flash_attention = cfg.gsv_use_flash_attention;
    req.use_cuda_graph = cfg.gsv_use_cuda_graph;
    req.use_cuda =
        cfg.gsv_device == 1; // CUDA 需要 GPU 版 gsv_cpp 构建（GSV_LIB_DIR 指向 out/build/cuda_probe/Release）
    // fp16 三态（页面/设置持久化）；CPU 会话由引擎强制 fp32，CUDA 会话按官方 device_config 规则
    req.fp16 = gsv_fp16_mode_from_config(cfg.gsv_use_fp16);
    req.out_wav = path_join(path_join(cfg.output_dir, "gsv"), gsv_output_name());
    return req;
}

void App::log_gsv_cpu_mode(GsvCpuMode mode) {
    if (mode == GsvCpuMode::Semantic)
        append_audit_once("gsv_semantic", "GSV 语义流式：逐窗口返回 PCM");
    else if (mode == GsvCpuMode::Fragment)
        append_audit_once("gsv_fragment", "GSV return_fragment=开：逐文本段返回");
}

void App::probe_gsv_device() {
    if (gsv_support || probing_gpu_)
        return;
    probing_gpu_ = true;
    gpu_probe_.submit([hint = path_join(path_join(cfg.gsv_root, "out"), "bin")](std::stop_token) {
        GpuSupport support;
        support.infer = inference::GsvSynthesisSession::probe(hint, support.error);
        support.train = query_training_devices(TrainingModel::Gsv, hint).cuda;
        return support;
    });
}

bool App::gsv_busy() const { return gsv.active() || gsv_session_.busy(); }

bool App::start_gsv() {
    if (training_job.busy()) {
        toast(gsv::i18n::gsv_caption("请等待 GPT-SoVITS 微调训练结束后再合成"));
        return false;
    }
    if (gsv.active() || gsv_session_.busy())
        return false;
    prepare_gsv_frontend(false);
    return true;
}

void App::prepare_gsv_frontend(bool preload) {
    gsv_weight_reload_pending_ = false;
    gsv_frontend_job_.submit([models = cfg.gsv_models, data = cfg.gsv_frontend, preload](std::stop_token stop) {
        GsvFrontendResult result{.models = models, .frontend = data, .preload = preload};
        try {
            const auto frontend = is_directory(data) ? to_path(data) : to_path(models).parent_path() / "frontend";
            vocsp::prepare_g2pw_frontend(frontend, stop);
        } catch (const std::exception& error) {
            result.warning = error.what();
        }
        return result;
    });
    preparing_gsv_frontend_ = true;
    gsv = GsvState{};
    gsv.running = true;
    gsv.started_at = GsvState::now_seconds();
    gsv.phase = GsvState::Phase::Loading;
    gsv.phase_text = gsv::i18n::gsv_caption("准备文本前端");
}

void App::report_gsv_fallback(const inference::GsvStart& started) {
    using inference::GsvFallback;
    switch (started.fallback) {
    case GsvFallback::Unavailable:
        append_log("GPT-SoVITS GPU 不可用，回退 CPU：" + started.detail, 3);
        toast(gsv::i18n::gsv_caption("GPU 不可用，已回退 CPU"));
        break;
    case GsvFallback::Weights:
        append_log("当前 voc_torch_gpu.dll 无法读取原版权重，已用 CPU 加载所选权重", 3);
        toast(gsv::i18n::gsv_caption("当前 GPU 模块版本较旧，已回退 CPU"));
        break;
    case GsvFallback::Semantic:
        append_log("当前 GPU 模块缺少语义流式入口，本次使用 CPU", 3);
        break;
    case GsvFallback::Advanced:
        append_log("当前 voc_torch_gpu.dll 版本较旧，已用 CPU 保留分段、批处理和 DiT 缓存设置", 3);
        toast(gsv::i18n::gsv_caption("GPU 模块需要更新，当前任务使用 CPU"));
        break;
    case GsvFallback::Preload:
        append_log("当前 GPU 模块无法预加载权重，使用 CPU", 3);
        break;
    case GsvFallback::Session:
        if (started.started) {
            append_log("GPT-SoVITS GPU 会话创建失败，回退 CPU", 3);
            toast(gsv::i18n::gsv_caption("GPU 会话创建失败，已回退 CPU"));
        }
        break;
    case GsvFallback::None:
        break;
    }
}

bool App::start_prepared_gsv() {
    if (cfg.gsv_device == 1 && !gsv_support) {
        probe_gsv_device();
        waiting_gsv_start_ = true;
        gsv = GsvState{};
        gsv.running = true;
        gsv.phase = GsvState::Phase::Loading;
        gsv.phase_text = gsv::i18n::gsv_caption("检查 GPU 设备");
        return true;
    }
    if (gsv_busy()) return false;
    if (!gsv_models_ready()) {
        toast(gsv::i18n::gsv_caption("GPT-SoVITS 模型目录不完整：") + cfg.gsv_models);
        return false;
    }
    if (!path_exists(cfg.gsv_ref_wav)) {
        toast(gsv::i18n::gsv_caption("参考音频不存在：") + cfg.gsv_ref_wav);
        return false;
    }
    if (trim_copy(cfg.gsv_ref_text).empty() || trim_copy(cfg.gsv_text).empty()) {
        toast(gsv::i18n::gsv_caption("参考文本与待合成文本不能为空"));
        return false;
    }
    const auto weights = configured_gsv_weights(cfg);
    if (const auto error = gsv_weight_path_error(weights); !error.empty()) {
        toast(error);
        return false;
    }
    ensure_directory(path_join(cfg.output_dir, "gsv"));
    gsv_req_ = make_gsv_request();
    const auto mode = cfg.gsv_semantic_streaming ? GsvCpuMode::Semantic :
                      cfg.gsv_return_fragment ? GsvCpuMode::Fragment : GsvCpuMode::Complete;
    const auto started = gsv_session_.submit(gsv_req_, weights, mode,
                                              path_join(path_join(cfg.gsv_root, "out"), "bin"));
    report_gsv_fallback(started);
    gsv = GsvState{};
    if (!started.started) {
        gsv.phase = GsvState::Phase::Failed;
        gsv.failed = true;
        gsv.error = gsv::i18n::gsv_caption("推理线程启动失败");
        append_log(gsv::i18n::gsv_caption("GPT-SoVITS 推理线程启动失败"), 4);
        toast(gsv::i18n::gsv_caption("GPT-SoVITS 推理线程启动失败"));
        return false;
    }
    gsv_req_.use_cuda = started.device == inference::GsvDevice::Cuda;
    gsv.running = true;
    gsv.started_at = GsvState::now_seconds();
    if (gsv_req_.use_cuda) {
        gsv.phase = GsvState::Phase::Loading;
        gsv.phase_text = gsv::i18n::gsv_caption("加载模型");
        gsv.progress = 0.02f;
        append_log("--- GPT-SoVITS 合成（CUDA）---", 1);
        append_log("模型：" + gsv_req_.models_dir, 0);
        append_log("参考音：" + gsv_req_.ref_wav, 0);
        append_log("输出：" + gsv_req_.out_wav, 0);
        if (started.advanced) {
            append_audit(std::format("GSV CUDA ABI v4：batch={} threshold={:.2f} split_bucket={} "
                                     "return_fragment={} cache_dit={} flash_attention={} cuda_graph={}",
                                     gsv_req_.batch_size, gsv_req_.batch_threshold, gsv_req_.split_bucket, cfg.gsv_return_fragment,
                                     gsv_req_.cache_dit.mode, gsv_req_.use_flash_attention,
                                     gsv_req_.use_cuda_graph));
        } else if (gsv_req_.use_cuda_graph) {
            append_audit_once("gsv_gpu_legacy_graph",
                              "旧版 voc_torch_gpu.dll 使用原有 CUDA 推理，CUDA Graph 需要 ABI v4");
        }
        if (started.extended) {
            append_audit_once("gsv_gpu_abi_v2", "GSV GPU 路径：已将采样参数与 fp16 设置传给 GPU 引擎");
        } else {
            const std::string ignored = gsv_gpu_ignored_params(cfg);
            if (!ignored.empty()) {
                append_log("旧版 voc_torch_gpu.dll 对以下设置使用默认值：" + ignored, 3);
            }
        }

        set_status(gsv::i18n::gsv_caption("GPT-SoVITS：GPU 加载模型…"));
        return true;
    }
    const auto& cached = started.cache;
    const bool state_reusable = cached.next == GsvCpuPhase::Generate;

    gsv.phase = state_reusable ? GsvState::Phase::Generating : GsvState::Phase::Loading;
    gsv.phase_text = state_reusable ? gsv::i18n::gsv_caption("合成中") : gsv::i18n::gsv_caption("加载模型");
    gsv.progress = state_reusable ? 0.35f : 0.02f;
    gsv.loaded = cached.loaded;
    gsv.reference_ready = cached.reference_ready;

    append_log("--- GPT-SoVITS 合成 ---", 1);
    append_log("模型：" + gsv_req_.models_dir, 0);
    append_log("参考音：" + gsv_req_.ref_wav, 0);
    {
        const std::string cfg_text =
            gsv_req_.cfg_rate < 0.0 ? std::string("默认") : std::format("{:.2f}", gsv_req_.cfg_rate);
        char params[320];
        std::snprintf(params, sizeof(params),
                      "采样 top_k=%lld top_p=%.2f temperature=%.2f repetition_penalty=%.2f speed=%.2f "
                      "fragment_interval=%.2f seed=%lld steps=%lld cfg=%s 切分=%s",
                      static_cast<long long>(gsv_req_.top_k), gsv_req_.top_p, gsv_req_.temperature,
                      gsv_req_.repetition_penalty, gsv_req_.speed, gsv_req_.fragment_interval,
                      static_cast<long long>(gsv_req_.seed), static_cast<long long>(gsv_req_.sample_steps),
                      cfg_text.c_str(), gsv_req_.split_method.c_str());
        append_log(params, 1);
    }
    // 高级参数审计（官方 TTS.run / WebUI：batch、return_fragment、cache-dit、flash、CUDA Graph）
    {
        char advanced[384];
        std::snprintf(advanced, sizeof(advanced),
                      "高级参数 batch=%lld threshold=%.2f split_bucket=%s return_fragment=%s "
                      "cache_dit=%s(fn=%lld thr=%.3f "
                      "warmup=%lld ds=%lld) use_flash_attention=%s use_cuda_graph=%s",
                      static_cast<long long>(gsv_req_.batch_size), gsv_req_.batch_threshold,
                      gsv_req_.split_bucket ? "开" : "关", cfg.gsv_return_fragment ? "开" : "关",
                      gsv_req_.cache_dit.mode.c_str(),
                      static_cast<long long>(gsv_req_.cache_dit.front_blocks.value_or(-1)),
                      gsv_req_.cache_dit.threshold, static_cast<long long>(gsv_req_.cache_dit.warmup),
                      static_cast<long long>(gsv_req_.cache_dit.downsample),
                      gsv_req_.use_flash_attention ? "开" : "关", gsv_req_.use_cuda_graph ? "开" : "关");
        append_audit(advanced);
    }
    append_log("输出：" + gsv_req_.out_wav, 0);
    const std::string fp16_audit_key =
        "gsv_fp16:" + cfg.gsv_use_fp16 + ":" + (gsv_req_.use_cuda ? "cuda" : "cpu");
    const std::string fp16_audit_text =
        "GSV fp16=" + cfg.gsv_use_fp16 + "（引擎三态 " +
        std::string(cfg.gsv_use_fp16 == "auto" ? "Auto：CUDA 满足官方 device_config 才开"
                    : cfg.gsv_use_fp16 == "on" ? "On：强制 CUDA half（CPU 会被引擎降级并告警）"
                                               : "Off：强制 fp32") +
        "；模块表见引擎 FP16 日志）";
    if (gsv_req_.use_cuda)
        append_audit_once(fp16_audit_key, fp16_audit_text);
    else
        append_audit_once(fp16_audit_key, fp16_audit_text + "；CPU 恒 fp32");
    if (state_reusable) log_gsv_cpu_mode(mode);
    set_status(state_reusable ? gsv::i18n::gsv_caption("GPT-SoVITS：合成中…")
                              : gsv::i18n::gsv_caption("GPT-SoVITS：加载模型…"));
    return true;
}

void App::cancel_gsv() {
    waiting_gsv_start_ = false;
    if (std::exchange(preparing_gsv_frontend_, false)) gsv_frontend_job_.cancel();
    if (!gsv.active())
        return;
    gsv_session_.cancel();
    if (gsv_session_.cuda_active()) {
        gsv.phase_text = gsv::i18n::gsv_caption("取消中…");
        append_log("已请求取消 GPT-SoVITS GPU 生成（段边界生效）", 3);
        set_status(gsv::i18n::gsv_caption("GPT-SoVITS：取消中…"));
        return;
    }
    gsv.phase = GsvState::Phase::Cancelled;
    gsv.phase_text = gsv::i18n::gsv_caption("已取消");
    gsv.running = false;
    gsv.ended_at = GsvState::now_seconds();
    append_log("已请求取消 GPT-SoVITS 生成", 3);
    set_status(gsv::i18n::gsv_caption("GPT-SoVITS：已取消"));
}

void App::request_gsv_weight_reload() { gsv_weight_reload_pending_ = true; }

void App::finish_gsv_preload() {
    gsv_preloading_ = false;
    gsv.running = false;
    gsv.loaded = true;
    gsv.reference_ready = false;
    gsv.phase = GsvState::Phase::Idle;
    gsv.phase_text = gsv::i18n::gsv_caption("权重已加载");
    gsv.progress = 1.0f;
    gsv.ended_at = GsvState::now_seconds();
    append_log("GPT-SoVITS 权重已加载：" + gsv_req_.models_dir, 5);
    set_status(gsv::i18n::gsv_caption("GPT-SoVITS：权重已加载"));
}

void App::preload_gsv_weights() {
    gsv_weight_reload_pending_ = false;
    gsv_req_ = make_gsv_request();
    const auto weights = configured_gsv_weights(cfg);
    gsv = GsvState{};
    gsv.phase = GsvState::Phase::Loading;
    gsv.phase_text = gsv::i18n::gsv_caption("加载权重");
    gsv.started_at = GsvState::now_seconds();
    auto error = gsv_weight_path_error(weights);
    if (error.empty() && !gsv_models_ready())
        error = gsv::i18n::gsv_caption("模型目录不完整：") + cfg.gsv_models;
    if (error.empty()) {
        const auto started = gsv_session_.preload(gsv_req_, weights,
                                                   path_join(path_join(cfg.gsv_root, "out"), "bin"));
        report_gsv_fallback(started);
        if (started.started) {
            gsv_preloading_ = gsv.running = true;
            return;
        }
        error = started.fallback == inference::GsvFallback::Session
            ? gsv::i18n::gsv_caption("GPU 会话创建失败")
            : gsv::i18n::gsv_caption("权重加载线程启动失败");
    }
    gsv.phase = GsvState::Phase::Failed;
    gsv.failed = true;
    gsv.phase_text = gsv::i18n::gsv_caption("加载权重失败");
    gsv.error = error;
    append_log(error, 4);
}

void App::poll_gsv() {
    if (auto update = gsv_frontend_job_.poll()) {
        preparing_gsv_frontend_ = false;
        gsv.running = false;
        gsv.phase = GsvState::Phase::Idle;
        if (!update->first) {
            gsv.failed = true;
            gsv.phase = GsvState::Phase::Failed;
            gsv.phase_text = "文本前端准备失败";
            append_log(gsv.phase_text, 4);
        } else if (auto& prepared = *update->first; prepared.models == cfg.gsv_models && prepared.frontend == cfg.gsv_frontend) {
            if (!prepared.warning.empty())
                append_log("G2PW 权重准备失败，使用词典模式：" + prepared.warning, 3);
            if (prepared.preload) preload_gsv_weights();
            else start_prepared_gsv();
        } else {
            gsv.phase_text = "模型目录已变更";
        }
    }
    if (auto update = gpu_probe_.poll()) {
        probing_gpu_ = false;
        gsv_support = update->first ? std::move(*update->first) : GpuSupport{false, false, "GPU 探测失败"};
        if (std::exchange(waiting_gsv_start_, false)) {
            gsv.running = false;
            gsv.phase = GsvState::Phase::Idle;
            start_prepared_gsv();
        }
    }
    if (gsv_weight_reload_pending_ && cfg.gsv_device == 1 && !gsv_support) {
        probe_gsv_device();
        return;
    }
    if (gsv_weight_reload_pending_ && !gsv.active() && !gsv_session_.busy() && !training_job.busy())
        prepare_gsv_frontend(true);
    if (gsv_session_.cuda_active()) {
        poll_gsv_gpu();
        return;
    }
    const auto append_page_log = [this](const std::string &text, int level) {
        LogLine line;
        line.text = text;
        line.level = level;
        line.at = now_since_start();
        gsv.lines.push_back(std::move(line));
        while (gsv.lines.size() > 200)
            gsv.lines.pop_front();
    };

    const auto update = gsv_session_.poll_cpu();
    if (!update) return;
    for (const gsv::Event &event : update->events) {
        switch (event.kind) {
        case gsv::Event::Kind::Log: {
            // FP16 决策/模块表、非 WAV 解码（Media Foundation）：审计行（level 3 + [audit]）
            // 额外落盘一次；页面仍按引擎原始级别显示，避免刷屏。
            const bool fp16_line = event.text.rfind("FP16", 0) == 0;
            const bool decode_line = event.text.find("Media Foundation") != std::string::npos ||
                                     event.text.find("非 WAV") != std::string::npos;
            if (fp16_line || decode_line) {
                append_audit_once("gsv_engine:" + event.text, event.text);
                append_page_log(event.text, gsv_level_value(event.level));
                break;
            }
            append_log(event.text, gsv_level_value(event.level));
            append_page_log(event.text, gsv_level_value(event.level));
            break;
        }
        case gsv::Event::Kind::Stage:
            gsv.phase_text = gsv_phase_name(event.stage);
            switch (event.stage) {
            case gsv::Stage::Loading:
                gsv.progress = std::max(gsv.progress, 0.05f);
                break;
            case gsv::Stage::PreparingReference:
                gsv.progress = std::max(gsv.progress, 0.20f);
                break;
            case gsv::Stage::Synthesizing:
                gsv.progress = std::max(gsv.progress, 0.35f);
                break;
            case gsv::Stage::Saving:
                gsv.progress = std::max(gsv.progress, 0.92f);
                break;
            default:
                break;
            }
            break;
        case gsv::Event::Kind::Plan:
            gsv.chunks = event.chunk_count;
            gsv.progress = std::max(gsv.progress, 0.40f);
            break;
        case gsv::Event::Kind::Chunk:
            gsv.chunk = event.chunk_index;
            gsv.chunks = std::max(gsv.chunks, event.chunk_count);
            if (event.chunk_count > 0) {
                gsv.progress = std::max(gsv.progress, 0.40f + 0.50f * static_cast<float>(event.chunk_index) /
                                                                  static_cast<float>(event.chunk_count));
            }
            break;
        case gsv::Event::Kind::Saved:
            gsv.out_path = event.text;
            gsv.audio_seconds = event.seconds;
            gsv.progress = std::max(gsv.progress, 0.98f);
            break;
        case gsv::Event::Kind::Audio:
            if (update->mode == GsvCpuMode::Semantic && event.sample_rate > 0 && !event.samples.empty()) {
                ++gsv.semantic_blocks;
                gsv.audio_seconds += static_cast<double>(event.samples.size()) / event.sample_rate;
                gsv.phase_text = gsv::i18n::gsv_format("语义流式 {:.2f} 秒", gsv.audio_seconds);
            }
            break;
        case gsv::Event::Kind::Finished: {
            if (event.cancelled) {
                gsv_preloading_ = false;
                gsv.running = false;
                gsv.ended_at = GsvState::now_seconds();
                gsv.phase = GsvState::Phase::Cancelled;
                gsv.phase_text = gsv::i18n::gsv_caption("已取消");
                append_log("GPT-SoVITS 生成已取消", 3);
                set_status(gsv::i18n::gsv_caption("GPT-SoVITS：已取消"));
                break;
            }
            if (update->phase == GsvCpuPhase::Load) {
                if (!event.ok) {
                    gsv_preloading_ = false;
                    gsv.phase = GsvState::Phase::Failed;
                    gsv.failed = true;
                    gsv.running = false;
                    gsv.ended_at = GsvState::now_seconds();
                    gsv.error = event.text.empty() ? gsv::i18n::gsv_caption("加载模型失败") : event.text;
                    append_log("GPT-SoVITS 加载失败：" + gsv.error, 4);
                    toast(gsv::i18n::gsv_caption("GPT-SoVITS 加载失败"));
                    break;
                }
                gsv.loaded = true;
                if (gsv_preloading_) {
                    finish_gsv_preload();
                    break;
                }
                gsv.progress = std::max(gsv.progress, 0.18f);
                if (update->advance_failed) {
                    gsv.phase = GsvState::Phase::Failed;
                    gsv.failed = true;
                    gsv.running = false;
                    gsv.ended_at = GsvState::now_seconds();
                    gsv.error = gsv::i18n::gsv_caption("参考音编码线程启动失败");
                    append_log("GPT-SoVITS 参考音编码线程启动失败", 4);
                }
                break;
            }
            if (update->phase == GsvCpuPhase::Reference) {
                if (!event.ok) {
                    gsv.phase = GsvState::Phase::Failed;
                    gsv.failed = true;
                    gsv.running = false;
                    gsv.ended_at = GsvState::now_seconds();
                    gsv.error = event.text.empty() ? gsv::i18n::gsv_caption("参考音编码失败") : event.text;
                    append_log("GPT-SoVITS 参考音编码失败：" + gsv.error, 4);
                    toast(gsv::i18n::gsv_caption("GPT-SoVITS 参考音编码失败"));
                    break;
                }
                gsv.reference_ready = true;
                gsv.progress = std::max(gsv.progress, 0.30f);
                log_gsv_cpu_mode(update->mode);
                if (update->advance_failed) {
                    gsv.phase = GsvState::Phase::Failed;
                    gsv.failed = true;
                    gsv.running = false;
                    gsv.ended_at = GsvState::now_seconds();
                    gsv.error = gsv::i18n::gsv_caption("生成线程启动失败");
                    append_log("GPT-SoVITS 生成线程启动失败", 4);
                }
                break;
            }
            // 生成结束
            const gsv::Result& result = update->result;
            gsv.running = false;
            gsv.ended_at = GsvState::now_seconds();
            if (!event.ok) {
                gsv.phase = GsvState::Phase::Failed;
                gsv.failed = true;
                gsv.error = event.text.empty() ? result.error : event.text;
                append_log("GPT-SoVITS 生成失败：" + gsv.error, 4);
                toast(gsv::i18n::gsv_caption("GPT-SoVITS 生成失败"));
                set_status(gsv::i18n::gsv_caption("GPT-SoVITS：失败"));
                break;
            }
            gsv.phase = GsvState::Phase::Done;
            gsv.phase_text = gsv::i18n::gsv_caption("完成");
            gsv.done = true;
            gsv.progress = 1.0f;
            if (!result.out_wav.empty())
                gsv.out_path = result.out_wav;
            if (result.seconds > 0.0)
                gsv.audio_seconds = result.seconds;
            if (gsv.semantic_blocks)
                append_log(std::format("语义流式已返回 {} 个 PCM 块", gsv.semantic_blocks), 5);
            append_log("GPT-SoVITS 完成：" + gsv.out_path, 5);
            toast(gsv::i18n::gsv_caption("GPT-SoVITS 合成完成"));
            set_status(gsv::i18n::gsv_caption("GPT-SoVITS：完成"));
            rescan_results();
            if (!gsv.out_path.empty())
                select_result(gsv.out_path);
            break;
        }
        default:
            break;
        }
    }
}

} // namespace voc
