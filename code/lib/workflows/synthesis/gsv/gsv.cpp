#include "lib/workflows/application.h"
#include "lib/workflows/support.h"
#include "lib/workflows/assets/models/gsv_model_assets.h"
#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"
#include <algorithm>
#include <cmath>
#include <format>
#include "gsv/i18n.hpp"
#include "lib/inference/service/gsv/detail/gsv_gpu_client.h"
#include <filesystem>

namespace voc {

double GsvState::now_seconds() { return now_since_start(); }
// ---------------------------------------------------------------------------
// GPT-SoVITS v5 合成（gsv_engine）：状态机 = load → prepare_reference → generate
// ---------------------------------------------------------------------------
namespace {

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

std::string gsv_reference_signature(const gsv::Request &request) {
    return request.ref_wav + "\n" + request.ref_lang + "\n" + request.ref_text;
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
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
    localtime_s(&tm, &now);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "gsv_%04d%02d%02d_%02d%02d%02d.wav", tm.tm_year + 1900, tm.tm_mon + 1,
                  tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
    return buf;
}

} // namespace
// GPU 路径：gsv_gpu.dll（CUDA 依赖在 DLL 内；主 exe 保持 CPU-only）
// ---------------------------------------------------------------------------
namespace {

void gsv_gpu_log_cb(void *user, int level, const char *message) {
    auto *app = static_cast<App *>(user);
    std::lock_guard<std::mutex> lock(app->gsv_gpu_mutex);
    LogLine line;
    line.text = message != nullptr ? message : "";
    line.level = level;
    line.at = now_since_start();
    app->gsv_gpu_logs.push_back(std::move(line));
    while (app->gsv_gpu_logs.size() > 200)
        app->gsv_gpu_logs.pop_front();
    if (level == 4) {
        app->gsv_gpu_error = message != nullptr ? message : "";
    }
}

void gsv_gpu_progress_cb(void *user, int stage, int percent) {
    auto *app = static_cast<App *>(user);
    app->gsv_gpu_stage.store(stage);
    app->gsv_gpu_percent.store(percent);
}

void gsv_gpu_chunk_cb(void *user, int index, int count, double) {
    auto *app = static_cast<App *>(user);
    app->gsv_gpu_chunks.store(count);
    app->gsv_gpu_chunk.store(index);
}

void gsv_gpu_pcm_cb(void *user, const std::int16_t *, std::uint64_t count, int, int) {
    if (!count)
        return;
    auto *app = static_cast<App *>(user);
    app->gsv_gpu_pcm_samples.fetch_add(count);
    app->gsv_gpu_pcm_blocks.fetch_add(1);
}

int gsv_gpu_cancel_cb(void *user) {
    auto *app = static_cast<App *>(user);
    return app->gsv_gpu_cancel.load() != 0 ? 1 : 0;
}

const char *gsv_gpu_stage_text(int stage) {
    switch (stage) {
    case 0:
        return gsv::i18n::gsv_caption("加载模型");
    case 1:
        return gsv::i18n::gsv_caption("编码参考音");
    case 2:
        return gsv::i18n::gsv_caption("合成中");
    case 3:
        return gsv::i18n::gsv_caption("保存结果");
    case 4:
        return gsv::i18n::gsv_caption("完成");
    case 5:
        return gsv::i18n::gsv_caption("失败");
    case 6:
        return gsv::i18n::gsv_caption("已取消");
    default:
        return gsv::i18n::gsv_caption("准备中");
    }
}

} // namespace

bool App::start_gsv_gpu() {
    if (gsv.active() || gsv_runner.busy())
        return false;
    if (!gsv_models_ready() || !path_exists(cfg.gsv_ref_wav) || trim_copy(cfg.gsv_ref_text).empty() ||
        trim_copy(cfg.gsv_text).empty()) {
        toast(gsv::i18n::gsv_caption("GPT-SoVITS 参数不齐（模型/参考音/文本）"));
        return false;
    }
    gsv_weights_ = configured_gsv_weights(cfg);
    if (const auto error = gsv_weight_path_error(gsv_weights_); !error.empty()) {
        toast(error);
        return false;
    }
    ensure_directory(cfg.output_dir);

    auto &client = gpu::gsv_gpu_client();
    if (!gsv_support || !gsv_support->infer) {
        append_log("GPT-SoVITS GPU 不可用，回退 CPU：" + (gsv_support ? gsv_support->error : std::string{}), 3);
        toast(gsv::i18n::gsv_caption("GPU 不可用，已回退 CPU"));
        return start_gsv_cpu();
    }
    const bool has_weight_override = gsv_weights_ != gsv::WeightSources{};
    if (has_weight_override && !client.supports_weight_sources()) {
        append_log("当前 gsv_gpu.dll 无法读取原版权重，已用 CPU 加载所选权重", 3);
        toast(gsv::i18n::gsv_caption("当前 GPU 模块版本较旧，已回退 CPU"));
        return start_gsv_cpu();
    }
    const bool supports_advanced = client.supports_advanced_options();
    const bool semantic = cfg.gsv_semantic_streaming;
    if (semantic && !client.supports_semantic_streaming()) {
        append_log("当前 GPU 模块缺少语义流式入口，本次使用 CPU", 3);
        return start_gsv_cpu();
    }
    const bool fragment = cfg.gsv_return_fragment;
    if (!supports_advanced && (fragment || cfg.gsv_batch_size > 1 || cfg.gsv_cache_dit_mode != "off" ||
                               !cfg.gsv_use_flash_attention)) {
        append_log("当前 gsv_gpu.dll 版本较旧，已用 CPU 保留分段、批处理和 DiT 缓存设置", 3);
        toast(gsv::i18n::gsv_caption("GPU 模块需要更新，当前任务使用 CPU"));
        return start_gsv_cpu();
    }
    if (gsv_gpu_handle == nullptr) {
        gsv_gpu_handle = client.create();
    }
    if (gsv_gpu_handle == nullptr) {
        append_log("GPT-SoVITS GPU 会话创建失败，回退 CPU", 3);
        toast(gsv::i18n::gsv_caption("GPU 会话创建失败，已回退 CPU"));
        return start_gsv_cpu();
    }

    gsv_req_ = make_gsv_request();
    gsv = GsvState{};
    gsv.phase = GsvState::Phase::Loading;
    gsv.phase_text = gsv::i18n::gsv_caption("加载模型");
    gsv.running = true;
    gsv.started_at = GsvState::now_seconds();
    gsv.progress = 0.02f;
    {
        std::lock_guard<std::mutex> lock(gsv_gpu_mutex);
        gsv_gpu_logs.clear();
        gsv_gpu_error.clear();
        gsv_gpu_out = gsv_req_.out_wav;
        gsv_gpu_seconds = 0.0;
    }
    gsv_gpu_mode = true;
    gsv_gpu_finished.store(false);
    gsv_gpu_result.store(0);
    gsv_gpu_stage.store(0);
    gsv_gpu_percent.store(0);
    gsv_gpu_chunk.store(0);
    gsv_gpu_chunks.store(0);
    gsv_gpu_pcm_samples.store(0);
    gsv_gpu_pcm_blocks.store(0);
    gsv_gpu_cancel.store(0);

    append_log("--- GPT-SoVITS 合成（CUDA）---", 1);
    append_log("模型：" + gsv_req_.models_dir, 0);
    append_log("参考音：" + gsv_req_.ref_wav, 0);
    append_log("输出：" + gsv_req_.out_wav, 0);
    if (supports_advanced) {
        append_audit(std::format("GSV CUDA ABI v4：batch={} threshold={:.2f} split_bucket={} "
                                 "return_fragment={} cache_dit={} flash_attention={} cuda_graph={}",
                                 gsv_req_.batch_size, gsv_req_.batch_threshold, gsv_req_.split_bucket, fragment,
                                 gsv_req_.cache_dit.mode, gsv_req_.use_flash_attention,
                                 gsv_req_.use_cuda_graph));
    } else if (gsv_req_.use_cuda_graph) {
        append_audit_once("gsv_gpu_legacy_graph",
                          "旧版 gsv_gpu.dll 使用原有 CUDA 推理，CUDA Graph 需要 ABI v4");
    }
    if (client.supports_extended_options()) {
        append_audit_once("gsv_gpu_abi_v2", "GSV GPU 路径：已将采样参数与 fp16 设置传给 GPU 引擎");
    } else {
        const std::string ignored = gsv_gpu_ignored_params(cfg);
        if (!ignored.empty()) {
            append_log("旧版 gsv_gpu.dll 对以下设置使用默认值：" + ignored, 3);
        }
    }

    if (gsv_gpu_thread.joinable())
        gsv_gpu_thread.join();
    gsv_gpu_thread = std::thread([this, has_weight_override, supports_advanced, fragment, semantic]() {
        GsvGpuRequest request{};
        request.models_dir = gsv_req_.models_dir.c_str();
        request.ref_wav = gsv_req_.ref_wav.c_str();
        request.ref_text = gsv_req_.ref_text.c_str();
        request.text = gsv_req_.text.c_str();
        request.ref_lang = gsv_req_.ref_lang.c_str();
        request.text_lang = gsv_req_.text_lang.c_str();
        request.split_method = gsv_req_.split_method.c_str();
        request.out_wav = gsv_req_.out_wav.c_str();
        request.speed = gsv_req_.speed;
        request.seed = gsv_req_.seed;
        request.top_k = gsv_req_.top_k;
        GsvGpuOptions options;
        options.top_p = gsv_req_.top_p;
        options.temperature = gsv_req_.temperature;
        options.repetition_penalty = gsv_req_.repetition_penalty;
        options.fragment_interval = gsv_req_.fragment_interval;
        options.sample_steps = gsv_req_.sample_steps;
        options.cfg_rate = gsv_req_.cfg_rate;
        if (gsv_req_.fp16 == gsv::Fp16Mode::On)
            options.precision = GsvGpuPrecision::On;
        if (gsv_req_.fp16 == gsv::Fp16Mode::Off)
            options.precision = GsvGpuPrecision::Off;
        const GsvGpuWeights weights{gsv_weights_.gpt.c_str(), gsv_weights_.sovits.c_str(),
                                    gsv_weights_.sovits_base.c_str()};
        GsvGpuAdvancedOptions advanced;
        advanced.batch_size = gsv_req_.batch_size;
        advanced.batch_threshold = gsv_req_.batch_threshold;
        advanced.split_bucket = gsv_req_.split_bucket;
        advanced.return_fragment = fragment;
        advanced.cache_dit_mode = gsv_req_.cache_dit.mode.c_str();
        advanced.cache_dit_front_blocks = gsv_req_.cache_dit.front_blocks.value_or(-1);
        advanced.cache_dit_threshold = gsv_req_.cache_dit.threshold;
        advanced.cache_dit_warmup = gsv_req_.cache_dit.warmup;
        advanced.cache_dit_downsample = gsv_req_.cache_dit.downsample;
        advanced.use_flash_attention = gsv_req_.use_flash_attention;
        advanced.use_cuda_graph = gsv_req_.use_cuda_graph;
        advanced.chunk = &gsv_gpu_chunk_cb;
        if (semantic)
            advanced.audio = &gsv_gpu_pcm_cb;
        const int result = gpu::gsv_gpu_client().run(
            gsv_gpu_handle, request, options, has_weight_override ? &weights : nullptr,
            supports_advanced ? &advanced : nullptr, semantic, &gsv_gpu_log_cb, &gsv_gpu_progress_cb,
            &gsv_gpu_cancel_cb, this);
        gsv_gpu_result.store(result);
        gsv_gpu_finished.store(true);
    });
    set_status(gsv::i18n::gsv_caption("GPT-SoVITS：GPU 加载模型…"));
    return true;
}

void App::poll_gsv_gpu() {
    if (!gsv_gpu_mode)
        return;

    {
        std::deque<LogLine> pending;
        {
            std::lock_guard<std::mutex> lock(gsv_gpu_mutex);
            pending.swap(gsv_gpu_logs);
        }
        for (const LogLine &line : pending) {
            append_log(line.text, line.level);
            LogLine copy = line;
            copy.at = now_since_start();
            gsv.lines.push_back(std::move(copy));
            while (gsv.lines.size() > 200)
                gsv.lines.pop_front();
        }
    }

    const int stage = gsv_gpu_stage.load();
    const int percent = gsv_gpu_percent.load();
    gsv.phase_text = gsv_gpu_stage_text(stage);
    gsv.progress = std::max(gsv.progress, static_cast<float>(percent) / 100.0f);
    gsv.chunk = gsv_gpu_chunk.load();
    gsv.chunks = gsv_gpu_chunks.load();
    if (const auto samples = gsv_gpu_pcm_samples.load()) {
        gsv.audio_seconds = samples / 48000.0;
        if (stage == 2)
            gsv.phase_text = gsv::i18n::gsv_format("语义流式 {:.2f} 秒", gsv.audio_seconds);
    }

    if (!gsv_gpu_finished.load()) {
        return;
    }
    if (gsv_gpu_thread.joinable()) {
        gsv_gpu_thread.join();
    }
    const int result = gsv_gpu_result.load();
    gsv.running = false;
    gsv.ended_at = GsvState::now_seconds();
    gsv_gpu_mode = false;
    if (gsv_preloading_) {
        gsv_preloading_ = false;
        if (result == 0) {
            finish_gsv_preload();
            return;
        }
    }
    if (result == 1) {
        gsv.phase = GsvState::Phase::Cancelled;
        gsv.phase_text = gsv::i18n::gsv_caption("已取消");
        append_log("GPT-SoVITS GPU 生成已取消", 3);
        set_status(gsv::i18n::gsv_caption("GPT-SoVITS：已取消"));
        return;
    }
    if (result < 0) {
        std::string error;
        {
            std::lock_guard<std::mutex> lock(gsv_gpu_mutex);
            error = gsv_gpu_error;
        }
        gsv.phase = GsvState::Phase::Failed;
        gsv.failed = true;
        gsv.error = error.empty() ? gsv::i18n::gsv_caption("GPU 推理失败（详细见日志）") : error;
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
    {
        std::lock_guard<std::mutex> lock(gsv_gpu_mutex);
        if (!gsv_gpu_out.empty())
            gsv.out_path = gsv_gpu_out;
        if (gsv_gpu_seconds > 0.0)
            gsv.audio_seconds = gsv_gpu_seconds;
        if (const auto blocks = gsv_gpu_pcm_blocks.load())
            append_log(
                std::format("语义流式已返回 {} 个 PCM 块，{} 个采样", blocks, gsv_gpu_pcm_samples.load()), 5);
    }
    if (gsv.out_path.empty())
        gsv.out_path = gsv_req_.out_wav;
    if (gsv.audio_seconds <= 0.0)
        gsv.audio_seconds = wav_duration(gsv.out_path);
    append_log("GPT-SoVITS 完成（GPU）：" + gsv.out_path, 5);
    toast(gsv::i18n::gsv_caption("GPT-SoVITS 合成完成"));
    set_status(gsv::i18n::gsv_caption("GPT-SoVITS：完成"));
    rescan_results();
    if (!gsv.out_path.empty())
        select_result(gsv.out_path);
}

void App::stop_gsv_gpu() {
    if (!gsv_gpu_mode && !gsv_gpu_thread.joinable())
        return;
    gsv_gpu_cancel.store(1);
    if (gsv_gpu_thread.joinable()) {
        gsv_gpu_thread.join();
    }
    gsv_gpu_mode = false;
}

bool App::gsv_models_ready() const { return models.gsv_ready; }

bool App::gsv_can_run() const {
    return gsv_models_ready() && path_exists(cfg.gsv_ref_wav) && !trim_copy(cfg.gsv_ref_text).empty() &&
           !trim_copy(cfg.gsv_text).empty();
}

gsv::Request App::make_gsv_request() const {
    gsv::Request req;
    req.models_dir = cfg.gsv_models;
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

bool App::gsv_start_generate() {
    // return_fragment（官方 TTS.run(return_fragment=True)）：走 Runner::start_fragment，逐文本段回调 Audio；
    // 与 batch 同时开启时由引擎按官方语义分组（组内可批 T2S）。
    if (cfg.gsv_semantic_streaming) {
        append_audit_once("gsv_semantic", "GSV 语义流式：逐窗口返回 PCM");
        return gsv_runner.start_stream(gsv_req_, true);
    }
    gsv_fragment_ = cfg.gsv_return_fragment;
    if (gsv_fragment_) {
        append_audit_once("gsv_fragment", "GSV return_fragment=开：逐文本段返回");
        return gsv_runner.start_fragment(gsv_req_);
    }
    return gsv_runner.start(gsv_req_);
}

void App::probe_gsv_device() {
    if (gsv_support || probing_gpu_)
        return;
    probing_gpu_ = true;
    gpu_probe_.submit([hint = path_join(path_join(cfg.gsv_root, "out"), "bin")](std::stop_token) {
        GpuSupport support;
        auto &client = gpu::gsv_gpu_client();
        if (client.load(hint, &support.error)) {
            support.infer = client.available();
            support.train = client.supports_training() && client.train_available() != 0;
            if (!support.infer)
                support.error = "CUDA 设备不可用";
        }
        return support;
    });
}

bool App::start_gsv() {
    if (training_job.busy()) {
        toast(gsv::i18n::gsv_caption("请等待 GPT-SoVITS 微调训练结束后再合成"));
        return false;
    }
    if (gsv.active() || gsv_runner.busy())
        return false;
    prepare_gsv_frontend(false);
    return true;
}

void App::prepare_gsv_frontend(bool preload) {
    gsv_weight_reload_pending_ = false;
    gsv_frontend_job_.submit([models = cfg.gsv_models, preload](std::stop_token stop) {
        GsvFrontendResult result{.models = models, .preload = preload};
        try {
            const auto frontend = to_path(models).parent_path() / "frontend";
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

bool App::start_prepared_gsv() {
    if (cfg.gsv_device == 1) {
        if (gsv_support)
            return start_gsv_gpu();
        probe_gsv_device();
        waiting_gsv_start_ = true;
        gsv = GsvState{};
        gsv.running = true;
        gsv.phase = GsvState::Phase::Loading;
        gsv.phase_text = gsv::i18n::gsv_caption("检查 GPU 设备");
        return true;
    }
    return start_gsv_cpu();
}

bool App::start_gsv_cpu() {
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
    ensure_directory(path_join(cfg.output_dir, "gsv"));

    gsv_req_ = make_gsv_request();
    gsv_req_.use_cuda = false;
    gsv_weights_ = configured_gsv_weights(cfg);
    if (const auto error = gsv_weight_path_error(gsv_weights_); !error.empty()) {
        toast(error);
        return false;
    }
    gsv = GsvState{};
    const std::string ref_sig = gsv_reference_signature(gsv_req_);
    const bool model_reusable = gsv_runner.loaded() && gsv_active_models_ == gsv_req_.models_dir &&
                                gsv_active_device_ == (gsv_req_.use_cuda ? 1 : 0) &&
                                gsv_active_weights_ == gsv_weights_;
    const bool state_reusable =
        model_reusable && gsv_runner.reference_ready() && gsv_active_ref_sig_ == ref_sig;

    gsv.phase = state_reusable ? GsvState::Phase::Generating : GsvState::Phase::Loading;
    gsv.phase_text = state_reusable ? gsv::i18n::gsv_caption("合成中") : gsv::i18n::gsv_caption("加载模型");
    gsv.running = true;
    gsv.started_at = GsvState::now_seconds();
    gsv.progress = state_reusable ? 0.35f : 0.02f;
    gsv.loaded = gsv_runner.loaded();
    gsv.reference_ready = gsv_runner.reference_ready();
    gsv_stage_ = state_reusable ? 2 : model_reusable ? 1 : 0;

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
    const bool started = state_reusable   ? gsv_start_generate()
                         : model_reusable ? gsv_runner.prepare_reference(gsv_req_)
                                          : gsv_runner.load_with_weights(gsv_req_, gsv_weights_);
    if (!started) {
        gsv.phase = GsvState::Phase::Failed;
        gsv.failed = true;
        gsv.running = false;
        gsv.error = gsv::i18n::gsv_caption("推理线程启动失败");
        append_log(gsv::i18n::gsv_caption("GPT-SoVITS 推理线程启动失败"), 4);
        toast(gsv::i18n::gsv_caption("GPT-SoVITS 推理线程启动失败"));
        return false;
    }
    set_status(state_reusable ? gsv::i18n::gsv_caption("GPT-SoVITS：合成中…")
                              : gsv::i18n::gsv_caption("GPT-SoVITS：加载模型…"));
    return true;
}

void App::cancel_gsv() {
    waiting_gsv_start_ = false;
    if (std::exchange(preparing_gsv_frontend_, false)) gsv_frontend_job_.cancel();
    if (!gsv.active())
        return;
    if (gsv_gpu_mode) {
        gsv_gpu_cancel.store(1);
        gsv.phase_text = gsv::i18n::gsv_caption("取消中…");
        append_log("已请求取消 GPT-SoVITS GPU 生成（段边界生效）", 3);
        set_status(gsv::i18n::gsv_caption("GPT-SoVITS：取消中…"));
        return;
    }
    gsv_runner.cancel();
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
    gsv_weights_ = configured_gsv_weights(cfg);
    gsv = GsvState{};
    gsv.phase = GsvState::Phase::Loading;
    gsv.phase_text = gsv::i18n::gsv_caption("加载权重");
    gsv.started_at = GsvState::now_seconds();
    auto error = gsv_weight_path_error(gsv_weights_);
    if (error.empty() && !gsv_models_ready())
        error = gsv::i18n::gsv_caption("模型目录不完整：") + cfg.gsv_models;
    if (error.empty() && gsv_req_.use_cuda) {
        auto &client = gpu::gsv_gpu_client();
        if (gsv_support && gsv_support->infer && client.supports_preload()) {
            if (!gsv_gpu_handle)
                gsv_gpu_handle = client.create();
            if (!gsv_gpu_handle)
                error = gsv::i18n::gsv_caption("GPU 会话创建失败");
            else {
                if (gsv_gpu_thread.joinable())
                    gsv_gpu_thread.join();
                gsv_gpu_error.clear();
                gsv_gpu_stage.store(0);
                gsv_gpu_percent.store(0);
                gsv_gpu_chunk.store(0);
                gsv_gpu_chunks.store(0);
                gsv_gpu_pcm_samples.store(0);
                gsv_gpu_cancel.store(0);
                gsv_gpu_finished.store(false);
                gsv_gpu_mode = gsv_preloading_ = gsv.running = true;
                gsv_gpu_thread = std::thread([this] {
                    const GsvGpuWeights weights{gsv_weights_.gpt.c_str(), gsv_weights_.sovits.c_str(),
                                                gsv_weights_.sovits_base.c_str()};
                    const auto precision = gsv_req_.fp16 == gsv::Fp16Mode::On    ? GsvGpuPrecision::On
                                           : gsv_req_.fp16 == gsv::Fp16Mode::Off ? GsvGpuPrecision::Off
                                                                                 : GsvGpuPrecision::Auto;
                    const int result =
                        gpu::gsv_gpu_client().load_weights(gsv_gpu_handle, gsv_req_.models_dir.c_str(),
                                                           precision, &weights, &gsv_gpu_log_cb, this);
                    gsv_gpu_result.store(gsv_gpu_cancel.load() && result == 0 ? 1 : result);
                    gsv_gpu_finished.store(true);
                });
                return;
            }
        } else {
            append_log("当前 GPU 模块无法预加载权重，使用 CPU", 3);
            error.clear();
            gsv_req_.use_cuda = false;
        }
    }
    if (error.empty()) {
        gsv_stage_ = 0;
        if (gsv_runner.load_with_weights(gsv_req_, gsv_weights_)) {
            gsv_preloading_ = gsv.running = true;
            return;
        }
        error = gsv::i18n::gsv_caption("权重加载线程启动失败");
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
        } else if (auto& prepared = *update->first; prepared.models == cfg.gsv_models) {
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
            start_gsv_gpu();
        }
    }
    if (gsv_weight_reload_pending_ && cfg.gsv_device == 1 && !gsv_support) {
        probe_gsv_device();
        return;
    }
    if (gsv_weight_reload_pending_ && !gsv.active() && !gsv_runner.busy() && !training_job.busy())
        prepare_gsv_frontend(true);
    if (gsv_gpu_mode) {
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

    for (const gsv::Event &event : gsv_runner.drain()) {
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
            if (cfg.gsv_semantic_streaming && event.sample_rate > 0 && !event.samples.empty()) {
                ++gsv.semantic_blocks;
                gsv.audio_seconds += static_cast<double>(event.samples.size()) / event.sample_rate;
                gsv.phase_text = gsv::i18n::gsv_format("语义流式 {:.2f} 秒", gsv.audio_seconds);
            }
            break;
        case gsv::Event::Kind::Finished: {
            if (gsv_stage_ == 0) {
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
                gsv_active_models_ = gsv_req_.models_dir;
                gsv_active_weights_ = gsv_weights_;
                gsv_active_device_ = gsv_req_.use_cuda ? 1 : 0;
                gsv_active_ref_sig_.clear();
                if (gsv_preloading_) {
                    finish_gsv_preload();
                    break;
                }
                gsv.progress = std::max(gsv.progress, 0.18f);
                gsv_stage_ = 1;
                if (!gsv_runner.prepare_reference(gsv_req_)) {
                    gsv.phase = GsvState::Phase::Failed;
                    gsv.failed = true;
                    gsv.running = false;
                    gsv.ended_at = GsvState::now_seconds();
                    gsv.error = gsv::i18n::gsv_caption("参考音编码线程启动失败");
                    append_log("GPT-SoVITS 参考音编码线程启动失败", 4);
                }
                break;
            }
            if (gsv_stage_ == 1) {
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
                gsv_active_ref_sig_ = gsv_reference_signature(gsv_req_);
                gsv.progress = std::max(gsv.progress, 0.30f);
                gsv_stage_ = 2;
                if (!gsv_start_generate()) {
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
            const gsv::Result result = gsv_runner.result();
            gsv.running = false;
            gsv.ended_at = GsvState::now_seconds();
            if (event.cancelled) {
                gsv.phase = GsvState::Phase::Cancelled;
                gsv.phase_text = gsv::i18n::gsv_caption("已取消");
                append_log("GPT-SoVITS 生成已取消", 3);
                set_status(gsv::i18n::gsv_caption("GPT-SoVITS：已取消"));
                break;
            }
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
