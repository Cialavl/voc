module voc.workflows.synthesis.gsv.plan;
import std;
import voc.foundation.paths;
import voc.foundation.text;

namespace voc::workflows::gsv_plan {

compute::gsv::WeightSources configured_weights(const AppConfig& cfg) {
    return {cfg.gsv_gpt_weights, cfg.gsv_sovits_weights, cfg.gsv_sovits_base};
}

WeightValidation validate_weights(const compute::gsv::WeightSources& weights) {
    if (!weights.sovits_base.empty() && weights.sovits.empty())
        return {WeightValidationKind::MissingSovits, {}};
    for (const auto* path : {&weights.gpt, &weights.sovits, &weights.sovits_base}) {
        if (path->empty())
            continue;
        std::error_code error;
        if (!std::filesystem::is_regular_file(to_path(*path), error))
            return {WeightValidationKind::MissingFile, *path};
    }
    return {};
}

compute::gsv::Fp16Mode fp16_mode_from_config(std::string_view value) noexcept {
    if (value == "on")
        return compute::gsv::Fp16Mode::On;
    if (value == "off")
        return compute::gsv::Fp16Mode::Off;
    return compute::gsv::Fp16Mode::Auto;
}

std::string gpu_ignored_params(const AppConfig& cfg) {
    std::string ignored;
    auto add = [&ignored](const char* name) {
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

std::string output_name(std::int64_t unix_seconds) {
    return format_stamp(unix_seconds, "gsv_%Y%m%d_%H%M%S.wav");
}

compute::gsv::Request make_request(const AppConfig& cfg, std::int64_t unix_seconds) {
    compute::gsv::Request req;
    req.models_dir = cfg.gsv_models;
    if (is_directory(cfg.gsv_frontend))
        req.data_dir = cfg.gsv_frontend;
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
    // R14：桌面只提供 CPU/CUDA 两档，CUDA 视为“优先使用 GPU”的偏好：由插件解析最优卡并回报实际设备，
    // 旧插件语义不变；需要指定卡号的调用方走服务 API（Request.device_index + automatic_device=false）。
    req.automatic_device = req.use_cuda;
    // fp16 三态（页面/设置持久化）；CPU 会话由引擎强制 fp32，CUDA 会话按官方 device_config 规则
    req.fp16 = fp16_mode_from_config(cfg.gsv_use_fp16);
    req.out_wav = path_join(path_join(cfg.output_dir, "gsv"), output_name(unix_seconds));
    return req;
}

bool inputs_ready(const AppConfig& cfg) {
    return path_exists(cfg.gsv_ref_wav) && !trim_copy(cfg.gsv_ref_text).empty() && !trim_copy(cfg.gsv_text).empty();
}

} // namespace voc::workflows::gsv_plan
