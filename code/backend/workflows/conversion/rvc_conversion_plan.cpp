module voc.workflows.conversion.rvc_conversion_plan;
import std;
import voc.foundation.paths;

namespace voc::workflows::conversion {

std::string rvc_output_extension(int output_format) {
    switch (output_format) {
    case 3:
        return ".flac";
    case 4:
        return ".mp3";
    case 5:
        return ".m4a";
    default:
        return ".wav";
    }
}

RvcConversionPlan plan_rvc_conversion(const AppConfig& cfg, const std::string& rvc_dir,
                                      const RvcConversionInputs& inputs) {
    RvcConversionPlan plan;
    const bool selected_files = !inputs.selected_files.empty();
    const bool batch = selected_files || is_directory(inputs.input);
    plan.batch = batch;
    plan.selected_files = selected_files;
    plan.input_label = selected_files ? std::to_string(inputs.selected_files.size()) + " 个文件" : inputs.input;

    RvcOptions& options = plan.options;
    options.input_wav = inputs.input;
    options.input_files = inputs.selected_files;
    if (batch) {
        options.batch = true;
        options.output_dir = cfg.rvc_batch_output_dir.empty() ? rvc_dir : cfg.rvc_batch_output_dir;
        options.recursive = !selected_files && inputs.recursive;
        options.overwrite = inputs.overwrite;
    } else {
        std::string stem = path_stem(inputs.input);
        if (stem.empty())
            stem = "rvc";
        const std::string output_ext = rvc_output_extension(cfg.rvc_output_format);
        options.output_wav = path_join(rvc_dir, stem + "_rvc" + output_ext);
        for (int i = 2; path_exists(options.output_wav) && i < 100; ++i)
            options.output_wav = path_join(rvc_dir, stem + "_rvc" + std::to_string(i) + output_ext);
    }
    options.rvc_root = cfg.rvc_root;
    options.model_path = cfg.rvc_model;
    options.index_path = cfg.rvc_index;
    options.pitch = cfg.rvc_pitch;
    options.index_rate = cfg.rvc_index_rate;
    options.protect = cfg.rvc_protect;
    options.rms_mix = cfg.rvc_rms_mix;
    options.resample_sr = cfg.rvc_resample_sr;
    options.sid = cfg.rvc_sid;
    options.f0_method = cfg.rvc_f0_method == 1 ? "pm" : (cfg.rvc_f0_method == 2 ? "fcpe" : "rmvpe");
    options.output_format = cfg.rvc_output_format;
    options.bitrate_kbps = cfg.rvc_bitrate;
    options.use_cuda = cfg.rvc_device == 1;
    options.automatic_device = cfg.rvc_device == 2;
    options.use_directml = cfg.rvc_device == 3;
    options.device_index = cfg.rvc_device_index;
    // 精度三态（auto/on/off）：实际决策在 runner/lib 内按官方 GPU 规则执行并打 [audit] 行；
    // 不再写旧 bool use_fp16，避免覆盖 auto 语义。
    options.fp16_mode = cfg.rvc_use_fp16;
    options.x_pad = cfg.rvc_x_pad;
    options.x_query = cfg.rvc_x_query;
    options.x_center = cfg.rvc_x_center;
    options.x_max = cfg.rvc_x_max;
    // 复现种子：GUI 持久化值（-1 = 不固定）；env/测试覆盖由调用方通过 seed_override 传入。
    options.seed = cfg.rvc_seed >= 0 ? static_cast<std::int64_t>(cfg.rvc_seed) : -1;
    if (inputs.seed_override)
        options.seed = *inputs.seed_override;
    return plan;
}

} // namespace voc::workflows::conversion
