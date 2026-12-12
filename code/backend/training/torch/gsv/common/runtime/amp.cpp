module;

module gsv.training.control;
import std;
import gsv.training.job;
import gsv.training.api;

extern "C++" {
namespace gsv::train {

std::optional<AmpMode> parse_amp_mode(std::string_view text) {
    if (text.empty() || text == "auto") return AmpMode::Auto;
    if (text == "on" || text == "1" || text == "true" || text == "yes") return AmpMode::On;
    if (text == "off" || text == "0" || text == "false" || text == "no") return AmpMode::Off;
    return std::nullopt;
}

const char* amp_mode_name(AmpMode mode) {
    switch (mode) {
        case AmpMode::On: return "on";
        case AmpMode::Off: return "off";
        case AmpMode::Auto:
        default: return "auto";
    }
}

AmpResolution resolve_train_amp(AmpMode mode, bool cuda) {
    AmpResolution resolution;
    switch (mode) {
        case AmpMode::On:
            resolution.enabled = cuda;
            resolution.reason = cuda
                ? "显式 AMP=on：autocast(fp16) + GradScaler（官方 fp16_run=true / 16-mixed 口径）"
                : "显式 AMP=on 但设备是 CPU：LibTorch CPU 训练不支持 autocast 半精度，回退 fp32";
            return resolution;
        case AmpMode::Off:
            resolution.enabled = false;
            resolution.reason = "显式 AMP=off：fp32 训练（与官方 fp16_run=true 的差异见 docs/train_loop_alignment.md）";
            return resolution;
        case AmpMode::Auto:
        default:
            resolution.enabled = cuda;
            resolution.reason = cuda
                ? "Auto: CUDA 设备 -> autocast(fp16) + GradScaler（官方 s2.json fp16_run=true / s1 precision=16-mixed）"
                : "Auto: CPU 设备 -> fp32（官方 CPU 同样走 fp32）";
            return resolution;
    }
}

TrainGraphResolution resolve_train_graph(const std::filesystem::path& models_dir, std::string_view stem,
                                         bool prefer_half) {
    TrainGraphResolution resolution;
    resolution.requested = prefer_half;
    resolution.path = models_dir / (std::string(stem) + ".pt");
    if (!prefer_half) {
        return resolution;
    }
    const std::filesystem::path half_path = models_dir / (std::string(stem) + "_half.pt");
    std::error_code error;
    if (std::filesystem::is_regular_file(half_path, error)) {
        resolution.path = half_path;
        resolution.half_safe = true;
        return resolution;
    }
    resolution.missing = true;
    return resolution;
}

}  // namespace gsv::train
} // extern "C++"
