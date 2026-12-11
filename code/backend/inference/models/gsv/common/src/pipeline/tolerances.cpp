module;
// ============================================================================
// gsv_cpp —— src/pipeline/tolerances.cpp
// ============================================================================

module gsv.inference;
import std;
import gsv.pipeline;

extern "C++" {
namespace gsv::pipeline {
namespace {

// 跨实现敏感层的实测阈值（见头文件说明）
constexpr LayerTolerance kParitySsl{1e-2, 1e-4};          // 12 层 transformer（matmul 累加）
constexpr LayerTolerance kParityMel{1e-3, 1e-5};          // stft + log 近零 bin
constexpr LayerTolerance kParityMelNorm{1e-4, -1.0};      // CFM 输出（归一化域）
constexpr LayerTolerance kParityMelDenorm{1e-3, -1.0};    // denorm 放大 7 倍
constexpr LayerTolerance kParityWav{2e-3, -1.0};          // 48k 波形（实测 max 5e-4）
constexpr LayerTolerance kParityVocoder{1e-4, -1.0};

bool ends_with(std::string_view text, std::string_view suffix) {
    return text.size() >= suffix.size() && text.substr(text.size() - suffix.size()) == suffix;
}

bool equals_any(std::string_view text, std::initializer_list<std::string_view> names) {
    for (const std::string_view name : names) {
        if (text == name) {
            return true;
        }
    }
    return false;
}

}  // namespace

std::string LayerTolerance::describe() const {
    if (mean_abs < 0.0) {
        return std::format("max<={:.0e}", max_abs);
    }
    return std::format("max<={:.0e},mean<={:.0e}", max_abs, mean_abs);
}

LayerTolerance probe_tolerance(std::string_view layer, ToleranceMode mode) {
    if (mode == ToleranceMode::Strict) {
        return layer == "vocoder" ? kToleranceStrictVocoder : kToleranceStrict;
    }
    if (layer == "ssl") {
        return kParitySsl;
    }
    if (layer == "refprep") {
        // 这一层同时比 ge(严格) 与 mel2(敏感)：给 mel 的阈值，ge 的实测误差只有 7e-07，远低于它
        return kParityMel;
    }
    if (layer == "vocoder") {
        return kParityVocoder;
    }
    return kToleranceStrict;
}

LayerTolerance bundle_tolerance(std::string_view key, ToleranceMode mode) {
    if (mode == ToleranceMode::Strict) {
        if (key == "ref_wav") {
            return kToleranceStrictVocoder;
        }
        return kToleranceStrict;
    }
    if (equals_any(key, {"ref_ssl"})) {
        return kParitySsl;
    }
    if (equals_any(key, {"ref_mel2"})) {
        return kParityMel;
    }
    if (ends_with(key, "prompt")) {  // chunk0_prompt / chunk1_prompt：mel 域 prompt
        return kParityMel;
    }
    if (equals_any(key, {"ref_final_mel_norm"})) {
        return kParityMelNorm;
    }
    if (ends_with(key, "mel_full")) {  // chunk0_mel_full / chunk1_mel_full
        return kParityMelNorm;
    }
    if (ends_with(key, "generated")) {  // chunk0_generated / chunk1_generated
        return kParityMelNorm;
    }
    if (equals_any(key, {"ref_final_mel_denorm"})) {
        return kParityMelDenorm;
    }
    if (equals_any(key, {"ref_wav"})) {
        return kParityWav;
    }
    return kToleranceStrict;
}

}  // namespace gsv::pipeline
} // extern "C++"
