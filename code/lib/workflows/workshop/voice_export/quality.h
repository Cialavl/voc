#pragma once
// 质量闸门与响度归一：入库前挡掉削波/过低信噪/过长静音/过轻的片段，
// 并做去直流 + RMS 归一 + 峰值限幅 + 首尾淡入淡出（这些来自 TTS 数据集的常规做法）。
#include <string>
#include <vector>

namespace voc::vocsp {

struct QualityOptions {
    double min_snr_db = 10.0;         // 估计信噪比下限
    double max_clipping_ratio = 0.005;  // |x| > 0.99 的采样占比上限
    double max_silence_ratio = 0.70;  // 低于 -45 dBFS 的帧占比上限
    double min_peak = 0.02;           // 峰值（约 -34 dBFS）下限
};

struct QualityReport {
    double peak = 0.0;
    double rms_dbfs = -100.0;
    double snr_db = 0.0;
    double clipping_ratio = 0.0;
    double silence_ratio = 0.0;
    double dc_offset = 0.0;
    bool ok = true;
    std::string reason;
};

struct NormalizeOptions {
    double target_rms_dbfs = -20.0;   // 目标响度（RMS）
    double max_peak = 0.94;           // 峰值上限（约 -0.5 dBFS）
    double fade_seconds = 0.01;       // 首尾淡入淡出
    bool remove_dc = true;
};

QualityReport measure_quality(const std::vector<float>& mono, int sample_rate, const QualityOptions& options);

// 原地归一：去直流 → 增益到目标 RMS → 峰值限幅 → 首尾淡入淡出
void normalize_audio(std::vector<float>& mono, int sample_rate, const NormalizeOptions& options);

} // namespace voc::vocsp
