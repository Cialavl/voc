module;
#include <torch/types.h>

export module gsv.reference_audio;
import std;
import gsv.core;
import gsv.model.api;
import voc.audio.resample.tensor;

export extern "C++" {

// ============================================================================
// 参考音重采样 —— 单声道波形重采样（LibTorch 实现，Kaiser 窗 sinc）
//
// 与 Python 的差异（已知、可接受）：
//   * TTS.py 内部有两套重采样：
//       - 16 kHz（HuBERT 路径）走 resampy "kaiser_best"（match_librosa=True）
//       - 32 kHz（refprep 路径）走 torchaudio.transforms.Resample
//     本实现统一用「Kaiser 窗 sinc 多相插值」（beta=14, 半宽 24 个源采样），
//     与两者都不是逐样本一致，但都是高质量带限插值；A/B 时可用 --ref16k/--ref32k
//     直接喂 Python 侧重采样结果，从而把重采样差异隔离出去。
// ============================================================================

namespace gsv::pipeline {

// 通用高质量重采样（Kaiser 窗 sinc；与 Python 两套实现都不是逐样本一致，保留作对照/兜底）
torch::Tensor resample_audio(const torch::Tensor& wav, std::int64_t src_sr, std::int64_t dst_sr);

// **与 torchaudio.functional.resample 逐样本一致**的实现（sinc_interp_hann, lowpass_filter_width=6,
// rolloff=0.99，即 torchaudio.transforms.Resample 的默认口径）。TTS.py 的 32k 路径用的正是它。
torch::Tensor resample_torchaudio(const torch::Tensor& wav, std::int64_t src_sr, std::int64_t dst_sr);

// ---- 16k 参考音路径：resampy "kaiser_best" ----
// 官方 TTS.py:49-114（load_audio_gpu(..., match_librosa=True)）用 resampy 的 kaiser_best 滤波表 +
// 自带 torch 多相插值；与 torchaudio 口径不同。这里逐样本移植该算法（float32 语义），
// 滤波表来自 out/models/resampy_kaiser_best.bin（tools/py/export_resampy_filter.py 生成，
// 也可用环境变量 GSV_RESAMPY_FILTER 指定其它路径）。表缺失时回退 resample_torchaudio 并 warn。
// 官方语义：src_sr == dst_sr 时直接返回拷贝（不做插值）。
torch::Tensor resample_resampy_kaiser_best(const torch::Tensor& wav, std::int64_t src_sr, std::int64_t dst_sr);

// 16k 参考音专用入口（官方 TTS.py:907-918 的 match_librosa=True 路径，目标固定 16000）
torch::Tensor resample_reference_16k(const torch::Tensor& wav, std::int64_t src_sr);
void validate_reference_length(std::int64_t frames_16k);

// resampy kaiser_best 滤波表是否可用（缺失时会回退 torchaudio；日志/测试用）
bool resampy_kaiser_best_available();

}  // namespace gsv::pipeline

namespace gsv::pipeline {
torch::Tensor load_decoder_mono(const std::filesystem::path& path, int rate);
}


namespace gsv::pipeline {
struct ReferenceAudioFeatures {
    torch::Tensor ssl;      // [1,768,T50]
    torch::Tensor codes;    // [T25] int64
    torch::Tensor ge;       // [1,512,1]
    torch::Tensor mel2;     // [1,100,T]
};

torch::Tensor load_wav_1n(const std::filesystem::path& path, std::int64_t* sample_rate, const char* what);
torch::Tensor normalize_codes_1d(const torch::Tensor& codes);
torch::Tensor extract_reference_mel(model::ScriptModule& refprep, const torch::Tensor& ref32k);
ReferenceAudioFeatures extract_reference_audio(model::ScriptModule& ssl, model::ScriptModule& vq,
    model::ScriptModule& refprep, const torch::Device& encoder_device, bool refprep_on_gpu,
    const torch::Tensor& ref16k, const torch::Tensor& ref32k, std::int64_t ssl_silence_samples);
}

}
