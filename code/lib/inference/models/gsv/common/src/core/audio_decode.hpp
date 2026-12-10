// ============================================================================
// gsv_cpp —— src/core/audio_decode.hpp
//
// 参考音解码抽象（core 层，不依赖 torch）：
//   * WAV（.wav/.wave）：完全走 core::read_wav（PCM 8/16/24/32、IEEE float 32/64、
//     WAVE_FORMAT_EXTENSIBLE），行为/数值与以前一致；
//   * Ogg 和 MP3 优先使用原生 libsndfile，AAC 和 MP4 音频使用 media/ 中的 FFmpeg。
//   * 其他非 WAV 格式及缺少相应解码库的环境使用 Windows Media Foundation（MF），
//     **不新增链接依赖**：mfplat.dll / mfreadwrite.dll 用 LoadLibrary 动态加载 +
//     函数指针，COM 接口只走虚函数，GUID 常量在本地定义（不引用 import lib 的 extern GUID）；
//   * 输出恒为 float32 单声道、保持源的采样率（16k/32k 重采样仍由 pipeline 层按原口径做，
//     16k 走 resampy kaiser_best / 32k 走 torchaudio，见 docs/reference_audio_processing.md）。
//
// MF 不支持的容器/编解码器、Windows N 版缺 Media Feature Pack 等情况会抛可读错误
// （错误信息包含文件路径、HRESULT 与处理建议）。
// ============================================================================
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace gsv::core {

// float32 解码结果，保持源采样率。
struct DecodedAudio {
    int sample_rate = 0;        // 源采样率（Hz）
    int channels = 1;           // decode_audio 默认降混，decode_audio_channels 保留原通道
    std::string format;         // "wav" / "mp3" / "flac" / "m4a" ...（小写扩展名，用于日志）
    std::vector<float> samples; // 通道交织，float 源可能超出满幅
    std::uint32_t channel_mask = 0;
};

// 是否按 WAV 处理（扩展名 .wav / .wave，大小写不敏感）
[[nodiscard]] bool is_wav_path(const std::filesystem::path& path);

// 解码任意支持的音频文件为 float32 单声道（保持源采样率）
DecodedAudio decode_audio(const std::filesystem::path& path);

// Interleaved samples with the original channels for dataset tools.
DecodedAudio decode_audio_channels(const std::filesystem::path& path);

// 便捷版：直接取单声道样本 + 源采样率（语义等价 core::read_wav + core::mix_to_mono）
std::vector<float> decode_audio_mono(const std::filesystem::path& path, std::int64_t* sample_rate);

// Media Foundation 运行库是否可用且初始化成功（用于日志/测试；WAV 解码不依赖它）
[[nodiscard]] bool media_foundation_available();

}  // namespace gsv::core
