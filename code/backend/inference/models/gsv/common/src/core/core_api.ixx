export module gsv.core;
import std;

export extern "C++" {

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

// ============================================================================
// gsv_cpp —— src/core/log.hpp
//
// 统一日志前缀（全部 ASCII，规避 Windows 控制台代码页问题）：
//   [stage]  阶段开始/进度（缩进 2 空格）
//   [ OK ]   单项通过
//   [FAIL]   单项失败
//   [warn]   警告（不中断）
//   [error]  错误（写 stderr）
// 所有函数都是模板 + std::format_string，用法同 std::println。
// ============================================================================

namespace gsv::log {

// 段标题：前后各留一个空行
inline void section(std::string_view title) {
    std::println("");
    std::println("== {} ==", title);
}

inline void blank() { std::println(); }

// 缩进信息行（"        ..."）
template <typename... Args>
void info(std::format_string<Args...> fmt, Args&&... args) {
    std::print("      ");
    std::println(fmt, std::forward<Args>(args)...);
}

// 关键行，不缩进
template <typename... Args>
void plain(std::format_string<Args...> fmt, Args&&... args) {
    std::println(fmt, std::forward<Args>(args)...);
}

template <typename... Args>
void ok(std::format_string<Args...> fmt, Args&&... args) {
    std::print("[ OK ] ");
    std::println(fmt, std::forward<Args>(args)...);
}

template <typename... Args>
void fail(std::format_string<Args...> fmt, Args&&... args) {
    std::print("[FAIL] ");
    std::println(fmt, std::forward<Args>(args)...);
}

template <typename... Args>
void warn(std::format_string<Args...> fmt, Args&&... args) {
    std::print("[warn] ");
    std::println(fmt, std::forward<Args>(args)...);
}

template <typename... Args>
void error(std::format_string<Args...> fmt, Args&&... args) {
    std::print(std::cerr, "[error] ");
    std::println(std::cerr, fmt, std::forward<Args>(args)...);
}

}  // namespace gsv::log

namespace gsv::core {

enum class Pcm16Conversion { Saturate, V5, SemanticStream };

inline std::int16_t pcm16_sample(float sample, Pcm16Conversion conversion) {
    if (!std::isfinite(sample)) return 0;
    const float bounded = std::clamp(sample, -1.0F, 1.0F);
    if (conversion == Pcm16Conversion::SemanticStream)
        return static_cast<std::int16_t>(bounded * 32767.0F);
    const auto value = static_cast<std::int32_t>(bounded * 32768.0F);
    // TTS.audio_postprocess casts +32768 to numpy.int16 after fragment normalization.
    if (conversion == Pcm16Conversion::V5 && value == 32768) return -32768;
    return static_cast<std::int16_t>(std::min(value, 32767));
}

}  // namespace gsv::core

// ============================================================================
// gsv_cpp —— src/core/wav.hpp
//
// 最小 WAV 写出（RIFF / PCM16，单/双声道，不引入第三方依赖）。
// 数值转换刻意对齐 Python 参考实现：
//   torchaudio / numpy 侧是 (x * 32768).clamp(-32768, 32767).astype(int16)
//   C++ 侧用 double 乘法后 static_cast<std::int16_t>（C++ 的 float->int 也是向零截断，
//   与 numpy astype 一致），因此同一 float 波形写出的 PCM 与 Python 逐样本相同。
// ============================================================================

namespace gsv::core {

struct WavSpec {
    int sample_rate = 48000;  // v5 vocoder 输出 48 kHz
    int channels = 1;         // mono
    Pcm16Conversion conversion = Pcm16Conversion::Saturate;
};

// samples 为交织排列的 float 波形（范围约定 [-1, 1]，超出直接 clamp），
// frames 为每声道的采样点数（总样本数 = frames * channels）。
void write_wav_pcm16(const std::filesystem::path& path, std::span<const float> samples, std::size_t frames,
                     const WavSpec& spec);

// 写出 IEEE float32 WAV（不做 clamp/量化；对拍/测试用：保留重采样/归一化的完整精度）。
// WAVE_FORMAT_IEEE_FLOAT、32 bit、与 numpy soundfile subtype="FLOAT" / torchaudio .float() 等价。
void write_wav_float32(const std::filesystem::path& path, std::span<const float> samples, std::size_t frames,
                       const WavSpec& spec);

// ---- 读取（本工程推理入口用；支持 PCM 8/16/24/32 与 IEEE float 32/64，
//      WAVE_FORMAT_EXTENSIBLE 亦可；多声道按原样保存交织样本，调用方可自行降混）----
struct WavAudio {
    int sample_rate = 0;
    int channels = 0;
    int bits_per_sample = 0;
    int format = 0;  // 1=PCM, 3=IEEE float
    std::size_t frames = 0;
    std::vector<float> samples;  // 交织，[-1,1] 归一化
    std::uint32_t channel_mask = 0;
};

WavAudio read_wav(const std::filesystem::path& path);

// 多声道降混为单声道（算术平均，与 torchaudio/py 一致）
std::vector<float> mix_to_mono(const WavAudio& audio);

}  // namespace gsv::core

}
