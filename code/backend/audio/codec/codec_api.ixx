export module voc.audio.codec;
import std;

export extern "C++" {

// WAV 读写与重采样：内部一律 24 kHz 单声道 float，路径为 UTF-8。

namespace voc::vocsp {

struct AudioBuffer {
    int sample_rate = 24000;
    std::vector<float> mono;

    bool empty() const { return mono.empty(); }
    double seconds() const { return sample_rate > 0 ? static_cast<double>(mono.size()) / sample_rate : 0.0; }
};

// 读 WAV：PCM8/16/24/32、float32/64，多声道按算术平均降混。
AudioBuffer read_wav(const std::string& utf8_path);

// 写 16-bit 单声道 WAV。
void write_wav(const std::string& utf8_path, const std::vector<float>& mono, int sample_rate);

// 线性插值重采样（同采样率转换、升采样等无混叠风险的场景）。
void resample_linear(AudioBuffer& buffer, int target_rate);

// 带抗混叠的 sinc 插值重采样（降采样到 16 kHz 给 ASR 用）。
void resample_sinc(AudioBuffer& buffer, int target_rate);

} // namespace voc::vocsp

// WAV 走内置读取器，其余容器由静态链接的 FFmpeg 解码到目标采样率的单声道 float。

namespace voc::vocsp {

AudioBuffer decode_audio(const std::string& utf8_path, int target_rate = 24000);

} // namespace voc::vocsp

}
