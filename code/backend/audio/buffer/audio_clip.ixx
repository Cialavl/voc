export module voc.audio.buffer.audio_clip;
import std;

export extern "C++" {

// 音频：WAV 解码（PCM16 / PCM24 / float32，多声道混单声道）、波形峰值、XAudio2 播放（不可用时 WinMM 回退）。

namespace voc {

struct AudioClip {
	int sample_rate = 0;
	int source_channels = 1;
	std::vector<float> samples;   // 单声道 [-1, 1]

	bool valid() const { return sample_rate > 0 && !samples.empty(); }
	float duration() const {
		return sample_rate > 0 ? static_cast<float>(samples.size()) / static_cast<float>(sample_rate) : 0.0f;
	}
	bool load(const std::string& path);
	void clear();
};

// 只读文件头得到时长（列表展示用，不加载采样）
float wav_duration(const std::string& path);

struct WavInfo {
	int sample_rate = 0;
	int channels = 0;
	int bits = 0;
	float seconds = 0.0f;
};
// 只读文件头得到采样率/声道/位深/时长（列表缩略信息用）
bool wav_info(const std::string& path, WavInfo& out);

struct Peaks {
	std::vector<float> values;   // 每个桶的绝对值峰值 0..1
	float threshold = 0.0f;      // 静音参考线（用于淡色绘制）
};
Peaks compute_peaks(const std::vector<float>& mono, int buckets);

// 播放（异步）：同一时刻只播一个；XAudio2 流式缓冲，播放进度按开始时刻 + 时长判断
// Returns when queued. Device errors are delivered by take_playback_error().
std::string take_playback_error();
bool start_playback(const std::string& path, float duration_hint = 0.0f);
void stop_playback();
bool playback_active();
float playback_progress();

} // namespace voc

}
