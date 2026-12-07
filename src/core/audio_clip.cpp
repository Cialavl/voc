#include "core/audio_clip.h"

#include "core/fsutil.h"
#include "core/text.h"

#include <windows.h>
#include <mmsystem.h>
#include <xaudio2.h>

#include <mutex>
#include <vector>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>

namespace voc {
namespace {

std::uint32_t rd32(const unsigned char* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24); }
std::uint16_t rd16(const unsigned char* p) { return static_cast<std::uint16_t>(p[0] | (p[1] << 8)); }

struct Chunk {
	std::uint16_t format = 1;
	std::uint16_t channels = 1;
	std::uint32_t sample_rate = 0;
	std::uint16_t bits = 16;
	std::size_t data_offset = 0;
	std::size_t data_size = 0;
};

bool parse_header(std::ifstream& f, Chunk& out) {
	char hdr[12];
	f.read(hdr, 12);
	if (!f || std::memcmp(hdr, "RIFF", 4) != 0 || std::memcmp(hdr + 8, "WAVE", 4) != 0) return false;
	while (f) {
		char id[4];
		unsigned char sz[4];
		f.read(id, 4);
		f.read(reinterpret_cast<char*>(sz), 4);
		if (!f) return false;
		const std::uint32_t size = rd32(sz);
		const std::streampos body = f.tellg();
		if (std::memcmp(id, "fmt ", 4) == 0) {
			std::vector<unsigned char> buf(std::min<std::uint32_t>(size, 64));
			f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
			if (buf.size() < 16) return false;
			out.format = rd16(buf.data());
			out.channels = rd16(buf.data() + 2);
			out.sample_rate = rd32(buf.data() + 4);
			out.bits = rd16(buf.data() + 14);
			if (out.format == 0xFFFE && buf.size() >= 40) out.format = rd16(buf.data() + 24);   // WAVE_FORMAT_EXTENSIBLE
		} else if (std::memcmp(id, "data", 4) == 0) {
			out.data_offset = static_cast<std::size_t>(body);
			out.data_size = size;
			return true;
		}
		f.seekg(body + static_cast<std::streamoff>(size + (size & 1u)));
	}
	return false;
}

bool decode(const Chunk& c, const std::vector<unsigned char>& raw, AudioClip& clip) {
	if (c.channels == 0 || c.sample_rate == 0) return false;
	const int bytes = c.bits / 8;
	if (bytes <= 0) return false;
	const std::size_t frames = raw.size() / (static_cast<std::size_t>(bytes) * c.channels);
	if (frames == 0) return false;
	clip.sample_rate = static_cast<int>(c.sample_rate);
	clip.source_channels = c.channels;
	clip.samples.resize(frames);
	for (std::size_t i = 0; i < frames; ++i) {
		float sum = 0.0f;
		for (int ch = 0; ch < c.channels; ++ch) {
			const unsigned char* p = raw.data() + (i * c.channels + ch) * bytes;
			float v = 0.0f;
			if (c.format == 3 && c.bits == 32) {
				float fv = 0.0f;
				std::memcpy(&fv, p, 4);
				v = fv;
			} else if (c.bits == 16) {
				v = static_cast<float>(static_cast<std::int16_t>(rd16(p))) / 32768.0f;
			} else if (c.bits == 24) {
				std::int32_t s = (static_cast<std::int32_t>(p[2]) << 24) | (static_cast<std::int32_t>(p[1]) << 16)
					| (static_cast<std::int32_t>(p[0]) << 8);
				v = static_cast<float>(s >> 8) / 8388608.0f;
			} else if (c.bits == 32) {
				v = static_cast<float>(static_cast<std::int32_t>(rd32(p))) / 2147483648.0f;
			} else if (c.bits == 8) {
				v = (static_cast<float>(p[0]) - 128.0f) / 128.0f;
			}
			sum += v;
		}
		clip.samples[i] = sum / static_cast<float>(c.channels);
	}
	return true;
}

// 所有模块共用的试听播放器：XAudio2 流式缓冲，避免 WinMM PlaySound 的断续/延迟。
// XAudio2_8.dll 通过 LoadLibrary 动态查找，不新增链接依赖；失败时回退 PlaySound。
class XAudioPlayer {
public:
    ~XAudioPlayer() { stop(); }

    bool start(const std::string& path) {
        stop();
        AudioClip clip;
        if (!clip.load(path) || clip.samples.empty() || clip.sample_rate <= 0) return false;

        HRESULT com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        com_initialized_ = SUCCEEDED(com);
        if (!com_initialized_ && com != RPC_E_CHANGED_MODE) return false;

        lib_ = LoadLibraryW(L"XAudio2_8.dll");
        if (lib_ == nullptr) { release_com(); return false; }
        using CreateFn = HRESULT(WINAPI*)(IXAudio2**, UINT32, XAUDIO2_PROCESSOR);
        const auto create = reinterpret_cast<CreateFn>(GetProcAddress(lib_, "XAudio2Create"));
        if (create == nullptr || FAILED(create(&engine_, 0, XAUDIO2_DEFAULT_PROCESSOR))) {
            stop();
            return false;
        }
        if (engine_ != nullptr &&
            FAILED(engine_->CreateMasteringVoice(&master_, XAUDIO2_DEFAULT_CHANNELS, XAUDIO2_DEFAULT_SAMPLERATE,
                                                 0, nullptr, nullptr, AudioCategory_Media)) &&
            FAILED(engine_->CreateMasteringVoice(&master_))) {
            stop();
            return false;
        }
        WAVEFORMATEX format{};
        format.wFormatTag = WAVE_FORMAT_PCM;
        format.nChannels = 1;
        format.nSamplesPerSec = static_cast<DWORD>(clip.sample_rate);
        format.wBitsPerSample = 16;
        format.nBlockAlign = 2;
        format.nAvgBytesPerSec = format.nSamplesPerSec * 2;
        if (FAILED(engine_->CreateSourceVoice(&source_, &format, 0, XAUDIO2_DEFAULT_FREQ_RATIO,
                                              nullptr, nullptr, nullptr))) {
            stop();
            return false;
        }
        pcm_.resize(clip.samples.size());
        for (std::size_t i = 0; i < clip.samples.size(); ++i) {
            const float v = std::clamp(clip.samples[i], -1.0f, 1.0f);
            pcm_[i] = static_cast<std::int16_t>(std::lround(v * 32767.0f));
        }
        buffer_ = {};
        buffer_.AudioBytes = static_cast<UINT32>(pcm_.size() * sizeof(std::int16_t));
        buffer_.pAudioData = reinterpret_cast<const BYTE*>(pcm_.data());
        buffer_.Flags = XAUDIO2_END_OF_STREAM;
        if (FAILED(source_->SubmitSourceBuffer(&buffer_)) || FAILED(source_->Start(0))) {
            stop();
            return false;
        }
        return true;
    }

    void stop() {
        if (source_ != nullptr) {
            source_->Stop(0);
            source_->FlushSourceBuffers();
            source_->DestroyVoice();
            source_ = nullptr;
        }
        if (master_ != nullptr) {
            master_->DestroyVoice();
            master_ = nullptr;
        }
        if (engine_ != nullptr) {
            engine_->Release();
            engine_ = nullptr;
        }
        if (lib_ != nullptr) {
            FreeLibrary(lib_);
            lib_ = nullptr;
        }
        pcm_.clear();
        release_com();
    }

private:
    void release_com() {
        if (com_initialized_) {
            CoUninitialize();
            com_initialized_ = false;
        }
    }

    HMODULE lib_ = nullptr;
    IXAudio2* engine_ = nullptr;
    IXAudio2MasteringVoice* master_ = nullptr;
    IXAudio2SourceVoice* source_ = nullptr;
    std::vector<std::int16_t> pcm_;
    XAUDIO2_BUFFER buffer_{};
    bool com_initialized_ = false;
};

XAudioPlayer g_player;
ULONGLONG g_play_start = 0;
float g_play_duration = 0.0f;

} // namespace

void AudioClip::clear() {
	sample_rate = 0;
	source_channels = 1;
	samples.clear();
}

bool AudioClip::load(const std::string& path) {
	clear();
	std::ifstream f(utf8_to_wide(path), std::ios::binary);
	if (!f) return false;
	Chunk c;
	if (!parse_header(f, c)) return false;
	f.seekg(static_cast<std::streamoff>(c.data_offset));
	std::vector<unsigned char> raw(c.data_size);
	f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
	raw.resize(static_cast<std::size_t>(f.gcount()));
	return decode(c, raw, *this);
}

float wav_duration(const std::string& path) {
	std::ifstream f(utf8_to_wide(path), std::ios::binary);
	if (!f) return 0.0f;
	Chunk c;
	if (!parse_header(f, c)) return 0.0f;
	const int bytes = c.bits / 8;
	if (bytes <= 0 || c.channels == 0 || c.sample_rate == 0) return 0.0f;
	const std::size_t frames = c.data_size / (static_cast<std::size_t>(bytes) * c.channels);
	return static_cast<float>(frames) / static_cast<float>(c.sample_rate);
}

bool wav_info(const std::string& path, WavInfo& out) {
	out = WavInfo{};
	std::ifstream f(utf8_to_wide(path), std::ios::binary);
	if (!f) return false;
	Chunk c;
	if (!parse_header(f, c)) return false;
	const int bytes = c.bits / 8;
	if (bytes <= 0 || c.channels == 0 || c.sample_rate == 0) return false;
	const std::size_t frames = c.data_size / (static_cast<std::size_t>(bytes) * c.channels);
	out.sample_rate = static_cast<int>(c.sample_rate);
	out.channels = static_cast<int>(c.channels);
	out.bits = static_cast<int>(c.bits);
	out.seconds = static_cast<float>(frames) / static_cast<float>(c.sample_rate);
	return true;
}

Peaks compute_peaks(const std::vector<float>& mono, int buckets) {
	Peaks out;
	if (mono.empty() || buckets <= 0) return out;
	out.values.resize(static_cast<std::size_t>(buckets), 0.0f);
	const std::size_t per = std::max<std::size_t>(1, mono.size() / static_cast<std::size_t>(buckets));
	float peak = 0.0f;
	double sum = 0.0;
	for (int b = 0; b < buckets; ++b) {
		const std::size_t from = static_cast<std::size_t>(b) * per;
		const std::size_t to = std::min(mono.size(), from + per);
		float m = 0.0f;
		for (std::size_t i = from; i < to; ++i) {
			const float a = std::fabs(mono[i]);
			if (a > m) m = a;
			sum += static_cast<double>(a) * a;
		}
		out.values[static_cast<std::size_t>(b)] = m;
		peak = std::max(peak, m);
	}
	// 归一化：安静素材也能看到形状（留 6% 底）
	if (peak > 0.0001f) {
		for (auto& v : out.values) v = std::clamp(v / peak, 0.0f, 1.0f) * 0.94f + 0.06f;
	}
	out.threshold = static_cast<float>(std::sqrt(sum / static_cast<double>(mono.size())));
	return out;
}

bool start_playback(const std::string& path, float duration_hint) {
	if (!path_exists(path)) return false;
	stop_playback();
	// 优先 XAudio2 流式播放；系统组件不可用时回退 WinMM。
	if (g_player.start(path)) {
		g_play_start = GetTickCount64();
		g_play_duration = wav_duration(path);
		if (g_play_duration <= 0.0f) g_play_duration = duration_hint;
		return g_play_duration > 0.0f;
	}
	const std::wstring w = utf8_to_wide(path);
	if (!PlaySoundW(w.c_str(), nullptr, SND_FILENAME | SND_ASYNC | SND_NODEFAULT)) return false;
	g_play_start = GetTickCount64();
	g_play_duration = duration_hint > 0.0f ? duration_hint : wav_duration(path);
	return true;
}

void stop_playback() {
	g_player.stop();
	PlaySoundW(nullptr, nullptr, 0);
	g_play_duration = 0.0f;
}

bool playback_active() {
	if (g_play_duration <= 0.0f) return false;
	const double elapsed = static_cast<double>(GetTickCount64() - g_play_start) / 1000.0;
	if (elapsed >= static_cast<double>(g_play_duration)) {
		stop_playback();
		return false;
	}
	return true;
}

float playback_progress() {
	if (g_play_duration <= 0.0f) return 0.0f;
	const double elapsed = static_cast<double>(GetTickCount64() - g_play_start) / 1000.0;
	return std::clamp(static_cast<float>(elapsed / static_cast<double>(g_play_duration)), 0.0f, 1.0f);
}

} // namespace voc
