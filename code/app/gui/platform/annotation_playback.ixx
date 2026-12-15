module;
#include <windows.h>
#include <mmsystem.h>

export module voc.gui.annotation_playback;
import std;
import gsv.core;
import voc.gui.pages.gsv.gsv_i18n;

export namespace voc::ui::annotation {

// WinMM 只负责独立的试听设备。窗口和输入事件全部由 MKUI 管理。
class Playback {
public:
    Playback() = default;
    Playback(const Playback&) = delete;
    Playback& operator=(const Playback&) = delete;
    bool active() const { return device_ != nullptr; }
    ~Playback() { stop(); }

    void start(const gsv::core::DecodedAudio& audio, std::size_t first) {
        stop();
        if (first >= audio.samples.size()) first = 0;
        const auto count = audio.samples.size() - first;
        if (count > (std::numeric_limits<DWORD>::max)() / sizeof(short)) {
            throw std::runtime_error(gsv::i18n::gsv_caption("试听片段过长"));
        }
        pcm_.resize(count);
        for (std::size_t i = 0; i < pcm_.size(); ++i) {
            const auto sample = audio.samples[first + i];
            pcm_[i] = std::isfinite(sample) ? static_cast<short>(std::clamp(sample * 32768.0f, -32768.0f, 32767.0f)) : 0;
        }
        WAVEFORMATEX format{};
        format.wFormatTag = WAVE_FORMAT_PCM;
        format.nChannels = 1;
        format.nSamplesPerSec = audio.sample_rate;
        format.nAvgBytesPerSec = audio.sample_rate * sizeof(short);
        format.nBlockAlign = sizeof(short);
        format.wBitsPerSample = 16;
        if (waveOutOpen(&device_, WAVE_MAPPER, &format, 0, 0, CALLBACK_NULL) != MMSYSERR_NOERROR) {
            throw std::runtime_error(gsv::i18n::gsv_caption("无法打开音频输出设备"));
        }
        header_ = {};
        header_.lpData = reinterpret_cast<LPSTR>(pcm_.data());
        header_.dwBufferLength = static_cast<DWORD>(pcm_.size() * sizeof(short));
        if (waveOutPrepareHeader(device_, &header_, sizeof(header_)) != MMSYSERR_NOERROR ||
            waveOutWrite(device_, &header_, sizeof(header_)) != MMSYSERR_NOERROR) {
            stop();
            throw std::runtime_error(gsv::i18n::gsv_caption("无法开始播放"));
        }
        first_ = first;
    }

    void stop() noexcept {
        if (device_) {
            waveOutReset(device_);
            if (header_.dwFlags & WHDR_PREPARED) waveOutUnprepareHeader(device_, &header_, sizeof(header_));
            waveOutClose(device_);
            device_ = nullptr;
        }
    }

    std::optional<std::size_t> position() {
        if (!device_) return std::nullopt;
        if (header_.dwFlags & WHDR_DONE) {
            const auto end = first_ + pcm_.size();
            stop();
            return end;
        }
        MMTIME where{};
        where.wType = TIME_SAMPLES;
        if (waveOutGetPosition(device_, &where, sizeof(where)) != MMSYSERR_NOERROR) return std::nullopt;
        if (where.wType == TIME_SAMPLES) return first_ + where.u.sample;
        if (where.wType == TIME_BYTES) return first_ + where.u.cb / sizeof(short);
        return std::nullopt;
    }

private:
    HWAVEOUT device_{};
    WAVEHDR header_{};
    std::vector<short> pcm_;
    std::size_t first_ = 0;
};

} // namespace voc::ui::annotation
