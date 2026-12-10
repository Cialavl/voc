#include "lib/audio/buffer/audio_clip.h"
#include "lib/foundation/text/text.h"
#include "lib/tasks/tasks.h"
#include <windows.h>
#include <mmsystem.h>
#include <xaudio2.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <utility>

namespace voc {
namespace {
// 所有模块共用的试听播放器：XAudio2 流式缓冲，避免 WinMM PlaySound 的断续/延迟。
// XAudio2_8.dll 通过 LoadLibrary 动态查找，不新增链接依赖；失败时回退 PlaySound。
struct XAudioPlayer {
    ~XAudioPlayer() { stop(); }

    bool start(const std::string &path, std::stop_token stop_token) {
        stop();
        AudioClip clip;
        if (!clip.load(path) || stop_token.stop_requested() || clip.samples.empty() || clip.sample_rate <= 0)
            return false;

        HRESULT com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        com_initialized_ = SUCCEEDED(com);
        if (!com_initialized_ && com != RPC_E_CHANGED_MODE)
            return false;

        lib_ = LoadLibraryW(L"XAudio2_8.dll");
        if (lib_ == nullptr) {
            release_com();
            return false;
        }
        using CreateFn = HRESULT(WINAPI *)(IXAudio2 **, UINT32, XAUDIO2_PROCESSOR);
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
        if (FAILED(engine_->CreateSourceVoice(&source_, &format, 0, XAUDIO2_DEFAULT_FREQ_RATIO, nullptr,
                                              nullptr, nullptr))) {
            stop();
            return false;
        }
        pcm_.resize(clip.samples.size());
        for (std::size_t i = 0; i < clip.samples.size(); ++i) {
            if (i % 4096 == 0 && stop_token.stop_requested())
                return false;
            const float v = std::clamp(clip.samples[i], -1.0f, 1.0f);
            pcm_[i] = static_cast<std::int16_t>(std::lround(v * 32767.0f));
        }
        buffer_ = {};
        buffer_.AudioBytes = static_cast<UINT32>(pcm_.size() * sizeof(std::int16_t));
        buffer_.pAudioData = reinterpret_cast<const BYTE *>(pcm_.data());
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
    IXAudio2 *engine_ = nullptr;
    IXAudio2MasteringVoice *master_ = nullptr;
    IXAudio2SourceVoice *source_ = nullptr;
    std::vector<std::int16_t> pcm_;
    XAUDIO2_BUFFER buffer_{};
    bool com_initialized_ = false;
};

struct Playback {
    using Clock = std::chrono::steady_clock;
    std::mutex mutex;
    unsigned long long generation = 0;
    bool active = false;
    Clock::time_point start{};
    float seconds = 0.f;
    std::string error;
    tasks::Lane lane;

    void play(const std::string &path, float hint, std::stop_token token, unsigned long long request) {
        if (token.stop_requested())
            return;
        XAudioPlayer player;
        const auto duration = hint > 0.f ? hint : wav_duration(path);
        bool fallback = false;
        if (!player.start(path, token) && !token.stop_requested()) {
            fallback =
                PlaySoundW(utf8_to_wide(path).c_str(), nullptr, SND_FILENAME | SND_ASYNC | SND_NODEFAULT);
            if (!fallback)
                throw std::runtime_error("无法打开音频或播放设备");
        }
        if (!token.stop_requested()) {
            {
                std::lock_guard lock(mutex);
                if (generation == request) {
                    start = Clock::now();
                    seconds = duration;
                }
            }
            std::condition_variable_any finished;
            std::mutex timer;
            std::unique_lock lock(timer);
            finished.wait_for(lock, token, std::chrono::duration<float>(duration), [] { return false; });
        }
        if (fallback)
            PlaySoundW(nullptr, nullptr, 0);
    }
};
Playback &playback() {
    static Playback instance;
    return instance;
}
} // namespace

bool start_playback(const std::string &path, float duration_hint) {
    if (path.empty())
        return false;
    auto &state = playback();
    std::lock_guard lock(state.mutex);
    const auto request = ++state.generation;
    state.active = true;
    state.seconds = 0.f;
    state.error.clear();
    state.lane.submit([&state, path, duration_hint, request](std::stop_token token) {
        std::string message;
        try {
            state.play(path, duration_hint, token, request);
        } catch (const std::exception &e) {
            message = std::string("试听失败：") + e.what();
        }
        std::lock_guard publish(state.mutex);
        if (state.generation == request) {
            state.active = false;
            state.error = std::move(message);
        }
    });
    return true;
}

void stop_playback() {
    auto &state = playback();
    std::lock_guard lock(state.mutex);
    ++state.generation;
    state.active = false;
    state.seconds = 0.f;
    state.error.clear();
    state.lane.cancel();
}

bool playback_active() {
    auto &state = playback();
    std::lock_guard lock(state.mutex);
    return state.active;
}

float playback_progress() {
    auto &state = playback();
    std::lock_guard lock(state.mutex);
    if (!state.active || state.seconds <= 0.f)
        return 0.f;
    const auto elapsed = std::chrono::duration<float>(Playback::Clock::now() - state.start);
    return std::clamp(elapsed.count() / state.seconds, 0.f, 1.f);
}

std::string take_playback_error() {
    auto &state = playback();
    std::lock_guard lock(state.mutex);
    return std::exchange(state.error, {});
}

} // namespace voc
