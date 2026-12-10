#pragma once

#include "lib/audio/devices/wasapi_audio.h"

namespace voc::audio {

bool is_portaudio_host(std::string_view host);
std::vector<HostApiInfo> portaudio_host_apis();
std::string refresh_portaudio_devices();
AudioDeviceList enumerate_portaudio_devices(std::string_view host);

class PortAudioStream {
public:
    using Callback = void (*)(void*, const float*, float*, unsigned long);

    static std::expected<std::unique_ptr<PortAudioStream>, std::string> open(
        const AudioDevice& input, const AudioDevice& output, int rate, int block_frames,
        Callback callback, void* data);

    ~PortAudioStream();
    std::string start();
    void stop();

    int sample_rate() const;
    int input_channels() const;
    int output_channels() const;
    double input_latency_ms() const;
    double output_latency_ms() const;

private:
    PortAudioStream();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace voc::audio
