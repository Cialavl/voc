#include "lib/audio/devices/portaudio_audio.h"

#include <windows.h>

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace voc::audio {
namespace {

using Stream = void;

// The PortAudio v19 C ABI lets the application use an installed native ASIO build.
struct DeviceInfo {
    int struct_version;
    const char* name;
    int host_api;
    int max_input_channels;
    int max_output_channels;
    double low_input_latency;
    double low_output_latency;
    double high_input_latency;
    double high_output_latency;
    double default_sample_rate;
};

struct HostApiInfoNative {
    int struct_version;
    int type;
    const char* name;
    int device_count;
    int default_input;
    int default_output;
};

struct StreamParameters {
    int device;
    int channel_count;
    unsigned long sample_format;
    double suggested_latency;
    void* host_info;
};

struct StreamInfo {
    int struct_version;
    double input_latency;
    double output_latency;
    double sample_rate;
};

struct CallbackTimes {
    double input_adc_time;
    double current_time;
    double output_dac_time;
};

using Callback = int (*)(const void*, void*, unsigned long, const CallbackTimes*, unsigned long, void*);
constexpr int kAsio = 3;
constexpr int kWdmKs = 11;
constexpr unsigned long kFloat32 = 1;
constexpr std::pair<std::string_view, int> kHosts[] = {
    {"MME", 2}, {"DirectSound", 1}, {"ASIO", kAsio}, {"WDM-KS", kWdmKs},
};

int host_type(std::string_view host) {
    for (const auto& [name, type] : kHosts) {
        if (name == host) return type;
    }
    return -1;
}

struct PortAudio {
    HMODULE module = nullptr;
    bool initialized = false;
    int (*initialize)() = nullptr;
    int (*terminate)() = nullptr;
    int (*host_for_type)(int) = nullptr;
    const HostApiInfoNative* (*host_info)(int) = nullptr;
    int (*device_from_host)(int, int) = nullptr;
    const DeviceInfo* (*device_info)(int) = nullptr;
    const StreamInfo* (*stream_info)(Stream*) = nullptr;
    int (*open_stream)(Stream**, const StreamParameters*, const StreamParameters*, double,
                       unsigned long, unsigned long, Callback, void*) = nullptr;
    int (*close_stream)(Stream*) = nullptr;
    int (*start_stream)(Stream*) = nullptr;
    int (*abort_stream)(Stream*) = nullptr;
    const char* (*error_text)(int) = nullptr;
    std::string error;
    std::mutex mutex;
    unsigned active_streams = 0;

    template<class T>
    void load(T& symbol, const char* name) {
        symbol = reinterpret_cast<T>(GetProcAddress(module, name));
        if (!symbol) throw std::runtime_error(std::string("PortAudio 缺少 ") + name);
    }

    PortAudio() {
        std::wstring path(32768, L'\0');
        auto length = GetEnvironmentVariableW(L"VOC_ASIO_PORTAUDIO_DLL", path.data(),
                                               static_cast<DWORD>(path.size()));
        if (length > 0 && length < path.size()) {
            path.resize(length);
        } else {
            length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
            if (length == 0 || length >= path.size()) {
                error = "无法定位 PortAudio ASIO DLL";
                return;
            }
            path.resize(length);
            path = (std::filesystem::path(path).parent_path() / "libportaudio64bit-asio.dll").wstring();
        }
        module = LoadLibraryExW(path.c_str(), nullptr,
                                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!module) {
            error = "未找到可用的原生 PortAudio ASIO DLL";
            return;
        }
        try {
            load(initialize, "Pa_Initialize");
            load(terminate, "Pa_Terminate");
            load(host_for_type, "Pa_HostApiTypeIdToHostApiIndex");
            load(host_info, "Pa_GetHostApiInfo");
            load(device_from_host, "Pa_HostApiDeviceIndexToDeviceIndex");
            load(device_info, "Pa_GetDeviceInfo");
            load(stream_info, "Pa_GetStreamInfo");
            load(open_stream, "Pa_OpenStream");
            load(close_stream, "Pa_CloseStream");
            load(start_stream, "Pa_StartStream");
            load(abort_stream, "Pa_AbortStream");
            load(error_text, "Pa_GetErrorText");
            const auto result = initialize();
            initialized = result == 0;
            if (!initialized) error = error_text(result);
        } catch (const std::exception& failure) {
            error = failure.what();
        }
    }

    ~PortAudio() {
        if (initialized) terminate();
        if (module) FreeLibrary(module);
    }
};

PortAudio& portaudio() {
    static PortAudio api;
    return api;
}

int device_index(std::string_view id) {
    int index = -1;
    if (id.starts_with("asio:")) id.remove_prefix(5);
    else if (id.starts_with("portaudio:")) id.remove_prefix(10);
    else return -1;
    const auto result = std::from_chars(id.data(), id.data() + id.size(), index);
    return result.ec == std::errc{} && result.ptr == id.data() + id.size() ? index : -1;
}

}  // namespace

bool is_portaudio_host(std::string_view host) {
    return host_type(host) >= 0;
}

std::vector<HostApiInfo> portaudio_host_apis() {
    std::vector<HostApiInfo> result;
    auto& api = portaudio();
    const std::lock_guard lock(api.mutex);
    if (!api.initialized) return result;
    for (const auto& [name, type] : kHosts) {
        if (api.host_for_type(type) >= 0) {
            result.push_back({.name = std::string(name), .note = "原生 PortAudio"});
        }
    }
    return result;
}

std::string refresh_portaudio_devices() {
    auto& api = portaudio();
    const std::lock_guard lock(api.mutex);
    if (!api.initialized) return api.error;
    if (api.active_streams != 0) return "停止实时音频后可重载 PortAudio 设备";
    const auto stopped = api.terminate();
    if (stopped != 0) return api.error_text(stopped);
    const auto started = api.initialize();
    api.initialized = started == 0;
    api.error = api.initialized ? "" : api.error_text(started);
    return api.error;
}

AudioDeviceList enumerate_portaudio_devices(std::string_view host_name) {
    AudioDeviceList list;
    auto& api = portaudio();
    const std::lock_guard lock(api.mutex);
    if (!api.initialized) {
        list.error = api.error;
        return list;
    }
    const auto host_index = api.host_for_type(host_type(host_name));
    const auto* host = host_index >= 0 ? api.host_info(host_index) : nullptr;
    if (!host || host->device_count == 0) {
        list.error = "未找到 " + std::string(host_name) + " 设备";
        return list;
    }
    for (int offset = 0; offset < host->device_count; ++offset) {
        const auto index = api.device_from_host(host_index, offset);
        const auto* info = index >= 0 ? api.device_info(index) : nullptr;
        if (!info) continue;
        AudioDevice device;
        device.id = (host->type == kAsio ? "asio:" : "portaudio:") + std::to_string(index);
        device.name = info->name;
        device.host_api = host_name;
        device.is_input = info->max_input_channels > 0;
        device.is_output = info->max_output_channels > 0;
        device.default_sample_rate = static_cast<int>(info->default_sample_rate);
        if (device.is_input) {
            device.max_channels = info->max_input_channels;
            device.is_default = index == host->default_input;
            if (device.is_default) list.default_input_id = device.id;
            list.inputs.push_back(device);
        }
        if (device.is_output) {
            device.max_channels = info->max_output_channels;
            device.is_default = index == host->default_output;
            if (device.is_default) list.default_output_id = device.id;
            list.outputs.push_back(std::move(device));
        }
    }
    return list;
}

struct PortAudioStream::Impl {
    Stream* stream = nullptr;
    Callback callback = nullptr;
    void* data = nullptr;
    int inputs = 0;
    int outputs = 0;
    StreamInfo info{};
    bool started = false;

    static int process(const void* input, void* output, unsigned long frames, const CallbackTimes*,
                       unsigned long, void* user) noexcept {
        auto& self = *static_cast<Impl*>(user);
        try {
            self.callback(self.data, static_cast<const float*>(input), static_cast<float*>(output), frames);
            return 0;
        } catch (...) {
            return 2;
        }
    }
};

PortAudioStream::PortAudioStream() : impl_(std::make_unique<Impl>()) {}

PortAudioStream::~PortAudioStream() {
    stop();
    if (impl_->stream) {
        auto& api = portaudio();
        const std::lock_guard lock(api.mutex);
        api.close_stream(impl_->stream);
        --api.active_streams;
    }
}

std::expected<std::unique_ptr<PortAudioStream>, std::string> PortAudioStream::open(
    const AudioDevice& input, const AudioDevice& output, int rate, int block_frames,
    Callback callback, void* data) {
    auto stream = std::unique_ptr<PortAudioStream>(new PortAudioStream());
    auto& api = portaudio();
    const std::lock_guard lock(api.mutex);
    if (!api.initialized) return std::unexpected(api.error);
    const auto type = host_type(input.host_api);
    const auto input_index = device_index(input.id);
    const auto output_index = device_index(output.id);
    if (type < 0 || type != host_type(output.host_api) || input_index < 0 || output_index < 0) {
        return std::unexpected("采集和播放须选择同一音频接口下的有效设备");
    }
    if (type == kAsio && input_index != output_index) {
        return std::unexpected("ASIO 采集和播放须选择同一个驱动");
    }
    const auto host_index = api.host_for_type(type);
    const auto* capture_info = api.device_info(input_index);
    const auto* render_info = api.device_info(output_index);
    if (!capture_info || !render_info || capture_info->host_api != host_index ||
        render_info->host_api != host_index ||
        capture_info->max_input_channels <= 0 || render_info->max_output_channels <= 0) {
        return std::unexpected(input.host_api + " 设备缺少采集或播放通道");
    }
    auto& impl = *stream->impl_;
    impl.callback = callback;
    impl.data = data;
    impl.inputs = type == kWdmKs ? std::min(2, capture_info->max_input_channels) : 1;
    impl.outputs = std::min(2, render_info->max_output_channels);
    const StreamParameters capture{input_index, impl.inputs, kFloat32, capture_info->low_input_latency, nullptr};
    const StreamParameters render{output_index, impl.outputs, kFloat32, render_info->low_output_latency, nullptr};
    const auto open = [&](int sample_rate) {
        Stream* native = nullptr;
        const auto frames = type == kWdmKs ? static_cast<unsigned long>(block_frames) : 0UL;
        const auto result = api.open_stream(&native, &capture, &render, sample_rate, frames, 0,
                                            &Impl::process, &impl);
        if (result == 0) {
            impl.stream = native;
            ++api.active_streams;
        }
        return result;
    };
    auto result = open(rate);
    if (result != 0 && output.default_sample_rate > 0 && output.default_sample_rate != rate) {
        result = open(output.default_sample_rate);
    }
    if (result != 0) {
        return std::unexpected("打开 " + input.host_api + " 音频流失败：" + api.error_text(result));
    }
    if (const auto* statistics = api.stream_info(impl.stream)) impl.info = *statistics;
    if (impl.info.sample_rate <= 0) return std::unexpected(input.host_api + " 返回了无效采样率");
    return stream;
}

std::string PortAudioStream::start() {
    auto& impl = *impl_;
    auto& api = portaudio();
    if (impl.started) return {};
    const auto result = api.start_stream(impl.stream);
    impl.started = result == 0;
    return impl.started ? std::string{} : api.error_text(result);
}

void PortAudioStream::stop() {
    if (!impl_->started) return;
    portaudio().abort_stream(impl_->stream);
    impl_->started = false;
}

int PortAudioStream::sample_rate() const { return static_cast<int>(impl_->info.sample_rate); }
int PortAudioStream::input_channels() const { return impl_->inputs; }
int PortAudioStream::output_channels() const { return impl_->outputs; }
double PortAudioStream::input_latency_ms() const { return impl_->info.input_latency * 1000.0; }
double PortAudioStream::output_latency_ms() const { return impl_->info.output_latency * 1000.0; }

}  // namespace voc::audio
