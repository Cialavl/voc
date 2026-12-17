export module voc.audio.devices;
import std;

// Windows 音频设备与双工流。
//
// 对齐官方 realtime_gui.py 的音频部分（sounddevice/PortAudio）：
//   update_devices()  → enumerate_audio_devices()：输入/输出设备列表 + hostapi + 默认设备；
//   set_devices()     → DuplexAudioStream::open(input, output, ...)：按设备打开采集+播放；
//   sd.Stream(...)    → 采集线程（每个块交给推理线程）+ 播放线程（从输出队列取块）；
//   sd.WasapiSettings(exclusive=True) → OpenOptions.exclusive（AUDCLNT_SHAREMODE_EXCLUSIVE）；
//   stream.latency[-1] → output_latency_ms()（IAudioClient::GetStreamLatency）。
//
// WASAPI 使用 Windows 接口，其他主机接口使用可选的原生 PortAudio DLL。
//
// 线程模型：
//   - 采集线程：轮询 IAudioCaptureClient，把设备包拼成 block_frames 的单声道块压入输入队列；
//   - 播放线程：轮询 IAudioRenderClient 的 padding，必要时从输出队列取块写设备；
//   - 推理线程（调用方）：read_block() → 处理 → write_block()。
//   队列满/空时丢块计数（dropped_blocks / underrun_blocks），不阻塞音频设备线程。
//
// 采样率：共享模式用 AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM（可用任意请求采样率，引擎按设备采样率
// 处理）；独占模式要求设备支持该格式（float32，先单声道再立体声回退），失败给出可读中文错误。

export namespace voc::audio {

struct HostApiInfo {
    std::string name;          // 设备类型名（官方 realtime_gui 的 hostapi 下拉）
    bool implemented = true;
    std::string note;          // 未实现时的说明（延后项）
};

/// 注册的 hostapi 列表。
std::vector<HostApiInfo> host_apis();

struct AudioDevice {
    std::string id;                 // IMMDevice::GetId（WASAPI endpoint id，UTF-8）
    std::string name;               // 友好名（UTF-8；PKEY_Device_FriendlyName）
    std::string host_api = "WASAPI";
    bool is_input = false;
    bool is_output = false;
    bool is_default = false;        // eConsole 默认设备
    int default_sample_rate = 0;    // 共享模式混音采样率（IAudioClient::GetMixFormat）
    int max_channels = 0;           // 混音声道数
};

// WASAPI 端点 ID 持久有效。PortAudio 的序号可能重排，必须同时校验名称。
inline std::string device_key(std::string_view api, const auto& device) {
    if (api == "WASAPI") return device.id;
    return std::format("{}|{}|{}", api, device.id, device.name);
}

// 兼容旧设置的设备名和直接指定的 ID。同名旧配置必须由用户重新选择。
template<class Device>
const Device* resolve_device(const std::vector<Device>& devices, std::string_view api, std::string_view key) {
    if (key.empty()) {
        const auto it = std::ranges::find(devices, true, &Device::is_default);
        return it != devices.end() ? &*it : devices.empty() ? nullptr : &devices.front();
    }
    const Device* named = nullptr;
    int matches = 0;
    for (const auto& item : devices) {
        if (item.id == key || device_key(api, item) == key) return &item;
        if (item.name == key) {
            named = &item;
            ++matches;
        }
    }
    return matches == 1 ? named : nullptr;
}

struct AudioDeviceList {
    std::vector<AudioDevice> inputs;
    std::vector<AudioDevice> outputs;
    std::string default_input_id;
    std::string default_output_id;
    std::string error;              // 枚举失败的可读原因（无设备时为空列表 + 说明）

    bool ok() const { return error.empty(); }
};

/// 枚举所选主机接口的输入和输出设备。失败时 error 给出可读原因。
AudioDeviceList enumerate_audio_devices(std::string_view host_api = "WASAPI");

struct DuplexOpenOptions {
    int sample_rate = 48000;    ///< 请求采样率（调用方先定：模型采样率或设备默认采样率）
    int block_frames = 12000;   ///< 每块帧数（= 引擎的 block_frame）
    bool exclusive = false;     ///< WASAPI 独占模式
};

struct DuplexStreamStats {
    std::uint64_t captured_blocks = 0;
    std::uint64_t rendered_blocks = 0;
    std::uint64_t dropped_blocks = 0;    ///< 队列满时丢弃新块，统计输入和输出之和
    std::uint64_t input_dropped = 0, output_dropped = 0;
    std::uint64_t callback_last_ns = 0, callback_max_ns = 0;
    std::uint64_t underrun_blocks = 0;   ///< 输出队列空：补静音
    int sample_rate = 0;
    int block_frames = 0;
    int buffer_frames = 0;
    int capture_channels = 0;
    int render_channels = 0;
    int capture_bytes = 4;   ///< 采集样本字节数（4 = float32 / 2 = 独占 PCM16 回退）
    int render_bytes = 4;    ///< 播放样本字节数
    bool exclusive = false;
    bool running = false;
    double input_latency_ms = 0.0;
    double output_latency_ms = 0.0;
    std::string error;                   ///< 设备线程异常（可读原因）
};

class DuplexAudioStream {
 public:
    static std::expected<std::unique_ptr<DuplexAudioStream>, std::string> open(
        const AudioDevice& input, const AudioDevice& output, const DuplexOpenOptions& options);

    ~DuplexAudioStream();
    DuplexAudioStream(const DuplexAudioStream&) = delete;
    DuplexAudioStream& operator=(const DuplexAudioStream&) = delete;

    void start();
    /// 停止并回收采集/播放线程（幂等；可重复调用）。
    void stop();

    bool running() const;
    int sample_rate() const;
    int block_frames() const;

    /// 推理线程：取一个采集块（单声道 float32），最多等 timeout_ms 毫秒。超时返回 false。
    bool read_block(float* out, int timeout_ms);
    /// 推理线程：写一个播放块（单声道 float32；内部复制到所有输出声道）。
    void write_block(const float* data);

    DuplexStreamStats stats() const;
    /// 最近一次设备线程错误（空 = 正常）。
    std::string error() const;

 private:
    DuplexAudioStream();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace voc::audio

export namespace voc::audio {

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
