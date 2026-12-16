module;
#include <windows.h>

#include <audioclient.h>
#include <ksmedia.h>
#include <mmdeviceapi.h>
#include <mmreg.h>
#include <propidl.h>
#include <propkeydef.h>
#include <functiondiscoverykeys_devpkey.h>

#include <cmath>
#include <cstdio>
#include <cstring>

// WASAPI 设备枚举 + 双工流实现（官方 realtime_gui.py 的 sounddevice 部分）。
// 说明见头文件。所有失败都以中文可读错误返回（HRESULT 十六进制 + 系统消息 + 处理建议）。
module voc.audio.devices;
import std;

import voc.foundation.text;

namespace voc::audio {
namespace {

constexpr std::size_t kQueueBlocks = 3;          // 输入/输出队列容量（块）
constexpr int kPollSleepMs = 1;                  // 音频线程空闲轮询间隔
constexpr REFERENCE_TIME kMinSharedBuffer = 100000;  // 共享模式最小缓冲 10ms（100ns）

// ============================================================================
// COM 生命周期（每个调用线程各自初始化；MTA 足以使用 WASAPI 接口）
// ============================================================================

class ComInit {
 public:
    ComInit() {
        const HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (SUCCEEDED(hr)) {
            owns_ = true;
            initialized_ = true;
        } else if (hr == RPC_E_CHANGED_MODE) {
            // 该线程已被初始化成别的套间模型：接口仍可用，但不负责反初始化。
            initialized_ = true;
        }
    }
    ~ComInit() {
        if (owns_) CoUninitialize();
    }
    ComInit(const ComInit&) = delete;
    ComInit& operator=(const ComInit&) = delete;

    bool ok() const { return initialized_; }

 private:
    bool owns_ = false;
    bool initialized_ = false;
};

template <class T>
void release_com(T*& pointer) {
    if (pointer != nullptr) {
        pointer->Release();
        pointer = nullptr;
    }
}

std::string hresult_detail(HRESULT hr) {
    wchar_t* buffer = nullptr;
    const DWORD chars = FormatMessageW(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, static_cast<DWORD>(hr), MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        reinterpret_cast<wchar_t*>(&buffer), 0, nullptr);
    std::string detail;
    if (chars > 0 && buffer != nullptr) {
        std::wstring text(buffer, chars);
        while (!text.empty() && (text.back() == L'\n' || text.back() == L'\r' || text.back() == L' ')) {
            text.pop_back();
        }
        detail = wide_to_utf8(text);
    }
    if (buffer != nullptr) LocalFree(buffer);
    return detail;
}

std::string hresult_text(HRESULT hr) {
    char hex[32];
    std::snprintf(hex, sizeof(hex), "0x%08lX", static_cast<unsigned long>(hr));
    const std::string detail = hresult_detail(hr);
    return detail.empty() ? std::string(hex) : std::string(hex) + "（" + detail + "）";
}

/// 常见 WASAPI/Windows 错误的处理建议（对齐用户可操作项）。
std::string hresult_hint(HRESULT hr) {
    switch (static_cast<unsigned long>(hr)) {
    case 0x80070005UL:  // E_ACCESSDENIED
        return "系统拒绝访问音频设备：请到「设置 → 隐私 → 麦克风」允许桌面应用访问，"
               "并确认设备未被其它程序独占。";
    case 0x8889000AUL:  // AUDCLNT_E_DEVICE_IN_USE
        return "设备已被其它程序以独占方式占用：请关闭占用程序，或改用「WASAPI 共享」模式。";
    case 0x88890008UL:  // AUDCLNT_E_UNSUPPORTED_FORMAT
        return "设备不支持该采样率/声道格式：可改用「设备采样率」，或去掉「WASAPI 独占」。";
    case 0x88890010UL:  // AUDCLNT_E_EXCLUSIVE_MODE_NOT_ALLOWED
        return "系统禁止独占模式：请到「声音设置 → 设备属性 → 高级」勾选"
               "「允许应用程序独占控制该设备」。";
    case 0x88890004UL:  // AUDCLNT_E_DEVICE_INVALIDATED
        return "音频设备已失效或被拔出：请点击「重载设备列表」后重新选择设备。";
    case 0x80070490UL:  // ERROR_NOT_FOUND
    case 0x80070002UL:  // ERROR_FILE_NOT_FOUND
        return "找不到音频设备：请确认设备已连接并启用。";
    default:
        return {};
    }
}

std::string error_text(const char* action, HRESULT hr) {
    std::string text = std::string(action) + "失败：" + hresult_text(hr);
    const std::string hint = hresult_hint(hr);
    if (!hint.empty()) text += "；" + hint;
    return text;
}

// ============================================================================
// 设备枚举
// ============================================================================

/// IMMDevice → AudioDevice 的公共字段（id/名字/默认/采样率）。
bool fill_device(IMMDeviceEnumerator* enumerator, IMMDevice* device, bool is_input,
                 const std::string& default_id, AudioDevice& out) {
    LPWSTR device_id = nullptr;
    if (FAILED(device->GetId(&device_id)) || device_id == nullptr) return false;
    out.id = wide_to_utf8(std::wstring_view(device_id));
    CoTaskMemFree(device_id);
    out.name = "(未命名音频设备)";
    IPropertyStore* properties = nullptr;
    if (SUCCEEDED(device->OpenPropertyStore(STGM_READ, &properties)) && properties != nullptr) {
        PROPVARIANT value;
        PropVariantInit(&value);
        if (SUCCEEDED(properties->GetValue(PKEY_Device_FriendlyName, &value)) &&
            value.vt == VT_LPWSTR && value.pwszVal != nullptr) {
            out.name = wide_to_utf8(std::wstring_view(value.pwszVal));
        }
        PropVariantClear(&value);
        release_com(properties);
    }
    // 混音格式：共享模式的默认采样率 / 声道数（失败时保留 0，仅显示为「未知」）。
    IAudioClient* client = nullptr;
    if (SUCCEEDED(device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr,
                                   reinterpret_cast<void**>(&client))) &&
        client != nullptr) {
        WAVEFORMATEX* mix = nullptr;
        if (SUCCEEDED(client->GetMixFormat(&mix)) && mix != nullptr) {
            out.default_sample_rate = static_cast<int>(mix->nSamplesPerSec);
            out.max_channels = static_cast<int>(mix->nChannels);
            CoTaskMemFree(mix);
        }
        release_com(client);
    }
    out.host_api = "WASAPI";
    out.is_default = !default_id.empty() && out.id == default_id;
    if (is_input) {
        out.is_input = true;
    } else {
        out.is_output = true;
    }
    (void)enumerator;
    return true;
}

std::string endpoint_id(IMMDevice* device) {
    if (device == nullptr) return {};
    LPWSTR device_id = nullptr;
    std::string result;
    if (SUCCEEDED(device->GetId(&device_id)) && device_id != nullptr) {
        result = wide_to_utf8(std::wstring_view(device_id));
    }
    if (device_id != nullptr) CoTaskMemFree(device_id);
    return result;
}

/// 枚举一个方向（eCapture / eRender）的活动设备。
std::string enumerate_endpoint(IMMDeviceEnumerator* enumerator, EDataFlow flow,
                               const std::string& default_id, std::vector<AudioDevice>& out) {
    IMMDeviceCollection* collection = nullptr;
    HRESULT hr = enumerator->EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE, &collection);
    if (FAILED(hr)) {
        return error_text(flow == eCapture ? "枚举输入设备" : "枚举输出设备", hr);
    }
    UINT count = 0;
    hr = collection->GetCount(&count);
    if (FAILED(hr)) {
        release_com(collection);
        return error_text("统计音频设备数量", hr);
    }
    for (UINT index = 0; index < count; ++index) {
        IMMDevice* device = nullptr;
        if (FAILED(collection->Item(index, &device)) || device == nullptr) continue;
        AudioDevice entry;
        if (fill_device(enumerator, device, flow == eCapture, default_id, entry)) {
            out.push_back(std::move(entry));
        }
        release_com(device);
    }
    release_com(collection);
    return {};
}

// ============================================================================
// WAVEFORMAT 构造 / 比较
// ============================================================================

/// mono/stereo WAVEFORMATEXTENSIBLE：bits=32 → IEEE float，bits=16 → PCM。
WAVEFORMATEXTENSIBLE make_wave_format(int sample_rate, int channels, int bits) {
    WAVEFORMATEXTENSIBLE format{};
    format.Format.wFormatTag = WAVE_FORMAT_EXTENSIBLE;
    format.Format.nChannels = static_cast<WORD>(channels);
    format.Format.nSamplesPerSec = static_cast<DWORD>(sample_rate);
    format.Format.wBitsPerSample = static_cast<WORD>(bits);
    const int bytes = bits / 8;
    format.Format.nBlockAlign = static_cast<WORD>(channels * bytes);
    format.Format.nAvgBytesPerSec = static_cast<DWORD>(sample_rate * channels * bytes);
    format.Format.cbSize = static_cast<WORD>(sizeof(WAVEFORMATEXTENSIBLE) - sizeof(WAVEFORMATEX));
    format.Samples.wValidBitsPerSample = static_cast<WORD>(bits);
    format.dwChannelMask = channels == 1 ? SPEAKER_FRONT_CENTER
                                         : (SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT);
    format.SubFormat = bits == 32 ? KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
                                  : KSDATAFORMAT_SUBTYPE_PCM;
    return format;
}

/// 设备返回的格式是否可直接用：采样率一致且为 float32 或 16-bit PCM。
bool is_compatible_format(const WAVEFORMATEX* format, int sample_rate, int* out_bits) {
    if (format == nullptr) return false;
    if (format->nSamplesPerSec != static_cast<DWORD>(sample_rate)) return false;
    if (format->wFormatTag == WAVE_FORMAT_IEEE_FLOAT) {
        if (format->wBitsPerSample != 32) return false;
        if (out_bits != nullptr) *out_bits = 32;
        return true;
    }
    if (format->wFormatTag == WAVE_FORMAT_PCM) {
        if (format->wBitsPerSample != 16) return false;
        if (out_bits != nullptr) *out_bits = 16;
        return true;
    }
    if (format->wFormatTag == WAVE_FORMAT_EXTENSIBLE &&
        format->cbSize >= static_cast<WORD>(sizeof(WAVEFORMATEXTENSIBLE) - sizeof(WAVEFORMATEX))) {
        const auto* ext = reinterpret_cast<const WAVEFORMATEXTENSIBLE*>(format);
        if (IsEqualGUID(ext->SubFormat, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT) != FALSE) {
            if (ext->Format.wBitsPerSample != 32) return false;
            if (out_bits != nullptr) *out_bits = 32;
            return true;
        }
        if (IsEqualGUID(ext->SubFormat, KSDATAFORMAT_SUBTYPE_PCM) != FALSE) {
            if (ext->Format.wBitsPerSample != 16) return false;
            if (out_bits != nullptr) *out_bits = 16;
            return true;
        }
    }
    return false;
}

std::string describe_format(const WAVEFORMATEX* format) {
    if (format == nullptr) return "(未知)";
    char buffer[128];
    std::snprintf(buffer, sizeof(buffer), "%u Hz / %u 声道 / %u bit",
                  static_cast<unsigned>(format->nSamplesPerSec),
                  static_cast<unsigned>(format->nChannels),
                  static_cast<unsigned>(format->wBitsPerSample));
    return buffer;
}

int channels_of(const WAVEFORMATEX* format) {
    return format == nullptr ? 1 : static_cast<int>(format->nChannels);
}

}  // namespace

// ============================================================================
// hostapi / 设备枚举
// ============================================================================

std::vector<HostApiInfo> host_apis() {
    auto apis = portaudio_host_apis();
    apis.insert(apis.begin(), {.name = "WASAPI", .note = "共享 / 独占"});
    return apis;
}

AudioDeviceList enumerate_audio_devices(std::string_view host_api) {
    if (is_portaudio_host(host_api)) return enumerate_portaudio_devices(host_api);
    AudioDeviceList list;
    ComInit com;
    if (!com.ok()) {
        list.error = "COM 初始化失败：无法访问 Windows 音频接口";
        return list;
    }
    IMMDeviceEnumerator* enumerator = nullptr;
    HRESULT hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                  IID_PPV_ARGS(&enumerator));
    if (FAILED(hr) || enumerator == nullptr) {
        list.error = error_text("创建 WASAPI 设备枚举器", hr);
        return list;
    }

    // 默认设备（eConsole；没有时退回 eMultimedia，与系统「默认播放/录音设备」一致）。
    auto query_default = [&](EDataFlow flow) -> std::string {
        IMMDevice* device = nullptr;
        if (SUCCEEDED(enumerator->GetDefaultAudioEndpoint(flow, eConsole, &device)) &&
            device != nullptr) {
            std::string id = endpoint_id(device);
            release_com(device);
            return id;
        }
        if (SUCCEEDED(enumerator->GetDefaultAudioEndpoint(flow, eMultimedia, &device)) &&
            device != nullptr) {
            std::string id = endpoint_id(device);
            release_com(device);
            return id;
        }
        return {};
    };
    list.default_input_id = query_default(eCapture);
    list.default_output_id = query_default(eRender);

    std::string error = enumerate_endpoint(enumerator, eCapture, list.default_input_id, list.inputs);
    if (error.empty()) {
        error = enumerate_endpoint(enumerator, eRender, list.default_output_id, list.outputs);
    }
    release_com(enumerator);
    list.error = error;
    if (list.inputs.empty() && list.outputs.empty() && list.error.empty()) {
        list.error = "未找到活动的音频设备（请检查设备是否已启用/连接）";
    }
    return list;
}

// ============================================================================
// DuplexAudioStream::Impl
// ============================================================================

struct DuplexAudioStream::Impl {
    ComInit com;
    IMMDeviceEnumerator* enumerator = nullptr;
    IMMDevice* capture_device = nullptr;
    IMMDevice* render_device = nullptr;
    IAudioClient* capture_client = nullptr;
    IAudioClient* render_client = nullptr;
    IAudioCaptureClient* capture = nullptr;
    IAudioRenderClient* render = nullptr;
    std::unique_ptr<PortAudioStream> portaudio_stream;
    // PortAudio 回调的预分配缓冲（回调内不分配、不拷贝 vector）。
    std::vector<float> callback_input;
    std::vector<float> callback_output;
    int callback_input_used = 0;
    int callback_output_used = 0;

    int sample_rate = 0;
    int block_frames = 0;
    int buffer_frames = 0;
    int capture_channels = 0;
    int render_channels = 0;
    int capture_bytes = 4;   // 采集样本字节数：4 = float32 / 2 = PCM16（独占 16-bit 设备回退）
    int render_bytes = 4;    // 播放样本字节数：同上
    bool exclusive = false;
    double input_latency_ms = 0.0;
    double output_latency_ms = 0.0;

    std::atomic<bool> running{false};
    std::atomic<std::uint64_t> captured{0};
    std::atomic<std::uint64_t> rendered{0};
    std::atomic<std::uint64_t> input_dropped{0}, output_dropped{0};
    std::atomic<std::uint64_t> underruns{0};
    // R18：回调执行时间统计（内部观察用；回调内只做两次 steady_clock 读取 + 原子累加）。
    std::atomic<std::uint64_t> callback_last_ns{0};
    std::atomic<std::uint64_t> callback_max_ns{0};

    // R18：有界 SPSC 无锁环形缓冲替代 mutex+deque。槽位在 initialize()/start() 预分配，
    // 回调线程只做 memcpy 与原子读写，不做堆分配、不持锁；满时丢弃新块（dropped），
    // 空时补静音（underrun），保证音频线程不阻塞、不抖动。
    struct BlockRing {
        std::vector<std::vector<float>> slots;
        std::size_t capacity = 0;
        std::atomic<std::size_t> write{0};
        std::atomic<std::size_t> read{0};

        void reset(std::size_t capacity_, std::size_t frames) {
            capacity = capacity_;
            slots.assign(capacity, std::vector<float>(frames, 0.0F));
            write.store(0, std::memory_order_relaxed);
            read.store(0, std::memory_order_relaxed);
        }
        bool empty() const { return read.load(std::memory_order_acquire) == write.load(std::memory_order_acquire); }
        std::size_t size() const {
            const auto w = write.load(std::memory_order_acquire);
            const auto r = read.load(std::memory_order_acquire);
            return w - r;
        }
        bool push(const float* data, std::size_t count) {
            const auto w = write.load(std::memory_order_relaxed);
            const auto r = read.load(std::memory_order_acquire);
            if (w - r >= capacity) return false;   // 满：丢弃新块（不覆盖未读数据，避免撕裂）
            std::copy_n(data, count, slots[w % capacity].begin());
            write.store(w + 1, std::memory_order_release);
            return true;
        }
        bool pop(float* out, std::size_t count) {
            const auto r = read.load(std::memory_order_relaxed);
            const auto w = write.load(std::memory_order_acquire);
            if (r == w) return false;
            std::copy_n(slots[r % capacity].begin(), count, out);
            read.store(r + 1, std::memory_order_release);
            return true;
        }
        // 只能在线程已停止（无生产者/消费者）时调用。
        void clear() { read.store(write.load(std::memory_order_relaxed), std::memory_order_release); }
    };

    BlockRing input_ring;
    BlockRing output_ring;

    mutable std::mutex mutex;          // 只保护 thread_error，不参与音频数据路径
    // 一个已入队的输入块对应一个许可。停止也发出一个许可，防止通知落在检查与挂起之间。
    std::counting_semaphore<> input_ready{0};
    std::string thread_error;

    std::thread capture_thread;
    std::thread render_thread;

    ~Impl() {
        stop();
        release_com(capture);
        release_com(render);
        release_com(capture_client);
        release_com(render_client);
        release_com(capture_device);
        release_com(render_device);
        release_com(enumerator);
    }

    void set_error(std::string text) {
        {
            const std::scoped_lock lock(mutex);
            if (thread_error.empty()) thread_error = std::move(text);
        }
        if (running.exchange(false)) input_ready.release();
    }

    std::string initialize(const AudioDevice& input, const AudioDevice& output,
                           const DuplexOpenOptions& options);
    void start();
    void stop();

    bool read_block(float* out, int timeout_ms);
    void write_block(const float* data);

    void capture_loop();
    void render_loop();
    void portaudio_callback(const float* input, float* output, unsigned long frames);

    // R18：预分配槽位 + 无锁入队；满时丢弃新块并计数，绝不阻塞音频线程。
    void push_input(const float* data, std::size_t count) {
        if (input_ring.push(data, count)) input_ready.release();
        else input_dropped.fetch_add(1, std::memory_order_relaxed);
    }

    bool pop_output(float* data) {
        return output_ring.pop(data, static_cast<std::size_t>(block_frames));
    }
};

std::string DuplexAudioStream::Impl::initialize(const AudioDevice& input,
                                                const AudioDevice& output,
                                                const DuplexOpenOptions& options) {
    if (!com.ok()) return "COM 初始化失败：无法访问 Windows 音频接口";
    sample_rate = options.sample_rate;
    block_frames = options.block_frames;
    exclusive = options.exclusive;
    if (sample_rate <= 0 || block_frames <= 0) {
        return "音频流参数非法：采样率/块大小必须为正";
    }
    if (is_portaudio_host(input.host_api) || is_portaudio_host(output.host_api)) {
        auto opened = PortAudioStream::open(input, output, sample_rate, block_frames,
            [](void* self, const float* in, float* out, unsigned long frames) {
                static_cast<Impl*>(self)->portaudio_callback(in, out, frames);
            }, this);
        if (!opened) return opened.error();
        portaudio_stream = std::move(*opened);
        sample_rate = portaudio_stream->sample_rate();
        capture_channels = portaudio_stream->input_channels();
        render_channels = portaudio_stream->output_channels();
        input_latency_ms = portaudio_stream->input_latency_ms();
        output_latency_ms = portaudio_stream->output_latency_ms();
        buffer_frames = static_cast<int>(sample_rate * output_latency_ms / 1000.0);
        callback_input.resize(block_frames);
        callback_output.resize(block_frames);
        callback_output_used = block_frames;
        exclusive = false;
        return {};
    }

    HRESULT hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                  IID_PPV_ARGS(&enumerator));
    if (FAILED(hr) || enumerator == nullptr) {
        return error_text("创建 WASAPI 设备枚举器", hr);
    }

    auto open_device = [&](const AudioDevice& info, EDataFlow flow, IMMDevice*& target) -> std::string {
        if (!info.id.empty()) {
            hr = enumerator->GetDevice(utf8_to_wide(info.id).c_str(), &target);
            if (FAILED(hr) || target == nullptr) {
                return error_text("打开音频设备", hr) + "（" + info.name + "）";
            }
            return {};
        }
        hr = enumerator->GetDefaultAudioEndpoint(flow, eConsole, &target);
        if (FAILED(hr) || target == nullptr) {
            return error_text(flow == eCapture ? "打开默认录音设备" : "打开默认播放设备", hr);
        }
        return {};
    };
    std::string error = open_device(input, eCapture, capture_device);
    if (!error.empty()) return error;
    error = open_device(output, eRender, render_device);
    if (!error.empty()) return error;

    // ---- 采集/播放客户端的格式与缓冲 ----
    // 共享模式：AUTOCONVERTPCM 允许任意采样率/单声道（引擎自动混到设备混音格式）；
    // 独占模式：必须设备支持（先单声道、再立体声回退），失败给可读错误。
    const REFERENCE_TIME fallback_period = 100000;  // 10ms
    auto activate = [&](IMMDevice* device, IAudioClient*& client, const char* what) -> std::string {
        hr = device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr,
                              reinterpret_cast<void**>(&client));
        if (FAILED(hr) || client == nullptr) {
            return error_text(what, hr);
        }
        return {};
    };
    error = activate(capture_device, capture_client, "激活录音客户端");
    if (!error.empty()) return error;
    error = activate(render_device, render_client, "激活播放客户端");
    if (!error.empty()) return error;

    auto device_period = [](IAudioClient* client) -> REFERENCE_TIME {
        REFERENCE_TIME default_period = 0;
        REFERENCE_TIME min_period = 0;
        if (SUCCEEDED(client->GetDevicePeriod(&default_period, &min_period)) &&
            default_period > 0) {
            return default_period;
        }
        return fallback_period;
    };
    const REFERENCE_TIME capture_period = device_period(capture_client);
    const REFERENCE_TIME render_period = device_period(render_client);

    // 请求的块时长（100ns）+ 2 个设备周期作为缓冲（保持低延迟且不漏块）。
    auto buffer_duration = [&](REFERENCE_TIME period) -> REFERENCE_TIME {
        REFERENCE_TIME block_hns =
            static_cast<REFERENCE_TIME>((10000000LL * static_cast<long long>(block_frames)) /
                                        sample_rate);
        REFERENCE_TIME buffer = std::max<REFERENCE_TIME>(block_hns + 2 * period, kMinSharedBuffer);
        if (exclusive) {
            // 独占模式要求缓冲是周期整数倍，且不小于一个周期。
            buffer = ((buffer + period - 1) / period) * period;
        }
        return buffer;
    };

    auto initialize_client = [&](IAudioClient* client, bool input_side, int& out_channels,
                                 int& out_bytes, REFERENCE_TIME period) -> std::string {
        WAVEFORMATEXTENSIBLE format = make_wave_format(sample_rate, 1, 32);
        int bytes = 4;
        if (exclusive) {
            // 独占：设备格式必须精确匹配。候选顺序：float32 单/双声道 → PCM16 单/双声道
            //（很多板载声卡独占只支持 16-bit PCM，官方 PortAudio 同样会做格式协商）。
            bool negotiated = false;
            for (const int bits : {32, 16}) {
                for (int channels : {1, 2}) {
                    WAVEFORMATEXTENSIBLE candidate = make_wave_format(sample_rate, channels, bits);
                    WAVEFORMATEX* closest = nullptr;
                    hr = client->IsFormatSupported(AUDCLNT_SHAREMODE_EXCLUSIVE, &candidate.Format,
                                                   &closest);
                    if (hr == S_OK) {
                        format = candidate;
                        bytes = bits / 8;
                        negotiated = true;
                    } else if (hr == S_FALSE && closest != nullptr) {
                        // 最接近的格式：采样率一致且为 float32/16-bit PCM 时接受（声道数可能不同）。
                        int closest_bits = 0;
                        if (is_compatible_format(closest, sample_rate, &closest_bits)) {
                            std::memcpy(&format.Format, closest,
                                        closest->cbSize + sizeof(WAVEFORMATEX));
                            bytes = closest_bits / 8;
                            negotiated = true;
                        }
                    }
                    if (closest != nullptr) CoTaskMemFree(closest);
                    if (negotiated) break;
                }
                if (negotiated) break;
            }
            if (!negotiated) {
                return std::string(input_side ? "录音设备" : "播放设备") + "不支持 " +
                       std::to_string(sample_rate) + " Hz 独占格式（float32 / PCM16 均不支持；"
                       "可改用共享模式或「设备采样率」）";
            }
        }
        const REFERENCE_TIME buffer = buffer_duration(period);
        const DWORD flags = exclusive
                                ? 0
                                : (AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                                   AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY);
        hr = client->Initialize(exclusive ? AUDCLNT_SHAREMODE_EXCLUSIVE : AUDCLNT_SHAREMODE_SHARED,
                                flags, buffer, exclusive ? period : 0, &format.Format, nullptr);
        if (FAILED(hr)) {
            return error_text(input_side ? "初始化录音流" : "初始化播放流", hr);
        }
        out_channels = static_cast<int>(format.Format.nChannels);
        out_bytes = bytes;
        return {};
    };

    error = initialize_client(capture_client, /*input_side=*/true, capture_channels, capture_bytes,
                              capture_period);
    if (!error.empty()) return error;
    error = initialize_client(render_client, /*input_side=*/false, render_channels, render_bytes,
                              render_period);
    if (!error.empty()) return error;

    hr = capture_client->GetService(IID_PPV_ARGS(&capture));
    if (FAILED(hr) || capture == nullptr) return error_text("获取录音采集接口", hr);
    hr = render_client->GetService(IID_PPV_ARGS(&render));
    if (FAILED(hr) || render == nullptr) return error_text("获取播放渲染接口", hr);

    UINT32 render_buffer_frames = 0;
    hr = render_client->GetBufferSize(&render_buffer_frames);
    if (FAILED(hr)) return error_text("读取播放缓冲大小", hr);
    buffer_frames = static_cast<int>(render_buffer_frames);
    if (buffer_frames < block_frames) {
        return "播放缓冲不足（" + std::to_string(buffer_frames) + " < " + std::to_string(block_frames) +
               " 帧）：请增大块时长或改用共享模式";
    }

    REFERENCE_TIME latency = 0;
    if (SUCCEEDED(render_client->GetStreamLatency(&latency))) {
        output_latency_ms = static_cast<double>(latency) / 10000.0;
    }
    if (SUCCEEDED(capture_client->GetStreamLatency(&latency))) {
        input_latency_ms = static_cast<double>(latency) / 10000.0;
    }
    return {};
}

void DuplexAudioStream::Impl::capture_loop() {
    std::vector<float> pending;
    pending.reserve(static_cast<std::size_t>(block_frames) * 2);
    while (running.load(std::memory_order_acquire)) {
        UINT32 packet_frames = 0;
        HRESULT hr = capture->GetNextPacketSize(&packet_frames);
        if (FAILED(hr)) {
            set_error(error_text("采集音频", hr));
            break;
        }
        if (packet_frames == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(kPollSleepMs));
            continue;
        }
        BYTE* data = nullptr;
        UINT32 frames = 0;
        DWORD flags = 0;
        hr = capture->GetBuffer(&data, &frames, &flags, nullptr, nullptr);
        if (FAILED(hr)) {
            set_error(error_text("读取采集缓冲", hr));
            break;
        }
        if (frames > 0) {
            if ((flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 || data == nullptr) {
                pending.insert(pending.end(), static_cast<std::size_t>(frames), 0.0F);
            } else if (capture_bytes == 2) {
                // 独占 16-bit PCM 设备回退：int16 → float（±1.0 满幅）
                const auto* source = reinterpret_cast<const std::int16_t*>(data);
                for (UINT32 index = 0; index < frames; ++index) {
                    float sum = 0.0F;
                    for (int channel = 0; channel < capture_channels; ++channel) {
                        sum += static_cast<float>(
                                   source[static_cast<std::size_t>(index) * capture_channels + channel]) /
                               32768.0F;
                    }
                    pending.push_back(sum / static_cast<float>(capture_channels));
                }
            } else {
                const float* source = reinterpret_cast<const float*>(data);
                for (UINT32 index = 0; index < frames; ++index) {
                    float sum = 0.0F;
                    for (int channel = 0; channel < capture_channels; ++channel) {
                        sum += source[static_cast<std::size_t>(index) * capture_channels + channel];
                    }
                    pending.push_back(sum / static_cast<float>(capture_channels));
                }
            }
        }
        capture->ReleaseBuffer(frames);
        while (static_cast<int>(pending.size()) >= block_frames) {
            // 直接写入环形槽位：不分配临时 vector、不拷贝整块。
            push_input(pending.data(), static_cast<std::size_t>(block_frames));
            pending.erase(pending.begin(), pending.begin() + block_frames);
            captured.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

void DuplexAudioStream::Impl::render_loop() {
    std::vector<float> block(static_cast<std::size_t>(block_frames));
    while (running.load(std::memory_order_acquire)) {
        UINT32 padding = 0;
        HRESULT hr = render_client->GetCurrentPadding(&padding);
        if (FAILED(hr)) {
            set_error(error_text("读取播放缓冲位置", hr));
            break;
        }
        const UINT32 available = padding < static_cast<UINT32>(buffer_frames)
                                     ? static_cast<UINT32>(buffer_frames) - padding
                                     : 0;
        if (available < static_cast<UINT32>(block_frames)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(kPollSleepMs));
            continue;
        }
        BYTE* data = nullptr;
        hr = render->GetBuffer(static_cast<UINT32>(block_frames), &data);
        if (FAILED(hr)) {
            set_error(error_text("申请播放缓冲", hr));
            break;
        }
        const bool has_block = pop_output(block.data());
        if (!has_block) {
            // 输出队列空：补静音（推理跟不上），计入 underrun。
            underruns.fetch_add(1, std::memory_order_relaxed);
            const std::size_t samples =
                static_cast<std::size_t>(block_frames) * static_cast<std::size_t>(render_channels);
            std::memset(data, 0, samples * static_cast<std::size_t>(render_bytes));
        } else if (render_bytes == 2) {
            // 独占 16-bit PCM 设备回退：float → int16（饱和）
            auto* destination = reinterpret_cast<std::int16_t*>(data);
            for (int frame = 0; frame < block_frames; ++frame) {
                const float sample = std::clamp(block[static_cast<std::size_t>(frame)], -1.0F, 1.0F);
                const auto value = static_cast<std::int16_t>(std::lrint(sample * 32767.0F));
                for (int channel = 0; channel < render_channels; ++channel) {
                    destination[static_cast<std::size_t>(frame) * render_channels + channel] = value;
                }
            }
        } else {
            auto* destination = reinterpret_cast<float*>(data);
            for (int frame = 0; frame < block_frames; ++frame) {
                const float sample = block[static_cast<std::size_t>(frame)];
                for (int channel = 0; channel < render_channels; ++channel) {
                    destination[static_cast<std::size_t>(frame) * render_channels + channel] = sample;
                }
            }
        }
        render->ReleaseBuffer(static_cast<UINT32>(block_frames), 0);
        rendered.fetch_add(1, std::memory_order_relaxed);
    }
}

void DuplexAudioStream::Impl::start() {
    if (running.load()) return;
    thread_error.clear();
    // R18：环形缓冲与回调缓冲按当前块长一次性预分配；只在启动前、无线程访问时重建。
    while (input_ready.try_acquire()) {}
    input_ring.reset(kQueueBlocks, static_cast<std::size_t>(block_frames));
    output_ring.reset(kQueueBlocks, static_cast<std::size_t>(block_frames));
    callback_input.assign(static_cast<std::size_t>(block_frames), 0.0F);
    callback_output.assign(static_cast<std::size_t>(block_frames), 0.0F);
    if (portaudio_stream) {
        callback_input_used = 0;
        callback_output_used = block_frames;
        running.store(true, std::memory_order_release);
        auto error = portaudio_stream->start();
        if (!error.empty()) set_error("启动音频设备失败：" + error);
        return;
    }
    HRESULT hr = capture_client->Start();
    if (FAILED(hr)) {
        set_error(error_text("启动录音流", hr));
        return;
    }
    hr = render_client->Start();
    if (FAILED(hr)) {
        capture_client->Stop();
        set_error(error_text("启动播放流", hr));
        return;
    }
    running.store(true, std::memory_order_release);
    capture_thread = std::thread([this] { capture_loop(); });
    render_thread = std::thread([this] { render_loop(); });
}

void DuplexAudioStream::Impl::stop() {
    const bool was_running = running.exchange(false, std::memory_order_acq_rel);
    if (was_running) input_ready.release();
    if (portaudio_stream) portaudio_stream->stop();
    if (capture_client != nullptr) capture_client->Stop();
    if (render_client != nullptr) render_client->Stop();
    if (capture_thread.joinable() && capture_thread.get_id() != std::this_thread::get_id()) {
        capture_thread.join();
    }
    if (render_thread.joinable() && render_thread.get_id() != std::this_thread::get_id()) {
        render_thread.join();
    }
    // 线程已停止，此时清空环形缓冲不会与生产者/消费者竞争。
    input_ring.clear();
    output_ring.clear();
}

void DuplexAudioStream::Impl::portaudio_callback(const float* input, float* output, unsigned long frames) {
    if (!running.load(std::memory_order_acquire)) {
        if (output) std::fill_n(output, static_cast<std::size_t>(frames) * render_channels, 0.0F);
        return;
    }
    const auto callback_started = std::chrono::steady_clock::now();
    for (unsigned long frame = 0; frame < frames; ++frame) {
        float sample = 0.0F;
        if (input) {
            const auto* channels = input + frame * capture_channels;
            for (int channel = 0; channel < capture_channels; ++channel) sample += channels[channel];
            sample /= static_cast<float>(capture_channels);
        }
        callback_input[callback_input_used++] = sample;
        if (callback_input_used == block_frames) {
            push_input(callback_input.data(), static_cast<std::size_t>(block_frames));
            captured.fetch_add(1, std::memory_order_relaxed);
            callback_input_used = 0;
        }
        if (!output) continue;
        if (callback_output_used == block_frames) {
            if (pop_output(callback_output.data())) rendered.fetch_add(1, std::memory_order_relaxed);
            else {
                std::fill(callback_output.begin(), callback_output.end(), 0.0F);
                underruns.fetch_add(1, std::memory_order_relaxed);
            }
            callback_output_used = 0;
        }
        std::fill_n(output + static_cast<std::size_t>(frame) * render_channels,
                    render_channels, callback_output[callback_output_used++]);
    }
    // R18：回调执行时间统计（max 用 CAS 无锁更新），用于观察是否出现抖动。
    const auto spent = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - callback_started)
            .count());
    callback_last_ns.store(spent, std::memory_order_relaxed);
    auto previous = callback_max_ns.load(std::memory_order_relaxed);
    while (spent > previous &&
           !callback_max_ns.compare_exchange_weak(previous, spent, std::memory_order_relaxed)) {
    }
}

bool DuplexAudioStream::Impl::read_block(float* out, int timeout_ms) {
    if (!running.load() || !input_ready.try_acquire_for(std::chrono::milliseconds(std::max(1, timeout_ms))))
        return false;
    if (!running.load()) return false;
    return input_ring.pop(out, static_cast<std::size_t>(block_frames));
}

void DuplexAudioStream::Impl::write_block(const float* data) {
    if (!running.load() || data == nullptr) return;
    // 输出队列满：丢弃新块并计数（不阻塞推理线程，也不覆盖尚未播放的音频）。
    if (!output_ring.push(data, static_cast<std::size_t>(block_frames)))
        output_dropped.fetch_add(1, std::memory_order_relaxed);
}

// ============================================================================
// DuplexAudioStream 转发
// ============================================================================

DuplexAudioStream::DuplexAudioStream() : impl_(std::make_unique<Impl>()) {}

DuplexAudioStream::~DuplexAudioStream() = default;

std::expected<std::unique_ptr<DuplexAudioStream>, std::string> DuplexAudioStream::open(
    const AudioDevice& input, const AudioDevice& output, const DuplexOpenOptions& options) {
    auto stream = std::unique_ptr<DuplexAudioStream>(new DuplexAudioStream());
    std::string error = stream->impl_->initialize(input, output, options);
    if (!error.empty()) {
        return std::unexpected(std::move(error));
    }
    return stream;
}

void DuplexAudioStream::start() { impl_->start(); }
void DuplexAudioStream::stop() { impl_->stop(); }
bool DuplexAudioStream::running() const { return impl_->running.load(); }
int DuplexAudioStream::sample_rate() const { return impl_->sample_rate; }
int DuplexAudioStream::block_frames() const { return impl_->block_frames; }

bool DuplexAudioStream::read_block(float* out, int timeout_ms) {
    return impl_->read_block(out, timeout_ms);
}

void DuplexAudioStream::write_block(const float* data) { impl_->write_block(data); }

DuplexStreamStats DuplexAudioStream::stats() const {
    DuplexStreamStats result;
    result.captured_blocks = impl_->captured.load();
    result.rendered_blocks = impl_->rendered.load();
    result.input_dropped = impl_->input_dropped.load();
    result.output_dropped = impl_->output_dropped.load();
    result.dropped_blocks = result.input_dropped + result.output_dropped;
    result.callback_last_ns = impl_->callback_last_ns.load();
    result.callback_max_ns = impl_->callback_max_ns.load();
    result.underrun_blocks = impl_->underruns.load();
    result.sample_rate = impl_->sample_rate;
    result.block_frames = impl_->block_frames;
    result.buffer_frames = impl_->buffer_frames;
    result.capture_channels = impl_->capture_channels;
    result.render_channels = impl_->render_channels;
    result.capture_bytes = impl_->capture_bytes;
    result.render_bytes = impl_->render_bytes;
    result.exclusive = impl_->exclusive;
    result.running = impl_->running.load();
    result.input_latency_ms = impl_->input_latency_ms;
    result.output_latency_ms = impl_->output_latency_ms;
    {
        const std::scoped_lock lock(impl_->mutex);
        result.error = impl_->thread_error;
    }
    return result;
}

std::string DuplexAudioStream::error() const {
    const std::scoped_lock lock(impl_->mutex);
    return impl_->thread_error;
}

}  // namespace voc::audio
