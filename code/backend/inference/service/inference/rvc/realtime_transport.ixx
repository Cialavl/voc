export module voc.inference.service.rvc.realtime_transport;
import std;
import voc.inference.service.rvc;
import voc.rvc.backend;

// RVC 实时宿主传输/配置适配器（项目自有类型）。
//
// RealtimeSession 核心只负责“加载模型 → 构建引擎 → 读块/推理/写块 → 统计”；
// 设备枚举/选择、采样率与块大小推导、WASAPI/PortAudio 双工流生命周期与错误映射
// 全部在本适配器内完成。接口不暴露 voc.audio.devices 或任何第三方服务类型。

export extern "C++" {

namespace voc::audio {

/// 纯配置映射：RealtimeHostConfig → Torch 后端配置（不读取进程全局状态）。
rvc_backend::RealtimeBackendConfig to_realtime_backend_config(const RealtimeHostConfig& config);

/// 统计/日志展示名（f0 方法 1=pm/2=fcpe/其他=rmvpe；模式 1=输入监听/其他=输出变声）。
std::string_view realtime_f0_name(int method);
std::string_view realtime_mode_name(int mode);

/// 设备枚举的项目封装（实现内部使用 voc.audio.devices / WASAPI / PortAudio）。
std::vector<std::string> transport_host_api_names();
RealtimeDeviceList transport_enumerate_devices(std::string_view host_api);

struct RealtimeTransportConfig {
	std::string host_api = "WASAPI";
	std::string input_device;
	std::string output_device;
	bool exclusive = false;
	bool use_model_sample_rate = true;
	double block_ms = 250.0;
};

/// 纯配置映射：RealtimeHostConfig → 传输适配器配置（只取设备/流相关字段）。
RealtimeTransportConfig to_realtime_transport_config(const RealtimeHostConfig& config);

struct RealtimeTransportDevices {
	std::string input_name;
	std::string output_name;
};

struct RealtimeTransportOpenInfo {
	int sample_rate = 0;
	int block_frames = 0;
	int buffer_frames = 0;
	int capture_bytes = 4;
	int render_bytes = 4;
	double output_latency_ms = 0.0;
	bool exclusive = false;
};

struct RealtimeTransportStats {
	std::uint64_t captured_blocks = 0;
	std::uint64_t rendered_blocks = 0;
	std::uint64_t dropped_blocks = 0;
	std::uint64_t input_dropped = 0, output_dropped = 0;
	std::uint64_t callback_last_ns = 0, callback_max_ns = 0;
	std::uint64_t underrun_blocks = 0;
	int capture_bytes = 4;
	int render_bytes = 4;
	bool exclusive = false;
	bool running = false;
	double output_latency_ms = 0.0;
	std::string error;
};

/// 双工音频传输适配器：选择设备 → 打开流（含共享模式采样率回退重建）→ 启停/读写/统计。
class RealtimeTransport {
 public:
	RealtimeTransport();
	~RealtimeTransport();
	RealtimeTransport(const RealtimeTransport&) = delete;
	RealtimeTransport& operator=(const RealtimeTransport&) = delete;

	/// 枚举并按名字/id/默认值选择输入、输出设备；错误含原枚举诊断。
	std::expected<RealtimeTransportDevices, std::string> select_devices(const RealtimeTransportConfig& config);
	/// 依据模型采样率与配置打开双工流；共享模式实际采样率不同时按实际采样率重建块大小与流。
	std::expected<RealtimeTransportOpenInfo, std::string> open(const RealtimeTransportConfig& config,
															int model_sample_rate);
	/// 启动音频线程；失败返回可读原因（"音频流启动失败" 或设备线程错误）。
	std::expected<void, std::string> start();
	/// 取一个采集块（最多等待 timeout_ms 毫秒）；超时/流停止返回 false。
	bool read_block(float* out, int timeout_ms);
	/// 写入一个播放块（内部复制到所有输出声道）。
	void write_block(const float* data);
	RealtimeTransportStats stats() const;
	/// 停止并回收音频线程（幂等）。
	void stop();

 private:
	struct Impl;
	std::unique_ptr<Impl> impl_;
};

} // namespace voc::audio

}
