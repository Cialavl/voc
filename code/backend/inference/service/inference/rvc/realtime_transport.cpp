module;
#include <cmath>

module voc.inference.service.rvc.realtime_transport;
import std;
import voc.audio.devices;
import voc.inference.service.rvc;
import voc.rvc.backend;

namespace voc::audio {
namespace {

/// Python round() 语义（half-to-even）；与实时管线几何推导保持一致。
std::int64_t python_round(double value) { return static_cast<std::int64_t>(std::nearbyint(value)); }

/// 官方 realtime_gui.py:585-618 的几何推导（zc = samplerate // 100）。
std::int64_t derive_block_frames(int sample_rate, double block_ms) {
	const std::int64_t zc = std::max<std::int64_t>(1, sample_rate / 100);
	return python_round(block_ms / 1000.0 * static_cast<double>(sample_rate) /
						static_cast<double>(zc)) *
		   zc;
}

} // namespace

std::string_view realtime_f0_name(int method) {
	return method == 1 ? "pm" : (method == 2 ? "fcpe" : "rmvpe");
}

std::string_view realtime_mode_name(int mode) { return mode == 1 ? "输入监听" : "输出变声"; }

rvc_backend::RealtimeBackendConfig to_realtime_backend_config(const RealtimeHostConfig& config) {
	rvc_backend::RealtimeBackendConfig backend;
	backend.rvc_root = config.rvc_root;
	backend.model_path = config.model_path;
	backend.index_path = config.index_path;
	backend.use_cuda = config.use_cuda;
	backend.automatic_device = config.automatic_device;
	backend.use_directml_features = config.use_directml_features;
	backend.device_index = config.device_index;
	backend.fp16_mode = config.fp16_mode;
	backend.block_ms = config.block_ms;
	backend.crossfade_ms = config.crossfade_ms;
	backend.extra_ms = config.extra_ms;
	backend.input_denoise = config.input_denoise;
	backend.output_denoise = config.output_denoise;
	backend.use_cuda_graphs = config.use_cuda_graphs;
	backend.pitch = config.pitch;
	backend.formant = config.formant;
	backend.index_rate = config.index_rate;
	backend.rms_mix = config.rms_mix;
	backend.threshold = config.threshold;
	backend.f0_method = config.f0_method;
	return backend;
}

RealtimeTransportConfig to_realtime_transport_config(const RealtimeHostConfig& config) {
	RealtimeTransportConfig transport;
	transport.host_api = config.host_api;
	transport.input_device = config.input_device;
	transport.output_device = config.output_device;
	transport.exclusive = config.wasapi_exclusive;
	transport.use_model_sample_rate = config.use_model_sample_rate;
	transport.block_ms = config.block_ms;
	return transport;
}

std::vector<std::string> transport_host_api_names() {
	std::vector<std::string> names;
	for (const HostApiInfo& api : host_apis()) names.push_back(api.name);
	if (names.empty()) names.push_back("WASAPI");
	return names;
}

RealtimeDeviceList transport_enumerate_devices(std::string_view host_api) {
	RealtimeDeviceList result;
	const AudioDeviceList devices = enumerate_audio_devices(host_api);
	const auto convert = [](const std::vector<AudioDevice>& source) {
		std::vector<RealtimeDeviceEntry> target;
		target.reserve(source.size());
		for (const AudioDevice& device : source) {
			RealtimeDeviceEntry entry;
			entry.id = device.id;
			entry.name = device.name;
			entry.is_default = device.is_default;
			entry.default_sample_rate = device.default_sample_rate;
			entry.channels = device.max_channels;
			target.push_back(std::move(entry));
		}
		return target;
	};
	result.inputs = convert(devices.inputs);
	result.outputs = convert(devices.outputs);
	for (const AudioDevice& device : devices.inputs) {
		if (device.is_default) result.default_input_name = device.name;
	}
	for (const AudioDevice& device : devices.outputs) {
		if (device.is_default) result.default_output_name = device.name;
	}
	result.error = devices.error;
	return result;
}

struct RealtimeTransport::Impl {
	AudioDevice input_device;
	AudioDevice output_device;
	bool selected = false;
	std::unique_ptr<DuplexAudioStream> stream;
};

RealtimeTransport::RealtimeTransport() : impl_(std::make_unique<Impl>()) {}

RealtimeTransport::~RealtimeTransport() {
	if (impl_->stream) impl_->stream->stop();
}

std::expected<RealtimeTransportDevices, std::string> RealtimeTransport::select_devices(
		const RealtimeTransportConfig& config) {
	const AudioDeviceList devices = enumerate_audio_devices(config.host_api);
	if (!devices.error.empty() && (devices.inputs.empty() || devices.outputs.empty())) {
		return std::unexpected(devices.error);
	}
	const auto pick_device = [](const std::vector<AudioDevice>& list,
								const std::string& wanted) -> const AudioDevice* {
		if (list.empty()) return nullptr;
		if (!wanted.empty()) {
			for (const auto& device : list) {
				if (device.id == wanted || device.name == wanted) return &device;
			}
		}
		for (const auto& device : list) {
			if (device.is_default) return &device;
		}
		return &list.front();
	};
	const AudioDevice* input_device = pick_device(devices.inputs, config.input_device);
	const AudioDevice* output_device = pick_device(devices.outputs, config.output_device);
	if (input_device == nullptr) {
		return std::unexpected("没有可用的录音设备（" + config.host_api + " 输入）。" +
							(devices.error.empty() ? std::string{} : devices.error));
	}
	if (output_device == nullptr) {
		return std::unexpected("没有可用的播放设备（" + config.host_api + " 输出）。" +
							(devices.error.empty() ? std::string{} : devices.error));
	}
	impl_->input_device = *input_device;
	impl_->output_device = *output_device;
	impl_->selected = true;
	return RealtimeTransportDevices{input_device->name, output_device->name};
}

std::expected<RealtimeTransportOpenInfo, std::string> RealtimeTransport::open(
		const RealtimeTransportConfig& config, int model_sample_rate) {
	if (!impl_->selected) return std::unexpected(std::string("音频设备尚未选择"));
	const AudioDevice& input_device = impl_->input_device;
	const AudioDevice& output_device = impl_->output_device;
	const int device_rate =
		output_device.default_sample_rate > 0
			? output_device.default_sample_rate
			: (input_device.default_sample_rate > 0 ? input_device.default_sample_rate : 48000);
	int requested_rate = config.use_model_sample_rate ? model_sample_rate : device_rate;
	int block_frames = static_cast<int>(derive_block_frames(requested_rate, config.block_ms));
	auto open_stream = [&](int rate, int frames)
		-> std::expected<std::unique_ptr<DuplexAudioStream>, std::string> {
		DuplexOpenOptions options;
		options.sample_rate = rate;
		options.block_frames = frames;
		options.exclusive = config.exclusive;
		return DuplexAudioStream::open(input_device, output_device, options);
	};
	auto opened = open_stream(requested_rate, block_frames);
	if (!opened) return std::unexpected(opened.error());
	std::unique_ptr<DuplexAudioStream> stream = std::move(*opened);
	if (stream->sample_rate() != requested_rate) {
		// 共享模式回退到设备混音采样率：按实际采样率重建块大小（引擎按实际设备采样率处理）。
		requested_rate = stream->sample_rate();
		stream->stop();
		stream.reset();
		block_frames = static_cast<int>(derive_block_frames(requested_rate, config.block_ms));
		auto reopened = open_stream(requested_rate, block_frames);
		if (!reopened) return std::unexpected(reopened.error());
		stream = std::move(*reopened);
	}
	impl_->stream = std::move(stream);
	const DuplexStreamStats stream_stats = impl_->stream->stats();
	RealtimeTransportOpenInfo info;
	info.sample_rate = requested_rate;
	info.block_frames = block_frames;
	info.buffer_frames = stream_stats.buffer_frames;
	info.capture_bytes = stream_stats.capture_bytes;
	info.render_bytes = stream_stats.render_bytes;
	info.output_latency_ms = stream_stats.output_latency_ms;
	info.exclusive = stream_stats.exclusive;
	return info;
}

std::expected<void, std::string> RealtimeTransport::start() {
	if (!impl_->stream) return std::unexpected(std::string("音频流尚未打开"));
	impl_->stream->start();
	if (!impl_->stream->running()) {
		const std::string error = impl_->stream->error();
		return std::unexpected(error.empty() ? std::string("音频流启动失败") : error);
	}
	return {};
}

bool RealtimeTransport::read_block(float* out, int timeout_ms) {
	return impl_->stream && impl_->stream->read_block(out, timeout_ms);
}

void RealtimeTransport::write_block(const float* data) {
	if (impl_->stream) impl_->stream->write_block(data);
}

RealtimeTransportStats RealtimeTransport::stats() const {
	RealtimeTransportStats result;
	if (!impl_->stream) return result;
	const DuplexStreamStats stream_stats = impl_->stream->stats();
	result.captured_blocks = stream_stats.captured_blocks;
	result.rendered_blocks = stream_stats.rendered_blocks;
	result.dropped_blocks = stream_stats.dropped_blocks;
	result.input_dropped = stream_stats.input_dropped;
	result.output_dropped = stream_stats.output_dropped;
	result.callback_last_ns = stream_stats.callback_last_ns;
	result.callback_max_ns = stream_stats.callback_max_ns;
	result.underrun_blocks = stream_stats.underrun_blocks;
	result.capture_bytes = stream_stats.capture_bytes;
	result.render_bytes = stream_stats.render_bytes;
	result.exclusive = stream_stats.exclusive;
	result.running = stream_stats.running;
	result.output_latency_ms = stream_stats.output_latency_ms;
	result.error = stream_stats.error;
	return result;
}

void RealtimeTransport::stop() {
	if (impl_->stream) impl_->stream->stop();
}

} // namespace voc::audio
