module;
#include <cstdio>

module voc.inference.service.rvc.realtime_capture;
import std;
import rvc.io.format;
import voc.rvc.backend;

namespace voc::audio {
namespace {
constexpr double kCaptureLimitSeconds = 300;   // 自测采集最长 5 分钟
}

struct RealtimeCapture::Impl {
	std::string wet_path;
	std::string dry_path;
	int sample_rate = 0;
	std::size_t limit_frames = 0;
	std::vector<float> wet;
	std::vector<float> dry;

	void append(std::vector<float>& target, std::span<const float> block) {
		if (target.size() < limit_frames) target.insert(target.end(), block.begin(), block.end());
	}

	void write(const std::string& path, const std::vector<float>& samples) const {
		if (path.empty() || samples.empty()) return;
		auto result = rvc_backend::write_host_audio_file(
			path, samples, sample_rate, rvc::io::AudioFormat::Wav, 16, 192);
		if (!result) {
			std::println(stderr, "[realtime] 采集写盘失败 {}：{}", path, result.error());
		}
	}
};

RealtimeCapture::RealtimeCapture(std::string wet_path, std::string dry_path, int sample_rate)
	: impl_(std::make_unique<Impl>()) {
	impl_->wet_path = std::move(wet_path);
	impl_->dry_path = std::move(dry_path);
	impl_->sample_rate = sample_rate;
	impl_->limit_frames = static_cast<std::size_t>(
		static_cast<double>(sample_rate) * kCaptureLimitSeconds);
}

RealtimeCapture::~RealtimeCapture() = default;

bool RealtimeCapture::enabled() const noexcept {
	return !impl_->wet_path.empty() || !impl_->dry_path.empty();
}

void RealtimeCapture::append_wet(std::span<const float> block) {
	if (!impl_->wet_path.empty()) impl_->append(impl_->wet, block);
}

void RealtimeCapture::append_dry(std::span<const float> block) {
	if (!impl_->dry_path.empty()) impl_->append(impl_->dry, block);
}

void RealtimeCapture::flush() {
	impl_->write(impl_->wet_path, impl_->wet);
	impl_->write(impl_->dry_path, impl_->dry);
}

} // namespace voc::audio
