export module voc.inference.service.rvc.realtime_capture;
import std;

// 实时链路的诊断采集（自测 A/B 录音）。与 RealtimeSession 核心解耦：
// 只有配置提供 capture_wet/capture_dry 时才累积样本，flush() 负责写 WAV 并报告失败。

export extern "C++" {

namespace voc::audio {

class RealtimeCapture {
 public:
	/// 采集上限 300 秒；空路径表示不采集对应声道。
	RealtimeCapture(std::string wet_path, std::string dry_path, int sample_rate);
	~RealtimeCapture();
	RealtimeCapture(const RealtimeCapture&) = delete;
	RealtimeCapture& operator=(const RealtimeCapture&) = delete;

	/// 是否有任一声道需要采集。
	bool enabled() const noexcept;
	/// 追加推理输出块（湿声）/ 输入块（干声）。
	void append_wet(std::span<const float> block);
	void append_dry(std::span<const float> block);
	/// 把非空采集写为 16-bit WAV；失败仅作为诊断输出到 stderr，不影响实时结果。
	void flush();

 private:
	struct Impl;
	std::unique_ptr<Impl> impl_;
};

} // namespace voc::audio

}
