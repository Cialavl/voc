export module voc.inference.service.whisper.detail;
import std;
export import voc.models.whisper.common.types;
export import voc.models.whisper.ctranslate2;

export extern "C++" {

namespace voc::whisper::client {

bool ct2_module_available();
ct2::Decoder open_ct2(const std::filesystem::path& folder, const std::string& device, const std::string& precision);

} // namespace voc::whisper::client

namespace voc::whisper::client {

// 模块是否可用（已加载 + ABI 版本匹配 + 带 whisper 能力）
bool gpu_whisper_available();
bool gpu_whisper_extended_available();

// 给人看的状态（设置页提示 / 日志）：模块路径或失败原因
std::string gpu_whisper_status();

struct GpuWhisper {
    GpuWhisper() = default;
    ~GpuWhisper();
    GpuWhisper(const GpuWhisper&) = delete;
    GpuWhisper& operator=(const GpuWhisper&) = delete;

    // 模块不可用或无 CUDA 设备时返回 false（调用方回退 CPU）
    bool create(const std::string& model_path, std::string& error);
    void reset();

    bool using_gpu() const;

    bool transcribe(std::span<const float> mono_16k, const std::string& language, AsrResult& result,
                    std::string& error,
                    const WhisperDecodeOptions& options) const;

private:
    void* handle_ = nullptr;
};

} // namespace voc::whisper::client

}
