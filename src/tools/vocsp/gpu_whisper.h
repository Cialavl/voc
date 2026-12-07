#pragma once
// 可选 GPU 模块（voc_gpu.dll）的加载器：主程序只链 CPU 版 whisper；
// 有 GPU 的机器上按需加载模块做 CUDA ASR，加载失败/无 CUDA 自动回退 CPU。
#include <string>
#include <vector>

namespace voc::vocsp {

struct WhisperDecodeOptions;
struct GpuWhisperToken {
    std::string text;
    double start = 0.0;
    double end = 0.0;
};

// 模块是否可用（已加载 + ABI 版本匹配 + 带 whisper 能力）
bool gpu_whisper_available();
bool gpu_whisper_extended_available();

// 给人看的状态（设置页提示 / 日志）：模块路径或失败原因
std::string gpu_whisper_status();

class GpuWhisper {
public:
    GpuWhisper() = default;
    ~GpuWhisper();
    GpuWhisper(const GpuWhisper&) = delete;
    GpuWhisper& operator=(const GpuWhisper&) = delete;

    // 模块不可用或无 CUDA 设备时返回 false（调用方回退 CPU）
    bool create(const std::string& model_path, std::string& error);
    void reset();

    bool valid() const { return handle_ != nullptr; }
    bool using_gpu() const;

    bool transcribe(const std::vector<float>& mono_16k, const std::string& language, std::string& text,
                    std::vector<GpuWhisperToken>& tokens, std::string& error, std::string& detected_language,
                    const WhisperDecodeOptions& options) const;

private:
    void* handle_ = nullptr;
};

} // namespace voc::vocsp
