#pragma once
// whisper.cpp 封装（可选依赖：
//   - CPU 静态后端：编译时定义 VOCSP_WITH_WHISPER；
//   - GPU 模块后端：运行时可加载 voc_gpu.dll（CUDA whisper），无需编译期依赖）。
// 以 pimpl 隔离 whisper.h，未启用后端时本类退化为恒返回失败的空壳。
#include <memory>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace voc::vocsp {

struct AsrToken {
    std::string text;
    double start = 0.0;   // 秒
    double end = 0.0;
};

struct AsrResult {
    std::string text;              // 整段转写
    std::vector<AsrToken> tokens;  // 带时间戳的 token（已过滤特殊 token）
    double seconds = 0.0;          // 音频时长
    std::string language;          // 实际识别语言代码
};

struct WhisperDecodeOptions {
    int beam_size = 1;
    bool token_timestamps = true;
    int num_threads = 0;   // 0 = 自动（与旧行为一致）；并行 worker 会按核数拆分
    std::stop_token stop;
};

std::vector<std::string> whisper_languages();
bool whisper_language_supported(std::string_view language);

// 是否有可用的 ASR 后端（CPU 静态后端 或 GPU 模块）
bool whisper_backend_available();

class WhisperAsr {
public:
    // model_path：ggml-*.bin；use_gpu=false 时强制 CPU（不加载 GPU 模块）。
    // use_gpu=true：优先 voc_gpu.dll（CUDA），模块不可用/无设备时自动回退 CPU。
    static std::unique_ptr<WhisperAsr> create(const std::string& model_path, bool use_gpu, std::string& error,
                                             bool require_extended = false);
    ~WhisperAsr();
    WhisperAsr(const WhisperAsr&) = delete;
    WhisperAsr& operator=(const WhisperAsr&) = delete;

    // 输入必须是 16 kHz 单声道；language 传 "zh" / "auto"
    bool transcribe(const std::vector<float>& mono_16k, const std::string& language, AsrResult& out,
                    std::string& error, const WhisperDecodeOptions& options = {}) const;

    bool using_gpu() const;
    bool valid() const;

    // 实际后端："GPU (voc_gpu.dll)" / "CPU" / "无"
    const char* backend_name() const;

private:
    WhisperAsr();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace voc::vocsp
