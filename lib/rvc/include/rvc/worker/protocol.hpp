#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

namespace rvc::worker {

// 与 RVCRealtimeVST/worker/rvc_worker.py 及 RVCRealtimeVST/src/WorkerClient.cpp 完全一致的协议。
inline constexpr uint32_t kMagic = 0x50564352;   // "RVCP"
inline constexpr uint32_t kProtocolVersion = 1;
inline constexpr uint32_t kHeaderBytes = 4096;
inline constexpr uint32_t kMaxFrames = 131072;
inline constexpr uint32_t kMapBytes = kHeaderBytes + kMaxFrames * sizeof(float) * 2;
inline constexpr uint32_t kInputOffset = kHeaderBytes;
inline constexpr uint32_t kOutputOffset = kHeaderBytes + kMaxFrames * sizeof(float);
inline constexpr uint32_t kStatusTextOffset = 128;
inline constexpr uint32_t kStatusTextBytes = 512;

enum class Status : int32_t {
    Starting = 1,
    Loading = 2,
    Ready = 3,
    Error = -1,
    Stop = -2,
};

/// Worker 启动配置（由插件写出的 JSON：rvc_root/model_path/index_path/sample_rate/...）。
struct EngineConfig {
    std::string rvc_root;
    std::string model_path;
    std::string index_path;
    int32_t sample_rate = 48000;
    double block_ms = 130.0;
    double crossfade_ms = 80.0;
    double extra_ms = 2000.0;

    /// 仅测试用：从该目录按序注入 noise_*.bin（复现 Python 参考的随机序列）。
    /// 生产配置不写该字段即可，worker 使用真实 randn。
    std::string noise_reference_dir;
    std::string device = "auto";

    /// 原生 worker 在 CUDA 上默认开启（与 RVC Python 的 is_half 行为一致）：
    /// use_fp16=false 或环境变量 RVC_WORKER_DISABLE_FP16=1 可关闭。
    bool use_fp16 = true;
    /// CUDA Graph 加速（实测与 eager 逐位一致）；默认开启，
    /// use_cuda_graphs=false 或环境变量 RVC_WORKER_DISABLE_CUDA_GRAPH=1 可关闭。
    bool use_cuda_graphs = true;
};

std::expected<EngineConfig, std::string> load_engine_config(const std::filesystem::path& path);

/// 每块的实时参数（来自共享内存固定偏移）。
struct ProcessParams {
    float pitch = 12.0F;
    float formant = 0.0F;
    float index_rate = 0.0F;
    float rms_mix = 0.5F;
    float threshold = -60.0F;
    /// f0 方法（与插件 InitEnum("F0 Method", 0, {"RMVPE","FCPE","PM"}) 的序号一致）：
    /// 0 = rmvpe（协议 v1 起的默认值）、1 = fcpe、2 = pm（Praat AC）。
    int32_t f0_method = 0;
};

/// 插件创建的共享内存块（worker 侧 OpenFileMappingW）。
class SharedBlock {
 public:
    static std::expected<SharedBlock, std::string> create(std::string_view name);
    static std::expected<SharedBlock, std::string> open(std::string_view name);

    SharedBlock(SharedBlock&&) noexcept;
    SharedBlock& operator=(SharedBlock&&) noexcept;
    ~SharedBlock();
    SharedBlock(const SharedBlock&) = delete;
    SharedBlock& operator=(const SharedBlock&) = delete;

    void initialize_header();          // 清零 + 写 magic/version + Starting
    bool verify_header() const;

    Status status() const;
    void set_status(Status status);
    std::string status_text() const;
    void set_status_text(std::string_view text);
    uint32_t sequence() const;
    void set_sequence(uint32_t value);
    uint32_t response_sequence() const;
    void set_response_sequence(uint32_t value);
    uint32_t frames() const;
    void set_frames(uint32_t value);
    uint32_t sample_rate() const;
    float infer_ms() const;
    void set_infer_ms(float value);
    ProcessParams params() const;
    void set_params(const ProcessParams& params);

    float* input() const;
    float* output() const;

 private:
    struct Impl;
    explicit SharedBlock(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

class NamedEvent {
 public:
    static std::expected<NamedEvent, std::string> create(std::string_view name);
    static std::expected<NamedEvent, std::string> open(std::string_view name);

    NamedEvent(NamedEvent&&) noexcept;
    NamedEvent& operator=(NamedEvent&&) noexcept;
    ~NamedEvent();
    NamedEvent(const NamedEvent&) = delete;
    NamedEvent& operator=(const NamedEvent&) = delete;

    /// true = 已触发；false = 超时。
    bool wait(uint32_t timeout_ms) const;
    void set();

 private:
    struct Impl;
    explicit NamedEvent(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace rvc::worker
