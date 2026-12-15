export module voc.inference.service.gsv;
import std;
import gsv;

export extern "C++" {
namespace voc::inference {
struct GsvSynthesisCallbacks {
    GsvGpuLogFn log = nullptr;
    GsvGpuProgressFn progress = nullptr;
    GsvGpuCancelledFn cancelled = nullptr;
    GsvGpuChunkFn chunk = nullptr;
    GsvGpuAudioFn audio = nullptr;
    void* user = nullptr;
};

class GsvGpuSession {
public:
    GsvGpuSession();
    ~GsvGpuSession();
    GsvGpuSession(const GsvGpuSession&) = delete;
    GsvGpuSession& operator=(const GsvGpuSession&) = delete;

    bool available(const std::string& hint, std::string& error);
    bool supports_preload() const;
    bool supports_weights() const;
    bool supports_semantic() const;
    bool supports_advanced() const;
    bool supports_extended() const;
    // R14：设备策略能力。旧插件没有 gsv_gpu_set_device_policy 导出时，自动请求保持
    // 旧行为，显式设备请求由 check_device_policy() 返回明确原因（不静默改自动）。
    bool supports_device_policy() const;
    // 只依赖设备字段（不绑定具体 Request 类型）：服务层项目契约请求与引擎 gsv::Request
    // 都可直接传字段调用。
    std::string check_device_policy(int device_index, bool automatic_device) const;
    // 最近一次加载/合成实际使用的 CUDA 设备编号；-1 = CPU 或未知。
    int actual_device() const;
    bool open();
    void close();
    int preload(const gsv::Request&, const gsv::WeightSources&, const GsvSynthesisCallbacks&);
    int run(const gsv::Request&, const gsv::WeightSources&, bool fragment, bool streaming,
            const GsvSynthesisCallbacks&);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    void* handle_ = nullptr;
};
}
}
