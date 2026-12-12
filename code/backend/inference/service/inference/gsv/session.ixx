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
