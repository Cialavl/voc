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
    GsvGpuSession() = default;
    ~GsvGpuSession();
    GsvGpuSession(const GsvGpuSession&) = delete;
    GsvGpuSession& operator=(const GsvGpuSession&) = delete;

    bool open();
    void close();
    int preload(const gsv::Request&, const gsv::WeightSources&, const GsvSynthesisCallbacks&);
    int run(const gsv::Request&, const gsv::WeightSources&, bool fragment, bool streaming,
            const GsvSynthesisCallbacks&);

private:
    void* handle_ = nullptr;
};
}
}
