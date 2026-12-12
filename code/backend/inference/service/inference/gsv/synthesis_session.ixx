export module voc.inference.service.gsv.synthesis_session;
import std;
import gsv;
export import voc.inference.service.gsv.cpu_session;

export namespace voc::inference {

enum class GsvDevice { Cpu, Cuda };
enum class GsvFallback { None, Unavailable, Weights, Semantic, Advanced, Preload, Session };

struct GsvStart {
    bool started = false;
    GsvDevice device = GsvDevice::Cpu;
    GsvFallback fallback = GsvFallback::None;
    std::string detail;
    GsvCpuCache cache{GsvCpuPhase::Load, false, false};
    bool advanced = false;
    bool extended = false;
};

struct GsvCudaUpdate {
    std::vector<gsv::Event> events;
    int percent = 0;
    std::optional<gsv::Result> result;
};

// The host thread owns this session and drains events between submissions.
class GsvSynthesisSession {
public:
    GsvSynthesisSession();
    ~GsvSynthesisSession();
    static bool probe(const std::string& hint, std::string& error);
    GsvStart submit(gsv::Request request, gsv::WeightSources weights, GsvCpuMode mode, const std::string& hint);
    GsvStart preload(gsv::Request request, gsv::WeightSources weights, const std::string& hint);
    std::optional<GsvCpuUpdate> poll_cpu();
    std::optional<GsvCudaUpdate> poll_cuda();
    bool busy() const;
    bool cuda_active() const;
    void cancel();
    void close();

private:
    GsvStart start(gsv::Request, gsv::WeightSources, GsvCpuMode, const std::string&, bool preload);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
