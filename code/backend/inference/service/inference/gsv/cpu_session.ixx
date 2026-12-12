export module voc.inference.service.gsv.cpu_session;
import std;
import gsv;
import gsv.cache;

export namespace voc::inference {
enum class GsvCpuPhase { Load, Reference, Generate };
enum class GsvCpuMode { Complete, Fragment, Semantic };

struct GsvCpuCache {
    GsvCpuPhase next;
    bool loaded;
    bool reference_ready;
};

struct GsvCpuUpdate {
    GsvCpuPhase phase;
    GsvCpuMode mode;
    std::vector<gsv::Event> events;
    bool advance_failed = false;
    gsv::Result result;
};

class GsvCpuSession {
public:
    GsvCpuCache cache_for(const gsv::Request&, const gsv::WeightSources&) const;
    bool start(const gsv::Request&, const gsv::WeightSources&, GsvCpuMode);
    bool preload(const gsv::Request&, const gsv::WeightSources&);
    [[nodiscard]] std::optional<GsvCpuUpdate> poll();
    [[nodiscard]] bool busy() const { return phase_.has_value(); }
    void cancel();

private:
    bool launch(GsvCpuPhase);
    gsv::Request request_;
    gsv::WeightSources weights_;
    std::optional<gsv::ModelKey> loaded_, loading_;
    std::optional<gsv::ReferenceKey> reference_, preparing_;
    std::optional<GsvCpuPhase> phase_;
    GsvCpuMode mode_ = GsvCpuMode::Complete;
    bool preload_ = false;
    bool cancelled_ = false;
    gsv::Runner runner_;
};
}
