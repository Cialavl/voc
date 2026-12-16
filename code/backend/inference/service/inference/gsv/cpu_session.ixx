export module voc.inference.service.gsv.cpu_session;
import std;
import gsv;
import gsv.cache;
import voc.compute.gsv.synthesis_service;

export namespace voc::inference {
// 内部 CPU 会话实现：对外只使用纯项目合成契约，gsv::Runner 仅作为私有成员。

class GsvCpuSession {
public:
    GsvCpuCache cache_for(const ::voc::compute::gsv::Request&, const ::voc::compute::gsv::WeightSources&) const;
    bool start(const ::voc::compute::gsv::Request&, const ::voc::compute::gsv::WeightSources&, GsvCpuMode);
    bool preload(const ::voc::compute::gsv::Request&, const ::voc::compute::gsv::WeightSources&);
    [[nodiscard]] std::optional<GsvCpuUpdate> poll();
    [[nodiscard]] bool busy() const { return phase_.has_value(); }
    void cancel();
    void set_completion_signal(std::move_only_function<void() noexcept> signal) {
        runner_.set_completion_signal(std::move(signal));
    }

private:
    bool launch(GsvCpuPhase);
    ::voc::compute::gsv::Request request_;
    ::voc::compute::gsv::WeightSources weights_;
    std::optional<gsv::ModelKey> loaded_, loading_;
    std::optional<gsv::ReferenceKey> reference_, preparing_;
    std::optional<GsvCpuPhase> phase_;
    GsvCpuMode mode_ = GsvCpuMode::Complete;
    bool preload_ = false;
    bool cancelled_ = false;
    gsv::Runner runner_;
};
}
