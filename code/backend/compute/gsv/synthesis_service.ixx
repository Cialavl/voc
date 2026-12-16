export module voc.compute.gsv.synthesis_service;
import std;
export import voc.compute.gsv.synthesis;

// GSV 合成服务公共契约（纯项目类型）：工作流只依赖本模块与 DTO，
// 具体模型/GPU 适配由组合根链接的 voc_gsv_synthesis_session 实现。
export namespace voc::inference {

enum class GsvDevice { Cpu, Cuda };
enum class GsvFallback { None, Unavailable, Weights, Semantic, Advanced, Preload, Session };
enum class GsvCpuPhase { Load, Reference, Generate };
enum class GsvCpuMode { Complete, Fragment, Semantic };

struct GsvCpuCache {
    GsvCpuPhase next = GsvCpuPhase::Load;
    bool loaded = false;
    bool reference_ready = false;
};

struct GsvStart {
    bool started = false;
    GsvDevice device = GsvDevice::Cpu;
    GsvFallback fallback = GsvFallback::None;
    std::string detail;
    GsvCpuCache cache{GsvCpuPhase::Load, false, false};
    bool advanced = false;
    bool extended = false;
};

struct GsvCpuUpdate {
    GsvCpuPhase phase = GsvCpuPhase::Load;
    GsvCpuMode mode = GsvCpuMode::Complete;
    std::vector<voc::compute::gsv::Event> events;
    bool advance_failed = false;
    voc::compute::gsv::Result result;
};

struct GsvCudaUpdate {
    std::vector<voc::compute::gsv::Event> events;
    int percent = 0;
    std::optional<voc::compute::gsv::Result> result;
};

// The host thread owns this session and drains events between submissions.
// 方法定义位于服务实现目标（voc_gsv_synthesis_session），工作流只按契约调用。
class GsvSynthesisSession {
public:
    GsvSynthesisSession();
    ~GsvSynthesisSession();
    void set_completion_signal(std::move_only_function<void() noexcept> signal);
    static bool probe(const std::string& hint, std::string& error);
    GsvStart submit(voc::compute::gsv::Request request, voc::compute::gsv::WeightSources weights,
                    GsvCpuMode mode, const std::string& hint);
    GsvStart preload(voc::compute::gsv::Request request, voc::compute::gsv::WeightSources weights,
                     const std::string& hint);
    std::optional<GsvCpuUpdate> poll_cpu();
    std::optional<GsvCudaUpdate> poll_cuda();
    bool busy() const;
    bool cuda_active() const;
    void cancel();
    void close();

private:
    GsvStart start(voc::compute::gsv::Request, voc::compute::gsv::WeightSources, GsvCpuMode,
                   const std::string&, bool preload);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// 服务边界提供的 GSV 文案查询/格式化（实现委托模型运行时 i18n；
// 工作流/资产层不直接导入 gsv 模型模块或 i18n 头）。
std::string gsv_caption(std::string_view native_caption);

template <class... Args>
std::string gsv_format(std::string_view native_caption, Args&&... args) {
    return std::vformat(gsv_caption(native_caption), std::make_format_args(args...));
}

} // namespace voc::inference
