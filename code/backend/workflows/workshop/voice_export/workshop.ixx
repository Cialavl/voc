export module voc.workflows.workshop;
import std;
export import voc.workflows.catalog;
export import voc.workflows.workshop.voice_export;

export extern "C++" {
namespace voc {

// 音色工厂（raw → 音色库）的运行状态
struct FactoryState {
    bool running = false;
    int done = 0;
    int total = 0;
    std::string character;
    std::string phase = "待命";
    int voices = 0;
    int blocks = 0;
    int skipped_confidence = 0;
    int skipped_short = 0;
    int skipped_quality = 0;
    int failed = 0;
    double mean_confidence = 0.0;
    double median_confidence = 0.0;
    std::deque<LogLine> lines;   // 独立于主日志
    std::vector<SliceCut> cuts;
    std::vector<std::string> excluded;
    bool cancelled = false;
    std::vector<vocsp::PartialCut> partial_cuts;   // 流式展示：本帧新到的区间

    bool active() const { return running; }
    float progress() const { return total > 0 ? static_cast<float>(done) / static_cast<float>(total) : 0.0f; }
};

struct VoiceBatch {
    WorkspaceSettings& settings;
    VoiceCatalog& voices;
    FactoryRunner factory_runner;
    FactoryState factory;
    bool start_factory();
    void cancel_factory();
    void poll_factory();
    void notify(const auto& signal) { factory_runner.set_completion_signal(signal); }
    ~VoiceBatch() {
        factory_runner.cancel();
        if (factory.running) voices.operation = VoiceCatalog::Operation::Idle;
    }
};

struct VoiceSlicing {
    WorkspaceSettings& settings;
    VoiceCatalog& voices;
    FactoryRunner slice_runner;
    FactoryState slice;
    bool start_slicing(const std::string& input, const std::string& output, vocsp::EditorInput editor);
    void cancel_slicing();
    void poll_slicing();
    void notify(const auto& signal) { slice_runner.set_completion_signal(signal); }
    ~VoiceSlicing() {
        slice_runner.cancel();
        if (slice.running) voices.operation = VoiceCatalog::Operation::Idle;
    }
};

} // namespace voc
}
