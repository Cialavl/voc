export module voc.workflows.enhancement.separation_job;
import std;
export import voc.inference.service.rvc;
export import voc.tasks.tasks;

export extern "C++" {

namespace voc {

struct SeparationStatus {
    bool running = false;
    float progress = 0.0f;
    std::string message, error;
};

struct SeparationJob {
    static std::span<const SeparationPreset> presets();
    void start(SeparationRequest request);
    void cancel();
    SeparationStatus snapshot() const;

private:
    mutable std::mutex mutex_;
    SeparationStatus status_;
    tasks::Lane lane_;
};

} // namespace voc

}
