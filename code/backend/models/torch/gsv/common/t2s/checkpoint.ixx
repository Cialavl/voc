export module gsv.t2s.checkpoint;
import std;

export extern "C++" {

namespace gsv::model { class ScriptModule; }

namespace gsv::model {

class GptCheckpoint {
public:
    explicit GptCheckpoint(const std::filesystem::path& path);

    // Apply the same weight snapshot to serial and lazily loaded batch graphs.
    void apply(ScriptModule& graph) const;
    void apply_training_weights(ScriptModule& graph) const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

}

}
