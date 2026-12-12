export module gsv.t2s.checkpoint;
import std;

export extern "C++" {

namespace torch::jit { struct Module; }

namespace gsv::model {

class GptCheckpoint {
public:
    explicit GptCheckpoint(const std::filesystem::path& path);

    // Apply the same weight snapshot to serial and lazily loaded batch graphs.
    void apply(torch::jit::Module& graph) const;
    void apply_training_weights(torch::jit::Module& graph) const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

}

}
