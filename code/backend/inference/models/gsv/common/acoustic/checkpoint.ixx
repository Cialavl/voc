export module gsv.acoustic.checkpoint;
import std;

export extern "C++" {

namespace torch::jit { struct Module; }

namespace rvc::io { class Value; }

namespace gsv::model {

class SovitsCheckpoint {
public:
    explicit SovitsCheckpoint(const std::filesystem::path& path,
                              const std::filesystem::path& base = {}, std::string_view version = {});
    void apply(torch::jit::Module& graph) const;
    const rvc::io::Value& config() const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

}

}
