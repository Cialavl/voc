export module voc.inference.backends.ggml.execution;
import std;

export namespace voc::ggml {
struct Cancelled {};
struct Stop {
    bool (*test)(void *) = nullptr;
    void *user = nullptr;
    bool requested() const noexcept { return test && test(user); }
    void check() const {
        if (requested())
            throw Cancelled{};
    }
    static bool poll(void *context) { return static_cast<Stop *>(context)->requested(); }
};

extern "C++" { struct Device; }
struct Execution : Stop {
    std::shared_ptr<Device> gpu;
};
std::shared_ptr<Device> cuda_backend();
}
