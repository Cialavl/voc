export module voc.inference.backends.sherpa_onnx;
import std;

export namespace voc::sherpa_onnx {
class Runtime {
public:
    explicit Runtime(const std::filesystem::path& library);
    ~Runtime();
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
    template<class Function>
    Function symbol(const char* name) const {
        return reinterpret_cast<Function>(resolve(name));
    }

private:
    using Procedure = std::intptr_t(*)();
    Procedure resolve(const char* name) const;
    void* library_;
};
} // namespace voc::sherpa_onnx
