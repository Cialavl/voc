module;
#include <onnxruntime_c_api.h>
#include <cpu_provider_factory.h>

export module voc.inference.backends.onnxruntime.native;
import std;
import voc.inference.backends.onnxruntime;

export namespace voc::onnxruntime::native {
struct Bindings {
    decltype(&OrtGetApiBase) base{};
    decltype(&OrtSessionOptionsAppendExecutionProvider_CPU) cpu{};
    OrtStatus* (ORT_API_CALL* dml)(OrtSessionOptions*, int){};
};

class Session;
class Runtime {
public:
    static std::shared_ptr<Runtime> create(const Bindings& bindings, std::string_view log_id);
    ~Runtime();
    const std::string& version() const;
    bool supports_directml() const;

private:
    struct State;
    explicit Runtime(std::unique_ptr<State>);
    std::unique_ptr<State> state_;
    friend class Session;
};

class Value {
public:
    Value(Value&&) noexcept;
    Value& operator=(Value&&) noexcept;
    ~Value();
    TensorInfo info() const;
    void* data() const;

private:
    struct State;
    explicit Value(std::unique_ptr<State>);
    std::unique_ptr<State> state_;
    friend class Session;
};
class Session {
public:
    Session(std::shared_ptr<Runtime>, const std::filesystem::path&, const Options& = {});
    Session(std::shared_ptr<Runtime>, std::span<const std::byte>, const Options& = {});
    ~Session();

    std::vector<std::string> input_names() const;
    std::vector<std::string> output_names() const;
    std::string metadata(const char* key) const;
    TensorInfo input_info(std::size_t index) const;
    std::vector<Value> run(std::span<const char* const> inputs, std::span<const TensorInput> tensors,
                           std::span<const char* const> outputs) const;

private:
    struct State;
    std::unique_ptr<State> state_;
};
}
