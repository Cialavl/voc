module;
#include <onnxruntime_c_api.h>

export module voc.inference.backends.onnxruntime;
import std;

// ABI shared with voc_onnxruntime_gpu.dll.
export extern "C++" {
inline constexpr std::uint32_t voc_ort_dml_abi = 1;
struct VocOrtDmlProvider {
    int (*supports)(void* ort_module);
    OrtStatus* (*append)(const OrtApi* api, void* ort_module, OrtSessionOptions* options, int adapter);
};
using VocOrtDmlProviderQuery = int (*)(std::uint32_t version, VocOrtDmlProvider* functions);
}

export namespace voc::onnxruntime {
enum class Provider { DefaultCpu, Cpu, DirectMl, Cuda };
struct Options {
    Provider provider = Provider::DefaultCpu;
    int adapter = 0;
    int intra_threads = 0;
    std::filesystem::path profile;
};

class Runtime {
public:
    static std::shared_ptr<Runtime> load(std::span<const std::filesystem::path> candidates,
                                         std::string_view log_id,
                                         std::uint32_t min_api = ORT_API_VERSION,
                                         const std::filesystem::path& directml_plugin = {});
    ~Runtime();
    const std::string& version() const;
    const std::filesystem::path& path() const;
    bool supports_directml() const;

private:
    struct State;
    explicit Runtime(std::unique_ptr<State>);
    std::unique_ptr<State> state_;
    friend class Session;
};

struct TensorInput {
    void* data;
    std::size_t bytes;
    std::span<const std::int64_t> shape;
    ONNXTensorElementDataType type;
};
struct TensorInfo {
    ONNXTensorElementDataType type;
    std::vector<std::int64_t> shape;
    std::size_t elements;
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
    TensorInfo input_info(std::size_t index) const;
    std::vector<Value> run(std::span<const char* const> inputs, std::span<const TensorInput> tensors,
                           std::span<const char* const> outputs) const;

private:
    struct State;
    std::unique_ptr<State> state_;
};
}
