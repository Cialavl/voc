export module voc.inference.backends.onnxruntime;
import std;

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
    static std::shared_ptr<Runtime> cpu(std::string_view log_id);
    static std::shared_ptr<Runtime> directml(std::string_view log_id);
    static std::shared_ptr<Runtime> load(const std::filesystem::path& library, std::string_view log_id);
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

// Stable numeric values used by VocOrtInput and VocOrtOutput.
enum class ElementType : std::int32_t { Undefined = 0, Float32 = 1, Int32 = 6, Int64 = 7, Float16 = 10 };

struct TensorInput {
    void* data;
    std::size_t bytes;
    std::span<const std::int64_t> shape;
    ElementType type;
};
struct TensorInfo {
    ElementType type;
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
    std::string metadata(const char* key) const;
    TensorInfo input_info(std::size_t index) const;
    std::vector<Value> run(std::span<const char* const> inputs, std::span<const TensorInput> tensors,
                           std::span<const char* const> outputs) const;

private:
    struct State;
    std::unique_ptr<State> state_;
};
}
