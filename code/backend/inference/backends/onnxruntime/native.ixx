export module voc.inference.backends.onnxruntime.native;
import std;
import voc.inference.backends.onnxruntime;

export namespace voc::onnxruntime::native {
class Session;
class Runtime {
public:
    // Statically linked ORT variant compiled into this engine target. The DML
    // engine variant (voc_onnxruntime_engine_dml) additionally binds the
    // DirectML execution provider; the CPU variant reports no DirectML.
    static std::shared_ptr<Runtime> create(std::string_view log_id);
    // Explicitly loads an ORT SDK DLL and resolves its provider entry points
    // without linking it. Used only for the host's external-runtime override.
    static std::shared_ptr<Runtime> create_external(const std::filesystem::path& library_file, std::string_view log_id);
    ~Runtime();
    const std::string& version() const;
    bool supports_directml() const;

private:
    struct State;
    static std::shared_ptr<Runtime> create_bound(void* module, void* base, void* cpu, void* dml, std::string_view log_id);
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
