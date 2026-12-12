module;
#include "bindings.h"

module voc.inference.backends.onnxruntime.native;
import std;
import voc.inference.backends.onnxruntime;

namespace voc::onnxruntime::native {
namespace {
static_assert(static_cast<int>(ElementType::Float32) == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
static_assert(static_cast<int>(ElementType::Float16) == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
static_assert(static_cast<int>(ElementType::Int32) == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
static_assert(static_cast<int>(ElementType::Int64) == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);

void check(const OrtApi& api, OrtStatus* status) {
    if (status) {
        const std::unique_ptr<OrtStatus, decltype(api.ReleaseStatus)> error(status, api.ReleaseStatus);
        throw std::runtime_error(api.GetErrorMessage(status));
    }
}

TensorInfo describe(const OrtApi& api, const OrtTensorTypeAndShapeInfo* info, bool concrete) {
    if (!info) throw std::runtime_error("ONNX 端口需要张量类型");
    TensorInfo result{};
    std::size_t rank = 0;
    ONNXTensorElementDataType type{};
    check(api, api.GetTensorElementType(info, &type));
    result.type = static_cast<ElementType>(type);
    check(api, api.GetDimensionsCount(info, &rank));
    result.shape.resize(rank);
    check(api, api.GetDimensions(info, result.shape.data(), rank));
    if (concrete) check(api, api.GetTensorShapeElementCount(info, &result.elements));
    return result;
}
} // namespace

struct Runtime::State {
    const OrtApi* api = nullptr;
    using AppendCpu = decltype(&OrtSessionOptionsAppendExecutionProvider_CPU);
    AppendCpu cpu = nullptr;
    using AppendDml = OrtStatus*(ORT_API_CALL*)(OrtSessionOptions*, int);
    AppendDml native_directml = nullptr;
    std::string version;
    std::unique_ptr<OrtEnv, decltype(OrtApi::ReleaseEnv)> env{nullptr, nullptr};
    void create_environment(std::string_view log_id) {
        OrtEnv* raw = nullptr;
        const std::string id(log_id);
        auto* status = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, id.c_str(), &raw);
        env = {raw, api->ReleaseEnv};
        check(*api, status);
    }
};
Runtime::Runtime(std::unique_ptr<State> state) : state_(std::move(state)) {}
Runtime::~Runtime() = default;

std::shared_ptr<Runtime> Runtime::create(const Bindings& bindings, std::string_view log_id) {
    const auto* base = bindings.base ? bindings.base() : nullptr;
    if (!base || !base->GetApi || !base->GetVersionString) throw std::runtime_error("OrtApiBase 不可用");
    auto state = std::make_unique<State>();
    state->version = base->GetVersionString();
    state->api = base->GetApi(ORT_API_VERSION);
    if (!state->api) throw std::runtime_error("ONNX Runtime API 版本不匹配");
    state->cpu = bindings.cpu;
    state->native_directml = bindings.dml;
    state->create_environment(log_id);
    return std::shared_ptr<Runtime>(new Runtime(std::move(state)));
}
const std::string& Runtime::version() const { return state_->version; }
bool Runtime::supports_directml() const { return state_->native_directml != nullptr; }

struct Value::State {
    std::shared_ptr<Runtime> runtime;
    const OrtApi& api;
    std::unique_ptr<OrtValue, decltype(OrtApi::ReleaseValue)> handle;
};
Value::Value(std::unique_ptr<State> state) : state_(std::move(state)) {}
Value::Value(Value&&) noexcept = default;
Value& Value::operator=(Value&&) noexcept = default;
Value::~Value() = default;
TensorInfo Value::info() const {
    const auto& api = state_->api;
    OrtTensorTypeAndShapeInfo* raw = nullptr;
    const auto status = api.GetTensorTypeAndShape(state_->handle.get(), &raw);
    const std::unique_ptr<OrtTensorTypeAndShapeInfo, decltype(api.ReleaseTensorTypeAndShapeInfo)>
        info(raw, api.ReleaseTensorTypeAndShapeInfo);
    check(api, status);
    return describe(api, info.get(), true);
}
void* Value::data() const {
    void* result = nullptr;
    check(state_->api, state_->api.GetTensorMutableData(state_->handle.get(), &result));
    return result;
}

struct Session::State {
    std::shared_ptr<Runtime> runtime;
    const OrtApi& api;
    std::unique_ptr<OrtSession, decltype(api.ReleaseSession)> session;
    std::unique_ptr<OrtMemoryInfo, decltype(api.ReleaseMemoryInfo)> memory;

    State(std::shared_ptr<Runtime> rt, const Options& config,
          const std::filesystem::path* path, std::span<const std::byte> buffer)
        : runtime(std::move(rt)), api(*runtime->state_->api),
          session(nullptr, api.ReleaseSession), memory(nullptr, api.ReleaseMemoryInfo) {
        const auto& library = *runtime->state_;
        OrtSessionOptions* raw_options = nullptr;
        auto status = api.CreateSessionOptions(&raw_options);
        const std::unique_ptr<OrtSessionOptions, decltype(api.ReleaseSessionOptions)>
            options(raw_options, api.ReleaseSessionOptions);
        check(api, status);
        check(api, api.SetSessionGraphOptimizationLevel(options.get(), ORT_ENABLE_ALL));
        check(api, api.SetIntraOpNumThreads(options.get(), config.intra_threads));
        check(api, api.SetSessionExecutionMode(options.get(), ORT_SEQUENTIAL));
        if (!config.profile.empty()) check(api, api.EnableProfiling(options.get(), config.profile.c_str()));
        switch (config.provider) {
        case Provider::DefaultCpu: break;
        case Provider::Cpu:
            if (!library.cpu) throw std::runtime_error("ONNX Runtime CPU EP 不可用");
            check(api, library.cpu(options.get(), 1));
            break;
        case Provider::DirectMl:
            if (!runtime->supports_directml()) throw std::runtime_error("ONNX Runtime DirectML EP 不可用");
            check(api, api.DisableMemPattern(options.get()));
            check(api, library.native_directml(options.get(), config.adapter));
            break;
        case Provider::Cuda: {
            OrtCUDAProviderOptions cuda{};
            cuda.device_id = config.adapter;
            check(api, api.SessionOptionsAppendExecutionProvider_CUDA(options.get(), &cuda));
            break;
        }
        }
        OrtSession* raw_session = nullptr;
        status = path ? api.CreateSession(library.env.get(), path->c_str(), options.get(), &raw_session)
                      : api.CreateSessionFromArray(library.env.get(), buffer.data(), buffer.size(), options.get(), &raw_session);
        session.reset(raw_session);
        check(api, status);
        OrtMemoryInfo* raw_memory = nullptr;
        status = api.CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &raw_memory);
        memory.reset(raw_memory);
        check(api, status);
    }

    std::vector<std::string> names(bool input) const {
        std::size_t count = 0;
        const auto count_fn = input ? api.SessionGetInputCount : api.SessionGetOutputCount;
        const auto name_fn = input ? api.SessionGetInputName : api.SessionGetOutputName;
        check(api, count_fn(session.get(), &count));
        OrtAllocator* allocator = nullptr;
        check(api, api.GetAllocatorWithDefaultOptions(&allocator));
        std::vector<std::string> result;
        result.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            char* name = nullptr;
            const auto status = name_fn(session.get(), index, allocator, &name);
            const auto release = [allocator](char* p) { allocator->Free(allocator, p); };
            const std::unique_ptr<char, decltype(release)> owned(name, release);
            check(api, status);
            result.emplace_back(owned.get());
        }
        return result;
    }
};
Session::Session(std::shared_ptr<Runtime> rt, const std::filesystem::path& path, const Options& options)
    : state_(std::make_unique<State>(std::move(rt), options, &path, std::span<const std::byte>{})) {}
Session::Session(std::shared_ptr<Runtime> rt, std::span<const std::byte> buffer, const Options& options)
    : state_(std::make_unique<State>(std::move(rt), options, nullptr, buffer)) {}
Session::~Session() = default;
std::vector<std::string> Session::input_names() const { return state_->names(true); }
std::vector<std::string> Session::output_names() const { return state_->names(false); }
std::string Session::metadata(const char* key) const {
    const auto& api = state_->api;
    OrtModelMetadata* raw = nullptr;
    const auto status = api.SessionGetModelMetadata(state_->session.get(), &raw);
    const std::unique_ptr<OrtModelMetadata, decltype(api.ReleaseModelMetadata)> metadata(raw, api.ReleaseModelMetadata);
    check(api, status);
    OrtAllocator* allocator = nullptr;
    check(api, api.GetAllocatorWithDefaultOptions(&allocator));
    char* data = nullptr;
    const auto lookup = api.ModelMetadataLookupCustomMetadataMap(metadata.get(), allocator, key, &data);
    auto release = [allocator](char* value) { allocator->Free(allocator, value); };
    const std::unique_ptr<char, decltype(release)> owned(data, release);
    check(api, lookup);
    if (!data) throw std::runtime_error(std::format("ONNX 模型缺少元数据 {}", key));
    return std::string(data);
}
TensorInfo Session::input_info(std::size_t index) const {
    const auto& api = state_->api;
    OrtTypeInfo* raw = nullptr;
    const auto status = api.SessionGetInputTypeInfo(state_->session.get(), index, &raw);
    const std::unique_ptr<OrtTypeInfo, decltype(api.ReleaseTypeInfo)> type(raw, api.ReleaseTypeInfo);
    check(api, status);
    const OrtTensorTypeAndShapeInfo* info = nullptr;
    check(api, api.CastTypeInfoToTensorInfo(type.get(), &info));
    return describe(api, info, false);
}
std::vector<Value> Session::run(std::span<const char* const> inputs, std::span<const TensorInput> tensors,
                                std::span<const char* const> outputs) const {
    if (inputs.size() != tensors.size()) throw std::invalid_argument("ONNX 输入名称和张量数量不符");
    const auto& api = state_->api;
    using OwnedValue = std::unique_ptr<OrtValue, decltype(api.ReleaseValue)>;
    std::vector<OwnedValue> owned_inputs;
    std::vector<const OrtValue*> raw_inputs;
    owned_inputs.reserve(tensors.size());
    raw_inputs.reserve(tensors.size());
    for (const auto& tensor : tensors) {
        OrtValue* raw = nullptr;
        const auto status = api.CreateTensorWithDataAsOrtValue(state_->memory.get(), tensor.data, tensor.bytes,
            tensor.shape.data(), tensor.shape.size(), static_cast<ONNXTensorElementDataType>(tensor.type), &raw);
        owned_inputs.emplace_back(raw, api.ReleaseValue);
        check(api, status);
        raw_inputs.push_back(raw);
    }
    std::vector<OrtValue*> raw_outputs(outputs.size());
    std::vector<OwnedValue> owned_outputs;
    owned_outputs.reserve(outputs.size());
    const auto status = api.Run(state_->session.get(), nullptr, inputs.data(), raw_inputs.data(), inputs.size(),
                                outputs.data(), outputs.size(), raw_outputs.data());
    for (auto* raw : raw_outputs) owned_outputs.emplace_back(raw, api.ReleaseValue);
    check(api, status);
    std::vector<Value> result;
    result.reserve(outputs.size());
    for (auto& handle : owned_outputs) {
        result.push_back(Value(std::make_unique<Value::State>(Value::State{state_->runtime, api, std::move(handle)})));
    }
    return result;
}
} // namespace voc::onnxruntime::native
