module;
#include <windows.h>
#include <onnxruntime_c_api.h>
#include <cpu_provider_factory.h>

module voc.inference.backends.onnxruntime;
import std;

namespace voc::onnxruntime {
namespace {
using Library = std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&FreeLibrary)>;

Library load_library(const std::filesystem::path& path) {
    return Library(path.is_absolute()
        ? LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH)
        : LoadLibraryW(path.c_str()), FreeLibrary);
}

void check(const OrtApi& api, OrtStatus* status) {
    if (status) {
        const std::unique_ptr<OrtStatus, decltype(api.ReleaseStatus)> error(status, api.ReleaseStatus);
        throw std::runtime_error(api.GetErrorMessage(status));
    }
}

std::string utf8(const std::filesystem::path& path) {
    const auto value = path.u8string();
    return {value.begin(), value.end()};
}

std::filesystem::path module_path(HMODULE module) {
    std::wstring buffer(32768, L'\0');
    const auto size = GetModuleFileNameW(module, buffer.data(), static_cast<DWORD>(buffer.size()));
    return size && size < buffer.size() ? std::filesystem::path(buffer.substr(0, size)) : std::filesystem::path{};
}

TensorInfo describe(const OrtApi& api, const OrtTensorTypeAndShapeInfo* info, bool concrete) {
    if (!info) throw std::runtime_error("ONNX 端口需要张量类型");
    TensorInfo result{};
    std::size_t rank = 0;
    check(api, api.GetTensorElementType(info, &result.type));
    check(api, api.GetDimensionsCount(info, &rank));
    result.shape.resize(rank);
    check(api, api.GetDimensions(info, result.shape.data(), rank));
    if (concrete) check(api, api.GetTensorShapeElementCount(info, &result.elements));
    return result;
}
} // namespace

struct Runtime::State {
    Library library{nullptr, FreeLibrary};
    Library plugin{nullptr, FreeLibrary};
    const OrtApi* api = nullptr;
    using AppendCpu = decltype(&OrtSessionOptionsAppendExecutionProvider_CPU);
    AppendCpu cpu = nullptr;
    using AppendDml = OrtStatus*(ORT_API_CALL*)(OrtSessionOptions*, int);
    AppendDml native_directml = nullptr;
    VocOrtDmlProvider directml{};
    std::filesystem::path path;
    std::string version;
    std::unique_ptr<OrtEnv, decltype(OrtApi::ReleaseEnv)> env{nullptr, nullptr};
};
Runtime::Runtime(std::unique_ptr<State> state) : state_(std::move(state)) {}
Runtime::~Runtime() = default;

std::shared_ptr<Runtime> Runtime::load(std::span<const std::filesystem::path> candidates,
                                       std::string_view log_id, std::uint32_t min_api,
                                       const std::filesystem::path& directml_plugin) {
    std::string errors;
    for (const auto& candidate : candidates) {
        try {
            auto state = std::make_unique<State>();
            state->library = load_library(candidate);
            if (!state->library) {
                const auto code = GetLastError();
                throw std::runtime_error(std::format("LoadLibrary 失败 ({})", code));
            }
            using GetApiBase = const OrtApiBase*(ORT_API_CALL*)();
            const auto get_base = reinterpret_cast<GetApiBase>(GetProcAddress(state->library.get(), "OrtGetApiBase"));
            const auto* base = get_base ? get_base() : nullptr;
            if (!base || !base->GetApi || !base->GetVersionString) throw std::runtime_error("OrtApiBase 不可用");
            state->version = base->GetVersionString();
            for (auto version = static_cast<std::uint32_t>(ORT_API_VERSION); version >= min_api && version > 0; --version) {
                state->api = base->GetApi(version);
                if (state->api) break;
            }
            if (!state->api) throw std::runtime_error(std::format("版本 {} 需要 API {}", state->version, min_api));
            state->path = module_path(state->library.get());
            state->cpu = reinterpret_cast<State::AppendCpu>(
                GetProcAddress(state->library.get(), "OrtSessionOptionsAppendExecutionProvider_CPU"));
            const auto append_dml = reinterpret_cast<State::AppendDml>(
                GetProcAddress(state->library.get(), "OrtSessionOptionsAppendExecutionProvider_DML"));
            if (directml_plugin.empty()) state->native_directml = append_dml;
            else if (append_dml) {
                state->plugin.reset(LoadLibraryExW(directml_plugin.c_str(), nullptr,
                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32));
                if (state->plugin) {
                    const auto query = reinterpret_cast<VocOrtDmlProviderQuery>(
                        GetProcAddress(state->plugin.get(), "voc_ort_dml_provider"));
                    if (query && !query(voc_ort_dml_abi, &state->directml)) state->directml = {};
                }
            }
            OrtEnv* env = nullptr;
            const std::string id(log_id);
            auto* status = state->api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, id.c_str(), &env);
            state->env = {env, state->api->ReleaseEnv};
            check(*state->api, status);
            return std::shared_ptr<Runtime>(new Runtime(std::move(state)));
        } catch (const std::runtime_error& error) {
            errors += std::format("\n  - {}：{}", utf8(candidate), error.what());
        }
    }
    throw std::runtime_error("无法加载可用的 ONNX Runtime" + errors);
}
const std::string& Runtime::version() const { return state_->version; }
const std::filesystem::path& Runtime::path() const { return state_->path; }
bool Runtime::supports_directml() const {
    const auto& state = *state_;
    return state.native_directml ||
        (state.directml.supports && state.directml.append && state.directml.supports(state.library.get()));
}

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
            if (library.native_directml) {
                check(api, api.DisableMemPattern(options.get()));
                check(api, library.native_directml(options.get(), config.adapter));
            } else {
                check(api, library.directml.append(&api, library.library.get(), options.get(), config.adapter));
            }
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
            tensor.shape.data(), tensor.shape.size(), tensor.type, &raw);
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
} // namespace voc::onnxruntime
