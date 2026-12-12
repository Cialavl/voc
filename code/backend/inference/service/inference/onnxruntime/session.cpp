module;
#include "local.h"
#include <onnxruntime_c_api.h>

module voc.inference.backends.onnxruntime;
import std;
import voc.inference.service.runtime;

namespace voc::onnxruntime {
namespace {
using Handle = std::unique_ptr<void, void (*)(void*)>;

void require(bool ok, const VocOrtError& error) {
    if (!ok) throw std::runtime_error(error.message[0] ? error.message : "ONNX 服务调用失败");
}

TensorInfo describe(const VocOrtOutput& view) {
    TensorInfo info{static_cast<ONNXTensorElementDataType>(view.type), {}, view.elements};
    if (view.rank) info.shape.assign(view.shape, view.shape + view.rank);
    return info;
}
} // namespace

struct Runtime::State {
    gpu::RuntimeLibrary plugin;
    const VocOrtService* api = nullptr;
    Handle env{nullptr, nullptr};
    std::filesystem::path path;
    std::string version;

    State(std::string_view log_id, gpu::RuntimeLibrary module = {}, std::filesystem::path external = {})
        : plugin(std::move(module)), path(plugin ? plugin.path() : std::move(external)) {
        if (plugin) {
            const auto query = plugin.symbol<VocOrtQuery>("voc_ort_service_query");
            api = query ? query(VOC_ORT_SERVICE_ABI) : nullptr;
            if (!api || api->abi != VOC_ORT_SERVICE_ABI || api->size < sizeof(VocOrtService) ||
                !api->create || !api->release || !api->version || !api->directml ||
                !api->open || !api->close || !api->text || !api->input_info || !api->run || !api->release_outputs)
                throw std::runtime_error("ONNX GPU 服务 ABI 不匹配");
        } else {
            api = &voc_ort_cpu_service();
        }
        const std::string id(log_id);
        VocOrtError error{};
        env = Handle(!plugin && !path.empty() ? voc_ort_external_runtime(id.c_str(), path.c_str())
                                               : api->create(id.c_str(), &error), api->release);
        require(bool(env), error);
        version = api->version(env.get());
    }
};

Runtime::Runtime(std::unique_ptr<State> state) : state_(std::move(state)) {}
Runtime::~Runtime() = default;
std::shared_ptr<Runtime> Runtime::cpu(std::string_view log_id) {
    return std::shared_ptr<Runtime>(new Runtime(std::make_unique<State>(log_id)));
}
std::shared_ptr<Runtime> Runtime::directml(std::string_view log_id) {
    auto plugin = gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_ONNXRUNTIME);
    if (!plugin) throw std::runtime_error("ONNX DirectML 服务不可用，请检查 GPU 设置和插件");
    auto rt = std::shared_ptr<Runtime>(new Runtime(std::make_unique<State>(log_id, std::move(plugin))));
    if (!rt->supports_directml()) throw std::runtime_error("ONNX DirectML 服务不支持 DirectML");
    return rt;
}
std::shared_ptr<Runtime> Runtime::load(const std::filesystem::path& file, std::string_view log_id) {
    if (file.empty()) throw std::invalid_argument("外部 ONNX Runtime 路径为空");
    return std::shared_ptr<Runtime>(new Runtime(std::make_unique<State>(
        log_id, gpu::RuntimeLibrary{}, std::filesystem::absolute(file))));
}
const std::string& Runtime::version() const { return state_->version; }
const std::filesystem::path& Runtime::path() const { return state_->path; }
bool Runtime::supports_directml() const { return state_->api->directml(state_->env.get()) != 0; }

struct Value::State {
    // Keep the service and its environment alive until all views of this run are released.
    std::shared_ptr<Runtime> runtime;
    std::shared_ptr<void> outputs;
    VocOrtOutput view;
};
Value::Value(std::unique_ptr<State> state) : state_(std::move(state)) {}
Value::Value(Value&&) noexcept = default;
Value& Value::operator=(Value&&) noexcept = default;
Value::~Value() = default;
TensorInfo Value::info() const { return describe(state_->view); }
void* Value::data() const { return state_->view.data; }

struct Session::State {
    std::shared_ptr<Runtime> runtime;
    const VocOrtService& api;
    Handle session{nullptr, nullptr};

    State(std::shared_ptr<Runtime> rt, const Options& options, const wchar_t* path, std::span<const std::byte> buffer)
        : runtime(std::move(rt)), api(*runtime->state_->api) {
        const VocOrtOptions cfg{path, buffer.data(), buffer.size(), options.profile.c_str(),
                                static_cast<int>(options.provider), options.adapter, options.intra_threads};
        VocOrtError error{};
        session = Handle(api.open(runtime->state_->env.get(), &cfg, &error), api.close);
        require(bool(session), error);
    }

    std::vector<std::string> text(bool inputs, const char* key = nullptr) const {
        std::vector<std::string> result;
        const auto receive = [](void* context, const char* value) noexcept -> int {
            try {
                static_cast<std::vector<std::string>*>(context)->emplace_back(value);
                return 1;
            } catch (...) { return 0; }
        };
        VocOrtError error{};
        require(api.text(session.get(), inputs, key, receive, &result, &error) != 0, error);
        return result;
    }
};
Session::Session(std::shared_ptr<Runtime> rt, const std::filesystem::path& path, const Options& options)
    : state_(std::make_unique<State>(std::move(rt), options, path.c_str(), std::span<const std::byte>{})) {}
Session::Session(std::shared_ptr<Runtime> rt, std::span<const std::byte> buffer, const Options& options)
    : state_(std::make_unique<State>(std::move(rt), options, nullptr, buffer)) {}
Session::~Session() = default;
std::vector<std::string> Session::input_names() const { return state_->text(true); }
std::vector<std::string> Session::output_names() const { return state_->text(false); }
std::string Session::metadata(const char* key) const { return state_->text(false, key).at(0); }
TensorInfo Session::input_info(std::size_t index) const {
    TensorInfo info{};
    const auto receive = [](void* context, const VocOrtOutput* view) noexcept -> int {
        try {
            *static_cast<TensorInfo*>(context) = describe(*view);
            return 1;
        } catch (...) { return 0; }
    };
    VocOrtError error{};
    require(state_->api.input_info(state_->session.get(), index, receive, &info, &error) != 0, error);
    return info;
}
std::vector<Value> Session::run(std::span<const char* const> inputs, std::span<const TensorInput> tensors,
                                std::span<const char* const> outputs) const {
    if (inputs.size() != tensors.size()) throw std::invalid_argument("ONNX 输入名称和张量数量不符");
    std::vector<VocOrtInput> data;
    data.reserve(tensors.size());
    for (const auto& t : tensors)
        data.push_back({t.data, t.bytes, t.shape.data(), t.shape.size(), static_cast<std::int32_t>(t.type)});
    std::vector<VocOrtOutput> views(outputs.size());
    VocOrtError error{};
    auto* raw = state_->api.run(state_->session.get(), inputs.data(), data.data(), data.size(),
                                outputs.data(), views.data(), views.size(), &error);
    require(raw != nullptr, error);
    std::shared_ptr<void> owner(raw, state_->api.release_outputs);
    std::vector<Value> result;
    result.reserve(views.size());
    for (const auto& view : views)
        result.push_back(Value(std::make_unique<Value::State>(Value::State{state_->runtime, owner, view})));
    return result;
}
} // namespace voc::onnxruntime
