#include "local.h"
#include <onnxruntime_c_api.h>
#include <cpu_provider_factory.h>
#include <cstdio>
#ifdef VOC_GPU_HAS_ONNXRUNTIME
extern "C" OrtStatus* ORT_API_CALL OrtSessionOptionsAppendExecutionProvider_DML(OrtSessionOptions*, int);
#endif

import std;
import voc.inference.backends.onnxruntime;
import voc.inference.backends.onnxruntime.native;
#ifndef VOC_GPU_HAS_ONNXRUNTIME
import voc.inference.service.runtime;
#endif

namespace {
namespace ort = voc::onnxruntime;
namespace engine = voc::onnxruntime::native;

struct Environment {
#ifndef VOC_GPU_HAS_ONNXRUNTIME
    voc::gpu::RuntimeLibrary external;
#endif
    std::shared_ptr<engine::Runtime> runtime;
};
struct Outputs {
    std::vector<engine::Value> values;
    std::vector<ort::TensorInfo> info;
};

template<class F>
auto guarded(VocOrtError* error, F action) noexcept -> decltype(action()) {
    try {
        return action();
    } catch (const std::exception& e) {
        if (error) std::snprintf(error->message, sizeof(error->message), "%s", e.what());
    } catch (...) {
        if (error) std::snprintf(error->message, sizeof(error->message), "ONNX Runtime service failure");
    }
    return {};
}

void* create(const char* id, VocOrtError* error) noexcept {
    return guarded(error, [&] {
        auto env = std::make_unique<Environment>();
        engine::Bindings bindings{&OrtGetApiBase, &OrtSessionOptionsAppendExecutionProvider_CPU};
#ifdef VOC_GPU_HAS_ONNXRUNTIME
        bindings.dml = &OrtSessionOptionsAppendExecutionProvider_DML;
#endif
        env->runtime = engine::Runtime::create(bindings, id);
        return env.release();
    });
}

void* open_session(void* env, const VocOrtOptions* cfg, VocOrtError* error) noexcept {
    return guarded(error, [&] {
        const auto& rt = static_cast<Environment*>(env)->runtime;
        if (cfg->provider < 0 || cfg->provider > static_cast<int>(ort::Provider::Cuda))
            throw std::invalid_argument("未知的 ONNX 设备");
        ort::Options opts{static_cast<ort::Provider>(cfg->provider), cfg->adapter, cfg->threads, cfg->profile};
        if (cfg->path) return new engine::Session(rt, std::filesystem::path(cfg->path), opts);
        const std::span model(static_cast<const std::byte*>(cfg->model), cfg->model_bytes);
        return new engine::Session(rt, model, opts);
    });
}

int text(void* handle, int inputs, const char* key, VocOrtTextSink sink, void* context, VocOrtError* error) noexcept {
    return guarded(error, [&] {
        const auto& session = *static_cast<engine::Session*>(handle);
        if (key) return sink(context, session.metadata(key).c_str());
        for (const auto& name : inputs ? session.input_names() : session.output_names())
            if (!sink(context, name.c_str())) return 0;
        return 1;
    });
}

VocOrtOutput describe(const ort::TensorInfo& info, void* data) noexcept {
    return {data, info.shape.data(), info.shape.size(), info.elements, static_cast<std::int32_t>(info.type)};
}
int input_info(void* handle, std::size_t index, VocOrtShapeSink sink, void* context, VocOrtError* error) noexcept {
    return guarded(error, [&] {
        const auto info = static_cast<engine::Session*>(handle)->input_info(index);
        const auto view = describe(info, nullptr);
        return sink(context, &view);
    });
}

void* run(void* handle, const char* const* names, const VocOrtInput* inputs, std::size_t count,
          const char* const* outputs, VocOrtOutput* views, std::size_t n, VocOrtError* error) noexcept {
    return guarded(error, [&] {
        std::vector<ort::TensorInput> tensors;
        tensors.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& t = inputs[i];
            tensors.push_back({t.data, t.bytes, {t.shape, t.rank}, static_cast<ONNXTensorElementDataType>(t.type)});
        }
        auto result = std::make_unique<Outputs>();
        result->values = static_cast<engine::Session*>(handle)->run({names, count}, tensors, {outputs, n});
        result->info.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            auto& value = result->values.at(i);
            result->info.push_back(value.info());
            views[i] = describe(result->info.back(), value.data());
        }
        return result.release();
    });
}

const VocOrtService service{
    VOC_ORT_SERVICE_ABI, sizeof(VocOrtService), create,
    [](void* p) { delete static_cast<Environment*>(p); },
    [](void* p) { return static_cast<Environment*>(p)->runtime->version().c_str(); },
    [](void* p) -> int { return static_cast<Environment*>(p)->runtime->supports_directml(); },
    open_session, [](void* p) { delete static_cast<engine::Session*>(p); },
    text, input_info, run, [](void* p) { delete static_cast<Outputs*>(p); }
};
} // namespace

#ifdef VOC_GPU_HAS_ONNXRUNTIME
extern "C" __declspec(dllexport) const VocOrtService* voc_ort_service_query(std::uint32_t abi) noexcept {
    return abi == VOC_ORT_SERVICE_ABI ? &service : nullptr;
}
#else
const VocOrtService& voc_ort_cpu_service() noexcept { return service; }

// Explicit external ORT SDK overrides never cross the project plugin ABI.
void* voc_ort_external_runtime(const char* id, const wchar_t* path) {
    auto env = std::make_unique<Environment>();
    auto& library = env->external;
    library = voc::gpu::RuntimeLibrary::external_ort(path);
    engine::Bindings api;
    api.base = library.symbol<decltype(api.base)>("OrtGetApiBase");
    api.cpu = library.symbol<decltype(api.cpu)>("OrtSessionOptionsAppendExecutionProvider_CPU");
    api.dml = library.symbol<decltype(api.dml)>("OrtSessionOptionsAppendExecutionProvider_DML");
    env->runtime = engine::Runtime::create(api, id);
    return env.release();
}
#endif
