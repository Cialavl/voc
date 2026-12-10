#include "lib/inference/models/ct_transformer/punctuation/asr_punctuation.h"

#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"

#include <windows.h>

#include <cstdint>
#include <stdexcept>
#include <system_error>

namespace voc::vocsp {
namespace {

// The stable offline punctuation subset of sherpa-onnx/c-api/c-api.h.
struct PunctuationModelConfig {
    const char* ct_transformer;
    std::int32_t num_threads;
    std::int32_t debug;
    const char* provider;
};
struct PunctuationConfig { PunctuationModelConfig model; };
struct PunctuationHandle;

std::filesystem::path backend_path() {
    return to_path(exe_directory()) / L"funasr" / L"punc" / L"sherpa-onnx-c-api.dll";
}

template <typename Function>
Function symbol(HMODULE module, const char* name) {
    const auto function = reinterpret_cast<Function>(GetProcAddress(module, name));
    if (!function) throw std::runtime_error(std::string("原生 CT-Transformer 缺少接口 ") + name);
    return function;
}

} // namespace

struct AsrPunctuation::Impl {
    using Destroy = void (*)(const PunctuationHandle*);
    using Restore = const char* (*)(const PunctuationHandle*, const char*);
    using FreeText = void (*)(const char*);
    HMODULE module = nullptr;
    const PunctuationHandle* handle = nullptr;
    Destroy destroy = nullptr;
    Restore restore = nullptr;
    FreeText free_text = nullptr;

    ~Impl() {
        if (handle) destroy(handle);
        if (module) FreeLibrary(module);
    }
};

AsrPunctuation::AsrPunctuation(const std::filesystem::path& model) : impl_(std::make_unique<Impl>()) {
    impl_->module = LoadLibraryExW(backend_path().c_str(), nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!impl_->module) throw std::system_error(GetLastError(), std::system_category(), "加载原生 CT-Transformer 依赖");
    const auto create = symbol<const PunctuationHandle* (*)(const PunctuationConfig*)>(
        impl_->module, "SherpaOnnxCreateOfflinePunctuation");
    impl_->destroy = symbol<Impl::Destroy>(impl_->module, "SherpaOnnxDestroyOfflinePunctuation");
    impl_->restore = symbol<Impl::Restore>(impl_->module, "SherpaOfflinePunctuationAddPunct");
    impl_->free_text = symbol<Impl::FreeText>(impl_->module, "SherpaOfflinePunctuationFreeText");
    const auto path = wide_to_utf8(std::filesystem::absolute(model).wstring());
    const PunctuationConfig config{{path.c_str(), 2, 0, "cpu"}};
    impl_->handle = create(&config);
    if (!impl_->handle) throw std::runtime_error("无法加载达摩 CT-Transformer 标点权重");
}

AsrPunctuation::~AsrPunctuation() = default;

std::string AsrPunctuation::restore(const std::string& text) const {
    if (text.empty()) return {};
    const std::unique_ptr<const char, Impl::FreeText> result(impl_->restore(impl_->handle, text.c_str()), impl_->free_text);
    if (!result || !*result.get() || !is_valid_utf8(result.get())) {
        throw std::runtime_error("CT-Transformer 未返回有效标点文本");
    }
    return result.get();
}

bool punctuation_runtime_available() {
    return std::filesystem::is_regular_file(backend_path());
}

} // namespace voc::vocsp
