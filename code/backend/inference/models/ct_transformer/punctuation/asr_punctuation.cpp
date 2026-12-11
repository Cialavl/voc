module;
#include <sherpa-onnx/c-api/c-api.h>

module voc.models.ct_transformer.punctuation.asr_punctuation;
import std;
import voc.inference.backends.sherpa_onnx;
import voc.foundation.paths;
import voc.foundation.text;

extern "C++" {
namespace voc::vocsp {
namespace {

std::filesystem::path backend_path() {
    return to_path(exe_directory()) / L"funasr" / L"punc" / L"sherpa-onnx-c-api.dll";
}

} // namespace

struct AsrPunctuation::Impl {
    using Destroy = decltype(&SherpaOnnxDestroyOfflinePunctuation);
    using Restore = decltype(&SherpaOfflinePunctuationAddPunct);
    using FreeText = decltype(&SherpaOfflinePunctuationFreeText);
    sherpa_onnx::Runtime runtime{backend_path()};
    const SherpaOnnxOfflinePunctuation* handle = nullptr;
    Destroy destroy = nullptr;
    Restore restore = nullptr;
    FreeText free_text = nullptr;

    ~Impl() {
        if (handle) destroy(handle);
    }
};

AsrPunctuation::AsrPunctuation(const std::filesystem::path& model) : impl_(std::make_unique<Impl>()) {
    auto& runtime = impl_->runtime;
    const auto create = runtime.symbol<decltype(&SherpaOnnxCreateOfflinePunctuation)>("SherpaOnnxCreateOfflinePunctuation");
    impl_->destroy = runtime.symbol<Impl::Destroy>("SherpaOnnxDestroyOfflinePunctuation");
    impl_->restore = runtime.symbol<Impl::Restore>("SherpaOfflinePunctuationAddPunct");
    impl_->free_text = runtime.symbol<Impl::FreeText>("SherpaOfflinePunctuationFreeText");
    const auto path = wide_to_utf8(std::filesystem::absolute(model).wstring());
    SherpaOnnxOfflinePunctuationConfig config{};
    config.model.ct_transformer = path.c_str();
    config.model.num_threads = 2;
    config.model.provider = "cpu";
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
} // extern "C++"
