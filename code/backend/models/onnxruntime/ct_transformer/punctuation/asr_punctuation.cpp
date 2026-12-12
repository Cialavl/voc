module;
#include <onnxruntime_c_api.h>
#include <sherpa-onnx/punctuation.h>
#include <cstdlib>

module voc.models.ct_transformer.punctuation.asr_punctuation;
import std;
import voc.inference.backends.onnxruntime;
import voc.foundation.text;

extern "C++" {
namespace voc::vocsp {
struct AsrPunctuation::Impl {
    std::filesystem::path path;
    bool automatic = false;
    bool gpu = false;
    std::unique_ptr<onnxruntime::Session> session;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::unique_ptr<::sherpa_onnx::Punctuation> processor;

    void open(bool directml) {
        session.reset();
        auto runtime = directml ? onnxruntime::Runtime::directml("punctuation_dml")
                                : onnxruntime::Runtime::cpu("punctuation_cpu");
        onnxruntime::Options options{
            .provider = directml ? onnxruntime::Provider::DirectMl : onnxruntime::Provider::DefaultCpu,
            .intra_threads = 2};
        if (const auto* profile = _wgetenv(L"VOC_PUNCTUATION_PROFILE"); profile && *profile)
            options.profile = profile;
        session = std::make_unique<onnxruntime::Session>(std::move(runtime), path, options);
        inputs = session->input_names();
        outputs = session->output_names();
        if (inputs.size() != 2 || outputs.size() != 1)
            throw std::runtime_error("CT-Transformer 输入或输出数量错误");
        processor = std::make_unique<::sherpa_onnx::Punctuation>(
            session->metadata("tokens"), std::stoi(session->metadata("vocab_size")),
            session->metadata("punctuations"), session->metadata("unk_symbol"));
        gpu = directml;
    }

    static std::vector<float> forward(void* context, std::int32_t* ids, std::int32_t length) {
        auto& self = *static_cast<Impl*>(context);
        const std::array<std::int64_t, 2> shape{1, length};
        const std::array<std::int64_t, 1> scalar{1};
        const std::array<onnxruntime::TensorInput, 2> tensors{{
            {ids, sizeof(*ids) * static_cast<std::size_t>(length), shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32},
            {&length, sizeof(length), scalar, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32}
        }};
        const std::array names{self.inputs[0].c_str(), self.inputs[1].c_str()};
        const std::array result{self.outputs[0].c_str()};
        auto values = self.session->run(names, tensors, result);
        const auto info = values.front().info();
        if (info.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || info.shape.size() != 3 ||
            info.shape[0] != 1 || info.shape[1] != length || info.shape[2] < 1)
            throw std::runtime_error("CT-Transformer 输出维度或数据类型错误");
        const auto* logits = static_cast<const float*>(values.front().data());
        return {logits, logits + info.elements};
    }
};

AsrPunctuation::AsrPunctuation(const std::filesystem::path& model, std::string_view device)
    : impl_(std::make_unique<Impl>()) {
    impl_->path = model;
    if (device == "auto") {
        if (const auto* preference = std::getenv("VOC_PUNCTUATION_DEVICE"); preference && *preference)
            device = preference;
    }
    impl_->automatic = device == "auto";
    if (!impl_->automatic && device != "cpu" && device != "directml")
        throw std::invalid_argument("标点设备应为 auto、cpu 或 directml");
    if (device != "cpu") {
        try {
            impl_->open(true);
            return;
        } catch (const std::exception&) {
            if (!impl_->automatic) throw;
        }
    }
    impl_->open(false);
}
AsrPunctuation::~AsrPunctuation() = default;
bool AsrPunctuation::using_directml() const noexcept { return impl_->gpu; }
std::string AsrPunctuation::restore(const std::string& text) const {
    if (text.empty()) return {};
    const auto run = [&] {
        auto result = impl_->processor->AddPunctuation(text, Impl::forward, impl_.get());
        if (result.empty() || !is_valid_utf8(result)) throw std::runtime_error("CT-Transformer 未返回有效标点文本");
        return result;
    };
    try {
        return run();
    } catch (const std::exception&) {
        if (!impl_->gpu || !impl_->automatic) throw;
        impl_->open(false);
        return run();
    }
}
}
}
