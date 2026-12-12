module;
#include <torch/types.h>

#include <ATen/Functions.h>
#include <onnxruntime_c_api.h>


module voc.models.uvr.foxjoy.uvr_foxjoy;
import std;
import voc.models.detail.audio_batch;
import voc.inference.backends.onnxruntime;
import gsv.paths;
import gsv.utf8.paths;
import gsv.torch_environment;

extern "C++" {
namespace gsv::train {
namespace {

using torch::Tensor;
constexpr std::int64_t kFft = 6144;
constexpr std::int64_t kHop = 1024;
constexpr std::int64_t kFrames = 512;
constexpr std::int64_t kBins = 3072;
constexpr std::int64_t kTrim = kFft / 2;
constexpr std::int64_t kWindow = kHop * (kFrames - 1);
constexpr std::int64_t kValid = kWindow - 2 * kTrim;
constexpr std::int64_t kMargin = 44100;
constexpr std::int64_t kSegment = 15 * kMargin;

std::shared_ptr<voc::onnxruntime::Runtime> load_runtime(std::string_view device) {
    using voc::onnxruntime::Runtime;
    if (device == "dml") return Runtime::directml("gsv_foxjoy");
    if (device == "cuda") {
        if (const auto* path = std::getenv("GSV_ORT_DLL"); path && *path)
            return Runtime::load(utf8::to_path(path), "gsv_foxjoy");
        throw std::runtime_error("FoxJoy CUDA 需要用 GSV_ORT_DLL 指定 CUDA 版 ONNX Runtime");
    }
    return Runtime::cpu("gsv_foxjoy");
}

voc::onnxruntime::Options session_options(std::string_view device) {
    using voc::onnxruntime::Provider;
    const auto provider = device == "cuda" ? Provider::Cuda :
                          device == "dml" ? Provider::DirectMl : Provider::DefaultCpu;
    return {.provider = provider, .intra_threads = std::max(1, model::cpu_thread_count())};
}
} // namespace

struct FoxJoy::Model {
    Model(const std::filesystem::path& weights, std::string_view device)
        : session(load_runtime(device), weights, session_options(device)) {
        auto inputs = session.input_names();
        auto outputs = session.output_names();
        if (inputs.size() != 1 || outputs.size() != 1)
            throw std::invalid_argument("FoxJoy 模型需要一个输入和一个输出");
        in_name = std::move(inputs.front());
        out_name = std::move(outputs.front());
        const auto type = session.input_info(0);
        const auto& dims = type.shape;
        if (dims.size() != 4 || (dims[0] != 1 && dims[0] != -1) || dims[1] != 4 || dims[2] != kBins ||
            dims[3] != kFrames || type.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::invalid_argument("权重与 FoxJoy 频谱形状不匹配");
        }
        window = torch::hann_window(kFft, torch::kFloat32);
    }

    Tensor predict(Tensor spectrum) {
        constexpr std::array<std::int64_t, 4> dims{1, 4, kBins, kFrames};
        const voc::onnxruntime::TensorInput tensor{spectrum.data_ptr<float>(), spectrum.nbytes(), dims,
                                                   ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};
        const char* inputs[] = {in_name.c_str()};
        const char* outputs[] = {out_name.c_str()};
        auto result = session.run(inputs, std::span(&tensor, 1), outputs);
        const auto info = result.front().info();
        if (!std::ranges::equal(info.shape, dims) || info.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            throw std::runtime_error("FoxJoy 输出频谱形状或精度不正确");
        return torch::from_blob(result.front().data(), dims, torch::kFloat32).clone();
    }

    Tensor process_segment(const Tensor& stereo, std::stop_token stop) {
        const auto length = stereo.size(1);
        const auto padding = kValid - length % kValid;
        const auto padded = torch::constant_pad_nd(stereo, {kTrim, kTrim + padding}, 0);
        auto output = torch::empty_like(stereo);
        for (std::int64_t start = 0; start < length; start += kValid) {
            detail::check_audio_batch_stop(stop);
            const auto wave = padded.slice(1, start, start + kWindow);
            const auto spec = torch::stft(wave, kFft, kHop, kFft, window, true, "reflect", false, true, true);
            const auto parts = torch::view_as_real(spec).permute({0, 3, 1, 2}).reshape({1, 4, kBins + 1, kFrames});
            auto band = parts.slice(2, 0, kBins).contiguous();
            const auto positive = predict(band);
            detail::check_audio_batch_stop(stop);
            const auto estimated = (positive - predict(-band)) * 0.5;
            const auto restored = torch::constant_pad_nd(estimated, {0, 0, 0, 1}, 0)
                                      .reshape({2, 2, kBins + 1, kFrames}).permute({0, 2, 3, 1}).contiguous();
            const auto time = torch::istft(torch::view_as_complex(restored), kFft, kHop, kFft, window);
            const auto valid = std::min(length - start, kValid);
            output.slice(1, start, start + valid).copy_(time.slice(1, kTrim, kTrim + valid));
        }
        return output;
    }

    voc::onnxruntime::Session session;
    std::string in_name;
    std::string out_name;
    Tensor window;
};

FoxJoy::FoxJoy(const std::filesystem::path& weights, std::string_view device)
    : model_(std::make_unique<Model>(weights, device)) {}

FoxJoy::~FoxJoy() = default;

Tensor FoxJoy::reverb(const Tensor& stereo, std::stop_token stop) const {
    const auto length = stereo.size(1);
    auto reverberation = torch::empty_like(stereo);
    for (std::int64_t start = 0; start < length; start += kSegment) {
        detail::check_audio_batch_stop(stop);
        const auto left = start == 0 ? 0 : kMargin;
        const auto end = std::min(start + kSegment + kMargin, length);
        const auto quantity = end == length ? length - start : kSegment;
        const auto relative = model_->process_segment(stereo.slice(1, start - left, end), stop);
        reverberation.slice(1, start, start + quantity).copy_(relative.slice(1, left, left + quantity));
        if (end == length) break;
    }
    return reverberation;
}

} // namespace gsv::train

} // extern "C++"
