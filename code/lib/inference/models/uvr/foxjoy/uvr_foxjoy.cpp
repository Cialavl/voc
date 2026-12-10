#include "lib/inference/models/uvr/foxjoy/uvr_foxjoy.hpp"
#include "lib/inference/models/detail/audio_batch.hpp"

#include "core/paths.hpp"
#include "core/utf8.hpp"
#include "model/torch_env.hpp"

#include <ATen/Functions.h>
#include <windows.h>

#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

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

class OrtLibrary {
public:
    OrtLibrary() {
        if (const auto* path = std::getenv("GSV_ORT_DLL"); path && *path) {
            handle_ = LoadLibraryExW(utf8::to_path(path).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        } else {
            const auto adjacent = core::executable_dir() / L"onnxruntime.dll";
            handle_ = LoadLibraryExW(adjacent.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
            if (!handle_) handle_ = LoadLibraryW(L"onnxruntime.dll");
        }
        if (!handle_) throw std::runtime_error("FoxJoy 需要 ONNX Runtime，可用 GSV_ORT_DLL 指定 DLL 路径");
        using GetApiBase = const OrtApiBase*(ORT_API_CALL*)();
        const auto get_base = reinterpret_cast<GetApiBase>(GetProcAddress(handle_, "OrtGetApiBase"));
        const auto* api = get_base ? get_base()->GetApi(17) : nullptr;
        if (!api) {
            FreeLibrary(handle_);
            throw std::runtime_error("FoxJoy 需要 ONNX Runtime 1.17 或更高版本");
        }
        Ort::InitApi(api);
    }

    ~OrtLibrary() { FreeLibrary(handle_); }

    void enable_directml(Ort::SessionOptions& options) const {
        using Append = OrtStatus*(ORT_API_CALL*)(OrtSessionOptions*, int);
        const auto append = reinterpret_cast<Append>(GetProcAddress(handle_, "OrtSessionOptionsAppendExecutionProvider_DML"));
        if (!append) throw std::runtime_error("当前 ONNX Runtime 未提供 DirectML");
        options.DisableMemPattern();
        options.SetExecutionMode(ORT_SEQUENTIAL);
        Ort::ThrowOnError(append(options, 0));
    }

private:
    HMODULE handle_ = nullptr;
};

} // namespace

struct FoxJoy::Model {
    Model(const std::filesystem::path& weights, std::string_view device) {
        env = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "gsv_foxjoy");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(std::max(1, model::cpu_thread_count()));
        if (device == "cuda") {
            OrtCUDAProviderOptions provider{};
            options.AppendExecutionProvider_CUDA(provider);
        } else if (device == "dml") {
            library.enable_directml(options);
        }
        session = Ort::Session(env, weights.c_str(), options);
        if (session.GetInputCount() != 1 || session.GetOutputCount() != 1) {
            throw std::invalid_argument("FoxJoy 模型需要一个输入和一个输出");
        }
        Ort::AllocatorWithDefaultOptions allocator;
        in_name = session.GetInputNameAllocated(0, allocator).get();
        out_name = session.GetOutputNameAllocated(0, allocator).get();
        const auto info = session.GetInputTypeInfo(0);
        const auto type = info.GetTensorTypeAndShapeInfo();
        const auto dims = type.GetShape();
        if (dims.size() != 4 || (dims[0] != 1 && dims[0] != -1) || dims[1] != 4 || dims[2] != kBins ||
            dims[3] != kFrames || type.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::invalid_argument("权重与 FoxJoy 频谱形状不匹配");
        }
        window = torch::hann_window(kFft, torch::kFloat32);
    }

    Tensor predict(Tensor spectrum) {
        constexpr std::array<std::int64_t, 4> dims{1, 4, kBins, kFrames};
        const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto value = Ort::Value::CreateTensor<float>(memory, spectrum.data_ptr<float>(), spectrum.numel(),
                                                      dims.data(), dims.size());
        const char* inputs[] = {in_name.c_str()};
        const char* outputs[] = {out_name.c_str()};
        auto result = session.Run(Ort::RunOptions{nullptr}, inputs, &value, 1, outputs, 1);
        const auto info = result.front().GetTensorTypeAndShapeInfo();
        if (!std::ranges::equal(info.GetShape(), dims) || info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::runtime_error("FoxJoy 输出频谱形状或精度不正确");
        }
        return torch::from_blob(result.front().GetTensorMutableData<float>(), dims, torch::kFloat32).clone();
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

    OrtLibrary library;
    Ort::Env env{nullptr};
    Ort::Session session{nullptr};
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
