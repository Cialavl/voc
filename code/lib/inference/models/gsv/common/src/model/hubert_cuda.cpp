#include "model/hubert_cuda.hpp"
#include "model/native_cuda_pipe.hpp"
#include <mutex>

namespace gsv::model {
struct HubertCuda::Impl {
    NativeCudaPipe pipe;
    bool half;
    std::mutex mutex;
    Impl(const std::filesystem::path& file, int index, bool precision, const std::filesystem::path& vq)
        : pipe(HubertCuda::executable(),file,index,precision,vq), half(precision) {}
};
std::filesystem::path HubertCuda::executable() { return NativeCudaPipe::executable(L"gsv_hubert_cuda.exe"); }
HubertCuda::HubertCuda(const std::filesystem::path& model, int index, bool half, const std::filesystem::path& vq)
    : impl_(std::make_unique<Impl>(model,index,half,vq)) {
    const auto ready = impl_->pipe.header();
    if (ready.channels || ready.frames != hubert_wire::version) throw std::runtime_error("incompatible native HuBERT runtime");
}
HubertCuda::~HubertCuda() = default;

torch::Tensor HubertCuda::forward(const torch::Tensor& wave, bool promote_half, torch::Tensor* codes) {
    std::lock_guard lock(impl_->mutex);
    auto input = wave.to(torch::kCPU, torch::kFloat32).contiguous();
    if (input.dim() != 2 || input.size(0) != 1 || !input.numel() || input.numel() > INT32_MAX)
        throw std::invalid_argument("HuBERT expects a single 16 kHz waveform");
    hubert_wire::Request request{input.numel(), promote_half, codes != nullptr};
    impl_->pipe.send(&request, sizeof(request));
    impl_->pipe.send(input.data_ptr(), input.nbytes());
    const auto result = impl_->pipe.header();
    if (result.channels < 1 || result.channels > 4096 || result.frames < 1 || result.frames > input.numel())
        throw std::runtime_error("invalid native HuBERT feature shape");
    auto tensor = torch::empty({1,result.channels,result.frames}, impl_->half && !promote_half ? at::kHalf : at::kFloat);
    impl_->pipe.receive(tensor.data_ptr(), tensor.nbytes());
    if (codes) {
        const auto result_codes = impl_->pipe.header();
        if (result_codes.channels != 1 || result_codes.frames < 1 || result_codes.frames > result.frames)
            throw std::runtime_error("invalid native HuBERT VQ output");
        *codes = torch::empty({result_codes.frames}, at::kLong);
        impl_->pipe.receive(codes->data_ptr(), codes->nbytes());
    }
    return tensor;
}
}
