#include "model/acoustic_cuda.hpp"
#include <torch/serialize.h>

namespace gsv::model {
bool AcousticCuda::available(const std::filesystem::path &dir) {
    return std::filesystem::is_regular_file(NativeCudaPipe::executable(L"gsv_acoustic_cuda.exe")) &&
           std::filesystem::is_regular_file(dir / "refprep_stock_fp16.pt") &&
           std::filesystem::is_regular_file(dir / "cfm_stock_fp16.pt");
}
AcousticCuda::AcousticCuda(const std::filesystem::path &dir, int index)
    : pipe_(NativeCudaPipe::executable(L"gsv_acoustic_cuda.exe"), dir, index, true) {
    const auto ready = pipe_.header();
    if (ready.channels || ready.frames != 1)
        throw std::runtime_error("Incompatible native V5 acoustic runtime");
}
std::vector<at::Tensor> AcousticCuda::run(AcousticStage stage, std::vector<at::Tensor> inputs, double speed) {
    for (auto &t : inputs)
        t = t.cpu().contiguous();
    auto bytes = torch::pickle_save(c10::ivalue::Tuple::create({c10::List<at::Tensor>(inputs), speed}));
    const hubert_wire::Response request{static_cast<int64_t>(stage), static_cast<int64_t>(bytes.size())};
    pipe_.send(&request, sizeof(request));
    pipe_.send(bytes.data(), bytes.size());
    const auto reply = pipe_.header();
    if (reply.channels || reply.frames <= 0 || reply.frames > INT32_MAX)
        throw std::runtime_error("Invalid native acoustic reply");
    bytes.resize(static_cast<size_t>(reply.frames));
    pipe_.receive(bytes.data(), bytes.size());
    return torch::pickle_load(bytes).toTensorList().vec();
}
} // namespace gsv::model
