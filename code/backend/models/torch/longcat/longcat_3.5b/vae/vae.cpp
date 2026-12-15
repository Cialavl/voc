module;
#include <torch/script.h>
#include "../../../../../inference/backends/torch/script.h"

module tvlib.longcat.vae;
import std;

extern "C++" {
namespace tvlib::detail {
void Vae::load(const std::filesystem::path& models, const std::string& encoder) {
    encoder_ = std::make_shared<torch::jit::Module>(
        voc::torch_backend::load_script(models / encoder, c10::kCPU));
    decoder_ = std::make_shared<torch::jit::Module>(
        voc::torch_backend::load_script(models / "vae_decoder.pt", c10::kCPU));
}

at::Tensor Vae::encode(const at::Tensor& waveform) const {
    return voc::torch_backend::run_script(*encoder_, "forward", {waveform}).toTensor().slice(2, 0, -3);
}

at::Tensor Vae::decode(const at::Tensor& latent) const {
    return voc::torch_backend::run_script(*decoder_, "forward", {latent}).toTensor();
}
}
}
