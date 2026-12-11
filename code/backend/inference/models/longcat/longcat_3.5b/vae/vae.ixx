module;
#include <ATen/Tensor.h>

export module tvlib.longcat.vae;
import std;

extern "C++" { namespace torch::jit { struct Module; } }

export extern "C++" {
namespace tvlib::detail {
class Vae {
public:
    void load(const std::filesystem::path& models, const std::string& encoder);
    at::Tensor encode(const at::Tensor& waveform) const;
    at::Tensor decode(const at::Tensor& latent) const;

private:
    std::shared_ptr<torch::jit::Module> encoder_;
    std::shared_ptr<torch::jit::Module> decoder_;
};
}
}
