module;
#include <ATen/Tensor.h>

export module tvlib.longcat.dit;
import std;
import tvlib.runtime;
import tvlib.longcat.dit.aoti;

export extern "C++" {
namespace tvlib::detail {
inline constexpr std::int64_t kLatentDim = 64;

// AOT 包尺寸（shape.txt 里的两列）：latent 帧上限 / 文本 token 上限
struct ModelPackage {
    std::string  dir;
    std::int64_t latent_frames = 128;   // LT
    std::int64_t text_tokens   = 128;   // TL
};

// 内编静态 AOTI 模型（dit/aoti_static/）的固定尺寸：与导出包 shape.txt 必须一致
inline constexpr std::int64_t kStaticAotiLatentFrames = 256;
inline constexpr std::int64_t kStaticAotiTextTokens = 256;

ModelPackage find_dit_package(const std::string& models_dir, const Events& events);

class DitRunner {
public:
    DitRunner(const ModelPackage& package, const Events& events);
    at::Tensor predict(const at::Tensor& latent, const at::Tensor& embedding, const at::Tensor& text_length,
                       const at::Tensor& time, const at::Tensor& generation_mask, const at::Tensor& text_mask,
                       const at::Tensor& context);

private:
    std::unique_ptr<AotiStaticRunner> runner_;
    bool use_8_args_ = false;
};
}
}
