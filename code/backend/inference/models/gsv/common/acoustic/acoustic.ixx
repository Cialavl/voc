module;
#include <torch/types.h>

export module gsv.acoustic;
import std;
import gsv;
import gsv.model.api;

export extern "C++" {

namespace gsv::pipeline {

bool use_static_cfm_conditioning(const CacheDitOptions& options);

std::int64_t cache_dit_front_blocks(const CacheDitOptions& options, std::int64_t steps,
                                    std::string_view model_version);

class CachedCfm {
public:
    CachedCfm(torch::jit::Module& module, std::int64_t exported_steps,
              double exported_guidance, double temperature);
    ~CachedCfm();
    torch::Tensor run(const torch::Tensor& mu, const torch::Tensor& lengths,
                      const torch::Tensor& prompt, const torch::Tensor& noise,
                      const CacheDitOptions& options, std::int64_t front_blocks,
                      std::int64_t steps, double guidance);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gsv::pipeline

namespace gsv::pipeline {
inline constexpr std::int64_t kMelBins = 100;
torch::Tensor normalize_codes_3d(const torch::Tensor& codes);
torch::Tensor denormalize_spec(const torch::Tensor& normalized);
void require_mel_shape(const torch::Tensor& mel, const char* who);
void require_feature(const torch::Tensor& feature, const char* who);

torch::Tensor encode_acoustic_features(model::ScriptModule& encp, const torch::Tensor& codes,
                                       const torch::Tensor& phones, const torch::Tensor& ge, double speed);
torch::Tensor encode_acoustic_features(model::ScriptModule& s1, model::ScriptModule& bridge,
                                       model::ScriptModule& s2, const torch::Tensor& codes,
                                       const torch::Tensor& phones, const torch::Tensor& ge, double speed);
}

}
