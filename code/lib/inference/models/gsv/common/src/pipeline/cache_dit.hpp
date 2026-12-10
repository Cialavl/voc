#pragma once

#include "gsv/cache_dit.h"

#include <torch/script.h>

#include <memory>
#include <string_view>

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
