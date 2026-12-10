#pragma once

#include <ATen/core/Tensor.h>
#include <optional>

namespace torch::jit { struct Module; }

namespace gsv::pipeline {

// Install the request-controlled SDPA operator before a CUDA T2S module is run.
void configure_t2s_attention(torch::jit::Module& module);
at::Tensor t2s_attention(const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
                         const std::optional<at::Tensor>& mask, double dropout = 0.0, bool causal = false,
                         std::optional<double> scale = {}, bool grouped_query = false);

class T2SAttentionScope {
public:
    explicit T2SAttentionScope(bool use_flash_attention);
    ~T2SAttentionScope();
    T2SAttentionScope(const T2SAttentionScope&) = delete;
    T2SAttentionScope& operator=(const T2SAttentionScope&) = delete;

private:
    bool previous_;
};

}
