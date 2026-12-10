#pragma once
#include <torch/types.h>
#include <filesystem>
#include <memory>

namespace gsv::model {
class HubertCuda {
public:
    static std::filesystem::path executable();
    HubertCuda(const std::filesystem::path& model, int device_index, bool half,
               const std::filesystem::path& vq = {});
    ~HubertCuda();
    torch::Tensor forward(const torch::Tensor& wave, bool promote_half = false, torch::Tensor* codes = nullptr);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
