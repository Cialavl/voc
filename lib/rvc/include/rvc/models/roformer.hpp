#pragma once
#include "rvc/models/vr_options.hpp"
#include "rvc/models/legacy_demix_options.hpp"

#include <torch/types.h>
#include <filesystem>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

namespace rvc::models {

class RoformerKernels {
public:
    virtual ~RoformerKernels() = default;
    virtual void set_architecture(bool mel, std::optional<bool> use_half = std::nullopt) = 0;
    virtual torch::Tensor linear(const torch::Tensor& x, const torch::Tensor& weight,
                                 const torch::Tensor& bias) = 0;
    virtual torch::Tensor attention(const torch::Tensor& q, const torch::Tensor& k,
                                    const torch::Tensor& v, double scale) = 0;
    virtual bool retry_float32(const std::exception& error) = 0;
};

struct RoformerOptions {
    int overlap_samples = -1;         // PyMSS overlap in samples. -1 uses the UVR YAML policy.
    int batch_size = 0;               // 0 uses the YAML value.
    bool tta = false;
    std::shared_ptr<RoformerKernels> kernels;
    std::optional<int> chunk_samples;
    std::optional<bool> standardize;
    bool normalize_outputs = false;
    LegacyDemixOptions legacy;
    VrInferenceOptions vr;
    bool pymss_config = false;
    std::optional<int> stem_batch_size;
    std::optional<std::string> mask_mode;
    std::optional<std::string> cuda_attention_backend;
    std::vector<int> cuda_device_ids;
    std::optional<std::string> model_dtype;
};

struct RoformerStem {
    std::string name;
    torch::Tensor audio;
};

class Roformer {
public:
    Roformer(const std::filesystem::path& weights, const std::filesystem::path& config,
             torch::Device device, RoformerOptions options = {});
    ~Roformer();

    int sample_rate() const;
    const std::vector<std::string>& instruments() const;
    std::vector<RoformerStem> separate(const torch::Tensor& stereo) const;
    std::vector<RoformerStem> separate(const torch::Tensor& stereo, std::stop_token stop,
        const std::function<void(float)>& progress = {}) const;

private:
    std::vector<RoformerStem> separate_once(const torch::Tensor&, std::stop_token,
        const std::function<void(float)>&) const;
    struct Model;
    std::unique_ptr<Model> model_;
    bool tta_ = false;
};

} // namespace rvc::models
