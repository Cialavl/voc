#pragma once
// Backend-private Lightning/SoVITS weight export helpers.
// Kept as a plain header (not a module interface): torch::jit / c10::IValue
// types stay inside the Torch training backend implementation. Business option
// structs are mirrored by the plain option views below.
#include <torch/types.h>

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>

#include "../gpt/optimizer.h"

namespace torch::jit { struct Module; }

namespace gsv::train {

struct LightningProgress {
    std::int64_t epoch, batches, epoch_batches, attempted_updates, epoch_updates;
    double lr, previous_lr;
    bool mixed_precision;
    double scale;
    std::int64_t growth_tracker;
};

// Subset of S1FinetuneOptions consumed when publishing a Lightning checkpoint.
// official_quirk mirrors S1LrScheduleMode::kOfficialQuirk.
struct LightningPublishOptions {
    std::filesystem::path out_dir;
    double lr = 0.0, lr_init = 0.0, lr_quirk = 0.0, lr_end = 0.0;
    std::int64_t warmup_steps = 0, decay_steps = 0;
    bool official_quirk = false;
};

void publish_lightning_s1(const LightningPublishOptions& options, const torch::jit::Module& graph,
    const ScaledAdam& optimizer, const c10::IValue& config, const LightningProgress& progress);

struct WeightTensor {
    std::string name;
    torch::Tensor tensor;
};

void write_training_pickle(const std::filesystem::path& path, const c10::IValue& value,
                           std::string_view zip_marker = {});
void export_gpt_weights(const std::filesystem::path& path, torch::jit::Module& model,
                        const c10::IValue& config, const std::string& info);
void export_sovits_lora(const std::filesystem::path& path, std::span<const WeightTensor> parameters,
                        const c10::IValue& config, int lora_rank, std::string_view lora_version, int epoch,
                        std::int64_t step);
void export_sovits_weights(const std::filesystem::path& path, torch::jit::Module& model,
                           const c10::IValue& config, int epoch, std::int64_t step);

}  // namespace gsv::train
