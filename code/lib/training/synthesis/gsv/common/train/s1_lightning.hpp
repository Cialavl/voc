#pragma once
#include "train/scaled_adam.hpp"
#include <filesystem>
#include <torch/script.h>
#include <unordered_map>

namespace gsv::train {
struct LightningS1Checkpoint {
    std::int64_t epochs = 0, batches = 0, updates = 0, scheduler_steps = 0;
    double lr = 0.;
    double grad_scale = 1.;
    bool scaled = false;
    std::int64_t growth_tracker = 0;
    std::unordered_map<std::string, torch::Tensor> model;
    ScaledAdamState optimizer;
};
LightningS1Checkpoint read_lightning_s1(const std::filesystem::path& path,
    const torch::jit::Module& graph, const std::vector<TrainableParameter>& trainables);

struct S1FinetuneOptions;
struct LightningProgress {
    std::int64_t epoch, batches, epoch_batches, attempted_updates, epoch_updates;
    double lr, previous_lr;
    bool mixed_precision;
    double scale;
    std::int64_t growth_tracker;
};
void publish_lightning_s1(const S1FinetuneOptions& options, const torch::jit::Module& graph,
    const ScaledAdam& optimizer, const c10::IValue& config, const LightningProgress& progress);
}
