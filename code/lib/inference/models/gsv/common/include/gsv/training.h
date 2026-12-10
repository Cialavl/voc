#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <stop_token>
#include <string>

namespace gsv::train {

enum class TrainingKind { S1, S2Lora, S2Full };
enum class TrainingVersion { Turbo, Dev };
enum class AmpMode { Auto, On, Off };
enum class TrainingStage { Features, Loading, Batch, Saving, Published };

std::filesystem::path training_log_directory(const std::filesystem::path& experiment, TrainingKind kind,
                                            TrainingVersion version, int rank);

struct TrainingJobOptions {
    TrainingKind kind = TrainingKind::S1;
    TrainingVersion version = TrainingVersion::Turbo;
    std::filesystem::path dataset, frontend, train_models, sovits_base, output;
    std::filesystem::path resume_from;
    int epochs = 3;
    int batch = 1;
    int save_every = 1;
    int lora_rank = 32;
    int max_steps = 0;
    bool cuda = false;
    AmpMode amp = AmpMode::Auto;
    bool resume = true;
    bool keep_latest = true;
    bool save_weights = true;
    bool grad_checkpointing = false;
    bool dpo = false;
    std::string devices;
};

struct TrainingProgress {
    TrainingStage stage = TrainingStage::Features;
    int epoch = 0, epochs = 0;
    std::size_t batch = 0, batches = 0;
    std::int64_t global_step = 0;
    double loss = 0;
    std::filesystem::path checkpoint, weights;
};

using TrainingProgressFn = std::function<void(const TrainingProgress&)>;

struct TrainingJobResult {
    bool cancelled = false;
    std::filesystem::path checkpoint, weights;
};

// Converts the prepared dataset to training tensors and runs the selected V5 trainer.
// Cancellation is cooperative. Files published at completed save points are retained.
TrainingJobResult run_training_job(const TrainingJobOptions& options, std::stop_token stop = {},
                                   const TrainingProgressFn& progress = {});

} // namespace gsv::train
