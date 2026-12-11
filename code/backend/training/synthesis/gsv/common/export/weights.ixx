module;
#include <torch/types.h>

export module gsv.training.weights;
import std;
import gsv.training.gpt;
import gsv.training.gpt.optimizer;
import gsv.training.sovits;

export extern "C++" {

namespace torch::jit { struct Module; }

namespace gsv::train {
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

namespace gsv::train {
struct WeightTensor {
    std::string name;
    torch::Tensor tensor;
};

void write_training_pickle(const std::filesystem::path& path, const c10::IValue& value,
                           std::string_view zip_marker = {});
void export_gpt_weights(const std::filesystem::path& path, torch::jit::Module& model,
                        const c10::IValue& config, const std::string& info);
void export_sovits_lora(const std::filesystem::path& path, std::span<const WeightTensor> parameters,
                        const c10::IValue& config, const S2FinetuneOptions& options, int epoch,
                        std::int64_t step);
void export_sovits_weights(const std::filesystem::path& path, torch::jit::Module& model,
                           const c10::IValue& config, int epoch, std::int64_t step);
}

}
