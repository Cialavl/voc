module;
#include <torch/types.h>

#include "backend/inference/backends/torch/training/parallel.h"

module voc.compute.rvc;
import std;
import rvc.train.api;
import rvc.io;
import rvc.index.api;

namespace voc::compute {
ModelMeta read_model_meta(const std::string& path) {
    ModelMeta meta;
    auto checkpoint = rvc::io::load_checkpoint(path);
    if (!checkpoint) return meta;
    // P1-3：支持官方 download 布局（{'model': ...}，无 config、float16），从权重推断
    // version/sr/f0/config；savee 布局直接读 metadata。归一化失败时回退旧 metadata 逻辑。
    auto info = rvc::train::normalize_training_base(*checkpoint, path);
    if (info) {
        meta.sample_rate = static_cast<int>(info->sample_rate);
        meta.if_f0 = static_cast<int>(info->if_f0);
        meta.version = info->version;
        meta.layout_note = info->layout_note;
        meta.download_layout = info->download_layout;
        return meta;
    }
    const auto get_int = [&](const char* key) -> int64_t {
        const auto it = checkpoint->metadata.find(key);
        if (it == checkpoint->metadata.end()) return -1;
        try {
            return it->second.as_int();
        } catch (...) {
            return -1;
        }
    };
    const auto get_string = [&](const char* key) -> std::string {
        const auto it = checkpoint->metadata.find(key);
        if (it == checkpoint->metadata.end()) return {};
        try {
            return it->second.as_string();
        } catch (...) {
            return {};
        }
    };
    if (const int64_t sr = get_int("sr"); sr > 0) meta.sample_rate = static_cast<int>(sr);
    if (const int64_t f0 = get_int("f0"); f0 >= 0) meta.if_f0 = static_cast<int>(f0);
    if (const std::string version = get_string("version"); !version.empty()) meta.version = version;
    return meta;
}

std::expected<rvc::train::DatasetSummary, std::string> RvcSession::prepare(
    const rvc::train::DatasetPlan& plan, rvc::train::DatasetStage stage, const rvc::train::DatasetLog& log) const {
    rvc::train::DatasetOptions options{plan};
    if (cuda_) options.device = torch::Device(torch::kCUDA, 0);
    if (stage == rvc::train::DatasetStage::All) return rvc::train::build_dataset(options, {}, log);
    return rvc::train::run_dataset_stage(options, stage, log);
}

std::expected<rvc::train::TrainSummary, std::string> RvcSession::train(
    const rvc::train::TrainPlan& plan, const rvc::train::TrainProgressFn& progress,
    const rvc::train::TrainLog& log, std::stop_token stop) const {
    rvc::train::TrainOptions options{plan};
    if (cuda_) options.device = torch::Device(torch::kCUDA, 0);
    if (all_devices_) options.devices = voc::torch_backend::parse_training_devices("all");
    return rvc::train::train(options, progress, log, stop);
}

struct IndexGroup::State {
    torch::Tensor vectors;
    torch::Tensor centroids;
};

IndexGroup::IndexGroup(std::unique_ptr<State> state) : state_(std::move(state)) {}
IndexGroup::IndexGroup(IndexGroup&&) noexcept = default;
IndexGroup::~IndexGroup() = default;

std::vector<IndexGroup> IndexGroup::load(const std::string& manifest, bool multispeaker, std::stop_token stop) {
    const auto count = rvc::train::sample_count(manifest);
    std::vector<torch::Tensor> features;
    std::vector<std::int64_t> speakers;
    features.reserve(count);
    speakers.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (stop.stop_requested()) return {};
        auto sample = rvc::train::load_sample(manifest, i);
        if (!sample || sample->training_repeat || !sample->hubert.numel()) continue;
        features.push_back(sample->hubert.to(torch::kFloat32).contiguous());
        speakers.push_back(sample->speaker_id);
    }
    if (features.empty()) return {};
    std::vector<IndexGroup> groups;
    for (const auto& group : rvc::train::group_index_features(features, speakers, multispeaker)) {
        if (stop.stop_requested()) return {};
        if (!group.features.defined() || !group.features.numel()) continue;
        IndexGroup item(std::make_unique<State>());
        item.speaker_id = group.speaker_id;
        item.state_->vectors = group.features.cpu().contiguous();
        groups.push_back(std::move(item));
    }
    return groups;
}

std::int64_t IndexGroup::rows() const { return state_->vectors.size(0); }
std::int64_t IndexGroup::centers() const { return state_->centroids.defined() ? state_->centroids.size(0) : 0; }

std::expected<void, std::string> IndexGroup::save(const std::filesystem::path& path, std::stop_token stop) {
    auto data = rvc::index::prepare_experiment_features(state_->vectors, path, speaker_id, stop);
    if (!data) return std::unexpected(data.error());
    state_->vectors = std::move(*data);
    return {};
}

std::expected<bool, std::string> IndexGroup::precluster(const rvc::index::PreclusterOptions& options,
                                                        const rvc::index::BuildLog& log) {
    auto data = rvc::index::precluster_features(state_->vectors, options, log);
    if (!data) return std::unexpected(data.error());
    if (data->clustered) state_->vectors = std::move(data->features);
    return data->clustered;
}

std::expected<void, std::string> IndexGroup::restore(const std::filesystem::path& path) {
    auto data = rvc::index::load_trained_centroids(path);
    if (!data) return std::unexpected(data.error());
    state_->centroids = std::move(*data);
    return {};
}

std::expected<void, std::string> IndexGroup::train(const rvc::index::IvfBuildOptions& options,
                                                   const std::filesystem::path& path, const rvc::index::BuildLog& log) {
    auto data = rvc::index::train_ivf(state_->vectors, options, path, log);
    if (!data) return std::unexpected(data.error());
    state_->centroids = std::move(*data);
    return {};
}

std::expected<void, std::string> IndexGroup::build(const std::filesystem::path& path,
    const rvc::index::IvfBuildOptions& options, const rvc::index::BuildLog& log) const {
    return rvc::index::build_ivf_index_from_centroids(state_->vectors, state_->centroids, path, options, log);
}
}
