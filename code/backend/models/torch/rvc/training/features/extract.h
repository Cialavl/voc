#pragma once

// Private declaration header for the rvc.training.dataset implementation units
// (dataset.cpp, features/extract.cpp).
//
// Include in module purview of rvc.training.dataset after the global module
// fragment's Torch include and the module's imports (rvc.models.hubert,
// rvc.models.rmvpe, rvc.models.dml, std). The declarations below attach to
// rvc.training.dataset and are not exported.

namespace rvc::train {
bool normalize_dataset_hubert_input(const DatasetOptions& options);
std::unique_ptr<rvc::models::HubertModel> load_dataset_hubert(const DatasetOptions& options);
std::unique_ptr<rvc::models::Rmvpe> load_dataset_rmvpe(const DatasetOptions& options);
std::shared_ptr<rvc::models::dml::DmlBackend> load_dataset_directml(
    const DatasetOptions& options, bool hubert, bool rmvpe, const DatasetLog& log);
torch::Tensor extract_dataset_hubert(rvc::models::HubertModel* hubert, rvc::models::dml::DmlBackend* dml,
                                   const torch::Tensor& audio16, bool use_v1, bool normalize);
std::vector<float> extract_dataset_f0(rvc::models::Rmvpe* rmvpe, rvc::models::dml::DmlBackend* dml,
                                     const torch::Tensor& audio16);
}  // namespace rvc::train
