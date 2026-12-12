module;
#include <torch/types.h>

export module rvc.training.feature_extraction;
import std;
import rvc.training.dataset;
import rvc.models.dml;
import rvc.models.hubert;
import rvc.models.rmvpe;

export extern "C++" {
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
}
}
