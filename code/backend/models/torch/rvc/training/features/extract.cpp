module;
#include <torch/types.h>
#include <boost/json.hpp>

module rvc.training.dataset;
import std;
import rvc.core;
import rvc.core.api;
import rvc.io;
import rvc.models;
import rvc.models.dml;
import rvc.models.dml.dml_assets;
import rvc.models.hubert;
import rvc.models.rmvpe;
import voc.foundation.gpu_adapter;
#include "backend/models/torch/rvc/training/features/extract.h"

extern "C++" {
namespace rvc::train {
using torch::Tensor;
namespace {
namespace json = boost::json;

template<typename T>
T require_feature_model(std::expected<T, std::string> result) {
    if (!result) throw std::runtime_error(result.error());
    return std::move(*result);
}
}

bool normalize_dataset_hubert_input(const DatasetOptions& options) {
    const auto model_path = rvc::core::utf8_path(
        options.hubert_config.empty() ? options.hubert_weights : options.hubert_config);
    if (model_path.empty()) return false;
    const auto path = model_path.parent_path() / "preprocessor_config.json";
    if (!std::filesystem::exists(path)) return false;
    std::ifstream input(path, std::ios::binary);
    const auto config = json::parse(std::string(std::istreambuf_iterator<char>(input), {}));
    const auto* field = config.as_object().if_contains("do_normalize");
    return field ? field->as_bool() : true;
}

std::unique_ptr<rvc::models::HubertModel> load_dataset_hubert(const DatasetOptions& options) {
    auto checkpoint = require_feature_model(rvc::io::load_checkpoint(rvc::core::utf8_path(options.hubert_weights)));
    auto model = require_feature_model(rvc::models::HubertModel::load(
        checkpoint, rvc::core::utf8_path(options.hubert_config)));
    if (!options.device.is_cpu()) model->to(options.device);
    return model;
}

std::unique_ptr<rvc::models::Rmvpe> load_dataset_rmvpe(const DatasetOptions& options) {
    auto checkpoint = require_feature_model(rvc::io::load_checkpoint(rvc::core::utf8_path(options.rmvpe_weights)));
    auto model = require_feature_model(rvc::models::Rmvpe::load(checkpoint));
    if (!options.device.is_cpu()) model->to(options.device);
    return model;
}

std::shared_ptr<rvc::models::dml::DmlBackend> load_dataset_directml(
        const DatasetOptions& options, bool hubert, bool rmvpe, const DatasetLog& log) {
    if (options.directml_adapter < 0 || (!hubert && !rmvpe)) return {};
    rvc::models::dml::DmlOptions device;
    device.adapter_index = options.directml_adapter;
    device.onnx_dir = rvc::core::utf8_path(options.directml_onnx_dir);
    const auto assets = !options.hubert_weights.empty()
        ? rvc::core::utf8_path(options.hubert_weights) : rvc::core::utf8_path(options.rmvpe_weights);
    device.rvc_root = assets.parent_path().parent_path().parent_path();
    auto backend = require_feature_model(rvc::models::dml::DmlBackend::load_features(device, hubert, rmvpe));
    if (backend->info().execution_provider != "dml") {
        throw std::runtime_error("DirectML 特征提取未取得 DirectML 执行提供程序");
    }
    if (log) {
        try {
            log(2, "[dataset] DirectML / " + voc::gpu::adapter_name(device.adapter_index) +
                   " · ORT " + backend->info().ort_version);
        } catch (...) {
            // 日志回调异常不影响特征提取。
        }
    }
    return backend;
}

Tensor extract_dataset_hubert(rvc::models::HubertModel* hubert, rvc::models::dml::DmlBackend* dml,
                              const Tensor& audio16, bool use_v1, bool normalize) {
    Tensor input = audio16;
    if (normalize) {
        const auto centered = audio16.to(torch::kFloat64) - audio16.mean(torch::kFloat64);
        input = (centered / (centered.square().mean() + 1e-5).sqrt()).to(torch::kFloat32);
    }
    auto features = dml ? dml->hubert_features(input, use_v1) : hubert->extract(input, use_v1);
    return features.detach().to(torch::kCPU, torch::kFloat32).squeeze(0).contiguous();
}

std::vector<float> extract_dataset_f0(rvc::models::Rmvpe* rmvpe, rvc::models::dml::DmlBackend* dml,
                                      const Tensor& audio16) {
    if (rmvpe && dml) return rmvpe->decode(dml->rmvpe_salience(rmvpe->extract_mel(audio16)));
    if (rmvpe) return rmvpe->infer_from_audio(audio16);
    const auto samples = rvc::core::to_vector(audio16);
    if (rvc::models::pm::frame_count(static_cast<int64_t>(samples.size()), 16000) <= 0) return {};
    auto values = rvc::models::pm::pitch_ac(samples);
    // Restore the frames lost to the Praat window before interpolating unvoiced frames.
    const auto frame_count = samples.size() / 160;
    if (values.size() < frame_count) {
        const auto left = (frame_count - values.size() + 1) / 2;
        values.insert(values.begin(), left, 0.0F);
        values.resize(frame_count, 0.0F);
    }
    return values;
}
}
}
