module;

#include <torch/types.h>

module rvc.models.dml;
import std;
import rvc.models.synthesizer;
import rvc.models.synthesizer_config;

extern "C++" {
namespace rvc::models::dml {

std::expected<std::shared_ptr<DmlBackend>, std::string> DmlBackend::load(
    const DmlOptions& options, std::shared_ptr<const Synthesizer> model) {
    try {
        if (!model) return std::unexpected("DirectML 需要已加载的原始模型");
        AssetResolveOptions resolve;
        resolve.allow_generated_net_g = true;
        resolve.require_rmvpe = options.require_rmvpe;
        resolve.onnx_dir = options.onnx_dir;
        resolve.rvc_root = options.rvc_root;
        resolve.model_path = options.model_path;
        auto paths = resolve_assets(resolve);
        if (!paths) return std::unexpected(paths.error());
        const auto& config = model->config();
        if (!paths->net_g_onnx.empty()) return load(options, config);
        NetGSignature signature;
        signature.version = config.version;
        signature.f0 = config.if_f0;
        signature.sample_rate = config.sr;
        signature.n_spk = config.spk_embed_dim;
        signature.inter_channels = config.inter_channels;
        signature.text_channels = config.text_channels();
        signature.upsample_rate_product = std::accumulate(config.upsample_rates.begin(), config.upsample_rates.end(),
                                                         int64_t{1}, std::multiplies<>{});
        auto backend = load_graphs(options, *paths, signature);
        if (!backend) return backend;
        auto networks = model->directml_networks(**backend);
        (*backend)->set_checkpoint_forward(
            [model = std::move(model), networks = std::move(networks)](
                const torch::Tensor& phone, const torch::Tensor& phone_lengths,
                const torch::Tensor& pitch, const torch::Tensor& pitchf, const torch::Tensor& sid,
                const torch::Tensor& z_noise, const torch::Tensor& src_noise) {
                Synthesizer::InferOptions inputs;
                inputs.noise = z_noise;
                inputs.source_noise = src_noise;
                inputs.directml = &networks;
                return model->infer(phone, phone_lengths, pitch, pitchf, sid, inputs);
            });
        return backend;
    } catch (const std::exception& error) {
        return std::unexpected(std::string("DirectML 检查点加载失败：") + error.what());
    }
}

} // namespace rvc::models::dml
}
