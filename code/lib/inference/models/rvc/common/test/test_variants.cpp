// test_variants.cpp —— 全模型变体验证：v1/v2 × 32k/40k/48k × f0/nof0。
//
// 参考数据：rvc_cpp/out/ref/variants/（tools/ref/dump_variants.py 生成）
//   index.json  变体列表（name/version/sample_rate/if_f0/ref_dir）
//   <name>/     逐层张量（feats_x2/z_noise/enc_p_m/logs/z_p/flow_z/net_g_audio/dec_noise_0/
//               pipeline_noise_*/pipeline_pcm16）+ manifest.json
// 共享张量在 rvc_cpp/out/ref（input_16k/hubert_v1/hubert_v2/rmvpe_f0）。
//
// 每个变体验证：逐层 max_abs（enc_p 1e-4、z_p/flow_z 1e-4、audio 1e-3）
// 以及离线 pipeline 端到端 int16 误差（≤32 LSB）。

#include "rvc/io/checkpoint.hpp"
#include "rvc/io/reference_tensor.hpp"
#include "rvc/models/hubert.hpp"
#include "rvc/models/rmvpe.hpp"
#include "rvc/models/synthesizer.hpp"
#include "rvc/pipeline/offline.hpp"
#include "test_util.hpp"

#include <boost/json.hpp>

#include <torch/torch.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::string read_text(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot open " + path.string());
    }
    return std::string((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

torch::Tensor to_int16_like_python(const torch::Tensor& audio) {
    const float audio_max = audio.abs().max().item<float>() / 0.99F;
    float max_int16 = 32768.0F;
    if (audio_max > 1.0F) {
        max_int16 /= audio_max;
    }
    auto scaled = (audio * max_int16).trunc();
    return torch::clamp(scaled, -32768.0, 32767.0).to(torch::kInt64);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    rvc::test::Report report;

    const std::filesystem::path variants_root = "rvc_cpp/out/ref/variants";
    const auto index = boost::json::parse(read_text(variants_root / "index.json")).as_object();
    const auto& entries = index.at("variants").as_array();
    std::printf("[variants] %zu 个变体\n", entries.size());

    auto shared = rvc::test::load_refs("rvc_cpp/out/ref");
    auto hubert_checkpoint = rvc::io::load_checkpoint("assets/hubert_base/pytorch_model.bin");
    auto rmvpe_checkpoint = rvc::io::load_checkpoint("assets/rmvpe/rmvpe.pt");
    if (!hubert_checkpoint || !rmvpe_checkpoint) {
        std::printf("[FATAL] 共享模型加载失败\n");
        return 2;
    }
    auto hubert = rvc::models::HubertModel::load(*hubert_checkpoint, "assets/hubert_base/config.json");
    auto rmvpe = rvc::models::Rmvpe::load(*rmvpe_checkpoint);
    if (!hubert || !rmvpe) {
        std::printf("[FATAL] 共享模型初始化失败\n");
        return 2;
    }

    for (const auto& entry_value : entries) {
        const auto& entry = entry_value.as_object();
        const std::string name(entry.at("name").as_string());
        const std::string ref_dir(entry.at("ref_dir").as_string());
        const int if_f0 = static_cast<int>(entry.at("if_f0").to_number<int64_t>());
        const std::filesystem::path model_path = std::filesystem::path("assets/weights/variants") / (name + ".pth");
        std::printf("\n=== %s (if_f0=%d) ===\n", name.c_str(), if_f0);

        auto checkpoint = rvc::io::load_checkpoint(model_path);
        if (!checkpoint) {
            std::printf("[FAIL] %s: checkpoint: %s\n", name.c_str(), checkpoint.error().c_str());
            return 1;
        }
        auto synthesizer = rvc::models::Synthesizer::load(*checkpoint);
        if (!synthesizer) {
            std::printf("[FAIL] %s: synthesizer: %s\n", name.c_str(), synthesizer.error().c_str());
            return 1;
        }
        auto refs_loaded = rvc::io::load_reference_set(variants_root / ref_dir);
        if (!refs_loaded) {
            std::printf("[FAIL] %s: refs: %s\n", name.c_str(), refs_loaded.error().c_str());
            return 1;
        }
        const auto& refs = *refs_loaded;

        const auto feats_x2 = refs.at("feats_x2");
        const auto lengths = torch::tensor({feats_x2.size(1)}, torch::TensorOptions().dtype(torch::kInt64));
        const auto sid = torch::tensor({0}, torch::TensorOptions().dtype(torch::kInt64));
        torch::Tensor pitch;
        torch::Tensor pitchf;
        if (if_f0 != 0) {
            pitch = refs.at("pitch");
            pitchf = refs.at("pitchf");
        }
        rvc::models::Synthesizer::InferOptions infer_options;
        infer_options.noise = refs.at("z_noise");
        if (refs.contains("dec_noise_0")) {
            infer_options.source_noise = refs.at("dec_noise_0");
        }
        const auto stages = (*synthesizer)
                                ->infer_stages(feats_x2, lengths, pitch, pitchf, sid, infer_options);
        report.check(name + "/enc_p_m", stages.m_p, refs.at("enc_p_m"), 1e-4);
        report.check(name + "/enc_p_logs", stages.logs_p, refs.at("enc_p_logs"), 1e-4);
        report.check(name + "/z_p", stages.z_p, refs.at("z_p"), 1e-4);
        report.check(name + "/flow_z", stages.z, refs.at("flow_z"), 1e-4);
        report.check(name + "/net_g_audio", stages.audio, refs.at("net_g_audio"), 1e-3);

        rvc::pipeline::OfflineOptions options;
        options.protect = 0.33F;
        options.rms_mix_rate = 1.0F;
        options.index_rate = 0.0F;
        options.z_noises = {refs.at("pipeline_noise_0")};
        if (if_f0 != 0 && refs.contains("pipeline_noise_1")) {
            options.source_noises = {refs.at("pipeline_noise_1")};
        }
        rvc::pipeline::OfflinePipeline pipeline(**hubert, **synthesizer, **rmvpe, options);
        auto converted = pipeline.process(shared.at("input_16k"));
        if (!converted) {
            std::printf("[FAIL] %s: pipeline: %s\n", name.c_str(), converted.error().c_str());
            return 1;
        }
        report.check(name + "/pipeline_pcm16", to_int16_like_python(*converted),
                     refs.at("pipeline_pcm16"), 32.0);
    }

    std::printf("\n[variants] %s（失败 %d 项）\n", report.failures() == 0 ? "全部通过" : "有失败",
                report.failures());
    return report.exit_code();
}
