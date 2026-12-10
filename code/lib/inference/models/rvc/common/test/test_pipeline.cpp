// test_pipeline.cpp —— 离线 pipeline 端到端对齐。
//
// 参考：rvc_cpp/out/ref/pipeline_pcm16（Python 用同一份输入 + 同一份噪声跑出来的 int16）。
// 噪声通过 OfflineOptions 注入（pipeline_noise_0 = z 噪声，pipeline_noise_1 = 谐波源噪声）。

#include "rvc/core/audio.hpp"
#include "rvc/io/checkpoint.hpp"
#include "rvc/models/hubert.hpp"
#include "rvc/models/rmvpe.hpp"
#include "rvc/models/synthesizer.hpp"
#include "rvc/pipeline/offline.hpp"
#include "test_util.hpp"

#include <torch/torch.h>

#include <cmath>
#include <cstdio>
#include <string>

namespace {

std::string require_paths() {
    for (const char* path : {"assets/weights/f0G48k_infer.pth",
                             "assets/hubert_base/pytorch_model.bin",
                             "assets/rmvpe/rmvpe.pt",
                             "rvc_cpp/out/ref/manifest.json"}) {
        if (!std::filesystem::exists(path)) {
            return std::string{"missing asset: "} + path;
        }
    }
    return {};
}

torch::Tensor to_int16_like_python(const torch::Tensor& audio) {
    const float audio_max = audio.abs().max().item<float>() / 0.99F;
    float max_int16 = 32768.0F;
    if (audio_max > 1.0F) {
        max_int16 /= audio_max;
    }
    auto scaled = audio * max_int16;
    // numpy astype(np.int16) 是向零截断；用 trunc 模拟后转 int64 方便比较
    auto truncated = scaled.trunc();
    truncated = torch::clamp(truncated, -32768.0, 32767.0);
    return truncated.to(torch::kInt64);
}

}  // namespace

int main() {
    if (const auto missing = require_paths(); !missing.empty()) {
        std::printf("[FATAL] %s\n", missing.c_str());
        return 2;
    }
    auto refs = rvc::test::load_refs();
    rvc::test::Report report;

    auto synth_ckpt = rvc::io::load_checkpoint("assets/weights/f0G48k_infer.pth");
    if (!synth_ckpt) {
        std::printf("[FATAL] %s\n", synth_ckpt.error().c_str());
        return 2;
    }
    auto synthesizer = rvc::models::Synthesizer::load(*synth_ckpt);
    if (!synthesizer) {
        std::printf("[FATAL] synthesizer: %s\n", synthesizer.error().c_str());
        return 2;
    }
    auto hubert_ckpt = rvc::io::load_checkpoint("assets/hubert_base/pytorch_model.bin");
    if (!hubert_ckpt) {
        std::printf("[FATAL] %s\n", hubert_ckpt.error().c_str());
        return 2;
    }
    auto hubert = rvc::models::HubertModel::load(*hubert_ckpt, "assets/hubert_base/config.json");
    if (!hubert) {
        std::printf("[FATAL] hubert: %s\n", hubert.error().c_str());
        return 2;
    }
    auto rmvpe_ckpt = rvc::io::load_checkpoint("assets/rmvpe/rmvpe.pt");
    if (!rmvpe_ckpt) {
        std::printf("[FATAL] %s\n", rmvpe_ckpt.error().c_str());
        return 2;
    }
    auto rmvpe = rvc::models::Rmvpe::load(*rmvpe_ckpt);
    if (!rmvpe) {
        std::printf("[FATAL] rmvpe: %s\n", rmvpe.error().c_str());
        return 2;
    }

    rvc::pipeline::OfflineOptions options;
    options.protect = 0.33F;
    options.rms_mix_rate = 1.0F;
    options.index_rate = 0.0F;
    options.f0_up_key = 0;
    options.sid = 0;
    // 与 tools/ref/dump_reference.py 的 pipeline 配置一致
    options.x_pad = 3;
    options.x_query = 10;
    options.x_center = 60;
    options.x_max = 65;
    options.z_noises = {refs.at("pipeline_noise_0")};
    options.source_noises = {refs.at("pipeline_noise_1")};

    rvc::pipeline::OfflinePipeline pipeline(**hubert, **synthesizer, **rmvpe, options);
    auto converted = pipeline.process(refs.at("input_16k"));
    if (!converted) {
        std::printf("[FATAL] pipeline: %s\n", converted.error().c_str());
        return 2;
    }
    std::printf("[pipeline] output %lld samples @ %d Hz\n",
                static_cast<long long>(converted->numel()), pipeline.target_sample_rate());
    report.check("pipeline_pcm16", to_int16_like_python(*converted), refs.at("pipeline_pcm16"), 32.0);

    // ---- 带索引的 pipeline（index_rate=0.75，参考由 Python faiss 同一索引生成）----
    auto loaded_index = rvc::index::FaissIndex::load("rvc_cpp/out/ref/index/test.index");
    if (!loaded_index) {
        std::printf("[FATAL] index: %s\n", loaded_index.error().c_str());
        return 2;
    }
    options.index = std::move(*loaded_index);
    options.index_rate = 0.75F;
    options.z_noises = {refs.at("pipeline_index_noise_0")};
    options.source_noises = {refs.at("pipeline_index_noise_1")};
    rvc::pipeline::OfflinePipeline index_pipeline(**hubert, **synthesizer, **rmvpe, options);
    auto index_converted = index_pipeline.process(refs.at("input_16k"));
    if (!index_converted) {
        std::printf("[FATAL] index pipeline: %s\n", index_converted.error().c_str());
        return 2;
    }
    std::printf("[pipeline] index output %lld samples\n",
                static_cast<long long>(index_converted->numel()));
    report.check("pipeline_index_pcm16", to_int16_like_python(*index_converted),
                 refs.at("pipeline_index_pcm16"), 32.0);

    std::printf("[pipeline] %s\n", report.failures() == 0 ? "OK" : "FAILED");
    return report.exit_code();
}
