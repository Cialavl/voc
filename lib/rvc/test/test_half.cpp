// test_half.cpp —— GPU fp16（原生 torch half）数值验证（仅 CUDA 构建）。
//
// 对照基准：同一批模型在 CPU 上的 fp32 结果（已与 Python 参考对齐到 ~1e-5..1e-6）。
// 检查：模型 to(cuda, kHalf) 后推理正常（finite、形状一致）；与 CPU fp32 的误差在
// half 量化合理范围；fp16 模型 + fp32 噪声注入应抛 invalid_argument。

#include "rvc/io/checkpoint.hpp"
#include "rvc/io/reference_tensor.hpp"
#include "rvc/models/hubert.hpp"
#include "rvc/models/rmvpe.hpp"
#include "rvc/models/synthesizer.hpp"
#include "test_util.hpp"

#include <torch/torch.h>

#include <cstdio>
#include <string>
#include <vector>

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (!torch::cuda::is_available()) {
        std::printf("[half] CUDA 不可用，跳过\n");
        return 0;
    }
    const torch::Device cuda(torch::kCUDA, 0);
    auto refs = rvc::test::load_refs();
    rvc::test::Report report;

    auto synth_ckpt = rvc::io::load_checkpoint("assets/weights/f0G48k_infer.pth");
    auto hubert_ckpt = rvc::io::load_checkpoint("assets/hubert_base/pytorch_model.bin");
    auto rmvpe_ckpt = rvc::io::load_checkpoint("assets/rmvpe/rmvpe.pt");
    if (!synth_ckpt || !hubert_ckpt || !rmvpe_ckpt) {
        std::printf("[FATAL] 检查点读取失败\n");
        return 2;
    }
    auto synthesizer = rvc::models::Synthesizer::load(*synth_ckpt);
    auto hubert = rvc::models::HubertModel::load(*hubert_ckpt, "assets/hubert_base/config.json");
    auto rmvpe = rvc::models::Rmvpe::load(*rmvpe_ckpt);
    if (!synthesizer || !hubert || !rmvpe) {
        std::printf("[FATAL] 模型初始化失败\n");
        return 2;
    }

    const torch::Tensor audio = refs.at("input_16k");
    const torch::Tensor feats_x2 = refs.at("feats_x2");
    const torch::Tensor pitch = refs.at("pitch");
    const torch::Tensor pitchf = refs.at("pitchf");
    const torch::Tensor sid = torch::tensor({0}, torch::TensorOptions().dtype(torch::kInt64));
    const torch::Tensor lengths =
        torch::tensor({feats_x2.size(1)}, torch::TensorOptions().dtype(torch::kInt64));
    rvc::models::Synthesizer::InferOptions fp32_options;
    fp32_options.noise = refs.at("z_noise");
    fp32_options.source_noise = refs.at("dec_noise_0");

    // CPU fp32 基准
    const torch::Tensor feats_cpu = (*hubert)->extract(audio, /*v1=*/false);
    const torch::Tensor mel_cpu = (*rmvpe)->extract_mel(audio);
    const torch::Tensor hidden_cpu = (*rmvpe)->hidden(mel_cpu);
    const std::vector<float> f0_cpu = (*rmvpe)->infer_from_audio(audio);
    const torch::Tensor audio_cpu_t =
        (*synthesizer)->infer(feats_x2, lengths, pitch, pitchf, sid, fp32_options);
    const torch::Tensor audio_cpu = audio_cpu_t.reshape({-1});

    // CUDA fp16
    (*hubert)->to(cuda, torch::kHalf);
    (*rmvpe)->to(cuda, torch::kHalf);
    (*synthesizer)->to(cuda, torch::kHalf);
    std::printf("[half] synthesizer dtype=half=%d device=%s\n",
                static_cast<int>((*synthesizer)->dtype() == torch::kHalf),
                (*synthesizer)->device().str().c_str());

    const torch::Tensor feats_half_t = (*hubert)->extract(audio, /*v1=*/false);
    const torch::Tensor feats_half = feats_half_t.cpu().to(torch::kFloat32);
    const torch::Tensor mel_half_t = (*rmvpe)->extract_mel(audio);
    const torch::Tensor mel_half = mel_half_t.cpu().to(torch::kFloat32);
    const torch::Tensor hidden_half_t = (*rmvpe)->hidden(mel_half);
    const torch::Tensor hidden_half = hidden_half_t.cpu().to(torch::kFloat32);
    const std::vector<float> f0_half = (*rmvpe)->infer_from_audio(audio);

    rvc::models::Synthesizer::InferOptions half_options;
    half_options.noise = refs.at("z_noise").to(cuda).to(torch::kHalf);
    half_options.source_noise = refs.at("dec_noise_0").to(cuda).to(torch::kHalf);
    const torch::Tensor audio_half_t = (*synthesizer)->infer(
        feats_x2.to(cuda), lengths.to(cuda), pitch.to(cuda), pitchf.to(cuda), sid.to(cuda),
        half_options);
    const torch::Tensor audio_half = audio_half_t.cpu().to(torch::kFloat32).reshape({-1});

    report.check("hubert_v2_half_vs_fp32", feats_half, feats_cpu, 3e-2);
    report.check("rmvpe_mel_half_vs_fp32", mel_half, mel_cpu, 1e-1);
    report.check("rmvpe_hidden_half_vs_fp32", hidden_half, hidden_cpu, 3e-2);
    report.check_vector("rmvpe_f0_half_vs_fp32", f0_half, f0_cpu, 10.0);
    report.check("netg_audio_half_vs_fp32", audio_half, audio_cpu, 1e-1);

    // 契约：fp16 模型 + fp32 噪声应拒绝
    bool rejected = false;
    try {
        rvc::models::Synthesizer::InferOptions wrong_options;
        wrong_options.noise = refs.at("z_noise").to(cuda);
        (void)(*synthesizer)->infer(feats_x2.to(cuda), lengths.to(cuda), pitch.to(cuda),
                                    pitchf.to(cuda), sid.to(cuda), wrong_options);
    } catch (const std::invalid_argument&) {
        rejected = true;
    } catch (const std::exception& error) {
        std::printf("[half] 非预期异常：%s\n", error.what());
    }
    report.check("fp16_noise_dtype_rejected", torch::tensor({rejected ? 1.0 : 0.0}),
                 torch::tensor({1.0}), 0.0);

    const float half_max_abs = audio_half.abs().max().item<float>();
    const bool finite_ok = (half_max_abs == half_max_abs) && (half_max_abs < 1e30F);
    report.check("audio_half_finite", torch::tensor({finite_ok ? 1.0 : 0.0}),
                 torch::tensor({1.0}), 0.0);

    std::printf("[half] %s\n", report.failures() == 0 ? "OK" : "FAILED");
    return report.exit_code();
}
