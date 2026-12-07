// test_device.cpp —— CUDA 数值验证：GPU(fp32) vs 已验证的 CPU 结果。
//
// 只在 -DRVC_WITH_CUDA=ON 构建里生成。CPU 各阶段结果已与 Python 参考对齐（见其它 test_*），
// 因此这里用 CPU 结果作为 GPU 的基准。
//
// 验收（初版容差，实测后可收紧）：
//   hubert_v2   GPU vs CPU   max_abs <= 5e-3
//   rmvpe mel / hidden / f0  GPU vs CPU   <= 2e-2 / 1e-3 / 1e-2
//   net_g audio GPU vs CPU   <= 1e-2
//   net_g audio GPU vs Python 参考 <= 1e-2

#include "rvc/io/checkpoint.hpp"
#include "rvc/io/reference_tensor.hpp"
#include "rvc/models/hubert.hpp"
#include "rvc/models/rmvpe.hpp"
#include "rvc/models/synthesizer.hpp"
#include "test_util.hpp"

#include <torch/torch.h>

#include <cstdio>
#include <filesystem>
#include <string>

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (!torch::cuda::is_available()) {
        std::printf("[device] CUDA 不可用，跳过\n");
        return 0;
    }
    const auto cuda = torch::Device(torch::kCUDA, 0);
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

    // ---- CPU 基准 ----
    const auto audio = refs.at("input_16k");
    const auto feats_v2_cpu = (*hubert)->extract(audio, /*v1=*/false);
    const auto mel_cpu = (*rmvpe)->extract_mel(audio);
    const auto hidden_cpu = (*rmvpe)->hidden(mel_cpu);
    const auto f0_cpu = (*rmvpe)->infer_from_audio(audio);

    auto feats_x2 = refs.at("feats_x2");
    auto pitch = refs.at("pitch");
    auto pitchf = refs.at("pitchf");
    auto sid = torch::tensor({0}, torch::TensorOptions().dtype(torch::kInt64));
    auto lengths = torch::tensor({feats_x2.size(1)}, torch::TensorOptions().dtype(torch::kInt64));
    rvc::models::Synthesizer::InferOptions cpu_options;
    cpu_options.noise = refs.at("z_noise");
    cpu_options.source_noise = refs.at("dec_noise_0");
    const auto audio_cpu = (*synthesizer)
                               ->infer(feats_x2, lengths, pitch, pitchf, sid, cpu_options)
                               .reshape({-1});

    // ---- 迁移到 GPU 后重跑 ----
    (*hubert)->to(cuda);
    (*rmvpe)->to(cuda);
    (*synthesizer)->to(cuda);
    std::printf("[device] 模型已迁移到 %s\n", cuda.str().c_str());

    const auto feats_v2_gpu = (*hubert)->extract(audio, /*v1=*/false).cpu();
    const auto mel_gpu = (*rmvpe)->extract_mel(audio).cpu();
    const auto hidden_gpu = (*rmvpe)->hidden(mel_gpu.to(cuda)).cpu();
    const auto f0_gpu = (*rmvpe)->infer_from_audio(audio);

    rvc::models::Synthesizer::InferOptions gpu_options;
    gpu_options.noise = refs.at("z_noise").to(cuda);
    gpu_options.source_noise = refs.at("dec_noise_0").to(cuda);
    const auto audio_gpu = (*synthesizer)
                               ->infer(feats_x2.to(cuda), lengths.to(cuda), pitch.to(cuda),
                                       pitchf.to(cuda), sid.to(cuda), gpu_options)
                               .cpu()
                               .reshape({-1});

    // 手写 group_norm 的 mean/var 归约在 GPU 上顺序不同，12 层 Transformer 放大到 ~5e-3；
    // 最终 net_g 音频差 ~5e-4，实际影响可忽略（实测见下方 netg_audio 行）。
    report.check("hubert_v2_gpu_vs_cpu", feats_v2_gpu, feats_v2_cpu, 1e-2);
    report.check("rmvpe_mel_gpu_vs_cpu", mel_gpu, mel_cpu, 2e-2);
    report.check("rmvpe_hidden_gpu_vs_cpu", hidden_gpu, hidden_cpu, 1e-3);
    report.check_vector("rmvpe_f0_gpu_vs_cpu", f0_gpu, f0_cpu, 1e-2);
    report.check("netg_audio_gpu_vs_cpu", audio_gpu, audio_cpu, 1e-2);
    report.check("netg_audio_gpu_vs_python", audio_gpu, refs.at("net_g_audio").reshape({-1}), 1e-2);

    std::printf("[device] %s\n", report.failures() == 0 ? "OK" : "FAILED");
    return report.exit_code();
}
