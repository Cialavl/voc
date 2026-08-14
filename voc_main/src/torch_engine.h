#pragma once
// torch_engine.h — TorchScript/AOT 模型加载与 ODE 推理（传统 TU，依赖 torch/sentencepiece）

#include <torch/torch.h>
#include <torch/script.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/csrc/inductor/aoti_runner/model_container_runner_cpu.h>
#include <sentencepiece_processor.h>
#include <memory>
#include <string>
#include <vector>

struct PkgInfo {
    std::string dir;
    int64_t LT = 128, TL = 128;
};

struct DitRunner {
    std::unique_ptr<torch::inductor::AOTIModelPackageLoader> pkg;
    std::unique_ptr<torch::inductor::AOTIModelContainerRunnerCpu> cpu;
    bool use_8_args = false;
    std::vector<at::Tensor> run(const std::vector<at::Tensor>& a) {
        return pkg ? pkg->run(a) : cpu->run(a);
    }
};

PkgInfo find_pkg(const std::string& models);

std::unique_ptr<DitRunner> load_dit(const std::string& pkgdir,
                                    torch::Tensor& tl_t, torch::Tensor& mask_t, torch::Tensor& cm_t);

std::vector<std::string> split_text_chunks(sentencepiece::SentencePieceProcessor& sp,
                                           const std::string& prompt_text, const std::string& gen_text,
                                           int64_t TL, int64_t max_chars);

torch::Tensor process_chunk(sentencepiece::SentencePieceProcessor& sp,
                            const std::string& chunk, const std::string& prompt_text,
                            const torch::Tensor& prompt_lat, int64_t Tp, double prompt_time,
                            int64_t LT, int64_t TL, int64_t LDIM,
                            const torch::Tensor& prompt_noise,
                            torch::jit::Module& te_mod, torch::jit::Module& vd_mod,
                            DitRunner& dit, torch::Tensor& tl_t, torch::Tensor& mask_t, torch::Tensor& cm_t,
                            int steps, float cfg, const std::string& method);
