#pragma once
// TorchScript / AOTInductor 后端实现声明。
// 只有 torch_backend_*.cpp 包含本文件：torch 依赖不向编排层与调用方泄漏。
#include "detail/backend.h"

#include "detail/text_plan.h"

#include <torch/script.h>
#include <torch/torch.h>
#include "detail/aoti_static_runner.h"

#include <sentencepiece_processor.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tvlib::detail {

inline constexpr std::int64_t kLatentDim = 64;

// AOT 包尺寸（shape.txt 里的两列）：latent 帧上限 / 文本 token 上限
struct ModelPackage {
    std::string  dir;
    std::int64_t latent_frames = 128;   // LT
    std::int64_t text_tokens   = 128;   // TL
};

// 内编静态 AOTI 模型（detail/aoti_static/）的固定尺寸：与导出包 shape.txt 必须一致
inline constexpr std::int64_t kStaticAotiLatentFrames = 256;
inline constexpr std::int64_t kStaticAotiTextTokens = 256;

// DiT 运行器：只走内编静态 AOTI（不再加载 .pyd / 不依赖 torch_cpu.dll）
class DitRunner {
public:
    std::vector<at::Tensor> run(const std::vector<at::Tensor>& args);

    std::unique_ptr<AotiStaticRunner> static_runner;
    bool use_8_args = false;
};

class TorchBackend final : public Backend {
public:
    void load_models(const std::string& models_dir, const std::string& encoder,
                     const Events& events, std::stop_token stop) override;
    VoicePrompt load_voice(const std::string& voice_dir, const Events& events,
                           std::stop_token stop) override;
    VoicePrompt initialize(const std::string& models_dir, const std::string& encoder,
                           const std::string& voice_dir, const Events& events,
                           std::stop_token stop) override;
    void prepare_run() override;
    text::TextPlan plan_text(std::string_view gen_text, const Events& events) override;
    std::vector<float> generate(const std::string& chunk, const GenParams& params,
                                const Events& events, std::stop_token stop) override;

    // 单段可生成的帧数 / 预计帧数 / 参考音语速：规划与采样共用，避免两套算法打架
    std::int64_t max_gen_frames() const { return max_latent_frames_ - prompt_frames_; }
    double speech_ratio() const;                                   // 相对 0.21s/字基准的语速系数
    std::int64_t count_tokens(std::string_view gen_text) const;    // Encode(prompt + " " + text)
    std::int64_t frames_for_text(std::string_view chunk) const;    // 生成帧数（上限内 + 尾部余量）

private:
    ModelPackage find_package(const std::string& models_dir, const Events& events) const;
    std::unique_ptr<DitRunner> load_dit(const std::string& package_dir, const Events& events);
    torch::Tensor sample_chunk(const std::string& chunk, const GenParams& params, const Events& events,
                               std::stop_token stop);

    sentencepiece::SentencePieceProcessor spiece_;
    torch::jit::Module text_encoder_;
    torch::jit::Module vae_encoder_;
    torch::jit::Module vae_decoder_;
    std::unique_ptr<DitRunner> dit_;

    torch::Tensor prompt_latent_;   // [1, Tp, 64]
    torch::Tensor prompt_noise_;    // [1, Tp, 64]
    std::int64_t  prompt_frames_      = 0;
    std::int64_t  max_latent_frames_  = 128;
    std::int64_t  max_text_tokens_    = 128;
    std::string   prompt_text_;
    double        prompt_seconds_     = 0.0;
};

} // namespace tvlib::detail
