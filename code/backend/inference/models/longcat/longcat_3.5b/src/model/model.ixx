module;
#include <ATen/Tensor.h>

export module tvlib.longcat.model;
import std;
import tvlib.detail;

import tvlib.longcat.dit;
import tvlib.longcat.text_encoder;
import tvlib.longcat.vae;

export extern "C++" {
namespace tvlib::detail {
class LongCatModel final : public Backend {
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
    at::Tensor sample_chunk(const std::string& chunk, const GenParams& params, const Events& events,
                               std::stop_token stop);

    TextEncoder text_encoder_;
    Vae vae_;
    std::unique_ptr<DitRunner> dit_;

    at::Tensor prompt_latent_;   // [1, Tp, 64]
    at::Tensor prompt_noise_;    // [1, Tp, 64]
    std::int64_t  prompt_frames_      = 0;
    std::int64_t  max_latent_frames_  = 128;
    std::int64_t  max_text_tokens_    = 128;
    std::string   prompt_text_;
    double        prompt_seconds_     = 0.0;
};
} // namespace tvlib::detail
}
