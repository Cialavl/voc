#pragma once
// 引擎后端接口：编排层（tts.cpp）只见纯 C++ 类型，torch 实现藏在 torch_backend*.cpp。
#include "tvlib/tts.h"

#include "detail/text_plan.h"

#include <cstdint>
#include <memory>
#include <stop_token>
#include <string>
#include <vector>

namespace tvlib::detail {

struct GenParams {
    int   steps    = 32;
    float guidance = 4.0f;
    bool  use_apg  = true;
};

// 音色包里的参考信息（profile.pt + source.txt）
struct VoicePrompt {
    std::string  text;          // 参考台词（UTF-8）
    std::int64_t frames = 0;    // 参考音隐含帧数
    double       seconds = 0.0;
};

class Backend {
public:
    virtual ~Backend() = default;

    // 加载模型：text encoder / VAE / AOT DiT / sentencepiece。
    // 可按需单独调用（常驻引擎复用同一次加载）。阶段上报：[1] 模型 → [3] DiT（DiT 后台并行加载）。
    virtual void load_models(const std::string& models_dir, const std::string& encoder,
                             const Events& events, std::stop_token stop) = 0;

    // 读取音色包并编码参考音。换音色只需重跑这一步（毫秒级），不必重载模型。
    // 前提：load_models() 已成功（需要 max_latent_frames_ 等尺寸信息）。
    virtual VoicePrompt load_voice(const std::string& voice_dir, const Events& events,
                                   std::stop_token stop) = 0;

    // 一次性冷启动 = load_models + load_voice（旧行为，供一次性 synthesize 使用）
    virtual VoicePrompt initialize(const std::string& models_dir, const std::string& encoder,
                                   const std::string& voice_dir, const Events& events,
                                   std::stop_token stop) = 0;

    // 每次生成前的复位（随机种子等）。常驻引擎复用后端时保证输出可复现。
    virtual void prepare_run() {}

    // 长文本分段规划：按「单段可容纳时长 + token 预算」切块，每块带预计时长/帧数。
    // 采样器用同一套 frames 计算，保证规划与生成一致（不会出现半句被裁掉）。
    virtual text::TextPlan plan_text(std::string_view gen_text, const Events& events) = 0;

    // 生成单块：ODE 采样 + VAE 解码，返回 24 kHz 单声道采样（取消时返回空）
    virtual std::vector<float> generate(const std::string& chunk, const GenParams& params,
                                        const Events& events, std::stop_token stop) = 0;
};

std::unique_ptr<Backend> make_backend();

// 供启动横幅展示（TORCH_VERSION）
std::string torch_version();

// —— 事件小工具：回调可能为空，统一在这里判空 ——
inline void report(const Events& events, Level level, std::string text) {
    if (events.log) events.log(level, text);
}

inline void report_stage(const Events& events, Stage stage) {
    if (events.stage) events.stage(stage);
}

} // namespace tvlib::detail
