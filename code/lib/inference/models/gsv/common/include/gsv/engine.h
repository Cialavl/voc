// ============================================================================
// gsv/engine.h —— 常驻引擎：自己掌控模型生命周期，加载一次、多次生成
//
//   gsv::Engine engine;
//   if (!engine.load(models_dir, use_cuda).ok) { ... }        // 几秒，只做一次
//   engine.prepare_reference(ref_wav, ref_text, "zh");        // 参考音编码（可复用）
//   engine.synthesize(req, events);                           // 每次几秒
//
// 线程模型：Engine 不是线程安全的，同一时刻只能有一个线程调用；
// 需要在后台跑请用 gsv/runner.h 的 Runner（内部持有一个 Engine）。
// ============================================================================
#pragma once

#include "gsv/tts.h"
#include "gsv/semantic_streaming.h"

#include <memory>
#include <stop_token>
#include <string>
#include <vector>


namespace gsv {

struct WeightSources {
    std::string gpt;
    std::string sovits;
    std::string sovits_base;

    bool operator==(const WeightSources&) const = default;
};

class Engine {
public:
    Engine();
    void set_encoder_sources(const std::string& bert, const std::string& hubert);
    ~Engine();
    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // 预加载模型（几秒~几十秒）。params 只用 models_dir / data_dir / use_cuda。
    Status load(const Request& params, const Events& events = {}, std::stop_token stop = {});
    // Use a compatible S1 checkpoint, a t2s.pt graph, or a separate V5 GPT directory.
    Status load_with_gpt(const Request& params, const std::string& gpt_models_dir,
                         const Events& events = {}, std::stop_token stop = {});
    Status load_with_weights(const Request& params, const std::string& gpt_source,
                             const std::string& sovits_checkpoint, const Events& events = {},
                             std::stop_token stop = {});
    Status load_with_sovits_base(const Request& params, const std::string& gpt_source,
                                 const std::string& sovits_checkpoint, const std::string& sovits_base,
                                 const Events& events = {}, std::stop_token stop = {});

    // 参考音 -> 音色缓存（ssl/codes/ge/mel2/fea_ref）。可跨多次 synthesize 复用；
    // 参考音频/文本/language 变化时重新调用。
    Status prepare_reference(const Request& params, const Events& events = {}, std::stop_token stop = {});
    Status prepare_auxiliary_references(const std::vector<std::string>& paths);

    // 用已加载模型 + 已准备参考音生成一段台词（阻塞）。
    // 与已加载状态不一致时返回错误（不会偷偷重载）；用 synthesize() 可自动加载。
    Result generate(const Request& req, const Events& events = {}, std::stop_token stop = {});
    Result generate(const Request& req, const Events& events, std::stop_token stop, bool parallel_infer);

    // 流式生成（逐 CFM 块，细粒度）：每完成一个 CFM 块就通过 events.audio 回调 48k int16 PCM；
    // 不写 out_wav（若 req.out_wav 非空则同时收集成完整 wav）。
    // 注意：这是 C++ 扩展的「音频块级」流式；官方 v5 的 streaming_mode 实际回退为分段返回，
    //       与官方对齐请用 generate_fragment()。
    Result generate_stream(const Request& req, const Events& events = {}, std::stop_token stop = {});

    Result generate_semantic_stream(const Request& req, const SemanticStreamingOptions& options,
                                    const Events& events = {}, std::stop_token stop = {});

    // 分段返回（官方 TTS.run(return_fragment=True) 语义）：
    //   * 按 Request.batch_size 将相邻文本段分组，每组完成后回调一次；
    //   * 每段按 TTS.py::audio_postprocess：峰值 >1 时除以峰值（归一到 1），再追加
    //     int(32000 * fragment_interval) 个 48k 零样本（官方口癖：用 32k 采样率算静音长度）；
    //   * 逐段通过 events.audio 回调 48k int16 PCM（last=false），全部结束后 last=true；
    //     同时可通过 events.chunk 拿到每段序号/时长；
    //   * 若 req.out_wav 非空，另写「各段（含尾部静音）拼接」的完整 wav。
    // 文本 chunk 切分由 frontend（split_method，默认 cut5）决定，与官方 pre_seg_text 对齐过程见 docs/api.md §3。
    Result generate_fragment(const Request& req, const Events& events = {}, std::stop_token stop = {});
    Result generate_fragment(const Request& req, const Events& events, std::stop_token stop, bool parallel_infer);

    // load + prepare_reference + generate 的便捷组合
    Result synthesize(const Request& req, const Events& events = {}, std::stop_token stop = {});
    Result synthesize_with_weights(const Request& req, const WeightSources& weights,
                                   const Events& events = {}, std::stop_token stop = {});
    Result synthesize_semantic_with_weights(const Request& req, const WeightSources& weights,
                                            const Events& events = {}, std::stop_token stop = {});
    Result synthesize_fragment_with_weights(const Request& req, const WeightSources& weights,
                                            const Events& events = {}, std::stop_token stop = {});

    // 批量合成：load / prepare_reference 只做一次，按 texts 依次生成；
    // 输出路径 = req.out_wav 的 stem + _i + ext（i 从 0 起，多文本时）。
    // 每段文本生成前重新按 req.seed 种种子，保证同参数下每段可复现。
    std::vector<Result> synthesize_batch(const Request& req, const std::vector<std::string>& texts,
                                         const Events& events = {}, std::stop_token stop = {});

    // 卸载模型与参考缓存，释放内存/显存
    void unload();

    bool loaded() const;
    bool reference_ready() const;
    std::string models_dir() const;
    std::string data_dir() const;
    bool cuda() const;

private:
    enum class Mode { Blocking, Stream, Fragment };
    Result generate_impl(const Request& req, const Events& events, std::stop_token stop, Mode mode,
                         const SemanticStreamingOptions* semantic = nullptr, bool parallel_infer = true);
    Status prepare_synthesis(const Request& req, const WeightSources& weights,
                             const Events& events, std::stop_token stop);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gsv
