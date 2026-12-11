export module gsv;
import std;

export extern "C++" {

namespace gsv {

struct CacheDitOptions {
    std::string mode = "off";
    std::optional<std::int64_t> front_blocks;
    double threshold = 0.02;
    std::int64_t warmup = 8;
    std::int64_t downsample = 4;
    std::int64_t warmup_interval = 1;
    std::int64_t max_cached = -1;
    std::int64_t max_continuous = -1;
    double max_accumulated = 0.0;
    bool ignore_prompt = false;
    bool force = false;
    bool trace = false;
    // Unset uses the V5 runtime environment. The desktop inference page
    // follows the upstream WebUI override.
    std::optional<bool> static_conditioning;
};

} // namespace gsv

namespace gsv::model {
// Returns an empty view if the header does not identify either supported V5 variant.
std::string_view identify_v5_checkpoint(const std::filesystem::path& path);
}

// gsv/ctc_abi.h —— gsv_gpu.dll 的 wav2vec2 CTC GPU 前向 ABI

extern "C" int gsv_ctc_api_version();
extern "C" int gsv_ctc_available();
extern "C" void* gsv_ctc_create(const char* model_path, char* error, int error_size);
extern "C" void gsv_ctc_destroy(void* handle);
// 输入固定 10s 单声道 16k float；输出 [1,T,V] logits。
// 返回写入的 float 数；out_capacity 不足返回 -3；失败返回负数。
extern "C" int gsv_ctc_forward(void* handle, const float* samples, int count,
                                   float* out, int out_capacity,
                                   int* frames, int* vocab,
                                   char* error, int error_size);

namespace gsv {

struct SemanticStreamingOptions {
    double chunk_seconds = 2.0;
    double lookahead_seconds = 0.12;
    double overlap_seconds = 0.04;
    double gpt_lookahead_seconds = 0.5;
    std::int64_t token_interval = 16;
    bool hybrid = false;
};

}

// ============================================================================
// gsv/tts.h —— GPT-SoVITS v5 C++ 引擎公共接口（与 tvlib 风格对齐）
//
// 设计原则（与 tvlib 一致）：
//   * 不暴露任何 torch 头：调用方只看到 Request / Events / Result；
//   * 路径一律 UTF-8；进度/日志通过 Events 回调同步上报；
//   * 模型加载代价高（几秒~几十秒），Engine 常驻，加载一次多次生成；
//   * 输出固定 48 kHz / 16 bit / 单声道 WAV；流式模式按块回调 48 kHz int16 PCM。
// ============================================================================

namespace gsv {

// 生成阶段：与 UI 进度条/状态文案一一对应
enum class Stage {
    Idle,
    Loading,             // 加载 8 个 TorchScript 模块（含 BERT）
    PreparingReference,  // 参考音频 -> ssl/codes/ge/mel2/fea_ref
    Synthesizing,        // 前端分句 + T2S + CFM + vocoder
    Saving,              // 写 wav
    Done,
    Failed,
    Cancelled,
};

// 日志级别
enum class Level { Info, Stage, Warning, Error, Success };

// fp16 推理三态（对齐官方 config.py:162-209::get_device_dtype_sm 的 is_half 规则）：
//   Auto = 有 CUDA 且满足官方规则时开（sm>6.1 且 显存+0.4GB>=4；sm==6.1 / GTX16 系关）；
//          CPU 恒关（官方 TTS_Config.__init__ 对 CPU 强制 is_half=False）。
//   On   = 强制开（仅 CUDA 会话有效；CPU 构建/CPU 设备会被降级为 fp32 并写 Warning 日志）。
//   Off  = 强制关（fp32，默认回归用）。
// 说明：实际支持 half 的模块见 docs/api.md；CFM(cfm_cuda.pt)/encp_s1/refprep/t2s 因图内
// dtype 常量保持 fp32（自动回退并告警），这不影响端到端可用性。
enum class Fp16Mode { Auto, On, Off };

struct Request {
    // 模型目录（out/models/v5turbo 或 v5dev）。空则报错。
    std::string models_dir;
    // 前端数据目录；空 = 自动取 <models_dir>/../frontend
    std::string data_dir;

    std::string ref_wav;   // 参考音频（任意采样率，内部重采样到 16k/32k）
    std::string ref_text;  // 参考文本（须与 ref_wav 内容一致）
    std::string text;      // 待合成文本（UTF-8）

    std::string ref_lang = "zh";   // zh / all_zh / en / auto（auto 当前等价 zh）
    std::string text_lang = "zh";  // zh / all_zh / en / auto
    std::string split_method = "cut5";  // cut0..cut5

    std::int64_t top_k = 15;
    double top_p = 1.0;
    double temperature = 1.0;
    double repetition_penalty = 1.35;
    double speed = 1.0;              // 语速（1.0 = 原速）
    double fragment_interval = 0.3;  // 片段间静音（秒，按 TTS.py 口径 32k*interval）
    std::int64_t seed = 42;

    // CFM 参数由运行时采样器执行，也可使用模型目录中匹配的已导出变体。
    //   sample_steps == 0 → 用模型目录 meta.json 的默认变体（v5turbo=4 步 / v5dev=32 步）
    //   cfg_rate 为 NaN  → 用默认（v5turbo=0 / v5dev=1.3）
    std::int64_t sample_steps = 0;
    double cfg_rate = std::numeric_limits<double>::quiet_NaN();

    // 批量推理（task-34 阶段 2；仅非流式 generate() 生效）：
    //   batch_size > 1 时按官方 TTS.py::to_batch 规则把文本 chunk 分组，每组一次 batch T2S
    //   （批图 <models>/t2s_batch.pt；CUDA 会话优先 t2s_batch_gpu_half.pt），VITS/CFM 仍逐
    //   chunk 串行（官方 v5 同样只并行 T2S）。batch > 1 的 token 序列与逐条合成不保证相同
    //   （RNG 形状不同，官方亦然）；流式/分段返回与 batch 按官方语义互斥（自动回退逐条）。
    std::int64_t batch_size = 1;
    double batch_threshold = 0.75;
    bool split_bucket = true;

    bool use_cuda = false;  // 需要 GPU 版构建（GSV_WITH_CUDA=ON 的 gsv_engine）
    // fp16 三态（默认 Auto：CUDA + 官方 device_config 规则满足才开；CPU 恒 fp32）
    Fp16Mode fp16 = Fp16Mode::Auto;
    std::string out_wav;    // WAV 输出路径；提供音频回调时可为空
    CacheDitOptions cache_dit;
    // CUDA T2S attention. False selects the LibTorch math implementation for this request.
    bool use_flash_attention = true;
    bool use_cuda_graph = false;
    int device_index = 0;
    bool automatic_device = false;
};

// 事件出口：调用方按需实现，留空即可
struct Events {
    std::function<void(Level, std::string_view)> log;   // 一行日志（UTF-8）
    std::function<void(Stage)> stage;                   // 阶段切换
    std::function<void(int chunks, double seconds)> plan;  // 前端切分完成：段数 + 预计时长
    std::function<void(int index, int count, double seconds)> chunk;  // 每段完成（index 从 1 起）
    // 48 kHz 单声道 int16 PCM。非流式一次回传完整音频；流式以 last=true 的空块表示结束。
    std::function<void(const std::int16_t* samples, std::size_t count, int sample_rate, bool last)> audio;
    std::function<void(std::string_view wav_path, double seconds)> saved;  // 已写盘
};

// 一次生成的结果
struct Result {
    bool ok = false;
    bool cancelled = false;
    std::string error;
    std::string out_wav;
    double seconds = 0.0;  // 生成音频时长
    bool recovery_audio = false; // A failed model forward delivered the source's one-second silence.
};

// 加载 / 参考音准备这类没有音频产出的操作的结果
struct Status {
    bool ok = false;
    bool cancelled = false;
    std::string error;
};

// Decode the selected file and check the V5 reference length before loading weights.
Status validate_reference_audio(const std::string& path);

// 按字符数估算语音时长（秒）：中文 0.21s/字、英文 0.082s/字符；不加载模型，UI 可随时调用。
double estimate_seconds(std::string_view text, double max_seconds = 1.0e9);

}  // namespace gsv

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

// ============================================================================
// gsv/gpu_abi.h —— gsv_gpu.dll 的 C ABI（GUI 通过 LoadLibrary 动态调用）
//
// 目的：把 libtorch CUDA / cublas / cudnn 等依赖从主 exe 挪进本 DLL。
// 主 exe（CPU 版）只在用户选择 CUDA 时才加载本 DLL；加载失败/无 GPU 时回退 CPU 引擎。
//
// 线程模型：gsv_gpu_run() 是阻塞调用（内部 load → prepare_reference → generate），
// 调用方应放到自己的后台线程；进度/日志通过回调上报，取消通过 cancelled 回调轮询。
// ============================================================================

struct GsvGpuRequest {
    const char* models_dir;   // UTF-8
    const char* ref_wav;
    const char* ref_text;
    const char* text;
    const char* ref_lang;     // zh / en
    const char* text_lang;
    const char* split_method; // cut0..cut5
    const char* out_wav;
    double speed;
    std::int64_t seed;
    std::int64_t top_k;
};

enum class GsvGpuPrecision : std::int32_t { Auto, On, Off };

struct GsvGpuOptions {
    double top_p = 1.0;
    double temperature = 1.0;
    double repetition_penalty = 1.35;
    double fragment_interval = 0.3;
    double cfg_rate = std::numeric_limits<double>::quiet_NaN();
    std::int64_t sample_steps = 0;
    GsvGpuPrecision precision = GsvGpuPrecision::Auto;
};

struct GsvGpuWeights {
    const char* gpt = nullptr;          // UTF-8, optional
    const char* sovits = nullptr;
    const char* sovits_base = nullptr;
};

// level: 0 info / 1 stage / 3 warning / 4 error / 5 success（与 voc 日志级别一致）
typedef void (*GsvGpuLogFn)(void* user, int level, const char* utf8_message);
// stage: 0=loading 1=preparing 2=synthesizing 3=saving 4=done 5=failed 6=cancelled
typedef void (*GsvGpuProgressFn)(void* user, int stage, int percent);
// 返回非 0 表示请求取消（协作式，段边界生效）
typedef int (*GsvGpuCancelledFn)(void* user);
typedef void (*GsvGpuChunkFn)(void* user, int index, int count, double seconds);
// PCM 整形为单声道 int16，缓冲区只在回调期间有效。末块 last 为 1。
typedef void (*GsvGpuAudioFn)(void* user, const std::int16_t* pcm, std::uint64_t count, int rate, int last);

struct GsvGpuAdvancedOptions {
    const char* cache_dit_mode = nullptr;
    std::int64_t batch_size = 1;
    double batch_threshold = 0.75;
    std::int64_t cache_dit_front_blocks = -1;
    double cache_dit_threshold = 0.02;
    std::int64_t cache_dit_warmup = 8;
    std::int64_t cache_dit_downsample = 4;
    std::int32_t split_bucket = 1;
    std::int32_t return_fragment = 0;
    std::int32_t use_flash_attention = 1;
    std::int32_t use_cuda_graph = 0;
    GsvGpuChunkFn chunk = nullptr;
    GsvGpuAudioFn audio = nullptr;
};

extern "C" int gsv_gpu_api_version();
extern "C" int gsv_gpu_available();
extern "C" void* gsv_gpu_create();
extern "C" void gsv_gpu_destroy(void* handle);
extern "C" int gsv_gpu_load_weights(void* handle, const char* models_dir, GsvGpuPrecision precision,
                                        const GsvGpuWeights* weights, GsvGpuLogFn log_fn, void* user);
// 返回：0 成功 / 1 取消 / 负数失败
extern "C" int gsv_gpu_run(void* handle, const GsvGpuRequest* request, GsvGpuLogFn log_fn,
                               GsvGpuProgressFn progress_fn, GsvGpuCancelledFn cancelled_fn, void* user);

// 原有 gsv_gpu_run 保留默认参数语义和 v1 请求布局。
extern "C" int gsv_gpu_run_v2(void* handle, const GsvGpuRequest* request, const GsvGpuOptions* options,
                                  GsvGpuLogFn log_fn, GsvGpuProgressFn progress_fn,
                                  GsvGpuCancelledFn cancelled_fn, void* user);
extern "C" int gsv_gpu_run_v3(void* handle, const GsvGpuRequest* request, const GsvGpuOptions* options,
                                 const GsvGpuWeights* weights, GsvGpuLogFn log_fn,
                                 GsvGpuProgressFn progress_fn, GsvGpuCancelledFn cancelled_fn, void* user);

extern "C" int gsv_gpu_run_v4(void* handle, const GsvGpuRequest* request, const GsvGpuOptions* options,
                                 const GsvGpuWeights* weights, const GsvGpuAdvancedOptions* advanced,
                                 GsvGpuLogFn log_fn, GsvGpuProgressFn progress_fn,
                                 GsvGpuCancelledFn cancelled_fn, void* user);

extern "C" int gsv_gpu_run_v5(void* handle, const GsvGpuRequest* request, const GsvGpuOptions* options,
                                 const GsvGpuWeights* weights, const GsvGpuAdvancedOptions* advanced, int semantic_streaming,
                                 GsvGpuLogFn log_fn, GsvGpuProgressFn progress_fn,
                                 GsvGpuCancelledFn cancelled_fn, void* user);

namespace gsv::i18n {

// The source WebUI reads the process language setting once at startup.
std::string_view gsv_ui_language();
const char* gsv_translation(std::string_view language, const char* source_key);
const char* gsv_caption(const char* native_caption, const char* source_key = nullptr);

template<class... Args>
std::string gsv_format(const char* caption, Args&&... args) {
    return std::vformat(gsv_caption(caption), std::make_format_args(args...));
}

}

// ============================================================================
// gsv/runner.h —— 后台推理线程封装（GUI 主线程只消费事件）
//
// Runner 内部持有 gsv::Engine：同一进程里连续生成时模型只加载一次。
// 用法：
//   runner.load(request);                    // 后台加载，事件里收 Stage/Log
//   runner.prepare_reference(request);       // 后台参考音编码
//   runner.start(request);                   // 后台生成（阻塞式 或 流式）
//   for (auto& ev : runner.drain()) { ... }  // 主线程渲染进度/播放流式音频
// ============================================================================

namespace gsv {

struct Event {
    enum class Kind { Log, Stage, Plan, Chunk, Audio, Saved, Finished };
    Kind kind = Kind::Log;
    Level level = Level::Info;   // Log
    Stage stage = Stage::Idle;   // Stage
    std::string text;            // Log / Finished（错误信息）
    int chunk_index = 0;         // Chunk：1 起
    int chunk_count = 0;         // Plan / Chunk
    double seconds = 0.0;        // Plan：预计时长；Chunk：本段时长；Saved：时长
    bool ok = false;             // Finished
    bool cancelled = false;      // Finished
    std::vector<std::int16_t> samples;  // Audio：48 kHz 单声道 PCM
    int sample_rate = 48000;            // Audio
    bool last = false;                  // Audio：最后一块
};

class Runner {
public:
    Runner() = default;
    ~Runner();
    Runner(const Runner&) = delete;
    Runner& operator=(const Runner&) = delete;

    // 后台加载模型；已在忙时返回 false。完成推 Finished（load 语义）
    bool load(const Request& request);
    bool load_with_weights(const Request& request, const WeightSources& weights);
    // 后台准备参考音（要求模型已加载）
    bool prepare_reference(const Request& request);
    // 后台生成（阻塞式写 wav；request 里无额外流式开关，流式请用 start_stream）
    bool start(const Request& request);
    // 后台流式生成：每块音频推 Event::Kind::Audio
    bool start_stream(const Request& request);
    bool start_stream(const Request& request, bool semantic);
    // 后台分段返回（官方 TTS.run(return_fragment=True) 语义）：按文本段分组，每段完成推一次
    // Event::Kind::Audio（48 kHz PCM；组内 batch_size>1 时组完成后一次推完）；last=true 表示结束。
    // parallel_infer=false 时组内逐段串行（官方 parallel_infer 语义）；batch 图缺失时自动串行。
    bool start_fragment(const Request& request, bool parallel_infer = true);

    std::vector<Event> drain();   // 主线程取事件
    void cancel();                // 协作式取消（在段边界生效）
    void reset();                 // 取消在途任务并释放模型
    bool running() const;
    bool loading() const;
    bool busy() const;
    bool loaded() const;
    bool reference_ready() const;
    Result result() const;

private:
    void run_load(const Request& request, const WeightSources& weights);
    void run_prepare(Request request);
    void run_generate(Request request, bool streaming, bool semantic = false);
    void run_fragment(Request request, bool parallel_infer);
    void push(Event event);
    Events make_events(bool streaming);

    std::thread thread_;
    std::stop_source stop_;
    mutable std::mutex mutex_;
    std::deque<Event> queue_;
    Result result_{};
    std::atomic<bool> running_{false};
    std::atomic<bool> loading_{false};
    Engine engine_;
};

}  // namespace gsv

}
