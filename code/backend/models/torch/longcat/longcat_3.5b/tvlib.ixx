export module tvlib.runtime;
import std;

export extern "C++" {

// tvlib —— 文本生成音频（Text-to-Audio / 声音克隆）公共接口。
//
// 设计原则：
//   * 不引入任何 torch / sentencepiece 头：调用方只看到 Request / Events / Result。
//   * 进度与日志通过 Events 回调同步上报；取消通过 std::stop_token 协作式中断。
//   * 路径一律 UTF-8（中文路径直接传），输出固定 24 kHz / 16 bit / 单声道 WAV。
//   * 模型加载代价高（几十秒），synthesize() 默认走进程级缓存，连续调用不会重复加载；
//     需要自己掌控生命周期时用下面的 Engine。
//   * 本库只提供同步计算能力；后台线程、事件队列和会话生命周期由推理服务负责。

namespace tvlib {

// 生成阶段：与调用方的进度条、状态文案一一对应
enum class Stage {
    Idle,
    Loading,      // 加载 text encoder / VAE
    Encoding,     // 编码参考音
    LoadingDit,   // 载入 AOT DiT
    Sampling,     // 扩散采样
    Decoding,     // 解码波形
    Saving,       // 写盘
    Done,
    Failed,
    Cancelled,
};

// 日志级别：0 普通 1 阶段 2 步进 3 警告 4 错误 5 成功
enum class Level { Info, Stage, Step, Warning, Error, Success };

struct Request {
    std::string models_dir;                 // 模型根目录（text_encoder.pt / vae_*.pt / dit_lt*_pkg）
    std::string voice_dir;                  // 音色包目录（profile.pt / source.txt）
    std::string text;                       // 台词（UTF-8，未规范化）
    std::string out_wav;                    // 输出 wav 绝对路径
    std::string encoder = "vae_encoder.pt"; // vae 编码器权重
    int         steps   = 32;               // 采样步数（32 为实测最优）
    float       guidance = 4.0f;            // 引导强度（4.0 为实测最优）
    bool        use_apg  = true;            // true = APG 自适应，false = CFG 经典
};

// 事件出口：调用方按需实现，未实现的留空即可
struct Events {
    std::function<void(Level, std::string_view)>              log;    // 一行日志（UTF-8）
    std::function<void(Stage)>                                stage;  // 阶段切换
    std::function<void(int step, int total, double seconds)>  step;   // 采样步进（单步耗时）
    // 长文本被切成多段时：切分完成后回调一次（段数、预计音频总时长秒），
    // 之后每段开始前回调 chunk（index 从 1 起、总段数、该段预计时长秒）。
    // 进度条按「段序号 + 段内步进」计算总进度，短文本（1 段）也能正确显示。
    std::function<void(int chunks, double total_seconds)>     plan;
    std::function<void(int index, int count, double seconds)> chunk;
    std::function<void(std::string_view wav, double seconds)> saved;  // 已保存的结果
};

// 一次生成的结果
struct Result {
    bool        ok        = false;
    bool        cancelled = false;
    std::string error;
    std::string out_wav;
    double      seconds   = 0.0;   // 生成音频时长
};

// 加载/准备这类没有音频产出的操作的结果
struct Status {
    bool        ok        = false;
    bool        cancelled = false;
    std::string error;
};

// 按字符数估算语音时长（秒）：中文 0.21s/字、英文 0.082s/字符，结果截断到 max_seconds。
// 与引擎内部进度估算同一套算法，不加载模型，可在 UI 上随时调用。
double estimate_seconds(std::string_view text, double max_seconds = 1.0e9);

// 阻塞执行一次生成。异常一律折成 Result::error 返回，不向外抛。
//
// 模型缓存（默认开启）：同一个 models_dir / encoder / voice_dir 连续调用时，
// 只有第一次会真正加载模型（几十秒），之后直接复用。调用方不需要关心这件事。
//   * 并发调用会被串行化（推理本就是重负载，不要在多线程里同时调）；
//   * 想自己管生命周期 / 想立刻回收内存 → 用下面的 Engine；
//   * 想每次冷启动（做基准测试时）→ set_cache_enabled(false)。
Result synthesize(const Request& req, const Events& events, std::stop_token stop = {});

// 进程级模型缓存开关，默认开启。关闭时立即释放已缓存的模型。
void set_cache_enabled(bool enabled);
bool cache_enabled();

// 立即释放缓存里的模型，把内存/显存还给系统；下次 synthesize() 会重新加载。
void release_cache();

} // namespace tvlib

// tvlib 常驻引擎：自己掌控模型生命周期，加载一次、多次生成。
//
//   Engine engine;
//   if (!engine.load(models_dir, voice_dir, events).ok) { ... }   // 几十秒，只做一次
//   engine.generate(text, out_wav, events);                      // 每次几秒
//   engine.generate(...);                                        // 复用，不再加载
//
// 与一次性 synthesize() 的分工：
//   * synthesize()：无脑调用，内部有进程级缓存，适合绝大多数场景；
//   * Engine      ：想显式控制「什么时候加载 / 什么时候释放 / 换模型换音色」时用。
//
// 线程模型：Engine 不是线程安全的，同一时刻只能有一个线程调用；
// 后台任务、停止令牌、事件队列与 UI 协议由推理服务（voc.inference.longcat）拥有。

namespace tvlib {

class Engine {
public:
    Engine();
    ~Engine();
    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // 预加载模型 + 音色包（几十秒）。
    //   models_dir / encoder 变化 → 重新加载全部模型
    //   voice_dir 变化            → 只重新编码参考音（毫秒级）
    //   都没变                    → 直接返回 ok，不重复加载
    Status load(const std::string& models_dir, const std::string& voice_dir,
                const Events& events = {}, std::stop_token stop = {},
                const std::string& encoder = "vae_encoder.pt");

    // 用已加载的模型生成一段台词。
    // 要求 models_dir / voice_dir 与已加载的一致；不一致返回错误（不会偷偷重载），
    // 请先调 load()。想「不一致就自动加载」用 synthesize()。
    Result generate(const Request& req, const Events& events = {}, std::stop_token stop = {});

    // load() + generate() 的便捷组合：参数不一致时先按需加载。
    Result synthesize(const Request& req, const Events& events = {}, std::stop_token stop = {});

    // 卸载模型，把内存/显存还给系统；下次调用会重新加载。
    void unload();

    bool loaded() const;                    // 模型已加载
    bool has_voice() const;                 // 音色包已编码
    bool matches(const Request& req) const; // 这个 Request 能否直接复用当前状态

    std::string models_dir() const;
    std::string voice_dir() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tvlib

}
