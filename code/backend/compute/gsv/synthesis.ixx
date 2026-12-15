export module voc.compute.gsv.synthesis;
import std;

// 纯项目合成契约：工作流、服务门面与模型实现之间的请求/事件/结果值类型。
// 不导入 gsv 模型模块，不包含第三方推理类型。
export namespace voc::compute::gsv {

enum class Fp16Mode { Auto, On, Off };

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

struct WeightSources {
    std::string gpt;
    std::string sovits;
    std::string sovits_base;

    bool operator==(const WeightSources&) const = default;
};

// 与模型 gsv::Request 字段/默认值一一对应；服务实现负责转换为引擎请求。
struct Request {
    std::string models_dir;
    std::string data_dir;

    std::string ref_wav;
    std::string ref_text;
    std::string text;

    std::string ref_lang = "zh";
    std::string text_lang = "zh";
    std::string split_method = "cut5";

    std::int64_t top_k = 15;
    double top_p = 1.0;
    double temperature = 1.0;
    double repetition_penalty = 1.35;
    double speed = 1.0;
    double fragment_interval = 0.3;
    std::int64_t seed = 42;

    // CFM 参数：sample_steps==0 / cfg_rate==NaN 时使用模型 meta.json 的默认变体。
    std::int64_t sample_steps = 0;
    double cfg_rate = std::numeric_limits<double>::quiet_NaN();

    std::int64_t batch_size = 1;
    double batch_threshold = 0.75;
    bool split_bucket = true;

    bool use_cuda = false;
    Fp16Mode fp16 = Fp16Mode::Auto;
    std::string out_wav;
    CacheDitOptions cache_dit;
    bool use_flash_attention = true;
    bool use_cuda_graph = false;
    // 设备策略跨 ABI 原样传给 GPU 插件（R14）：automatic_device=true 时由插件解析
    // 最优 CUDA 卡，device_index 仅作提示；false 时严格使用 device_index（显式
    // cuda:N）。旧插件没有设备策略入口时宿主在提交前给出明确错误/回退原因。
    int device_index = 0;
    bool automatic_device = false;
};

enum class Stage {
    Idle,
    Loading,
    PreparingReference,
    Synthesizing,
    Saving,
    Done,
    Failed,
    Cancelled,
};

enum class Level { Info, Stage, Warning, Error, Success };

struct Event {
    enum class Kind { Log, Stage, Plan, Chunk, Audio, Saved, Finished };
    Kind kind = Kind::Log;
    Level level = Level::Info;
    Stage stage = Stage::Idle;
    std::string text;
    int chunk_index = 0;
    int chunk_count = 0;
    double seconds = 0.0;
    bool ok = false;
    bool cancelled = false;
    std::vector<std::int16_t> samples;
    int sample_rate = 48000;
    bool last = false;
};

struct Result {
    bool ok = false;
    bool cancelled = false;
    std::string error;
    std::string out_wav;
    double seconds = 0.0;
    bool recovery_audio = false;
    // 实际执行设备（GPU 插件回传）：device_index=-1 表示 CPU/未知；device 为可展示
    // 标识（如 cuda:0 / cpu）。保持既有字段语义不变，仅追加观察信息（R14）。
    int device_index = -1;
    std::string device;
};

} // namespace voc::compute::gsv
