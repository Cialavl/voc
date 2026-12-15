// ============================================================================
// @layer pure-contract —— GSV 请求参数与展示枚举（纯项目值类型）
//
// 这里只放值类型：没有实现、没有第三方 SDK、没有文件系统访问，任何层（compute/training/
// workflows/服务/模型）都可以安全导入。GSV 的推理服务接口（Request/Events/Engine/Runner）与
// 内部模型适配器 C ABI 在模块 gsv.service（gsv_service_api.ixx）中；模块 gsv（gsv_api.ixx）
// 作为兼容门面 export import 两者，既有 `import gsv;` 调用方源码不变。
//
// 分区由 code/tools/check_architecture.py 的 ARCH-GSV-LAYER 规则静态校验（R19）。
// ============================================================================

export module gsv.contracts;
import std;

export extern "C++" {

// ---- @layer pure-contract：离线会话缓存参数（值类型，无实现依赖） ----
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

struct SemanticStreamingOptions {
    double chunk_seconds = 2.0;
    double lookahead_seconds = 0.12;
    double overlap_seconds = 0.04;
    double gpt_lookahead_seconds = 0.5;
    std::int64_t token_interval = 16;
    bool hybrid = false;
};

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

}  // namespace gsv

}
