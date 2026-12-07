// ============================================================================
// gsv/tts.h —— GPT-SoVITS v5 C++ 引擎公共接口（与 voc/lib/tvlib 风格对齐）
//
// 设计原则（与 tvlib 一致）：
//   * 不暴露任何 torch 头：调用方只看到 Request / Events / Result；
//   * 路径一律 UTF-8；进度/日志通过 Events 回调同步上报；
//   * 模型加载代价高（几秒~几十秒），Engine 常驻，加载一次多次生成；
//   * 输出固定 48 kHz / 16 bit / 单声道 WAV；流式模式按块回调 48 kHz int16 PCM。
// ============================================================================
#pragma once

#include "gsv/cache_dit.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <string_view>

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
