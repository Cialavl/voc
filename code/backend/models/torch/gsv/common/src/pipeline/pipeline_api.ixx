export module gsv.pipeline;
import std;
export import gsv;
export import gsv.frontend.frontend_types;
export import gsv.model;
export import gsv.acoustic.chunk_plan;
export import gsv.t2s.plan;

export extern "C++" {

// ============================================================================
// gsv_cpp —— src/pipeline/fp16_probe.hpp
//
// 模块级 fp16 验证（--fp16-probe）：用 <models>/probe 下的固定输入，把每个模块分别在
// CUDA fp32 / CUDA fp16 下前向，比较 max_abs / SNR / corr（整数输出比较全等率）。
// 不加载完整会话、不依赖 RNG，因此结果可复现；用于回答「哪些图支持 half、哪些必须回退 fp32」。
// ============================================================================

namespace gsv::pipeline {

struct Fp16ProbeOptions {
    std::filesystem::path models_dir;  // 含 8 个 .pt 与 probe/ 的模型目录
    std::filesystem::path probe_dir;   // 探针目录；空 = <models_dir>/probe
    int device_index = 0;              // CUDA 设备序号
};

// 退出码：0 = 全部 case 跑完（含 HALF-UNSUPPORTED 的如实记录）；1 = 有意外失败；2 = 参数/环境错误
int run_fp16_probe(const Fp16ProbeOptions& options);

}  // namespace gsv::pipeline

// ============================================================================
// src/pipeline/infer.hpp —— --infer：文本 + 参考音 -> 48 kHz wav（功能对齐 WebUI 推理）
//
// 数据流（对齐 GPT_SoVITS/inference_webui.py::get_tts_wav / TTS.run 的非流式路径）：
//   ref_text  --Frontend.process-->  phones0 / bert0（zh 段过 bert.pt，en 段补零）
//   text      --Frontend.preprocess(cutX)--> 若干 chunk（每 chunk: phones1/bert1）
//   ref_wav   --(resample 16k/32k)-->  ref16k / ref32k
//   每个 chunk: run_v5_pipeline -> 48k 片段；片段峰值>1 归一化；末尾补
//               int(32000 * fragment_interval) 个零（复刻 TTS.py audio_postprocess）
//   片段拼接 -> out wav（48 kHz / mono / PCM16）
//
// 支持的推理参数：
//   * top_k / top_p / temperature / repetition_penalty / speed / seed / fragment_interval 均可调；
//   * sample_steps / cfg_rate 支持原生运行时采样，也可使用匹配的导出变体；
//   * V5 Turbo 和 V5 Dev 支持流式、cache-dit 和批量 T2S。
// ============================================================================

namespace gsv::pipeline {

struct InferOptions {
    std::filesystem::path gpt_weights;
    std::filesystem::path sovits_weights;
    std::filesystem::path sovits_base;
    std::filesystem::path models_dir;   // 8 个 .pt
    std::filesystem::path data_dir;     // out/models/frontend
    std::filesystem::path ref_wav;      // 参考音频
    std::filesystem::path ref16k_wav;   // 可选：直接给 16k（隔离重采样差异，A/B 用）
    std::filesystem::path ref32k_wav;   // 可选：直接给 32k
    std::string ref_text;               // 参考文本（与 ref_wav 内容一致）
    std::string text;                   // 待合成文本
    frontend::Lang ref_lang = frontend::Lang::zh;
    frontend::Lang text_lang = frontend::Lang::zh;
    std::string split_method = "cut1";
    std::int64_t top_k = 15;
    double top_p = 1.0;
    double temperature = 1.0;
    double repetition_penalty = 1.35;
    double speed = 1.0;
    std::int64_t seed = 42;
    double fragment_interval = 0.3;
    // CFM 运行时变体（导出期常量，只能选已导出变体）：0 = 模型默认 steps，NaN = 模型默认 cfg
    std::int64_t sample_steps = 0;
    double cfg_rate = std::numeric_limits<double>::quiet_NaN();
    CacheDitOptions cache_dit;
    std::filesystem::path out_wav;
    std::filesystem::path stream_dir;  // 非空 = 流式模式（逐 CFM 块）：每块立刻写 chunk_XXX.wav，不写整段 wav
    // 分段返回（官方 TTS.run(return_fragment=True) 语义）：按文本 chunk 逐段返回并写
    // <out>_fragments/fragment_XXX.wav（每段 = 峰值归一化后的该段音频 + int(32000*interval) 静音）；
    // 同时仍写拼接后的整段 out_wav。与 stream_dir 互斥（后者是逐 CFM 块）。
    bool return_fragment = false;
    // ---- 批量 T2S（阶段 1，官方 TTS.run batch/parallel_infer 语义；见 docs/batch_infer_design.md）----
    // batch_size<=1 = 原逐条路径（零行为变化）；>1 = 文本 chunk 按官方 to_batch 分组，
    // 每组一次 t2s_batch.pt 批采样，VITS/CFM 仍逐 chunk 串行（官方 v5 同架构）。
    int batch_size = 1;
    double batch_threshold = 0.75;  // 官方 batch_threshold（split_bucket 贪心切批用）
    bool split_bucket = true;       // 官方 split_bucket（v5 官方在并行时也会关闭，见 infer.cpp 日志）
    bool use_cuda = false;             // GPU 版 exe（gsv_infer_gpu.exe）用；CPU-only 构建会报错
    int device_index = 0;
    // fp16 三态：-1 = auto（官方 device_config 规则）、1 = on、0 = off。
    // 仅 --infer 使用；CPU 设备/CPU-only 构建自动回退 fp32（写 warn）。
    int fp16_mode = -1;
    int repeat = 1;                    // 同一会话重复合成次数（测常驻会话/GPU 预热后性能）
};

// 退出码：0 成功 / 2 参数或数据错误 / 1 运行时异常（由 main 捕获再映射）
int run_infer(const InferOptions& options);

}  // namespace gsv::pipeline

// ============================================================================
// gsv_cpp —— src/pipeline/probe_common.hpp
// probe 目录相关的共用小工具（--probe-verify 与 --probe-pipeline 都要用）
// ============================================================================

namespace gsv::pipeline::probe {

inline constexpr std::int64_t kDefaultSeed = 20261121;

inline std::string size_text(const std::filesystem::path& path) {
    const double megabytes = static_cast<double>(gsv::model::ModelFiles::file_size(path)) / (1024.0 * 1024.0);
    return std::format("{:.1f} MB", megabytes);
}

// 从 probe/text.json 里取 "seed": 20261121（不引入 JSON 依赖，按已知导出格式做最小解析）
inline std::optional<std::int64_t> read_seed_from_text_json(const std::filesystem::path& path) {
    std::ifstream stream;
    stream.open(path, std::ios::binary);
    if (!stream) {
        return std::nullopt;
    }
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    const std::string text = buffer.str();
    const std::size_t key = text.find("\"seed\"");
    if (key == std::string::npos) {
        return std::nullopt;
    }
    std::size_t cursor = key + 6;
    while (cursor < text.size() &&
           (text[cursor] == ' ' || text[cursor] == ':' || text[cursor] == '\t' || text[cursor] == '\n' ||
            text[cursor] == '\r')) {
        ++cursor;
    }
    if (cursor >= text.size() || std::isdigit(static_cast<unsigned char>(text[cursor])) == 0) {
        return std::nullopt;
    }
    std::int64_t value = 0;
    while (cursor < text.size() && std::isdigit(static_cast<unsigned char>(text[cursor])) != 0) {
        value = value * 10 + (text[cursor] - '0');
        ++cursor;
    }
    return value;
}

// probe 目录解析：显式给出优先，否则 <models>/probe
inline std::filesystem::path resolve_probe_dir(const std::filesystem::path& models_dir,
                                               const std::filesystem::path& explicit_probe_dir) {
    if (!explicit_probe_dir.empty()) {
        return explicit_probe_dir;
    }
    return models_dir / "probe";
}

}  // namespace gsv::pipeline::probe

// ============================================================================
// gsv_cpp —— src/pipeline/probe_verify.hpp
//
// 两条「探针驱动」的验证入口（本头文件不暴露 torch 类型）：
//   run_probe_verify  —— 逐层加载 8 个 TorchScript 模块，用 probe/ 下的输入前向，
//                        与 probe/ 下的参考输出比对（任务 A：--probe-verify）
//   run_probe_pipeline —— 用 probe 的输入跑完整 v5 管线（含分块），
//                        验证分块 / 滚动尾 / 模块串联与逐层中间量（bundle 之外的补充验证）
// ============================================================================

namespace gsv::pipeline {

struct ProbeVerifyOptions {
    std::filesystem::path models_dir;  // 8 个 .pt 所在目录
    std::filesystem::path probe_dir;   // 探针目录；为空表示 <models_dir>/probe
    bool strict = false;               // true = 用 M1 原始口径 1e-5/1e-4（默认 = 跨实现数值一致口径）
};

struct ProbePipelineOptions {
    std::filesystem::path models_dir;
    std::filesystem::path probe_dir;
    bool strict = false;
};

// 退出码：0 全部通过 / 1 有失败
int run_probe_verify(const ProbeVerifyOptions& options);
int run_probe_pipeline(const ProbePipelineOptions& options);

}  // namespace gsv::pipeline

namespace gsv::pipeline {

int run_resample_dump(const std::filesystem::path& in_wav, std::int64_t target_sr,
                      const std::filesystem::path& out_wav);

}  // namespace gsv::pipeline

// ============================================================================
// gsv_cpp —— src/pipeline/run_bundle.hpp
//
// 任务 B：--run-bundle
//   bundle 是 Python 侧用 torch.save(dict) 落盘的「输入 + 参考输出 + 逐块调试量」字典。
//   这里读输入 -> 跑完整 v5 管线 -> 逐项与参考输出对拍 -> 写 48k/mono/PCM16 wav。
//
// 输入与基准可分离（--reference-file）：
//   * bundle_path   提供输入（ref16k/ref32k/phones/bert/top_k/seed）
//   * reference_path 提供参考输出（ref_* 与 chunk*_*）；为空表示与 bundle_path 同一个文件
//   默认 bundle 文件名是 bundle_eager.pt（eager Python 管线产出的 ground truth），
//   也可用 --run-bundle <path> 显式指定；--reference-file 可再单独指定基准文件。
// ============================================================================

namespace gsv::pipeline {

struct RunBundleOptions {
    std::filesystem::path bundle_path;     // 输入 bundle（torch.save(dict)）
    std::filesystem::path reference_path;  // 参考输出 bundle；为空 = 同 bundle_path
    std::filesystem::path models_dir;      // 8 个 TorchScript 模块所在目录
    std::filesystem::path out_wav;         // 输出 wav（48 kHz / mono / PCM16）
    bool strict = false;                   // true = 用 M1 原始口径 1e-5/1e-4
};

// 退出码：0 全部通过（Parity 口径）/ 1 有不一致或异常
int run_bundle(const RunBundleOptions& options);

}  // namespace gsv::pipeline

// ============================================================================
// gsv_cpp —— src/pipeline/tolerances.hpp
//
// 对拍容差策略（两种口径，输出里两个都算、都打印，不隐藏任何一项）：
//
//   Parity（默认）—— 「跨实现数值一致」口径：
//     C++ 侧是静态 LibTorch 2.15（BLAS=OpenBLAS、stft=nnpack/pocketfft 的 C++ 版本），
//     Python 参考是 torch 2.7.1 轮子（CPU BLAS 走 MKL/oneDNN、cu128 构建）。
//     同一份 TorchScript 图，两套算子的归约顺序不同，逐层误差会这样分布（实测，v5turbo 探针）：
//       bert 8.6e-06 / ge 7.2e-07 / encp 7.2e-07 / cfm 1.2e-06 / vocoder 3.0e-08 / vq,t2s 逐 token 全等
//       ssl          max 3.0e-03  mean 5.2e-05   <- 12 层 transformer，matmul 累加差异
//       refprep.mel2 max 1.0e-04  mean 4.4e-07   <- stft + log(clamp(1e-5))，近零 bin 上 log 放大
//     这两层用「max 阈值 + 平均误差阈值」双条件判定：既允许跨实现尖峰，又不允许整体偏移。
//     下游不受影响：vq 的 codes 与 t2s 的 pred_semantic 均逐 token 完全一致。
//
//     【ssl 容差依据】HuBERT = 卷积特征提取 + 12 层 self-attention，误差主要来自 GEMM 归约顺序：
//       Python 参考是 torch 2.7.1+cu128 轮子（CPU BLAS 走 MKL/oneDNN），C++ 是静态 LibTorch 2.15
//       （链 OpenBLAS）。对照实验：GSV_DISABLE_MKLDNN=1 关掉 oneDNN 后 ssl 仍为 3.000e-03
//       （打开时 3.001e-03）、mel2 仍为 1.033e-04，说明与 oneDNN fast path 无关，是 BLAS 实现差异；
//       12 层残差+LayerNorm 会把每层 ~1e-7 的差异放大到 max 3e-3（mean 仅 5.2e-05）。
//       该差异经 vq 量化后完全消失（codes 逐 token 一致），不影响音质。
//
//     【永不容差】vq 的 codes、t2s 的 pred_semantic：整数张量一律要求逐元素完全一致（含 --strict）。
//
//   Strict—— M1 验收原始口径：浮点 1e-5（vocoder 1e-4），整数逐元素完全一致。
//     用 --strict 打开；会如实把 ssl / mel2 / final_mel 等跨版本敏感层判红。
//
// 判定逻辑在 model::TensorDiff::ok(max, mean)。
// ============================================================================

namespace gsv::pipeline {

enum class ToleranceMode {
    Parity,  // 默认：跨实现数值一致（含实测阈值）
    Strict,  // 原始口径：1e-5 / 1e-4
};

struct LayerTolerance {
    double max_abs = 1e-5;  // 最大绝对误差阈值
    double mean_abs = -1.0; // 平均绝对误差阈值；<0 表示不检查均值

    // "max<=1e-2,mean<=1e-4" / "max<=1e-5"
    [[nodiscard]] std::string describe() const;
};

// 全局默认（非跨版本敏感层）
inline constexpr LayerTolerance kToleranceStrict{1e-5, -1.0};
inline constexpr LayerTolerance kToleranceStrictVocoder{1e-4, -1.0};

// 探针层名：ssl / bert / vq / refprep / encp / t2s / cfm / vocoder
[[nodiscard]] LayerTolerance probe_tolerance(std::string_view layer, ToleranceMode mode);

// bundle 键名：ref_ssl / ref_mel2 / ref_final_mel_norm / ref_wav / chunk0_mu / chunk0_prompt ...
[[nodiscard]] LayerTolerance bundle_tolerance(std::string_view key, ToleranceMode mode);

}  // namespace gsv::pipeline

}
