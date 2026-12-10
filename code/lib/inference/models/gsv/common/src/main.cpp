// ============================================================================
// gsv_cpp —— src/main.cpp
//
// CLI 入口（本文件不 include torch：所有 torch 相关实现都在 src/model 与
// src/pipeline 的 .cpp 里，这里只做参数解析与命令分发）。
//
//   --selftest        静态 LibTorch 链接 / CPU 算子 / 后端探测（M0 遗留）
//   --jit-probe       加载一个 TorchScript 模块并做一次前向
//   --probe-verify    8 个模块逐层对拍（任务 A）
//   --probe-pipeline  用 probe 输入跑完整管线，验证分块语义
//   --run-bundle      v5 全链路 + bundle 参考输出对拍（任务 B）
//   --train-poc       M4-a POC：S1 训练前向 TorchScript 的 C++ autograd 验证
//   --train-poc-s1-adam  M4-b POC：ScaledAdam + WarmupCosineLRSchedule C++ 移植对拍
//   --train-poc-s2    M5-a POC：S2（SoVITS v5 CFM）可微训练前向的 C++ forward/backward/3 步
//   --strict          对拍使用 M1 原始口径 1e-5 / 1e-4（默认是跨实现数值一致口径）
//   --reference-file  指定参考输出 bundle（默认与 --run-bundle 同一文件）
//   --version / -h
// ============================================================================

#include "core/log.hpp"
#include "gsv/tts.h"
#include "gsv/checkpoint_version.h"
#include "frontend/frontend_cli.hpp"
#include "core/paths.hpp"
#include "core/utf8.hpp"
#include "model/torch_diag.hpp"
#include "model/torch_env.hpp"
#include "model/fp16_auto.hpp"
#include "pipeline/fp16_probe.hpp"
#include "pipeline/infer.hpp"
#include "pipeline/resample_dump.hpp"
#include "pipeline/probe_verify.hpp"
#include "pipeline/sdpa_config.hpp"
#include "pipeline/sdpa_probe.hpp"
#include "pipeline/run_bundle.hpp"
#include "lib/training/synthesis/gsv/common/train/s1_adam_poc.hpp"
#include "lib/training/synthesis/gsv/common/train/official_data.hpp"
#include "lib/training/synthesis/gsv/common/train/s1_data.hpp"
#include "lib/training/synthesis/gsv/common/train/s1_finetune.hpp"
#include "lib/training/synthesis/gsv/common/train/s2_data.hpp"
#include "lib/training/synthesis/gsv/common/train/s2_finetune.hpp"
#include "lib/training/synthesis/gsv/common/train/s1_poc.hpp"
#include "lib/training/synthesis/gsv/common/train/s2_poc.hpp"
#include "lib/training/synthesis/gsv/common/train/slice_audio.hpp"
#include "lib/inference/models/frcrn/speech_frcrn_ans_cirm_16k/denoise.hpp"
#include "lib/training/synthesis/gsv/common/train/annotate.hpp"
#include "lib/inference/models/uvr/hp2/uvr_hp2.hpp"
#include "lib/training/synthesis/gsv/common/train/prepare_dataset.hpp"

#include <cstdlib>
#ifdef GSV_HAVE_YAML_CPP
#include <yaml-cpp/yaml.h>
#endif
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

constexpr char kProgramVersion[] = "0.2.0";

void print_usage() {
    std::println("gsv_cpp / gsv_infer —— GPT-SoVITS v5 C++ 推理工程（CPU / LibTorch 静态）");
    std::println("");
    std::println("用法:");
    gsv::train::print_slice_audio_usage();
    std::println("  gsv_infer --validate-reference --ref-audio <file>");
    gsv::train::print_denoise_usage();
    gsv::train::print_annotate_usage();
    gsv::train::print_uvr_usage();
    gsv::train::print_prepare_dataset_usage();
    std::println("  gsv_infer --selftest                                   静态 LibTorch 链接/算子自检");
    std::println("  gsv_infer --jit-probe <x.pt>                           加载 TorchScript 并做一次前向");
    std::println("  gsv_infer --probe-verify [--models <dir>] [--probe <dir>] [--strict]");
    std::println("                                                         8 个模块逐层对拍（任务 A）");
    std::println("  gsv_infer --probe-pipeline [--models <dir>] [--probe <dir>] [--strict]");
    std::println("                                                         用 probe 输入跑完整管线（分块验证）");
    std::println("  gsv_infer --run-bundle [<bundle.pt>] [--reference-file <ref.pt>] [--models <dir>] [--out <wav>] [--strict]");
    std::println("                                                         v5 全链路 + bundle 对拍（任务 B）");
    std::println("  gsv_infer --train-poc [--models <dir>]                  M4-a POC：S1 训练前向 C++ autograd（单步/3 步 SGD）");
    std::println("  gsv_infer --train-poc-s1-adam [--models <dir>]          M4-b POC：ScaledAdam + WarmupCosine 移植对拍（官方参考逐项）");
    std::println("  gsv_infer --train-poc-s2 [--models <dir>]               M5-a POC：S2（SoVITS v5 CFM）可微训练前向 + 3 步 SGD");
    std::println("  gsv_infer --train-s1-data (--exp-dir <exp>|--manifest <tsv>) --out <dir>");
    std::println("                                                         S1 数据特征（官方产物优先；含官方过滤规则）");
    std::println("  gsv_infer --train-s1 --features <dir> --out <dir>        S1 微调：ScaledAdam 训练循环（官方 lr quirk / 可选 cosine）");
    std::println("  gsv_infer --train-s2-data (--exp-dir <exp>|--manifest <tsv>) --out <dir> [--profile v4|v3]");
    std::println("                                                         S2 数据特征：ssl/spec/mel/text（v4=32k/100mel 默认）");
    std::println("  gsv_infer --train-s2 --features <dir> --out <dir>        S2 微调：AdamW + ExponentialLR（SynthesizerTrnV3 前向）");
    std::println("  gsv_infer --train-s1|--train-s2 --exp-dir <实验目录> [--out <训练目录>]");
    std::println("  gsv_infer --train-s1 -c <S1.yaml> 或 --train-s2 -c <S2.json>，命令行可覆盖配置参数");
    std::println("            直接读取已准备的实验，默认在实验下的 logs_s1_<版本> 或 logs_s2_<版本>[_lora_<秩>] 续训");
    std::println("  S2 训练默认口径 = 官方 v5 唯一入口 LoRA(r=32)：--sovits-base <同版 S2 全量底模.pth>");
    std::println("            [--lora-rank N=32] [--lora-version v5turbo|v5dev（缺省按底模名/meta 推断）]");
    std::println("            全参训练：--full-param（官方 s2_train_v3.py 路径，C++ 显式选项）");
    std::println("");
    std::println("训练选项（--train-s1 / --train-s2；不传则保持默认）:");
    std::println("  通用：--models <dir> --epochs N --batch N --lr X --max-steps N --seed N --device cpu|cuda");
    std::println("        --resume | --no-resume      自动续训（S1 读原生或 Lightning epoch/step 断点，S2 读 G_*.pth）");
    std::println("        --resume-from <ckpt>        显式指定续训 ckpt");
    std::println("        --no-full-ckpt              不写全量续训 ckpt（S1 s1_ckpt_e*.pt / S2 G_*.pth）");
    std::println("        --full-ckpt-every N         每 N 个 epoch 写一次全量 ckpt（默认 1）");
    std::println("        --no-mode-verify            关闭训练前 train()/eval() 数值探测");
    std::println("        --latest-ckpt               仅保留最新的续训检查点");
    std::println("        --no-inference-weights     S2 不导出推理权重");
    std::println("  S1：  --accum N（默认 4，官方梯度累积） --lr-mode official-quirk|cosine（默认 official-quirk）");
    std::println("        --lr-quirk X（默认 0.002） --lr-init X --lr-end X --warmup N --decay N（cosine 档）");
    std::println("        --beta1 X（默认 .9） --beta2 X（默认 .95） --clipping-scale X --clip-period N --size-period N");
    std::println("        S1/S2 多设备训练：--devices 0,1 或 --devices all");
    std::println("        S1/S2 公共推理权重：--exp-name <实验名> [--save-weight-dir <目录>]；S1 可指定 --version v5dev|v5turbo");
    std::println("        --no-half-ckpt --config-json <配置 json> --no-snapshots --freeze-layers N --patience K");
    std::println("        --dpo 使用 S1 偏好训练，实际训练批量减半（最少 1）");
    std::println("  S2：  --lr-gamma X（默认 0.999875） --beta1 X（默认 .8） --beta2 X（默认 .99） --eps X --weight-decay X");
    std::println("        --grad-ckpt（反向传播时重算 DiT 块）");
    std::println("        --exp-name <实验名>（S2 LoRA 输出 <实验名>_eN_sS_lR.pth）");
    std::println("  精度/数据：--amp auto|on|off（默认 auto：CUDA 开 autocast fp16 + GradScaler，对齐官方 fp16_run=true /");
    std::println("             s1 precision=16-mixed；CPU 自动回退 fp32）");
    std::println("        --data-workers N（数据加载并行，默认 4 = 官方 num_workers；0 = 单线程）");
    std::println("        --no-bucket-sampler（S2 关闭官方 DistributedBucketSampler 口径，用顺序/随机取样做 A/B）");
    std::println("        --no-shuffle（验证用：固定样本顺序，配合 --no-bucket-sampler 复现同 batch）");
    std::println("  说明：--lr 对 S1 是 ScaledAdam 初始 lr（默认 0.01；quirk 下首个 update 后被 0.002 覆盖），");
    std::println("        对 S2 是 AdamW lr（默认 1e-4）");
    std::println("  gsv_infer --s2-parity-dump <wav32k> --out <dump.pt> [--profile v4] [--basis <bin>]");
    std::println("                                                         导出 spec/mel 中间量（与官方 mel_processing 对拍）");
    std::println("  gsv_infer --export-features-raw <features.pt> --out <dir>");
    std::println("                                                         C++ 训练特征 -> Python 可读 raw（对拍/分析用）");
    std::println("  gsv_infer --fp16-probe [--models <dir>]              模块级 fp32 vs fp16 对比（probe 固定输入，CUDA）");
    std::println("  gsv_infer --sdpa-probe                               CUDA SDPA 四种后端计时/数值对比（FlashAttention 差异评估）");
    std::println("  --infer 可加 --sdpa-backend auto|flash|mem-efficient|math|cudnn  强制 LibTorch SDPA 后端（A/B 用）");
    std::println("  gsv_infer --frontend-dump --cases <f> [--lang zh|all_zh|en|auto|yue|all_yue|auto_yue|ja|all_ja|ko|all_ko] [--mode process|preprocess] [--method cut1]");
    std::println("                                                         文本前端 dump（golden 对拍用）");
    std::println("  gsv_infer --infer --ref-audio <wav> (--ref-text <s>|--ref-text-file <f>)");
    std::println("            [--gpt-weights <S1.ckpt|t2s.pt|directory>] [--sovits-weights <S2.pth>]");
    std::println("            [--sovits-base <original V5 S2.pth>] (for --sovits-weights LoRA)");
    std::println("            (--text <s>|--text-file <f>) [--ref-lang zh|all_zh|en|auto|yue|all_yue|auto_yue|ja|all_ja|ko|all_ko] [--text-lang ...]");
    std::println("            [--split-method cut0..cut5] [--top-k 15] [--top-p 1.0] [--temperature 1.0]");
    std::println("            [--cache-dit off|auto|f4|f8|f16] [--dbcache-fn N] [--dbcache-threshold X]");
    std::println("            [--dbcache-warmup N] [--dbcache-downsample N] [--dbcache-force]");
    std::println("            [--repetition-penalty 1.35] [--speed 1.0] [--seed 42] [--fragment-interval 0.3]");
    std::println("            [--sample-steps N] [--cfg-rate X]   CFM 采样参数（步数 0 或参数省略时用模型默认值）");
            std::println("            [--return-fragment]                 分段返回（官方 TTS.run(return_fragment=True) 语义）：按文本段");
            std::println("                                                返回，写 <out>_fragments/fragment_XXX.wav（与 --stream-dir 互斥）");
    std::println("            [--stream-dir <dir>]                流式（逐 CFM 块）：每块生成完立刻写 chunk_XXX.wav");
    std::println("            [--batch-size N] [--batch-threshold 0.75] [--split-bucket 0|1]");
    std::println("                                                批量 T2S（阶段 1，官方 TTS.run batch 语义）：文本 chunk 按官方");
    std::println("                                                to_batch 分组，一次批采样；VITS/CFM 仍逐 chunk 串行。");
    std::println("                                                N=1 = 原逐条路径（默认）；需要 out/models/<v>/t2s_batch.pt");
    std::println("            [--device auto|cpu|cuda|cuda:N]     按算力、显存选卡或指定设备编号");
    std::println("            [--fp16|--no-fp16|--fp16-auto]      fp16 三态（默认 auto：CUDA+官方 device_config 规则满足才开；");
    std::println("                                                CPU 恒 fp32；模块白名单/回退见 docs/api.md）");
    std::println("            [--repeat N]                        同一会话重复合成 N 次（压测/预热用）");
    std::println("            [--ref16k-wav <wav>] [--ref32k-wav <wav>] [--out <wav>] [--version v5turbo|v5dev]");
    std::println("                                                         文本 + 参考音 -> 48 kHz wav（v5）");
    std::println("  gsv_infer --version                                    打印版本");
    std::println("  gsv_infer -h | --help                                  显示本帮助");
    std::println("");
    std::println("默认路径（不依赖当前工作目录）:");
    std::println("  --models  <工程根>/out/models/v5turbo（从 exe 所在目录向上查找工程根）");
    std::println("  --probe   <models>/probe");
    std::println("  --run-bundle 省略路径时 = <models>/bundle_eager.pt（eager Python ground truth）");
    std::println("  --reference-file 省略时 = 与 --run-bundle 同一文件");
    std::println("  --train-poc / --train-poc-s1-adam 省略 --models 时 = <工程根>/out/models/train");
    std::println("  --exp-dir 省略时训练数据走 manifest fallback；官方产物由 tools/py/prepare_official_data.py 生成");
    std::println("  --profile v4（默认）= 32k/1280/320/100mel（官方 V4 loader + 推理 mel2）；v3 = 24k/1024/256（历史兼容）");
    std::println("  --out     <工程根>/out/output_audio/cpp_run_bundle.wav");
    std::println("");
    std::println("对拍口径:");
    std::println("  默认 Parity：整数逐元素全等；浮点用跨实现数值一致阈值（ssl/mel2 等敏感层见 src/pipeline/tolerances.hpp）");
    std::println("  --strict   ：M1 原始口径 1e-5（vocoder/wav 1e-4），跨版本敏感层会如实报红");
}

// 解析结果：一条命令 + 若干可选路径/开关
struct CommandLine {
    std::string command;      // selftest / jit-probe / probe-verify / probe-pipeline / run-bundle / version
    std::string models_text;  // --models 的 UTF-8 文本
    std::string gpt_weights_text;
    std::string sovits_weights_text;
    std::string sovits_base_text;
    std::string probe_text;   // --probe
    std::string bundle_text;  // --run-bundle 的路径（可省略）
    std::string jit_text;     // --jit-probe 的路径
    std::string out_text;     // --out
    std::string reference_text;  // --reference-file
    std::string cases_text;      // --cases（--frontend-dump 用）
    std::string lang_text;       // --lang zh|en
    std::string method_text;     // --method cut0..cut5
    std::string mode_text;       // --mode process|preprocess
    std::string data_dir_text;   // --data-dir（默认 <工程根>/out/models/frontend）
    std::string ref_audio_text;  // --ref-audio
    std::string ref16k_text;     // --ref16k-wav（A/B：直接用 16k，隔离重采样差异）
    std::string ref32k_text;     // --ref32k-wav
    std::string ref_text_value;  // --ref-text（直接文本）
    std::string ref_text_file;   // --ref-text-file
    std::string text_value;      // --text
    std::string text_file;       // --text-file
    std::string ref_lang_text;   // --ref-lang zh|en
    std::string text_lang_text;  // --text-lang zh|en
    std::string split_method_text = "cut5";  // --split-method
    std::string top_k_text;      // --top-k
    std::string top_p_text;      // --top-p
    std::string temperature_text;      // --temperature（T2S 采样温度，注意不是 CFM 噪声温度）
    std::string rep_penalty_text;      // --repetition-penalty
    std::string fragment_text;   // --fragment-interval
    std::string seed_text;       // --seed
    std::string speed_text;      // --speed（语速，WebUI 同名参数）
    std::string sample_steps_text;  // --sample-steps N（CFM 运行时变体步数：0=模型默认）
    std::string cfg_rate_text;      // --cfg-rate X（CFM 运行时 CFG：缺省=模型默认）
    std::string cache_dit_text;
    std::string dbcache_fn_text;
    std::string dbcache_threshold_text;
    std::string dbcache_warmup_text;
    std::string dbcache_downsample_text;
    bool dbcache_force = false;
    std::string sr_text;         // --sr（--resample-dump 用）
    std::string version_text;    // --version 作为「模型版本」参数（v5turbo / v5dev），仅 --infer 用
    std::string stream_dir_text;  // --stream-dir（流式：每 CFM 块立刻写 chunk_XXX.wav）
    bool return_fragment = false;  // --return-fragment（官方 return_fragment 语义：按文本段返回）
    std::string training_devices;
    std::string device_text;     // --device cpu|cuda（仅 GPU 版 exe 支持 cuda）
    int fp16_mode = -1;           // --fp16/--no-fp16/--fp16-auto：1/0/-1（auto）
    std::string repeat_text;     // --repeat N（同一会话重复合成，压测用）
    std::string batch_size_text;      // --batch-size N（批量 T2S，阶段 1；1 = 逐条）
    std::string batch_threshold_text; // --batch-threshold X（官方 split_bucket 阈值）
    std::string split_bucket_text;    // --split-bucket 0|1（官方 split_bucket）
    std::string manifest_text;   // --manifest（S1 数据特征构建）
    std::string exp_dir_text;    // --exp-dir（官方预处理产物目录）
    std::string train_config;
    std::string source_pretrain, source_resume_step;
    std::filesystem::path phoneme_table, semantic_table;
    std::optional<int> max_training_seconds;
    std::optional<int> training_log_interval;
    std::string experiment_name;
    std::string save_weight_dir;
    std::string profile_text;    // --profile v4|v3（S2 mel 口径）
    std::string dump_wav_text;   // --s2-parity-dump 的 wav 路径
    std::string raw_pt_text;     // --export-features-raw 的 features.pt 路径
    std::string features_text;   // --features（S1 微调特征目录）
    std::string epochs_text;     // --epochs
    std::string batch_text;      // --batch
    std::string lora_rank_text;
    std::string lora_version_text;
    std::string lr_text;         // --lr
    std::string max_steps_text;  // --max-steps
    std::string basis_text;          // --basis（S2 mel 基矩阵）
    std::string freeze_layers_text;  // --freeze-layers N
    bool dpo = false;
    std::string patience_text;       // --patience K（早停）
    bool no_snapshots = false;       // --no-snapshots
    bool strict = false;

    // ---- 训练循环新选项（task-5 实现，task-8 接线；不传时行为=默认）----
    std::string accum_text;             // --accum N（S1 梯度累积批数，官方 4）
    std::string train_lr_mode_text;     // --lr-mode official-quirk|cosine（S1 学习率口径）
    std::string resume_from_text;       // --resume-from <ckpt>
    std::string full_ckpt_every_text;   // --full-ckpt-every N
    std::string lr_gamma_text;          // --lr-gamma X（S2 ExponentialLR gamma）
    std::string lr_quirk_text;          // --lr-quirk X（S1 官方 quirk 锁定值，默认 0.002）
    std::string lr_init_text;           // --lr-init X（S1 公式档 init_lr）
    std::string lr_end_text;            // --lr-end X（S1 公式档 end_lr）
    std::string warmup_text;            // --warmup N（S1 公式档 warmup_steps）
    std::string decay_text;             // --decay N（S1 公式档 decay_steps）
    std::string beta1_text;             // --beta1（S1 0.9 / S2 0.8 的覆盖值）
    std::string beta2_text;             // --beta2（S1 0.95 / S2 0.99 的覆盖值）
    std::string eps_text;               // --eps（S2 AdamW eps）
    std::string weight_decay_text;      // --weight-decay（S2 AdamW weight_decay）
    std::string clipping_scale_text;    // --clipping-scale（S1 ScaledAdam clipping_scale）
    std::string clip_period_text;       // --clip-period（S1 clipping_update_period）
    std::string size_period_text;       // --size-period（S1 size_update_period）
    std::string config_json_text;       // --config-json（S1 半精度 ckpt 的 config 来源）
    gsv::train::S1YamlConfig s1_yaml;
    bool resume = true;                 // --resume / --no-resume（默认续训）
    bool no_full_ckpt = false;          // --no-full-ckpt
    bool latest_ckpt = false;
    bool no_inference_weights = false;
    bool no_half_ckpt = false;          // --no-half-ckpt（仅 S1）
    bool no_mode_verify = false;        // --no-mode-verify（关闭 train/eval 数值探测）
    bool grad_ckpt = false;             // --grad-ckpt（S2 use_grad_ckpt）
    bool full_param = false;            // --full-param（S2 显式全参训练；官方 v5 默认 LoRA r=32）
    std::string amp_text;               // --amp auto|on|off（训练 AMP/GradScaler；官方 fp16_run=true）
    std::string data_workers_text;      // --data-workers N（训练数据加载并行度，官方 num_workers=4）
    bool bucket_sampler = true;         // --no-bucket-sampler（关掉官方 DistributedBucketSampler 口径）
    bool shuffle_train = true;          // --no-shuffle（验证用：固定样本顺序）
    std::string n_process_text;         // --n-process N（切片/数据集准备内置并行；官方切片默认 4）
    std::string sdpa_backend_text;      // --sdpa-backend auto|flash|mem-efficient|math|cudnn
};

// Official WebUI files use paths relative to the process working directory.
void read_training_config(CommandLine& cli) {
#ifdef GSV_HAVE_YAML_CPP
    const bool s1 = cli.command == "train-s1";
    if (!s1 && cli.command != "train-s2") throw std::invalid_argument("训练配置仅适用于 --train-s1 或 --train-s2");
    std::ifstream file(gsv::utf8::to_path(cli.train_config),std::ios::binary);
    if (!file) throw std::invalid_argument("无法读取训练配置：" + cli.train_config);
    const auto root = YAML::Load(file);
    const auto train = root["train"];
    if (!train.IsMap()) throw std::invalid_argument("训练配置缺少 train 字段");
    if (s1 && cli.training_devices.empty()) {
        if (const char* visible = std::getenv("_CUDA_VISIBLE_DEVICES"))
            _putenv_s("CUDA_VISIBLE_DEVICES",visible);
    }
    if (cli.device_text.empty())
        cli.device_text = gsv::model::resolve_fp16_auto(true,-1).cuda_available ? "cuda" : "cpu";
    const auto field = [](std::string& target,const YAML::Node& value) {
        if (target.empty() && value && !value.IsNull()) target = value.as<std::string>();
    };
    const auto flag = [](const YAML::Node& value, bool fallback) {
        if (!value || value.IsNull()) return fallback;
        const auto raw = value.Scalar();
        if (raw == "0" || raw == "1") return raw == "1";
        return value.as<bool>();
    };
    field(cli.epochs_text,train["epochs"]);
    field(cli.batch_text,train["batch_size"]);
    field(cli.seed_text,train["seed"]);
    cli.latest_ckpt |= flag(train["if_save_latest"],false);
    const bool publish = flag(train["if_save_every_weights"],true);
    const auto data = root["data"];
    if (s1) {
        const auto read = [](const YAML::Node& section, const char* key, auto& target) {
            if (section && section[key]) {
                using T=typename std::decay_t<decltype(target)>::value_type;
                target=section[key].as<T>();
            }
        };
        auto& yc=cli.s1_yaml;
        yc.from_yaml = true;
        const auto model=root["model"];
        read(model,"head",yc.heads); read(model,"dropout",yc.embedding_dropout);
        read(model,"vocab_size",yc.vocab); read(model,"phoneme_vocab_size",yc.phone_vocab);
        read(model,"embedding_dim",yc.embedding_dim); read(model,"hidden_dim",yc.hidden_dim);
        read(model,"n_layer",yc.layers); read(model,"EOS",yc.eos);
        read(model,"linear_units",yc.linear_units); read(model,"random_bert",yc.random_bert);
        read(data,"pad_val",yc.pad_value); read(data,"max_eval_sample",yc.max_eval_samples);
        read(train,"gradient_clip",yc.gradient_clip); read(root["inference"],"top_k",yc.inference_top_k);
        cli.no_half_ckpt |= !publish;
        cli.dpo |= flag(train["if_dpo"],false);
        field(cli.gpt_weights_text,root["pretrained_s1"]);
        field(cli.experiment_name,train["exp_name"]);
        field(cli.save_weight_dir,train["half_weights_save_dir"]);
        field(cli.full_ckpt_every_text,train["save_every_n_epoch"]);
        field(cli.out_text,root["output_dir"]);
        field(cli.version_text,root["version"]);
        if (cli.version_text.empty() && (gsv::utf8::to_path(cli.out_text).filename() == "logs_s1_v5dev" ||
            gsv::utf8::to_path(cli.save_weight_dir).filename() == "GPT_weights_v5dev")) cli.version_text = "v5dev";
        if (data) {
            field(cli.data_workers_text,data["num_workers"]);
            if (data["max_sec"]) {
                cli.max_training_seconds = data["max_sec"].as<int>();
                if (*cli.max_training_seconds <= 0) throw std::invalid_argument("S1 max_sec 必须为正数");
            }
        }
        if (const auto opt = root["optimizer"]) {
            field(cli.lr_text,opt["lr"]); field(cli.lr_init_text,opt["lr_init"]); field(cli.lr_end_text,opt["lr_end"]);
            field(cli.warmup_text,opt["warmup_steps"]); field(cli.decay_text,opt["decay_steps"]);
        }
        if (cli.amp_text.empty() && train["precision"]) {
            const auto precision = train["precision"].as<std::string>();
            if (precision == "16-mixed" || precision == "16") cli.amp_text = "auto";
            else if (precision == "32" || precision == "32-true") cli.amp_text = "off";
            else throw std::invalid_argument("不支持的 S1 precision：" + precision);
        }
        if (cli.features_text.empty() && cli.exp_dir_text.empty() && root["train_phoneme_path"]) {
            const auto phones = gsv::utf8::to_path(root["train_phoneme_path"].as<std::string>());
            const auto semantic = gsv::utf8::to_path(root["train_semantic_path"].as<std::string>());
            cli.phoneme_table = phones;
            cli.semantic_table = semantic;
            cli.exp_dir_text = gsv::utf8::to_utf8(std::filesystem::absolute(phones).parent_path());
        }
    } else {
        cli.no_inference_weights |= !publish;
        cli.grad_ckpt |= flag(train["grad_ckpt"],false);
        field(cli.sovits_base_text,train["pretrained_s2G"]);
        field(cli.save_weight_dir,root["save_weight_dir"]); field(cli.experiment_name,root["name"]);
        if (!cli.full_param) {
            field(cli.lora_rank_text,train["lora_rank"]);
            if (const auto model = root["model"]) field(cli.lora_version_text,model["version"]);
        }
        if (cli.features_text.empty() && data) field(cli.exp_dir_text,data["exp_dir"]);
        field(cli.full_ckpt_every_text,train["save_every_epoch"]);
        if (train["log_interval"]) {
            cli.training_log_interval = train["log_interval"].as<int>();
            if (*cli.training_log_interval <= 0) throw std::invalid_argument("S2 log_interval 必须为正数");
        }
        field(cli.lr_text,train["learning_rate"]); field(cli.eps_text,train["eps"]); field(cli.lr_gamma_text,train["lr_decay"]);
        if (const auto betas = train["betas"]) {
            if (!betas.IsSequence() || betas.size()!=2) throw std::invalid_argument("S2 betas 需要两个数值");
            field(cli.beta1_text,betas[0]); field(cli.beta2_text,betas[1]);
        }
        if (cli.amp_text.empty()) cli.amp_text = flag(train["fp16_run"],true) ? "auto" : "off";
        if (cli.device_text == "cuda") field(cli.training_devices,train["gpu_numbers"]);
    }
#else
    throw std::invalid_argument("读取训练配置需要构建时提供原生 yaml-cpp SDK");
#endif
}

// 供 --infer 使用的文件/数值解析（出错直接 log + 退出 2，保持 main 简洁）
std::string read_text_file_utf8(const std::string& path_text) {
    std::ifstream stream(std::filesystem::u8path(path_text), std::ios::binary);
    if (!stream) {
        gsv::log::error("无法读取文本文件: {}", path_text);
        return {};
    }
    std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF && static_cast<unsigned char>(text[1]) == 0xBB &&
        static_cast<unsigned char>(text[2]) == 0xBF) {
        text.erase(0, 3);
    }
    return text;
}

bool parse_i64(const std::string& text, std::int64_t* out) {
    try {
        *out = std::stoll(text);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_double(const std::string& text, double* out) {
    try {
        *out = std::stod(text);
        return true;
    } catch (...) {
        return false;
    }
}

// 训练选项解析：把 text 解析为 int/double 并校验范围；失败时打印带 flag 名的错误
bool read_int_option(const std::string& text, std::string_view flag, std::int64_t minimum,
                     std::int64_t maximum, std::int64_t* out) {
    std::int64_t value = 0;
    if (!parse_i64(text, &value)) {
        gsv::log::error("{} 不是整数: {}", flag, text);
        return false;
    }
    if (value < minimum || value > maximum) {
        gsv::log::error("{} 超出范围 [{}, {}]: {}", flag, minimum, maximum, value);
        return false;
    }
    *out = value;
    return true;
}

bool read_double_option(const std::string& text, std::string_view flag, double minimum, double maximum,
                        double* out) {
    double value = 0.0;
    if (!parse_double(text, &value)) {
        gsv::log::error("{} 不是数字: {}", flag, text);
        return false;
    }
    if (value < minimum || value > maximum) {
        gsv::log::error("{} 超出范围 [{}, {}]: {}", flag, minimum, maximum, value);
        return false;
    }
    *out = value;
    return true;
}

std::filesystem::path default_out_infer_wav() {
    return gsv::core::project_root() / "out" / "output_audio" / "cpp_infer.wav";
}

std::filesystem::path default_out_wav() {
    return gsv::core::project_root() / "out" / "output_audio" / "cpp_run_bundle.wav";
}

std::string ascii_lower(std::string text) {
    for (char& ch : text) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    return text;
}

// S2 LoRA 版本（07=v5dev / 08=v5turbo）推断：优先显式参数，其次底模文件名（官方
// gsv-v5-pretrained/s2Gv5turbo.pth、s2Gv5dev.pth），最后 <models>/meta.json 的 version。
// 官方 webui.py:544-547 用训练配置里的 model.version 决定走哪个 v5 分支，LoRA 头字节与底模同版。
std::string infer_lora_version(const std::string& explicit_version, const std::filesystem::path& base,
                               const std::string& models_text) {
    if (!explicit_version.empty()) {
        if (explicit_version == "v5turbo" || explicit_version == "v5dev") return explicit_version;
        return {};
    }
    if (const auto detected = gsv::model::identify_v5_checkpoint(base); !detected.empty()) return std::string(detected);
    const std::string name = ascii_lower(gsv::utf8::to_utf8(base.filename()));
    if (name.find("v5turbo") != std::string::npos || name.find("v5_turbo") != std::string::npos ||
        name.find("turbo") != std::string::npos) {
        return "v5turbo";
    }
    if (name.find("v5dev") != std::string::npos || name.find("v5_dev") != std::string::npos ||
        name.find("dev") != std::string::npos) {
        return "v5dev";
    }
    const std::filesystem::path models = models_text.empty()
                                             ? gsv::core::default_models_dir("v5turbo")
                                             : gsv::utf8::to_path(models_text);
    std::ifstream meta(models / "meta.json", std::ios::binary);
    if (meta) {
        const std::string text((std::istreambuf_iterator<char>(meta)), std::istreambuf_iterator<char>());
        const auto version = text.find("\"version\"");
        if (version != std::string::npos) {
            const std::string tail = text.substr(version, 96);
            if (tail.find("v5turbo") != std::string::npos) return "v5turbo";
            if (tail.find("v5dev") != std::string::npos) return "v5dev";
        }
    }
    return {};
}

}  // namespace

static int run_cli(int argc, char** argv) {
    if (argc > 1 && std::string_view(argv[1]) == "--slice-audio") {
        return gsv::train::run_slice_audio_cli({argv + 2, static_cast<std::size_t>(argc - 2)});
    }
    if (argc > 1 && std::string_view(argv[1]) == "--denoise") {
        return gsv::train::run_denoise_cli({argv + 2, static_cast<std::size_t>(argc - 2)});
    }
    if (argc > 1 && std::string_view(argv[1]) == "--annotate") {
        return gsv::train::run_annotate_cli({argv + 2, static_cast<std::size_t>(argc - 2)});
    }
    if (argc > 1 && std::string_view(argv[1]) == "--uvr") {
        return gsv::train::run_uvr_cli({argv + 2, static_cast<std::size_t>(argc - 2)});
    }
    if (argc > 1 && std::string_view(argv[1]) == "--prepare-dataset") {
        return gsv::train::run_prepare_dataset_cli({argv + 2, static_cast<std::size_t>(argc - 2)});
    }
    CommandLine cli;
    bool show_help = false;

    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        auto take_value = [&](std::string& target) -> bool {
            if (index + 1 >= argc) {
                gsv::log::error("{} 需要一个参数", argument);
                return false;
            }
            target = argv[++index];
            return true;
        };

        if (argument == "-c" || argument == "--config" || argument == "--config_file") {
            if (!take_value(cli.train_config)) return 2;
            continue;
        }
        if (argument == "-p" || argument == "--pretrain") {
            if (!take_value(cli.source_pretrain)) return 2;
            continue;
        }
        if (argument == "-rs" || argument == "--resume_step") {
            if (!take_value(cli.source_resume_step)) return 2;
            continue;
        }
        if (argument == "--save-weight-dir") {
            if (!take_value(cli.save_weight_dir)) return 2;
            continue;
        }
        if (argument == "--models") {
            if (!take_value(cli.models_text)) {
                return 2;
            }
        } else if (argument == "--gpt-weights") {
            if (!take_value(cli.gpt_weights_text)) return 2;
        } else if (argument == "--sovits-weights") {
            if (!take_value(cli.sovits_weights_text)) return 2;
        } else if (argument == "--sovits-base") {
            if (!take_value(cli.sovits_base_text)) return 2;
        } else if (argument == "--probe") {
            if (!take_value(cli.probe_text)) {
                return 2;
            }
        } else if (argument == "--out") {
            if (!take_value(cli.out_text)) {
                return 2;
            }
        } else if (argument == "--reference-file") {
            if (!take_value(cli.reference_text)) {
                return 2;
            }
        } else if (argument == "--strict") {
            cli.strict = true;
        } else if (argument == "--cases") {
            if (!take_value(cli.cases_text)) {
                return 2;
            }
        } else if (argument == "--lang") {
            if (!take_value(cli.lang_text)) {
                return 2;
            }
        } else if (argument == "--method") {
            if (!take_value(cli.method_text)) {
                return 2;
            }
        } else if (argument == "--mode") {
            if (!take_value(cli.mode_text)) {
                return 2;
            }
        } else if (argument == "--data-dir") {
            if (!take_value(cli.data_dir_text)) {
                return 2;
            }
        } else if (argument == "--validate-reference") {
            cli.command = "validate-reference";
        } else if (argument == "--frontend-dump") {
            cli.command = "frontend-dump";
        } else if (argument == "--infer") {
            cli.command = "infer";
        } else if (argument == "--resample-dump") {
            cli.command = "resample-dump";
        } else if (argument == "--sr") {
            if (!take_value(cli.sr_text)) {
                return 2;
            }
        } else if (argument == "--ref-audio") {
            if (!take_value(cli.ref_audio_text)) {
                return 2;
            }
        } else if (argument == "--ref16k-wav") {
            if (!take_value(cli.ref16k_text)) {
                return 2;
            }
        } else if (argument == "--ref32k-wav") {
            if (!take_value(cli.ref32k_text)) {
                return 2;
            }
        } else if (argument == "--ref-text") {
            if (!take_value(cli.ref_text_value)) {
                return 2;
            }
        } else if (argument == "--ref-text-file") {
            if (!take_value(cli.ref_text_file)) {
                return 2;
            }
        } else if (argument == "--text") {
            if (!take_value(cli.text_value)) {
                return 2;
            }
        } else if (argument == "--text-file") {
            if (!take_value(cli.text_file)) {
                return 2;
            }
        } else if (argument == "--ref-lang") {
            if (!take_value(cli.ref_lang_text)) {
                return 2;
            }
        } else if (argument == "--text-lang") {
            if (!take_value(cli.text_lang_text)) {
                return 2;
            }
        } else if (argument == "--split-method") {
            if (!take_value(cli.split_method_text)) {
                return 2;
            }
        } else if (argument == "--top-k") {
            if (!take_value(cli.top_k_text)) {
                return 2;
            }
        } else if (argument == "--top-p") {
            if (!take_value(cli.top_p_text)) {
                return 2;
            }
        } else if (argument == "--temperature") {
            if (!take_value(cli.temperature_text)) {
                return 2;
            }
        } else if (argument == "--repetition-penalty") {
            if (!take_value(cli.rep_penalty_text)) {
                return 2;
            }
        } else if (argument == "--fragment-interval") {
            if (!take_value(cli.fragment_text)) {
                return 2;
            }
        } else if (argument == "--seed") {
            if (!take_value(cli.seed_text)) {
                return 2;
            }
        } else if (argument == "--speed") {
            if (!take_value(cli.speed_text)) {
                return 2;
            }
        } else if (argument == "--sample-steps") {
            if (!take_value(cli.sample_steps_text)) {
                return 2;
            }
        } else if (argument == "--cfg-rate") {
            if (!take_value(cli.cfg_rate_text)) {
                return 2;
            }
        } else if (argument == "--cache-dit") {
            if (!take_value(cli.cache_dit_text)) return 2;
        } else if (argument == "--dbcache-fn") {
            if (!take_value(cli.dbcache_fn_text)) return 2;
        } else if (argument == "--dbcache-threshold") {
            if (!take_value(cli.dbcache_threshold_text)) return 2;
        } else if (argument == "--dbcache-warmup") {
            if (!take_value(cli.dbcache_warmup_text)) return 2;
        } else if (argument == "--dbcache-downsample") {
            if (!take_value(cli.dbcache_downsample_text)) return 2;
        } else if (argument == "--dbcache-force") {
            cli.dbcache_force = true;
        } else if (argument == "--run-bundle") {
            cli.command = "run-bundle";
            // 路径可省略：省略时用 <models>/bundle_eager.pt
            if (index + 1 < argc && argv[index + 1][0] != '-') {
                cli.bundle_text = argv[++index];
            }
        } else if (argument == "--jit-probe") {
            cli.command = "jit-probe";
            if (!take_value(cli.jit_text)) {
                return 2;
            }
        } else if (argument == "--probe-verify") {
            cli.command = "probe-verify";
        } else if (argument == "--probe-pipeline") {
            cli.command = "probe-pipeline";
        } else if (argument == "--train-poc") {
            cli.command = "train-poc";
        } else if (argument == "--train-poc-s1-adam") {
            cli.command = "train-poc-s1-adam";
        } else if (argument == "--train-poc-s2") {
            cli.command = "train-poc-s2";
        } else if (argument == "--train-s1-data") {
            cli.command = "train-s1-data";
        } else if (argument == "--train-s1") {
            cli.command = "train-s1";
        } else if (argument == "--manifest") {
            if (!take_value(cli.manifest_text)) {
                return 2;
            }
        } else if (argument == "--exp-name") {
            if (!take_value(cli.experiment_name)) return 2;
        } else if (argument == "--exp-dir") {
            if (!take_value(cli.exp_dir_text)) {
                return 2;
            }
        } else if (argument == "--profile") {
            if (!take_value(cli.profile_text)) {
                return 2;
            }
        } else if (argument == "--s2-parity-dump") {
            cli.command = "s2-parity-dump";
            if (!take_value(cli.dump_wav_text)) {
                return 2;
            }
        } else if (argument == "--export-features-raw") {
            cli.command = "export-features-raw";
            if (!take_value(cli.raw_pt_text)) {
                return 2;
            }
        } else if (argument == "--features") {
            if (!take_value(cli.features_text)) {
                return 2;
            }
        } else if (argument == "--epochs") {
            if (!take_value(cli.epochs_text)) {
                return 2;
            }
        } else if (argument == "--batch") {
            if (!take_value(cli.batch_text)) {
                return 2;
            }
        } else if (argument == "--lora-rank") {
            if (!take_value(cli.lora_rank_text)) return 2;
        } else if (argument == "--lora-version") {
            if (!take_value(cli.lora_version_text)) return 2;
        } else if (argument == "--lr") {
            if (!take_value(cli.lr_text)) {
                return 2;
            }
        } else if (argument == "--max-steps") {
            if (!take_value(cli.max_steps_text)) {
                return 2;
            }
        } else if (argument == "--dpo") {
            cli.dpo = true;
        } else if (argument == "--freeze-layers") {
            if (!take_value(cli.freeze_layers_text)) {
                return 2;
            }
        } else if (argument == "--patience") {
            if (!take_value(cli.patience_text)) {
                return 2;
            }
        } else if (argument == "--no-snapshots") {
            cli.no_snapshots = true;
        } else if (argument == "--accum") {
            if (!take_value(cli.accum_text)) {
                return 2;
            }
        } else if (argument == "--lr-mode") {
            if (!take_value(cli.train_lr_mode_text)) {
                return 2;
            }
        } else if (argument == "--resume") {
            cli.resume = true;
        } else if (argument == "--no-resume") {
            cli.resume = false;
        } else if (argument == "--resume-from") {
            if (!take_value(cli.resume_from_text)) {
                return 2;
            }
        } else if (argument == "--no-full-ckpt") {
            cli.no_full_ckpt = true;
        } else if (argument == "--full-ckpt-every") {
            if (!take_value(cli.full_ckpt_every_text)) {
                return 2;
            }
        } else if (argument == "--no-half-ckpt") {
            cli.no_half_ckpt = true;
        } else if (argument == "--no-mode-verify") {
            cli.no_mode_verify = true;
        } else if (argument == "--latest-ckpt") {
            cli.latest_ckpt = true;
        } else if (argument == "--no-inference-weights") {
            cli.no_inference_weights = true;
        } else if (argument == "--lr-gamma") {
            if (!take_value(cli.lr_gamma_text)) {
                return 2;
            }
        } else if (argument == "--lr-quirk") {
            if (!take_value(cli.lr_quirk_text)) {
                return 2;
            }
        } else if (argument == "--lr-init") {
            if (!take_value(cli.lr_init_text)) {
                return 2;
            }
        } else if (argument == "--lr-end") {
            if (!take_value(cli.lr_end_text)) {
                return 2;
            }
        } else if (argument == "--warmup") {
            if (!take_value(cli.warmup_text)) {
                return 2;
            }
        } else if (argument == "--decay") {
            if (!take_value(cli.decay_text)) {
                return 2;
            }
        } else if (argument == "--beta1") {
            if (!take_value(cli.beta1_text)) {
                return 2;
            }
        } else if (argument == "--beta2") {
            if (!take_value(cli.beta2_text)) {
                return 2;
            }
        } else if (argument == "--eps") {
            if (!take_value(cli.eps_text)) {
                return 2;
            }
        } else if (argument == "--weight-decay") {
            if (!take_value(cli.weight_decay_text)) {
                return 2;
            }
        } else if (argument == "--clipping-scale") {
            if (!take_value(cli.clipping_scale_text)) {
                return 2;
            }
        } else if (argument == "--clip-period") {
            if (!take_value(cli.clip_period_text)) {
                return 2;
            }
        } else if (argument == "--size-period") {
            if (!take_value(cli.size_period_text)) {
                return 2;
            }
        } else if (argument == "--config-json") {
            if (!take_value(cli.config_json_text)) {
                return 2;
            }
        } else if (argument == "--grad-ckpt") {
            cli.grad_ckpt = true;
        } else if (argument == "--full-param") {
            cli.full_param = true;
        } else if (argument == "--amp") {
            if (!take_value(cli.amp_text)) return 2;
        } else if (argument == "--data-workers") {
            if (!take_value(cli.data_workers_text)) return 2;
        } else if (argument == "--no-bucket-sampler") {
            cli.bucket_sampler = false;
        } else if (argument == "--no-shuffle") {
            cli.shuffle_train = false;
        } else if (argument == "--n-process") {
            if (!take_value(cli.n_process_text)) return 2;
        } else if (argument == "--sdpa-backend") {
            if (!take_value(cli.sdpa_backend_text)) return 2;
        } else if (argument == "--sdpa-probe") {
            cli.command = "sdpa-probe";
        } else if (argument == "--basis") {
            if (!take_value(cli.basis_text)) {
                return 2;
            }
        } else if (argument == "--train-s2-data") {
            cli.command = "train-s2-data";
        } else if (argument == "--train-s2") {
            cli.command = "train-s2";
        } else if (argument == "--selftest") {
            cli.command = "selftest";
        } else if (argument == "--repeat") {
            if (!take_value(cli.repeat_text)) {
                return 2;
            }
        } else if (argument == "--batch-size") {
            if (!take_value(cli.batch_size_text)) {
                return 2;
            }
        } else if (argument == "--batch-threshold") {
            if (!take_value(cli.batch_threshold_text)) {
                return 2;
            }
        } else if (argument == "--split-bucket") {
            if (!take_value(cli.split_bucket_text)) {
                return 2;
            }
        } else if (argument == "--fp16") {
            cli.fp16_mode = 1;
        } else if (argument == "--no-fp16") {
            cli.fp16_mode = 0;
        } else if (argument == "--fp16-auto") {
            cli.fp16_mode = -1;
        } else if (argument == "--fp16-probe") {
            cli.command = "fp16-probe";
        } else if (argument == "--device") {
            if (!take_value(cli.device_text)) {
                return 2;
            }
        } else if (argument == "--devices") {
            if (!take_value(cli.training_devices)) return 2;
        } else if (argument == "--stream-dir") {
            if (!take_value(cli.stream_dir_text)) {
                return 2;
            }
        } else if (argument == "--return-fragment") {
            cli.return_fragment = true;
        } else if (argument == "--version") {
            // 兼容两种用法：单独 --version 打印版本；--infer ... --version v5dev 指定模型版本
            if (index + 1 < argc && std::string_view(argv[index + 1]).find("--") != 0) {
                cli.version_text = argv[++index];
            } else {
                cli.command = "version";
            }
        } else if (argument == "-h" || argument == "--help") {
            show_help = true;
        } else {
            gsv::log::error("未知参数: {}", argument);
            print_usage();
            return 2;
        }
    }

    if (show_help) {
        print_usage();
        return EXIT_SUCCESS;
    }
    if (cli.command.empty()) {
        print_usage();
        return 2;
    }
    if (cli.command == "version") {
        std::println("gsv_cpp {} (LibTorch {})", kProgramVersion, gsv::model::version_string());
        return EXIT_SUCCESS;
    }

    // 某个 flag 只对另一条训练命令生效时给出明确提示（避免静默忽略）
    const auto warn_ignored = [](std::initializer_list<std::pair<const char*, bool>> flags,
                                 const char* used_by) {
        for (const auto& [flag, present] : flags) {
            if (present) {
                gsv::log::warn("{} 只对 {} 生效，本次忽略", flag, used_by);
            }
        }
    };

    try {
        if (!cli.source_pretrain.empty() || !cli.source_resume_step.empty()) {
            if (cli.command != "train-s2") throw std::invalid_argument("-p 和 -rs 仅适用于 --train-s2");
            if (!cli.source_resume_step.empty()) {
                std::size_t used = 0;
                static_cast<void>(std::stoll(cli.source_resume_step,&used));
                if (used != cli.source_resume_step.size()) throw std::invalid_argument("-rs 需要整数");
            }
            // Upstream get_hparams records these fields; the V5 LoRA trainer never reads them.
            gsv::log::info("V5 S2 从实验目录选择续训断点；显式指定原生断点可使用 --resume-from");
        }
        if (!cli.train_config.empty()) read_training_config(cli);
        if (cli.command == "selftest") {
            return gsv::model::run_selftest();
        }
        if (cli.command == "jit-probe") {
            if (cli.jit_text.empty()) {
                gsv::log::error("--jit-probe 需要一个 .pt 路径");
                return 2;
            }
            return gsv::model::run_jit_probe(gsv::utf8::to_path(cli.jit_text));
        }

        if (cli.command == "train-poc") {
            // 训练 POC 的默认目录是 out/models/train（与推理的 v5turbo 目录区分）
            gsv::train::S1PocOptions options;
            options.models_dir = cli.models_text.empty() ? gsv::core::default_models_dir("train")
                                                         : gsv::utf8::to_path(cli.models_text);
            return gsv::train::run_s1_poc(options);
        }
        if (cli.command == "train-s1-data") {
            if ((cli.exp_dir_text.empty() && cli.manifest_text.empty()) || cli.out_text.empty()) {
                gsv::log::error("--train-s1-data 需要 (--exp-dir <官方产物目录> 或 --manifest <manifest.tsv>) 与 --out <目录>");
                return 2;
            }
            gsv::train::S1DataOptions options;
            options.exp_dir = cli.exp_dir_text.empty() ? std::filesystem::path()
                                                       : gsv::utf8::to_path(cli.exp_dir_text);
            options.manifest = cli.manifest_text.empty() ? std::filesystem::path()
                                                         : gsv::utf8::to_path(cli.manifest_text);
            options.out_dir = gsv::utf8::to_path(cli.out_text);
            options.base_models = cli.models_text.empty() ? gsv::core::default_models_dir("v5turbo")
                                                          : gsv::utf8::to_path(cli.models_text);
            options.data_dir = cli.data_dir_text.empty() ? gsv::core::default_models_dir("frontend")
                                                         : gsv::utf8::to_path(cli.data_dir_text);
            options.cuda = cli.device_text == "cuda";
            return gsv::train::run_s1_build_data(options);
        }
        if (cli.command == "train-s1") {
            if (cli.exp_dir_text.empty() == cli.features_text.empty() || (!cli.features_text.empty() && cli.out_text.empty())) {
                gsv::log::error("--train-s1 请选择 --exp-dir <实验目录> 或 --features <特征目录> --out <输出目录>");
                return 2;
            }
            gsv::train::S1FinetuneOptions options;
            options.pretrained = gsv::utf8::to_path(cli.gpt_weights_text);
            options.phoneme_path = cli.phoneme_table;
            options.semantic_path = cli.semantic_table;
            options.max_sec = cli.max_training_seconds;
            options.yaml=cli.s1_yaml;
            if (!cli.experiment_name.empty()) options.experiment_name = cli.experiment_name;
            if (!cli.version_text.empty()) options.version = cli.version_text;
            options.save_weight_dir = gsv::utf8::to_path(cli.save_weight_dir);
            if (options.version != "v5dev" && options.version != "v5turbo") {
                gsv::log::error("S1 训练版本应为 v5dev 或 v5turbo");
                return 2;
            }
            options.devices = cli.training_devices;
            options.dpo = cli.dpo;
            options.features_dir = gsv::utf8::to_path(cli.features_text);
            options.out_dir = gsv::utf8::to_path(cli.out_text);
            options.train_models = cli.models_text.empty() ? gsv::core::default_models_dir("train")
                                                           : gsv::utf8::to_path(cli.models_text);
            if (!cli.epochs_text.empty()) options.epochs = std::atoi(cli.epochs_text.c_str());
            if (!cli.batch_text.empty()) options.batch = std::atoi(cli.batch_text.c_str());
            if (!cli.lr_text.empty()) options.lr = std::atof(cli.lr_text.c_str());
            if (!cli.max_steps_text.empty()) options.max_steps = std::atoi(cli.max_steps_text.c_str());
            if (!cli.freeze_layers_text.empty()) options.freeze_layers = std::atoi(cli.freeze_layers_text.c_str());
            if (!cli.patience_text.empty()) options.early_stop_patience = std::atoi(cli.patience_text.c_str());
            options.save_snapshots = !cli.no_snapshots;
            if (!cli.seed_text.empty()) options.seed = std::atoi(cli.seed_text.c_str());
            options.cuda = cli.device_text == "cuda";
            if (!cli.amp_text.empty()) {
                const auto amp = gsv::train::parse_amp_mode(cli.amp_text);
                if (!amp.has_value()) {
                    gsv::log::error("--amp 只支持 auto|on|off（当前: {}）", cli.amp_text);
                    return 2;
                }
                options.amp = *amp;
            }
            if (!cli.data_workers_text.empty()) {
                std::int64_t workers = 0;
                if (!read_int_option(cli.data_workers_text, "--data-workers", 0, 32, &workers)) return 2;
                options.data_workers = static_cast<int>(workers);
            }

            // ---- 训练循环选项（与 S1FinetuneOptions 对齐；不传则保持默认）----
            warn_ignored({{"--lr-gamma", !cli.lr_gamma_text.empty()},
                          {"--eps", !cli.eps_text.empty()},
                          {"--weight-decay", !cli.weight_decay_text.empty()},
                          {"--grad-ckpt", cli.grad_ckpt}},
                         "--train-s2");
            options.resume = cli.resume;
            if (!cli.resume_from_text.empty()) {
                options.resume_from = gsv::utf8::to_path(cli.resume_from_text);
                options.resume = true;
                std::error_code error;
                if (!std::filesystem::is_regular_file(options.resume_from, error)) {
                    gsv::log::error("--resume-from 文件不存在: {}", cli.resume_from_text);
                    return 2;
                }
            }
            options.save_full_ckpt = !cli.no_full_ckpt;
            options.save_half_ckpt = !cli.no_half_ckpt;
            options.keep_latest_ckpt = cli.latest_ckpt;
            options.verify_train_mode = !cli.no_mode_verify;
            if (!cli.full_ckpt_every_text.empty()) {
                std::int64_t value = 0;
                if (!read_int_option(cli.full_ckpt_every_text, "--full-ckpt-every", 1, 100000, &value)) {
                    return 2;
                }
                options.full_ckpt_every_epochs = static_cast<int>(value);
            }
            if (!cli.accum_text.empty()) {
                std::int64_t value = 0;
                if (!read_int_option(cli.accum_text, "--accum", 1, 1024, &value)) {
                    return 2;
                }
                options.accumulation_steps = static_cast<int>(value);
            }
            if (!cli.train_lr_mode_text.empty()) {
                if (cli.train_lr_mode_text == "official-quirk" || cli.train_lr_mode_text == "quirk") {
                    options.lr_mode = gsv::train::S1LrScheduleMode::kOfficialQuirk;
                } else if (cli.train_lr_mode_text == "cosine" || cli.train_lr_mode_text == "formula") {
                    options.lr_mode = gsv::train::S1LrScheduleMode::kFormula;
                } else {
                    gsv::log::error("--lr-mode 只支持 official-quirk|cosine（当前: {}）", cli.train_lr_mode_text);
                    return 2;
                }
            }
            if (!cli.lr_quirk_text.empty() &&
                !read_double_option(cli.lr_quirk_text, "--lr-quirk", 0.0, 1.0, &options.lr_quirk)) {
                return 2;
            }
            if (!cli.lr_init_text.empty() &&
                !read_double_option(cli.lr_init_text, "--lr-init", 0.0, 1.0, &options.lr_init)) {
                return 2;
            }
            if (!cli.lr_end_text.empty() &&
                !read_double_option(cli.lr_end_text, "--lr-end", 0.0, 1.0, &options.lr_end)) {
                return 2;
            }
            if (!cli.warmup_text.empty()) {
                std::int64_t value = 0;
                if (!read_int_option(cli.warmup_text, "--warmup", 0, 100000000, &value)) {
                    return 2;
                }
                options.warmup_steps = value;
            }
            if (!cli.decay_text.empty()) {
                std::int64_t value = 0;
                if (!read_int_option(cli.decay_text, "--decay", 1, 100000000, &value)) {
                    return 2;
                }
                options.decay_steps = value;
            }
            if (options.lr_mode == gsv::train::S1LrScheduleMode::kFormula &&
                options.warmup_steps >= options.decay_steps) {
                gsv::log::error("--lr-mode cosine 需要 warmup < decay（当前 {} >= {}）", options.warmup_steps,
                                options.decay_steps);
                return 2;
            }
            if (!cli.beta1_text.empty() &&
                !read_double_option(cli.beta1_text, "--beta1", 0.0, 1.0, &options.beta1)) {
                return 2;
            }
            if (!cli.beta2_text.empty() &&
                !read_double_option(cli.beta2_text, "--beta2", 0.0, 1.0, &options.beta2)) {
                return 2;
            }
            if (options.beta1 <= 0.0 || options.beta2 >= 1.0 || options.beta1 > options.beta2) {
                gsv::log::error("ScaledAdam 需要 0 < beta1 <= beta2 < 1（当前 {} / {}）", options.beta1,
                                options.beta2);
                return 2;
            }
            if (!cli.clipping_scale_text.empty()) {
                double value = 0.0;
                if (!read_double_option(cli.clipping_scale_text, "--clipping-scale", 0.0, 1.0e6, &value)) {
                    return 2;
                }
                options.clipping_scale = value;
            }
            if (!cli.clip_period_text.empty()) {
                std::int64_t value = 0;
                if (!read_int_option(cli.clip_period_text, "--clip-period", 1, 10000000, &value)) {
                    return 2;
                }
                options.clipping_update_period = value;
            }
            if (!cli.size_period_text.empty()) {
                std::int64_t value = 0;
                if (!read_int_option(cli.size_period_text, "--size-period", 1, 1000000, &value)) {
                    return 2;
                }
                options.size_update_period = value;
            }
            if (!cli.config_json_text.empty()) {
                options.config_json = gsv::utf8::to_path(cli.config_json_text);
                std::error_code error;
                if (!std::filesystem::is_regular_file(options.config_json, error)) {
                    gsv::log::error("--config-json 文件不存在: {}", cli.config_json_text);
                    return 2;
                }
            }
            if (!cli.exp_dir_text.empty()) {
                const auto dataset = gsv::core::clean_input_path(gsv::utf8::to_path(cli.exp_dir_text));
                if (cli.experiment_name.empty()) options.experiment_name = gsv::utf8::to_utf8(std::filesystem::weakly_canonical(dataset).filename());
                return gsv::train::run_experiment_finetune(options,dataset,gsv::utf8::to_path(cli.data_dir_text));
            }
            return gsv::train::run_s1_finetune(options);
        }
        if (cli.command == "train-s2-data") {
            if ((cli.exp_dir_text.empty() && cli.manifest_text.empty()) || cli.out_text.empty()) {
                gsv::log::error("--train-s2-data 需要 (--exp-dir <官方产物目录> 或 --manifest <manifest_s2.tsv>) 与 --out <目录>");
                return 2;
            }
            gsv::train::S2MelProfile profile = gsv::train::S2MelProfile::v4_32k;
            if (!cli.profile_text.empty()) {
                const auto parsed = gsv::train::parse_s2_mel_profile(cli.profile_text);
                if (!parsed.has_value()) {
                    gsv::log::error("--profile 只支持 v4|v3（当前: {}）", cli.profile_text);
                    return 2;
                }
                profile = *parsed;
            }
            gsv::train::S2DataOptions options;
            options.exp_dir = cli.exp_dir_text.empty() ? std::filesystem::path()
                                                       : gsv::utf8::to_path(cli.exp_dir_text);
            options.manifest = cli.manifest_text.empty() ? std::filesystem::path()
                                                         : gsv::utf8::to_path(cli.manifest_text);
            options.out_dir = gsv::utf8::to_path(cli.out_text);
            options.base_models = cli.models_text.empty() ? gsv::core::default_models_dir("v5turbo")
                                                          : gsv::utf8::to_path(cli.models_text);
            options.data_dir = cli.data_dir_text.empty() ? gsv::core::default_models_dir("frontend")
                                                         : gsv::utf8::to_path(cli.data_dir_text);
            options.profile = profile;
            options.mel_basis = cli.basis_text.empty()
                                    ? (gsv::core::default_models_dir("train") /
                                       gsv::train::s2_mel_basis_filename(profile))
                                    : gsv::utf8::to_path(cli.basis_text);
            options.cuda = cli.device_text == "cuda";
            return gsv::train::run_s2_build_data(options);
        }
        if (cli.command == "export-features-raw") {
            if (cli.raw_pt_text.empty() || cli.out_text.empty()) {
                gsv::log::error("--export-features-raw 需要 <features.pt> 与 --out <目录>");
                return 2;
            }
            gsv::train::RawExportOptions options;
            options.features = gsv::core::resolve_output_path(gsv::utf8::to_path(cli.raw_pt_text));
            options.out_dir = gsv::core::resolve_output_path(gsv::utf8::to_path(cli.out_text));
            return gsv::train::export_tensor_list_raw(options);
        }
        if (cli.command == "s2-parity-dump") {
            if (cli.dump_wav_text.empty() || cli.out_text.empty()) {
                gsv::log::error("--s2-parity-dump 需要 <wav32k> 与 --out <dump.pt>");
                return 2;
            }
            gsv::train::S2MelProfile profile = gsv::train::S2MelProfile::v4_32k;
            if (!cli.profile_text.empty()) {
                const auto parsed = gsv::train::parse_s2_mel_profile(cli.profile_text);
                if (!parsed.has_value()) {
                    gsv::log::error("--profile 只支持 v4|v3（当前: {}）", cli.profile_text);
                    return 2;
                }
                profile = *parsed;
            }
            gsv::train::S2ParityDumpOptions options;
            options.wav = gsv::core::resolve_output_path(gsv::utf8::to_path(cli.dump_wav_text));
            options.out = gsv::core::resolve_output_path(gsv::utf8::to_path(cli.out_text));
            options.profile = profile;
            options.mel_basis = cli.basis_text.empty()
                                    ? (gsv::core::default_models_dir("train") /
                                       gsv::train::s2_mel_basis_filename(profile))
                                    : gsv::utf8::to_path(cli.basis_text);
            return gsv::train::run_s2_parity_dump(options);
        }
        if (cli.command == "train-s2") {
            if (cli.exp_dir_text.empty() == cli.features_text.empty() || (!cli.features_text.empty() && cli.out_text.empty())) {
                gsv::log::error("--train-s2 请选择 --exp-dir <实验目录> 或 --features <特征目录> --out <输出目录>");
                return 2;
            }
            gsv::train::S2FinetuneOptions options;
            if (cli.training_log_interval) options.log_every = *cli.training_log_interval;
            options.save_weight_dir = gsv::utf8::to_path(cli.save_weight_dir);
            options.devices = cli.training_devices;
            if (!cli.experiment_name.empty()) options.experiment_name = cli.experiment_name;
            options.features_dir = gsv::utf8::to_path(cli.features_text);
            options.out_dir = gsv::utf8::to_path(cli.out_text);
            options.train_models = cli.models_text.empty() ? gsv::core::default_models_dir("train")
                                                           : gsv::utf8::to_path(cli.models_text);
            if (!cli.epochs_text.empty()) options.epochs = std::atoi(cli.epochs_text.c_str());
            if (!cli.batch_text.empty()) options.batch = std::atoi(cli.batch_text.c_str());
            if (!cli.lr_text.empty()) options.lr = std::atof(cli.lr_text.c_str());
            if (!cli.max_steps_text.empty()) options.max_steps = std::atoi(cli.max_steps_text.c_str());
            if (!cli.seed_text.empty()) options.seed = std::atoi(cli.seed_text.c_str());
            options.cuda = cli.device_text == "cuda";
            if (!cli.amp_text.empty()) {
                const auto amp = gsv::train::parse_amp_mode(cli.amp_text);
                if (!amp.has_value()) {
                    gsv::log::error("--amp 只支持 auto|on|off（当前: {}）", cli.amp_text);
                    return 2;
                }
                options.amp = *amp;
            }
            if (!cli.data_workers_text.empty()) {
                std::int64_t workers = 0;
                if (!read_int_option(cli.data_workers_text, "--data-workers", 0, 32, &workers)) return 2;
                options.data_workers = static_cast<int>(workers);
            }
            options.bucket_sampler = cli.bucket_sampler;
            options.shuffle = cli.shuffle_train;

            // ---- 训练默认口径：官方 v5 唯一入口是 LoRA r=32（webui.py:544-547）----
            // --lora-rank 缺省 = 32；--full-param（或 --lora-rank 0）显式走全参（官方 s2_train_v3.py 路径）。
            if (cli.full_param) {
                if (!cli.lora_rank_text.empty() || !cli.lora_version_text.empty()) {
                    gsv::log::error("--full-param 与 --lora-rank / --lora-version 互斥");
                    return 2;
                }
                options.lora_rank = 0;
            } else if (!cli.lora_rank_text.empty()) {
                std::int64_t rank = 0;
                if (!read_int_option(cli.lora_rank_text, "--lora-rank", 0, 1024, &rank)) return 2;
                options.lora_rank = static_cast<int>(rank);
            }
            if (options.lora_rank > 0) {
                if (cli.sovits_base_text.empty()) {
                    gsv::log::error("--train-s2 默认走官方 LoRA(r={}) 口径，需要 --sovits-base <同版 S2 全量底模 .pth>；"
                                    "全参训练请显式加 --full-param",
                                    options.lora_rank);
                    return 2;
                }
                options.lora_base = gsv::utf8::to_path(cli.sovits_base_text);
                options.lora_version = infer_lora_version(cli.lora_version_text, options.lora_base, cli.models_text);
                if (options.lora_version.empty()) {
                    gsv::log::error("无法从底模文件名/模型目录 meta.json 推断 LoRA 版本（07=v5dev / 08=v5turbo），"
                                    "请显式 --lora-version v5turbo|v5dev");
                    return 2;
                }
                gsv::log::plain("S2 训练口径：官方 v5 默认 LoRA（rank={}，version={}，底模 {}）；全参请用 --full-param",
                                options.lora_rank, options.lora_version, cli.sovits_base_text);
            } else if (!cli.lora_version_text.empty()) {
                gsv::log::error("全参训练（--full-param / --lora-rank 0）不接受 --lora-version");
                return 2;
            } else if (!cli.sovits_base_text.empty()) {
                options.full_base = gsv::utf8::to_path(cli.sovits_base_text);
                options.lora_version = infer_lora_version({}, options.full_base, cli.models_text);
            }

            // ---- 训练循环选项（与 S2FinetuneOptions 对齐；不传则保持默认）----
            warn_ignored({{"--accum", !cli.accum_text.empty()},
                          {"--lr-mode", !cli.train_lr_mode_text.empty()},
                          {"--lr-quirk", !cli.lr_quirk_text.empty()},
                          {"--lr-init", !cli.lr_init_text.empty()},
                          {"--lr-end", !cli.lr_end_text.empty()},
                          {"--warmup", !cli.warmup_text.empty()},
                          {"--decay", !cli.decay_text.empty()},
                          {"--clipping-scale", !cli.clipping_scale_text.empty()},
                          {"--clip-period", !cli.clip_period_text.empty()},
                          {"--size-period", !cli.size_period_text.empty()},
                          {"--no-half-ckpt", cli.no_half_ckpt},
                          {"--config-json", !cli.config_json_text.empty()}},
                         "--train-s1");
            options.resume = cli.resume;
            if (!cli.resume_from_text.empty()) {
                options.resume_from = gsv::utf8::to_path(cli.resume_from_text);
                options.resume = true;
                std::error_code error;
                if (!std::filesystem::is_regular_file(options.resume_from, error)) {
                    gsv::log::error("--resume-from 文件不存在: {}", cli.resume_from_text);
                    return 2;
                }
            }
            options.save_full_ckpt = !cli.no_full_ckpt;
            options.verify_train_mode = !cli.no_mode_verify;
            options.use_grad_ckpt = cli.grad_ckpt;
            options.keep_latest_ckpt = cli.latest_ckpt;
            options.save_inference_weights = !cli.no_inference_weights;
            options.lora_weights_at_checkpoint = options.save_full_ckpt;
            if (!cli.full_ckpt_every_text.empty()) {
                std::int64_t value = 0;
                if (!read_int_option(cli.full_ckpt_every_text, "--full-ckpt-every", 1, 100000, &value)) {
                    return 2;
                }
                options.full_ckpt_every_epochs = static_cast<int>(value);
            }
            if (!cli.lr_gamma_text.empty()) {
                if (!read_double_option(cli.lr_gamma_text, "--lr-gamma", 0.0, 1.0, &options.lr_gamma)) {
                    return 2;
                }
                if (options.lr_gamma <= 0.0) {
                    gsv::log::error("--lr-gamma 需要大于 0（当前: {}）", cli.lr_gamma_text);
                    return 2;
                }
            }
            if (!cli.beta1_text.empty() &&
                !read_double_option(cli.beta1_text, "--beta1", 0.0, 1.0, &options.beta1)) {
                return 2;
            }
            if (!cli.beta2_text.empty() &&
                !read_double_option(cli.beta2_text, "--beta2", 0.0, 1.0, &options.beta2)) {
                return 2;
            }
            if (options.beta1 < 0.0 || options.beta2 >= 1.0 || options.beta1 > options.beta2) {
                gsv::log::error("AdamW 需要 0 <= beta1 <= beta2 < 1（当前 {} / {}）", options.beta1, options.beta2);
                return 2;
            }
            if (!cli.eps_text.empty() &&
                !read_double_option(cli.eps_text, "--eps", 0.0, 1.0, &options.eps)) {
                return 2;
            }
            if (!cli.weight_decay_text.empty() &&
                !read_double_option(cli.weight_decay_text, "--weight-decay", 0.0, 1.0, &options.weight_decay)) {
                return 2;
            }
            if (!cli.exp_dir_text.empty()) {
                const auto dataset = gsv::core::clean_input_path(gsv::utf8::to_path(cli.exp_dir_text));
                if (cli.experiment_name.empty()) options.experiment_name = gsv::utf8::to_utf8(std::filesystem::weakly_canonical(dataset).filename());
                return gsv::train::run_experiment_finetune(options,dataset,gsv::utf8::to_path(cli.data_dir_text));
            }
            return gsv::train::run_s2_finetune(options);
        }
        if (cli.command == "train-poc-s1-adam") {
            gsv::train::S1AdamPocOptions options;
            options.models_dir = cli.models_text.empty() ? gsv::core::default_models_dir("train")
                                                         : gsv::utf8::to_path(cli.models_text);
            return gsv::train::run_s1_adam_poc(options);
        }
        if (cli.command == "validate-reference") {
            if (cli.ref_audio_text.empty()) {
                gsv::log::error("--validate-reference 需要 --ref-audio <file>");
                return 2;
            }
            const auto checked = gsv::validate_reference_audio(cli.ref_audio_text);
            if (!checked.ok) gsv::log::error("{}", checked.error);
            else gsv::log::plain("参考音频时长有效");
            return checked.ok ? 0 : 1;
        }
        if (cli.command == "resample-dump") {
            std::int64_t target_sr = 32000;
            if (!cli.sr_text.empty() && !parse_i64(cli.sr_text, &target_sr)) {
                gsv::log::error("--sr 不是整数: {}", cli.sr_text);
                return 2;
            }
            if (cli.ref_audio_text.empty() || cli.out_text.empty()) {
                gsv::log::error("--resample-dump 需要 --ref-audio <in.wav> 与 --out <out.wav>");
                return 2;
            }
            return gsv::pipeline::run_resample_dump(gsv::core::resolve_output_path(gsv::utf8::to_path(cli.ref_audio_text)),
                                                    target_sr,
                                                    gsv::core::resolve_output_path(gsv::utf8::to_path(cli.out_text)));
        }
        if (cli.command == "infer") {
            gsv::pipeline::InferOptions options;
            if (!cli.gpt_weights_text.empty()) options.gpt_weights = gsv::utf8::to_path(cli.gpt_weights_text);
            if (!cli.sovits_weights_text.empty()) options.sovits_weights = gsv::utf8::to_path(cli.sovits_weights_text);
            if (!cli.sovits_base_text.empty()) options.sovits_base = gsv::utf8::to_path(cli.sovits_base_text);
            auto model_version = cli.version_text;
            if (model_version.empty()) model_version = gsv::model::identify_v5_checkpoint(options.sovits_weights);
            if (model_version.empty()) model_version = "v5turbo";
            if (model_version != "v5turbo" && model_version != "v5dev") {
                gsv::log::error("--version 目前只支持 v5turbo / v5dev（当前: {}）", model_version);
                return 2;
            }
            gsv::log::info("模型版本 = {}（目录 <=> out/models/{}）", model_version, model_version);
            options.models_dir = cli.models_text.empty() ? gsv::core::default_models_dir(model_version)
                                                         : gsv::utf8::to_path(cli.models_text);
            options.data_dir = cli.data_dir_text.empty()
                                   ? (gsv::core::project_root() / "out" / "models" / "frontend")
                                   : gsv::utf8::to_path(cli.data_dir_text);
            if (cli.ref_audio_text.empty()) {
                gsv::log::error("--infer 需要 --ref-audio <wav>");
                return 2;
            }
            options.ref_wav = gsv::core::resolve_output_path(gsv::utf8::to_path(cli.ref_audio_text));
            if (!cli.ref16k_text.empty()) {
                options.ref16k_wav = gsv::core::resolve_output_path(gsv::utf8::to_path(cli.ref16k_text));
            }
            if (!cli.ref32k_text.empty()) {
                options.ref32k_wav = gsv::core::resolve_output_path(gsv::utf8::to_path(cli.ref32k_text));
            }
            options.ref_text = cli.ref_text_value;
            if (!cli.ref_text_file.empty()) {
                options.ref_text = read_text_file_utf8(cli.ref_text_file);
            }
            options.text = cli.text_value;
            if (!cli.text_file.empty()) {
                options.text = read_text_file_utf8(cli.text_file);
            }
            if (options.ref_text.empty() || options.text.empty()) {
                gsv::log::error("--infer 需要参考文本与待合成文本（--ref-text/--ref-text-file 与 --text/--text-file）");
                return 2;
            }
            if (!gsv::frontend::is_supported_language(cli.ref_lang_text)) {
                gsv::log::error("不支持 --ref-lang {}（可用值：zh|all_zh|en|auto|yue|all_yue|auto_yue|ja|all_ja|ko|all_ko）", cli.ref_lang_text);
                return 2;
            }
            if (!gsv::frontend::is_supported_language(cli.text_lang_text)) {
                gsv::log::error("不支持 --text-lang {}（可用值：zh|all_zh|en|auto|yue|all_yue|auto_yue|ja|all_ja|ko|all_ko）", cli.text_lang_text);
                return 2;
            }
            options.ref_lang = gsv::frontend::parse_supported_language(cli.ref_lang_text);
            options.text_lang = gsv::frontend::parse_supported_language(cli.text_lang_text);
            const auto device = gsv::model::parse_inference_device(cli.device_text.empty() ? "auto" : cli.device_text);
            options.use_cuda = device.cuda;
            options.device_index = device.index;
            options.fp16_mode = cli.fp16_mode < 0 && device.automatic_half ?
                static_cast<int>(*device.automatic_half) : cli.fp16_mode;
            if (!cli.sdpa_backend_text.empty()) {
                std::string error;
                if (!gsv::pipeline::set_sdpa_backend(cli.sdpa_backend_text, &error)) {
                    gsv::log::error("{}", error);
                    return 2;
                }
                gsv::log::info("SDPA 后端（--sdpa-backend {}）: {}", cli.sdpa_backend_text,
                               gsv::pipeline::sdpa_backend_summary());
            }
            if (!cli.repeat_text.empty()) {
                std::int64_t repeat = 1;
                if (!parse_i64(cli.repeat_text, &repeat) || repeat < 1 || repeat > 20) {
                    gsv::log::error("--repeat 需要 1..20 的整数: {}", cli.repeat_text);
                    return 2;
                }
                options.repeat = static_cast<int>(repeat);
            }
            if (!cli.batch_size_text.empty()) {
                std::int64_t batch_size = 1;
                if (!parse_i64(cli.batch_size_text, &batch_size) || batch_size < 1 || batch_size > 32) {
                    gsv::log::error("--batch-size 需要 1..32 的整数: {}", cli.batch_size_text);
                    return 2;
                }
                options.batch_size = static_cast<int>(batch_size);
            }
            if (!cli.batch_threshold_text.empty() &&
                !parse_double(cli.batch_threshold_text, &options.batch_threshold)) {
                gsv::log::error("--batch-threshold 不是数字: {}", cli.batch_threshold_text);
                return 2;
            }
            if (!cli.split_bucket_text.empty()) {
                if (cli.split_bucket_text == "0" || cli.split_bucket_text == "off" ||
                    cli.split_bucket_text == "false") {
                    options.split_bucket = false;
                } else if (cli.split_bucket_text == "1" || cli.split_bucket_text == "on" ||
                           cli.split_bucket_text == "true") {
                    options.split_bucket = true;
                } else {
                    gsv::log::error("--split-bucket 只支持 0|1（当前: {}）", cli.split_bucket_text);
                    return 2;
                }
            }
            options.split_method = cli.split_method_text;
            if (!cli.top_k_text.empty() && !parse_i64(cli.top_k_text, &options.top_k)) {
                gsv::log::error("--top-k 不是整数: {}", cli.top_k_text);
                return 2;
            }
            if (!cli.top_p_text.empty() && !parse_double(cli.top_p_text, &options.top_p)) {
                gsv::log::error("--top-p 不是数字: {}", cli.top_p_text);
                return 2;
            }
            if (!cli.temperature_text.empty() && !parse_double(cli.temperature_text, &options.temperature)) {
                gsv::log::error("--temperature 不是数字: {}", cli.temperature_text);
                return 2;
            }
            if (!cli.rep_penalty_text.empty() && !parse_double(cli.rep_penalty_text, &options.repetition_penalty)) {
                gsv::log::error("--repetition-penalty 不是数字: {}", cli.rep_penalty_text);
                return 2;
            }
            if (!cli.seed_text.empty() && !parse_i64(cli.seed_text, &options.seed)) {
                gsv::log::error("--seed 不是整数: {}", cli.seed_text);
                return 2;
            }
            if (!cli.speed_text.empty() && !parse_double(cli.speed_text, &options.speed)) {
                gsv::log::error("--speed 不是数字: {}", cli.speed_text);
                return 2;
            }
            if (!cli.fragment_text.empty() && !parse_double(cli.fragment_text, &options.fragment_interval)) {
                gsv::log::error("--fragment-interval 不是数字: {}", cli.fragment_text);
                return 2;
            }
            if (!cli.sample_steps_text.empty()) {
                std::int64_t steps = 0;
                if (!parse_i64(cli.sample_steps_text, &steps) || steps < 0 || steps > 1024) {
                    gsv::log::error("--sample-steps 需要 0..1024 的整数（0=模型默认变体）: {}", cli.sample_steps_text);
                    return 2;
                }
                options.sample_steps = steps;
            }
            if (!cli.cfg_rate_text.empty()) {
                double cfg = 0.0;
                if (!parse_double(cli.cfg_rate_text, &cfg) || cfg < 0.0 || cfg > 10.0) {
                    gsv::log::error("--cfg-rate 需要 0..10 的数字: {}", cli.cfg_rate_text);
                    return 2;
                }
                options.cfg_rate = cfg;
            }
            auto& cache = options.cache_dit;
            if (!cli.cache_dit_text.empty()) cache.mode = cli.cache_dit_text;
            if (!cli.dbcache_fn_text.empty()) {
                std::int64_t front = 0;
                if (!read_int_option(cli.dbcache_fn_text, "--dbcache-fn", 0, 1024, &front)) return 2;
                cache.front_blocks = front;
            }
            if (!cli.dbcache_threshold_text.empty() &&
                !read_double_option(cli.dbcache_threshold_text, "--dbcache-threshold", 0.0, 1e6, &cache.threshold)) return 2;
            if (!cli.dbcache_warmup_text.empty() &&
                !read_int_option(cli.dbcache_warmup_text, "--dbcache-warmup", -1, 1024, &cache.warmup)) return 2;
            if (!cli.dbcache_downsample_text.empty() &&
                !read_int_option(cli.dbcache_downsample_text, "--dbcache-downsample", 1, 1024, &cache.downsample)) return 2;
            cache.force = cli.dbcache_force;
            options.out_wav = cli.out_text.empty() ? default_out_infer_wav()
                                                   : gsv::core::resolve_output_path(gsv::utf8::to_path(cli.out_text));
            if (!cli.stream_dir_text.empty()) {
                options.stream_dir = gsv::core::resolve_output_path(gsv::utf8::to_path(cli.stream_dir_text));
            }
            if (cli.return_fragment && !cli.stream_dir_text.empty()) {
                gsv::log::error("--return-fragment 与 --stream-dir 互斥：前者按文本段返回（官方 return_fragment），"
                                "后者逐 CFM 块写文件");
                return 2;
            }
            options.return_fragment = cli.return_fragment;
            return gsv::pipeline::run_infer(options);
        }
        if (cli.command == "sdpa-probe") {
            return gsv::pipeline::run_sdpa_probe(0);
        }
        if (cli.command == "fp16-probe") {
            gsv::pipeline::Fp16ProbeOptions options;
            options.models_dir = cli.models_text.empty() ? gsv::core::default_models_dir("v5turbo")
                                                         : gsv::utf8::to_path(cli.models_text);
            options.probe_dir = cli.probe_text.empty() ? std::filesystem::path()
                                                       : gsv::utf8::to_path(cli.probe_text);
            options.device_index = 0;
            return gsv::pipeline::run_fp16_probe(options);
        }
        if (cli.command == "frontend-dump") {
            if (cli.cases_text.empty()) {
                gsv::log::error("--frontend-dump 需要 --cases <file>");
                return 2;
            }
            gsv::frontend::FrontendDumpOptions options;
            options.cases_path = gsv::utf8::to_path(cli.cases_text);
            options.data_dir = cli.data_dir_text.empty()
                                   ? (gsv::core::project_root() / "out" / "models" / "frontend")
                                   : gsv::utf8::to_path(cli.data_dir_text);
            if (!gsv::frontend::is_supported_language(cli.lang_text)) {
                gsv::log::error("不支持 --lang {}（可用值：zh|all_zh|en|auto|yue|all_yue|auto_yue|ja|all_ja|ko|all_ko）", cli.lang_text);
                return 2;
            }
            options.language = gsv::frontend::parse_supported_language(cli.lang_text);
            options.method = cli.method_text.empty() ? "cut1" : cli.method_text;
            options.preprocess_mode = (cli.mode_text == "preprocess");
            return gsv::frontend::run_frontend_dump(options);
        }
        if (cli.command == "train-poc-s2") {
            gsv::train::S2PocOptions options;
            options.models_dir = cli.models_text.empty() ? gsv::core::default_models_dir("train")
                                                         : gsv::utf8::to_path(cli.models_text);
            return gsv::train::run_s2_poc(options);
        }

        // 模型目录：显式 --models 优先，否则从 exe 位置推断
        const std::filesystem::path models_dir = cli.models_text.empty()
                                                     ? gsv::core::default_models_dir("v5turbo")
                                                     : gsv::utf8::to_path(cli.models_text);
        const std::filesystem::path probe_dir =
            cli.probe_text.empty() ? std::filesystem::path() : gsv::utf8::to_path(cli.probe_text);

        if (cli.command == "probe-verify") {
            gsv::pipeline::ProbeVerifyOptions options;
            options.models_dir = models_dir;
            options.probe_dir = probe_dir;
            options.strict = cli.strict;
            return gsv::pipeline::run_probe_verify(options);
        }
        if (cli.command == "probe-pipeline") {
            gsv::pipeline::ProbePipelineOptions options;
            options.models_dir = models_dir;
            options.probe_dir = probe_dir;
            options.strict = cli.strict;
            return gsv::pipeline::run_probe_pipeline(options);
        }
        if (cli.command == "run-bundle") {
            gsv::pipeline::RunBundleOptions options;
            options.bundle_path = cli.bundle_text.empty() ? (models_dir / "bundle_eager.pt")
                                                          : gsv::core::resolve_output_path(gsv::utf8::to_path(cli.bundle_text));
            options.reference_path = cli.reference_text.empty()
                                         ? std::filesystem::path()
                                         : gsv::core::resolve_output_path(gsv::utf8::to_path(cli.reference_text));
            options.models_dir = models_dir;
            options.out_wav = cli.out_text.empty()
                                  ? default_out_wav()
                                  : gsv::core::resolve_output_path(gsv::utf8::to_path(cli.out_text));
            options.strict = cli.strict;
            return gsv::pipeline::run_bundle(options);
        }
        gsv::log::error("未知命令: {}", cli.command);
        return 2;
    } catch (const std::exception& error) {
        gsv::log::error("运行失败: {}", error.what());
        return EXIT_FAILURE;
    } catch (...) {
        gsv::log::error("运行失败: 未知异常");
        return EXIT_FAILURE;
    }
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
    std::vector<std::string> arguments;
    arguments.reserve(static_cast<std::size_t>(argc));
    for (int index = 0; index < argc; ++index) {
        arguments.push_back(gsv::utf8::to_utf8(std::filesystem::path(argv[index])));
    }
    std::vector<char*> pointers;
    pointers.reserve(arguments.size() + 1);
    for (auto& argument : arguments) pointers.push_back(argument.data());
    pointers.push_back(nullptr);
    return run_cli(argc, pointers.data());
} catch (const std::exception& error) {
    gsv::log::error("读取命令行失败: {}", error.what());
    return EXIT_FAILURE;
}
#else
int main(int argc, char** argv) {
    return run_cli(argc, argv);
}
#endif
