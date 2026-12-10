// voc —— 单程序双入口：控制台命令行模式（与 GUI 共用同一套核心库）
//
//   无参数启动 GUI；带子命令时由 voc.exe 以控制台模式调用本文件。
//
//   voc selftest [--probe <媒体文件>]
//   voc vocsp   --raw <素材目录> --voices <音色库目录> [--character 名称]
//               [--dry-run] [--cpu] [--min-seconds 1.5]
#include "lib/workflows/settings/config.h"
#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"


#include "lib/audio/codec/audio_source.h"
#include "lib/inference/service/wav2vec2/ctc_align.h"
#include "lib/workflows/workshop/slicing/energy.h"
#include "lib/workflows/workshop/annotation/evaluate.h"
#include "lib/workflows/workshop/annotation/gold.h"
#include "lib/workflows/transcription/gsv_asr.h"
#include "lib/workflows/assets/models/gsv_model_assets.h"
#include "lib/foundation/text/text_blocks.h"
#include "lib/inference/models/wav2vec2/zh_ctc/wav2vec2.h"
#include "lib/workflows/workshop/voice_export/vocsp.h"
#include "lib/audio/codec/wav_io.h"

#include <windows.h>
#include <shellapi.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <map>
#include <print>
#include <string>
#include <string_view>
#include <vector>

import voc.inference.whisper;
import voc.synthesis.longcat;

namespace {

using voc::vocsp::Level;

const char* level_tag(Level level) {
    switch (level) {
    case Level::Info: return "..";
    case Level::Stage: return "==";
    case Level::Warning: return "!!";
    case Level::Error: return "ERR";
    case Level::Success: return "OK";
    }
    return "..";
}

voc::vocsp::Events make_events() {
    voc::vocsp::Events events;
    events.log = [](Level level, std::string_view text) {
        if (level == Level::Info || level == Level::Stage || level == Level::Success || level == Level::Error)
            std::println("{}", text);   // report() 已带 [OK]/[FAIL]
        else
            std::println("[{}] {}", level_tag(level), text);
    };
    events.progress = [](int done, int total, std::string_view character) {
        if (total <= 0 || done >= total) return;
        std::println("  ({}/{}) {}", done + 1, total, character);
    };
    return events;
}

void print_usage() {
    std::println("  voc gsv-models [--group all|base|g2pw|uvr|asr] [--root 工作区] [--hub V5/G2PW/UVR 镜像地址]");
    std::println("voc —— 声匠工具集");
    std::println("");
    std::println("  voc selftest [--probe <媒体文件>]");
    std::println("      自检：WAV 往返 / 文本处理 / 能量谷 / profile.pt / 媒体解码 / 分割");
    std::println("");
    std::println("  voc models");
    std::println("      打印模型加载路径解析结果（程序目录 models 自动探测 / 手动指定）与区块状态");
    std::println("");
    std::println("  voc slice --raw <素材目录> --out <切片输出目录> [--preset quick|standard|high] [--whisper <模型>] [--cpu]");
    std::println("      只做语音切片：按台词/静音切分，输出 <out>/<角色>/<切片>/source.wav + source.txt（不生成音色包）");
    std::println("");
    std::println("  voc ctc   --model-dir <wav2vec2 目录> [--dump] [--probe <媒体>] [--seconds 20]");
    std::println("      方案 C：wav2vec2 前向 + CTC 贪心解码（自检/强制对齐用）");
    std::println("");
    std::println("  voc clip  --audio <原始音频> --start 12.0 --end 15.0 --out probe.wav");
    std::println("      剪一小段出来试听（定位真实边界用）");
    std::println("");
    std::println("  voc synth --models <模型目录> --voice <音色包目录> --text <文本|文件> --out <wav>");
    std::println("                 [--steps 32] [--guidance 4.0]");
    std::println("      用指定音色克隆生成一段音频（下游验证用）");
    std::println("");
    std::println("  voc ctc-refine --model <wav2vec2_zh_traced.pt> --vocab <vocab.json>");
    std::println("                      --diagnostics <诊断.tsv> --media <媒体> [--script <台词.txt>] [--out <tsv>]");
    std::println("      用已知台词的 CTC 强制对齐精修每一刀（v5 给粗切点，这里移到真正的静音中点）");
    std::println("");
    std::println("  voc gold  --diagnostics <诊断.tsv> --media <媒体文件> [--script <台词.txt>]");
    std::println("                 [--out <gold.tsv>] [--probes <目录>] [--work-wav <wav>]");
    std::println("                 [--sample 40] [--seed N] [--include-failures K] [--no-audio]");
    std::println("      生成切点标注材料：标注表（全量 + pick 抽样标记）+ 探针 wav + 整轨 24k wav");
    std::println("");
    std::println("  voc score --gold <gold.tsv> [--run <诊断.tsv>]");
    std::println("      切点口径打分：median / P95 / 有符号偏差 / 分层命中率；");
    std::println("      --run 可把任意一版管线的诊断对到同一份 gold 上（按 idx 对齐）");
    std::println("");
    std::println("  voc review --voices <音色库目录> --out <gold.tsv>   （旧口径，兼容保留）");
    std::println("  voc score  --gold <旧模板.tsv>                     （旧口径，keep 记 0 偏乐观）");
    std::println("");
    std::println("  voc eval  --voices <音色库目录> [--whisper 模型] [--limit N]");
    std::println("      评估：逐个 source.wav 转写，与 source.txt 比字符相似度");
    std::println("");
    std::println("  voc transcribe --audio <wav> [--whisper 模型] [--language zh] [--out 文本]");
    std::println("      转写任意音频（验证长文本生成是否把每句都念全）");
    std::println("");
    std::println("  voc gsv-asr --input <音频目录> --out <目录> [--whisper <GGML 模型>]");
    std::println("                   [--ct2-model <CTranslate2 目录> --precision auto|float32|float16|int8]");
    std::println("                   [--ct2-preset medium|medium.en|large-v2|large-v3|large-v3-turbo]");
    std::println("                   [--funasr nano|paraformer --funasr-models <GGUF 目录>]");
    std::println("                   [--language auto] [--device auto|cpu|cuda] [--vad <Silero JIT>|--no-vad]");
    std::println("      批量转写并生成同名 GPT-SoVITS .list。--list-languages 列出语言代码");
    std::println("");
    std::println("  voc vocsp --raw <素材目录> --voices <音色库目录> [--character 名称]");
    std::println("                  [--whisper 模型] [--vad silero_vad.jit] [--min-confidence 0.3] [--min-snr 10]");
    std::println("                  [--vad-padding 0.02] [--vad-gap 0.15] [--vad-min-speech 0.25]");
    std::println("                  [--aligner v5|v4] [--asr-cache 目录] [--diagnostics 文件]");
    std::println("                  [--ctc-model wav2vec2_zh_traced.pt --ctc-vocab vocab.json]");
    std::println("                  [--no-segment-asr] [--no-recover-missed] [--no-island-asr]");
    std::println("                  [--no-normalize] [--dry-run] [--cpu] [--min-seconds 1.5]");
    std::println("      从 raw/{{角色}}/{{角色}}.mp4 + .txt 生成音色包（每个角色一个子目录）");
    std::println("");
    std::println("whisper 后端：{}", voc::vocsp::whisper_backend_available() ? "已启用" : "未启用");
}

bool next_value(const std::vector<std::string>& args, std::size_t& i, std::string& out) {
    if (i + 1 >= args.size()) return false;
    out = args[++i];
    return true;
}

} // namespace

int voc_cli_main() {
    SetConsoleOutputCP(CP_UTF8);
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);

    // Windows 的 char** argv 是 ANSI(GBK)，中文路径会乱码：改从宽字符命令行取，统一转 UTF-8
    std::vector<std::string> args;
    if (int wargc = 0; LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc)) {
        for (int i = 1; i < wargc; ++i) args.push_back(voc::wide_to_utf8(wargv[i]));
        LocalFree(wargv);
    }
    if (args.empty()) {
        print_usage();
        return 1;
    }

    const std::string& command = args[0];
    if (command == "--help" || command == "-h" || command == "help") {
        print_usage();
        return 0;
    }
    if (command == "gsv-models") {
        std::string group="all", root=voc::find_workspace_root(), hub;
        try {
            for (std::size_t i=1;i<args.size();++i) {
                if (args[i]=="--help") { print_usage(); return 0; }
                if (args[i]=="--root" && next_value(args,i,root)) continue;
                if (args[i]=="--group" && next_value(args,i,group)) continue;
                if (args[i]=="--hub" && next_value(args,i,hub)) continue;
                throw std::invalid_argument("无效的模型安装参数："+args[i]);
            }
            voc::vocsp::install_gsv_models(voc::to_path(root),group,hub);
            return 0;
        } catch (const std::exception& e) {
            std::println(stderr,"{}",e.what());
            return 1;
        }
    }
    if (command == "gsv-asr") {
        auto options = voc::vocsp::default_gsv_asr_options();
        try {
            for (std::size_t i = 1; i < args.size(); ++i) {
                const auto& arg = args[i];
                if (arg == "--help" || arg == "-h") { print_usage(); return 0; }
                if (arg == "--list-languages") {
                    for (const auto& language : voc::vocsp::whisper_languages()) std::println("{}", language);
                    return 0;
                }
                if (arg == "--no-vad") { options.vad_model.clear(); continue; }
                std::string value;
                if (!next_value(args, i, value)) throw std::invalid_argument("参数缺少值：" + arg);
                if (arg == "--input") options.input_dir = std::move(value);
                else if (arg == "--out") options.output_dir = std::move(value);
                else if (arg == "--whisper") options.whisper_model = std::move(value);
                else if (arg == "--ct2-model") options.ct2_model = std::move(value);
                else if (arg == "--ct2-preset") options.ct2_preset = std::move(value);
                else if (arg == "--precision") options.precision = std::move(value);
                else if (arg == "--funasr") options.funasr_variant = std::move(value);
                else if (arg == "--funasr-models") options.funasr_models = std::move(value);
                else if (arg == "--vad") options.vad_model = std::move(value);
                else if (arg == "--device") options.device = std::move(value);
                else if (arg == "--language") options.language = std::move(value);
                else throw std::invalid_argument("未知 ASR 参数：" + arg);
            }
            const auto result = voc::vocsp::run_gsv_asr(options, {}, [](const voc::vocsp::GsvAsrProgress& event) {
                if (!event.file.empty()) {
                    std::println("({}/{}) {}{}", event.finished, event.total, event.file,
                                 event.error.empty() ? " 已识别" : " 失败：" + event.error);
                    if (!event.note.empty()) std::println("{}", event.note);
                } else if (!event.backend.empty()) {
                    std::println("ASR 后端 {}", event.backend);
                } else if (!event.note.empty()) {
                    std::println("{}", event.note);
                }
            });
            if (!result.manifest.empty()) std::println("标注清单 {}", result.manifest);
            std::println("成功 {}，失败 {}", result.succeeded, result.failed);
            return result.failed || result.cancelled || result.manifest.empty() ? 1 : 0;
        } catch (const std::invalid_argument& error) {
            std::println(stderr, "{}", error.what());
            return 2;
        } catch (const std::exception& error) {
            std::println(stderr, "{}", error.what());
            return 1;
        }
    }
    if (command == "selftest") {
        std::string probe;
        std::string whisper_model;
        for (std::size_t i = 1; i < args.size(); ++i) {
            if (args[i] == "--probe") next_value(args, i, probe);
            else if (args[i] == "--whisper") next_value(args, i, whisper_model);
        }
        return voc::vocsp::self_test(make_events(), probe, whisper_model) == 0 ? 0 : 1;
    }

    if (command == "slice") {
        voc::vocsp::Options options;
        options.slice_only = true;
        std::string preset = "standard";
        bool cpu_only = false;
        for (std::size_t i = 1; i < args.size(); ++i) {
            std::string value;
            if (args[i] == "--raw" && next_value(args, i, value)) {
                options.raw_dir = value;
            } else if (args[i] == "--out" && next_value(args, i, value)) {
                options.voices_dir = value;
            } else if (args[i] == "--preset" && next_value(args, i, value)) {
                preset = value;
            } else if (args[i] == "--whisper" && next_value(args, i, value)) {
                options.whisper_model = value;
            } else if (args[i] == "--help" || args[i] == "-h") {
                print_usage();
                return 0;
            } else if (args[i] == "--cpu") {
                cpu_only = true;
            } else {
                std::println(stderr, "未知参数：{}", args[i]);
                print_usage();
                return 1;
            }
        }
        if (options.raw_dir.empty() || options.voices_dir.empty()) {
            std::println(stderr, "用法：voc slice --raw <素材目录> --out <切片输出目录> [--preset quick|standard|high] [--whisper <模型>] [--cpu]");
            return 1;
        }
        const voc::AppConfig cfg = voc::AppConfig::load();
        voc::AppConfig effective = cfg;
        voc::AppConfig::apply_slice_preset(effective, preset);
        options.min_confidence = effective.min_confidence;
        options.segment_asr = effective.segment_asr;
        options.recover_missed = effective.recover_missed;
        options.aligner = effective.aligner;
        options.strict_quality = effective.strict_quality;
        options.vad_padding = effective.vad_padding;
        options.vad_min_gap = effective.vad_min_gap;
        options.vad_min_speech = effective.vad_min_speech;
        options.vad_model = voc::path_exists(effective.vad_model) ? effective.vad_model : std::string();
        options.ctc_model = voc::path_exists(effective.ctc_model) ? effective.ctc_model : std::string();
        options.ctc_vocab = voc::path_exists(effective.ctc_vocab) ? effective.ctc_vocab : std::string();
        if (options.whisper_model.empty() && voc::path_exists(effective.whisper_model))
            options.whisper_model = effective.whisper_model;
        options.use_cuda = !cpu_only;
        options.asr_gpu = !cpu_only;
        voc::ensure_directory(options.voices_dir);
        std::println("语音切片：{} → {}", options.raw_dir, options.voices_dir);
        const auto summary = voc::vocsp::generate(options, make_events());
        std::println("完成：{} 个切片（失败 {}，跳过 低置信 {} / 过短 {} / 质量 {}）", summary.voices,
                     summary.failed, summary.skipped_low_confidence, summary.skipped_short,
                     summary.skipped_quality);
        return summary.failed == 0 && summary.voices > 0 ? 0 : 1;
    }

    if (command == "models") {
        const voc::AppConfig cfg = voc::AppConfig::load();
        const voc::AppConfig auto_cfg = voc::AppConfig::defaults();
        const std::string program_root = voc::AppConfig::program_models_root();
        std::println("程序目录：{}", voc::exe_directory());
        std::println("程序模型根：{}", program_root.empty() ? "（未找到 <exe>\\models）" : program_root);
        std::println("工作区根：{}", voc::find_workspace_root());
        const auto check_dir = [](const char* label, const std::string& path, const std::string& auto_path) {
            const bool ok = voc::is_directory(path);
            std::println("[{}] {:<14} {}  （{}）", ok ? "OK" : "MISS", label, path,
                         path == auto_path ? "自动" : "手动");
        };
        const auto check_file = [](const char* label, const std::string& path, const std::string& auto_path) {
            const bool ok = !path.empty() && voc::path_exists(path);
            std::println("[{}] {:<14} {}  （{}）", ok ? "OK" : "MISS", label,
                         path.empty() ? "（未设置）" : path,
                         path == auto_path ? "自动" : "手动");
        };
        std::println("—— 龙猫 ——");
        check_dir("longcat", cfg.models_dir, auto_cfg.models_dir);
        check_file("text_encoder", voc::path_join(cfg.models_dir, "text_encoder.pt"),
                   voc::path_join(auto_cfg.models_dir, "text_encoder.pt"));
        check_file("vae_encoder", voc::path_join(cfg.models_dir, "vae_encoder.pt"),
                   voc::path_join(auto_cfg.models_dir, "vae_encoder.pt"));
        std::println("—— GSV ——");
        check_dir("gsv_models", cfg.gsv_models, auto_cfg.gsv_models);
        check_dir("frontend", cfg.gsv_frontend, auto_cfg.gsv_frontend);
        check_dir("uvr", cfg.gsv_uvr, auto_cfg.gsv_uvr);
        check_dir("training_base", cfg.gsv_training_base, auto_cfg.gsv_training_base);
    {
        const std::string graphs = voc::AppConfig::auto_gsv_train_graphs();
        check_dir("train_graphs", graphs, graphs);
    }
        std::println("—— RVC ——");
        check_dir("rvc_root", cfg.rvc_root, auto_cfg.rvc_root);
        check_file("rvc_model", cfg.rvc_model, auto_cfg.rvc_model);
        check_file("rvc_index", cfg.rvc_index, auto_cfg.rvc_index);
        std::println("—— ASR（共享）——");
        check_file("whisper", cfg.whisper_model, auto_cfg.whisper_model);
        check_file("vad", cfg.vad_model, auto_cfg.vad_model);
        check_file("ctc", cfg.ctc_model, auto_cfg.ctc_model);
        check_file("ctc_vocab", cfg.ctc_vocab, auto_cfg.ctc_vocab);
        std::println("—— 数据 ——");
        check_dir("voices", cfg.voices_dir, auto_cfg.voices_dir);
        return 0;
    }

    if (command == "vocsp") {
        voc::vocsp::Options options;
        bool force_cpu = false;
        for (std::size_t i = 1; i < args.size(); ++i) {
            std::string value;
            if (args[i] == "--raw" && next_value(args, i, value)) {
                options.raw_dir = value;
            } else if (args[i] == "--voices" && next_value(args, i, value)) {
                options.voices_dir = value;
            } else if (args[i] == "--character" && next_value(args, i, value)) {
                options.character = value;
            } else if (args[i] == "--min-seconds" && next_value(args, i, value)) {
                options.min_seconds = std::atof(value.c_str());
            } else if (args[i] == "--whisper" && next_value(args, i, value)) {
                options.whisper_model = value;
            } else if (args[i] == "--segment-asr") {
                options.segment_asr = true;
            } else if (args[i] == "--no-segment-asr") {
                options.segment_asr = false;
            } else if (args[i] == "--no-recover-missed") {
                options.recover_missed = false;
            } else if (args[i] == "--no-island-asr") {
                options.island_asr = false;
            } else if (args[i] == "--ctc-model" && next_value(args, i, value)) {
                options.ctc_model = value;
            } else if (args[i] == "--ctc-vocab" && next_value(args, i, value)) {
                options.ctc_vocab = value;
            } else if (args[i] == "--vad" && next_value(args, i, value)) {
                options.vad_model = value;
            } else if (args[i] == "--vad-padding" && next_value(args, i, value)) {
                options.vad_padding = std::atof(value.c_str());
            } else if (args[i] == "--vad-gap" && next_value(args, i, value)) {
                options.vad_min_gap = std::atof(value.c_str());
            } else if (args[i] == "--vad-min-speech" && next_value(args, i, value)) {
                options.vad_min_speech = std::atof(value.c_str());
            } else if (args[i] == "--aligner" && next_value(args, i, value)) {
                options.aligner = value;
            } else if (args[i] == "--miss-penalty" && next_value(args, i, value)) {
                options.v5_miss_penalty = std::atof(value.c_str());
            } else if (args[i] == "--extra-penalty" && next_value(args, i, value)) {
                options.v5_extra_penalty = std::atof(value.c_str());
            } else if (args[i] == "--strict-quality") {
                options.strict_quality = true;
            } else if (args[i] == "--reject-text" && next_value(args, i, value)) {
                options.v5_reject_text = std::atof(value.c_str());
            } else if (args[i] == "--review-text" && next_value(args, i, value)) {
                options.v5_review_text = std::atof(value.c_str());
            } else if (args[i] == "--asr-cache" && next_value(args, i, value)) {
                options.asr_cache_dir = value;
            } else if (args[i] == "--diagnostics" && next_value(args, i, value)) {
                options.diagnostics_path = value;
            } else if (args[i] == "--min-confidence" && next_value(args, i, value)) {
                options.min_confidence = std::atof(value.c_str());
            } else if (args[i] == "--min-snr" && next_value(args, i, value)) {
                options.min_snr_db = std::atof(value.c_str());
            } else if (args[i] == "--no-normalize") {
                options.normalize = false;
            } else if (args[i] == "--dry-run") {
                options.dry_run = true;
            } else if (args[i] == "--cpu") {
                force_cpu = true;
            } else {
                std::println(stderr, "未知参数：{}", args[i]);
                print_usage();
                return 1;
            }
        }
        if (options.raw_dir.empty() || options.voices_dir.empty()) {
            std::println(stderr, "--raw 与 --voices 必填");
            print_usage();
            return 1;
        }
        options.use_cuda = !force_cpu;
        const auto summary = voc::vocsp::generate(options, make_events());
        std::println("");
        std::println("段数 {} → 音色 {}（置信度不足 {}，过短 {}，质量不过关 {}，失败 {}）", summary.blocks,
                     summary.voices, summary.skipped_low_confidence, summary.skipped_short,
                     summary.skipped_quality, summary.failed);
        std::println("语音岛 {} 个（{}）；未匹配台词 {}，多余语音岛 {}", summary.islands,
                     summary.used_vad ? "Silero VAD" : "能量法", summary.unmatched_blocks, summary.extra_islands);
        std::println("对齐置信度 mean={:.3f} median={:.3f}", summary.mean_confidence, summary.median_confidence);
        for (const auto& error : summary.errors) std::println(stderr, "  {}", error);
        return summary.failed == 0 && summary.voices > 0 ? 0 : 1;
    }

    if (command == "eval") {
        std::string voices;
        std::string whisper_model;
        int limit = 0;
        for (std::size_t i = 1; i < args.size(); ++i) {
            std::string value;
            if (args[i] == "--voices" && next_value(args, i, value)) voices = value;
            else if (args[i] == "--whisper" && next_value(args, i, value)) whisper_model = value;
            else if (args[i] == "--limit" && next_value(args, i, value)) limit = std::atoi(value.c_str());
        }
        if (voices.empty()) {
            std::println(stderr, "--voices 必填");
            return 1;
        }
        if (whisper_model.empty()) {
            whisper_model = "downloaded_models\\whisper\\ggml-large-v3.bin";
            if (!voc::path_exists(whisper_model)) {
                std::println(stderr, "找不到 whisper 模型（--whisper 指定）");
                return 1;
            }
        }
        std::vector<voc::vocsp::EvalItem> items;
        const auto evaluated = voc::vocsp::evaluate_voices(voices, whisper_model, make_events(), &items, limit);
        if (!evaluated) {
            std::println(stderr, "whisper 初始化失败：{}", evaluated.error());
            return 1;
        }
        const auto& summary = *evaluated;
        for (const auto& item : items)
            std::println("  {:<42} {:5.1f}s  {:.2f}  {}", item.name, item.seconds, item.ratio,
                         item.ratio < 0.6 ? item.actual.substr(0, 24) : std::string());
        std::println("");
        std::println("样本 {}（失败 {}）  相似度 mean={:.3f} p25={:.3f} median={:.3f}  低分(<0.6) {} ({:.0f}%)  平均时长 {:.1f}s",
                     summary.count, summary.failed, summary.mean, summary.p25, summary.median, summary.low,
                     summary.count > 0 ? 100.0 * summary.low / summary.count : 0.0, summary.mean_seconds);
        return 0;
    }

    if (command == "transcribe") {
        std::string audio_path;
        std::string whisper_model;
        std::string language = "zh";
        std::string out_path;
        bool force_cpu = false;
        for (std::size_t i = 1; i < args.size(); ++i) {
            std::string value;
            if (args[i] == "--audio" && next_value(args, i, value)) audio_path = value;
            else if (args[i] == "--whisper" && next_value(args, i, value)) whisper_model = value;
            else if (args[i] == "--language" && next_value(args, i, value)) language = value;
            else if (args[i] == "--out" && next_value(args, i, value)) out_path = value;
            else if (args[i] == "--cpu") force_cpu = true;
        }
        if (audio_path.empty()) {
            std::println(stderr, "用法：voc transcribe --audio <wav> [--whisper 模型] [--language zh] [--out 文本] [--cpu]");
            return 1;
        }
        if (whisper_model.empty()) {
            whisper_model = "downloaded_models\\whisper\\ggml-large-v3.bin";
            if (!voc::path_exists(whisper_model)) {
                std::println(stderr, "找不到 whisper 模型（--whisper 指定）");
                return 1;
            }
        }
        auto audio = voc::vocsp::decode_audio(audio_path, 24000);
        if (audio.empty()) {
            std::println(stderr, "读不出音频：{}", audio_path);
            return 1;
        }
        voc::vocsp::resample_sinc(audio, 16000);
        std::string error;
        auto asr = voc::vocsp::WhisperSession::open({.model_path = whisper_model,
            .device = force_cpu ? voc::vocsp::WhisperDevice::Cpu : voc::vocsp::WhisperDevice::Auto}, error);
        if (!asr) {
            std::println(stderr, "whisper 初始化失败：{}", error);
            return 1;
        }
        std::println("ASR 后端：{}", asr->backend_name());
        voc::vocsp::AsrResult result;
        if (!asr->transcribe(audio.mono, language, result, error)) {
            std::println(stderr, "转写失败：{}", error);
            return 1;
        }
        std::println("{}", result.text);
        std::println("");
        std::println("--- 时间戳（{} 个 token，音频 {:.1f}s）---", result.tokens.size(), result.seconds);
        for (const auto& token : result.tokens) {
            if (token.text.empty() || token.text == " ") continue;
            std::println("  [{:6.2f} - {:6.2f}] {}", token.start, token.end, token.text);
        }
        if (!out_path.empty() && voc::write_text_file(out_path, result.text + "\n"))
            std::println("已写入 {}", out_path);
        return 0;
    }

    if (command == "clip") {
        std::string audio_path;
        std::string out_path;
        double start = 0.0;
        double end = 0.0;
        for (std::size_t i = 1; i < args.size(); ++i) {
            std::string value;
            if (args[i] == "--audio" && next_value(args, i, value)) audio_path = value;
            else if (args[i] == "--out" && next_value(args, i, value)) out_path = value;
            else if (args[i] == "--start" && next_value(args, i, value)) start = std::atof(value.c_str());
            else if (args[i] == "--end" && next_value(args, i, value)) end = std::atof(value.c_str());
        }
        if (audio_path.empty() || out_path.empty() || end <= start) {
            std::println(stderr, "用法：voc clip --audio <原始音频> --start 12.0 --end 15.0 --out probe.wav");
            return 1;
        }
        auto audio = voc::vocsp::decode_audio(audio_path, 24000);
        const auto a = static_cast<std::size_t>(std::max(0.0, start) * 24000.0);
        const auto b = std::min<std::size_t>(audio.mono.size(), static_cast<std::size_t>(end * 24000.0));
        if (b <= a) {
            std::println(stderr, "区间为空（音频总长 {:.2f}s）", audio.seconds());
            return 1;
        }
        const std::vector<float> slice(audio.mono.begin() + static_cast<std::ptrdiff_t>(a),
                                       audio.mono.begin() + static_cast<std::ptrdiff_t>(b));
        voc::vocsp::write_wav(out_path, slice, 24000);
        std::println("已导出 {:.2f}s → {}（{} 采样）", static_cast<double>(b - a) / 24000.0, out_path, slice.size());
        return 0;
    }

    if (command == "synth") {
        std::string models_dir;
        std::string voice_dir;
        std::string text_arg;
        std::string text_file;
        std::string out_wav;
        int steps = 32;
        float guidance = 4.0f;
        for (std::size_t i = 1; i < args.size(); ++i) {
            std::string value;
            if (args[i] == "--models" && next_value(args, i, value)) models_dir = value;
            else if (args[i] == "--voice" && next_value(args, i, value)) voice_dir = value;
            else if (args[i] == "--text" && next_value(args, i, value)) text_arg = value;
            else if (args[i] == "--text-file" && next_value(args, i, value)) text_file = value;
            else if (args[i] == "--out" && next_value(args, i, value)) out_wav = value;
            else if (args[i] == "--steps" && next_value(args, i, value)) steps = std::atoi(value.c_str());
            else if (args[i] == "--guidance" && next_value(args, i, value)) guidance = static_cast<float>(std::atof(value.c_str()));
            else {
                std::println(stderr, "未知参数：{}", args[i]);
                return 1;
            }
        }
        std::string text = text_arg;
        if (text.empty() && !text_file.empty()) text = voc::trim_copy(voc::read_text_file(text_file));
        if (models_dir.empty() || voice_dir.empty() || text.empty() || out_wav.empty()) {
            std::println(stderr, "用法：voc synth --models <dir> --voice <dir> --text <文本|--text-file 文件> --out <wav>");
            return 1;
        }

        voc::synthesis::longcat::Request request;
        request.models_dir = models_dir;
        request.voice_dir = voice_dir;
        request.text = text;
        request.out_wav = out_wav;
        request.steps = steps;
        request.guidance = guidance;

        voc::synthesis::longcat::Events events;
        events.log = [](voc::synthesis::longcat::Level level, std::string_view line) {
            using voc::synthesis::longcat::Level;
            if (level == Level::Info || level == Level::Step) return;
            std::println("  {}", line);
        };
        const auto result = voc::synthesis::longcat::synthesize_file(request, events);
        if (!result.ok) {
            std::println(stderr, "生成失败：{}", result.error);
            return 1;
        }
        std::println("已生成 {}（{:.2f}s）", result.out_wav, result.seconds);
        return 0;
    }

    if (command == "ctc-refine") {
        std::string model_path;
        std::string vocab_path;
        std::string diagnostics;
        std::string raw;
        std::string character;
        std::string media;
        std::string script;
        std::string out_path;
        double snap_radius = 0.20;
        double window = 5.0;
        int tail_chars = 8;
        int head_chars = 8;
        for (std::size_t i = 1; i < args.size(); ++i) {
            std::string value;
            if (args[i] == "--model" && next_value(args, i, value)) model_path = value;
            else if (args[i] == "--vocab" && next_value(args, i, value)) vocab_path = value;
            else if (args[i] == "--diagnostics" && next_value(args, i, value)) diagnostics = value;
            else if (args[i] == "--raw" && next_value(args, i, value)) raw = value;
            else if (args[i] == "--character" && next_value(args, i, value)) character = value;
            else if (args[i] == "--media" && next_value(args, i, value)) media = value;
            else if (args[i] == "--script" && next_value(args, i, value)) script = value;
            else if (args[i] == "--out" && next_value(args, i, value)) out_path = value;
            else if (args[i] == "--snap" && next_value(args, i, value)) snap_radius = std::atof(value.c_str());
            else if (args[i] == "--window" && next_value(args, i, value)) window = std::atof(value.c_str());
            else if (args[i] == "--tail-chars" && next_value(args, i, value)) tail_chars = std::atoi(value.c_str());
            else if (args[i] == "--head-chars" && next_value(args, i, value)) head_chars = std::atoi(value.c_str());
            else {
                std::println(stderr, "未知参数：{}", args[i]);
                return 1;
            }
        }
        if (model_path.empty() || vocab_path.empty() || diagnostics.empty()) {
            std::println(stderr, "用法：voc ctc-refine --model <pt> --vocab <json> --diagnostics <tsv> --media <媒体>");
            return 1;
        }

        // 定位媒体与台词（同 gold 命令）
        auto is_media_extension = [](const std::string& ext) {
            static const char* kMedia[] = {".mp4", ".wav", ".mkv", ".m4a", ".mp3", ".flac", ".aac", ".wma"};
            for (const char* candidate : kMedia)
                if (ext == candidate) return true;
            return false;
        };
        if (media.empty()) {
            if (raw.empty() || character.empty()) {
                std::println(stderr, "需要 --media <媒体文件>，或 --raw + --character");
                return 1;
            }
            const std::string dir = voc::path_join(raw, character);
            for (const auto& entry : voc::list_directory(dir)) {
                if (entry.directory) continue;
                if (!is_media_extension(voc::path_extension(entry.name))) continue;
                if (media.empty() || voc::file_size(entry.path) > voc::file_size(media)) media = entry.path;
            }
        }
        if (script.empty() && !media.empty()) {
            for (const auto& entry : voc::list_directory(voc::path_parent(media))) {
                if (entry.directory) continue;
                if (voc::path_extension(entry.name) == ".txt") {
                    script = entry.path;
                    break;
                }
            }
        }
        if (media.empty() || script.empty()) {
            std::println(stderr, "找不到媒体或台词文件");
            return 1;
        }

        std::vector<voc::vocsp::DiagnosticsRow> rows;
        std::string error;
        if (!voc::vocsp::read_diagnostics(diagnostics, rows, error)) {
            std::println(stderr, "{}", error);
            return 1;
        }
        const auto blocks = voc::vocsp::split_blocks(voc::read_text_file(script));

        auto audio = voc::vocsp::decode_audio(media, 24000);
        if (audio.empty()) {
            std::println(stderr, "解码失败：{}", media);
            return 1;
        }
        voc::vocsp::AudioBuffer audio16 = audio;
        voc::vocsp::resample_sinc(audio16, 16000);

        voc::vocsp::CtcAlignOptions options;
        options.model_path = model_path;
        options.vocab_path = vocab_path;
        options.window = window;
        options.snap_radius = snap_radius;
        options.tail_chars = tail_chars;
        options.head_chars = head_chars;
        auto aligner = voc::vocsp::CtcAligner::load(options, error);
        if (!aligner) {
            std::println(stderr, "{}", error);
            return 1;
        }
        std::println("{}", aligner->describe());
        std::println("诊断 {} 行 / 台词 {} 块 / 音频 {:.1f}s", rows.size(), blocks.size(), audio.seconds());

        std::vector<double> cuts(rows.size(), 0.0);
        std::vector<double> raws(rows.size(), 0.0);
        std::vector<char> refined(rows.size(), 0);
        std::vector<char> edge(rows.size(), 0);
        std::vector<char> fallback(rows.size(), 0);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            cuts[i] = rows[i].end;
            if (i + 1 >= rows.size()) continue;
            if (rows[i + 1].idx != rows[i].idx + 1) continue;
            if (rows[i].idx < 0 || static_cast<std::size_t>(rows[i].idx + 1) >= blocks.size()) continue;
            const auto boundary = aligner->refine_boundary(blocks[static_cast<std::size_t>(rows[i].idx)],
                                                           blocks[static_cast<std::size_t>(rows[i].idx + 1)],
                                                           audio16.mono, rows[i].end);
            if (!boundary.ok) continue;
            cuts[i] = boundary.snapped;
            raws[i] = boundary.raw;
            refined[i] = 1;
            edge[i] = boundary.snapped_edge ? 1 : 0;
            fallback[i] = boundary.fallback ? 1 : 0;
        }
        // 单调修正
        for (std::size_t i = 1; i < cuts.size(); ++i)
            if (cuts[i] <= cuts[i - 1] + 0.05) cuts[i] = cuts[i - 1] + 0.05;

        int ok_count = 0;
        std::vector<double> deltas;
        std::println("");
        std::println("  idx   v5切点   CTC原值   吸附后     Δ(ms)  标记");
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (refined[i] == 0) continue;
            ++ok_count;
            const double delta = (cuts[i] - rows[i].end) * 1000.0;
            deltas.push_back(std::fabs(delta));
            const char* mark = fallback[i] != 0 ? "回退(切点非静音)" : (edge[i] != 0 ? "吸附>120ms" : "");
            std::println("  {:>3}  {:7.2f}  {:8.2f}  {:8.2f}  {:+7.0f}  {}", rows[i].idx, rows[i].end, raws[i], cuts[i],
                         delta, mark);
        }
        if (!deltas.empty()) {
            std::sort(deltas.begin(), deltas.end());
            const double median = deltas[deltas.size() / 2];
            double sum = 0.0;
            for (const double d : deltas) sum += d;
            std::println("");
            int fallback_count = 0;
            for (const char f : fallback) fallback_count += (f != 0) ? 1 : 0;
            std::println("精修 {} / {} 刀（其中 {} 刀切点非静音已回退）；|Δ| median {:.0f}ms  mean {:.0f}ms  max {:.0f}ms",
                         ok_count, rows.size(), fallback_count, median, sum / static_cast<double>(deltas.size()),
                         deltas.back());
        }

        if (!out_path.empty()) {
            std::string tsv = "idx\tstart_s\tend_s\talign\ttext\tdur\tbnd\tvad\tdecision\tflags\n";
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const double start = (i == 0) ? rows[i].start : cuts[i - 1];
                tsv += std::format("{}\t{:.2f}\t{:.2f}\t0.00\t0.00\t0.00\t0.00\t0.00\t{}\t{}\n", rows[i].idx, start,
                                   cuts[i], rows[i].decision, refined[i] != 0 ? "ctc" : "v5");
            }
            if (!voc::write_text_file(out_path, tsv)) {
                std::println(stderr, "写入失败：{}", out_path);
                return 1;
            }
            std::println("已写出精修后的诊断：{}", out_path);
        }
        return 0;
    }

    if (command == "gold") {
        std::string diagnostics;
        std::string media;
        std::string script;
        std::string raw;
        std::string character;
        std::string out_sheet;
        std::string probes_dir;
        std::string work_wav;
        int sample_count = 40;
        unsigned seed = 20260118u;
        int include_failures = 0;
        bool no_audio = false;
        for (std::size_t i = 1; i < args.size(); ++i) {
            std::string value;
            if (args[i] == "--diagnostics" && next_value(args, i, value)) diagnostics = value;
            else if (args[i] == "--media" && next_value(args, i, value)) media = value;
            else if (args[i] == "--script" && next_value(args, i, value)) script = value;
            else if (args[i] == "--raw" && next_value(args, i, value)) raw = value;
            else if (args[i] == "--character" && next_value(args, i, value)) character = value;
            else if (args[i] == "--out" && next_value(args, i, value)) out_sheet = value;
            else if (args[i] == "--probes" && next_value(args, i, value)) probes_dir = value;
            else if (args[i] == "--work-wav" && next_value(args, i, value)) work_wav = value;
            else if (args[i] == "--sample" && next_value(args, i, value)) sample_count = std::atoi(value.c_str());
            else if (args[i] == "--seed" && next_value(args, i, value))
                seed = static_cast<unsigned>(std::strtoul(value.c_str(), nullptr, 10));
            else if (args[i] == "--include-failures" && next_value(args, i, value))
                include_failures = std::atoi(value.c_str());
            else if (args[i] == "--no-audio") no_audio = true;
            else {
                std::println(stderr, "未知参数：{}", args[i]);
                return 1;
            }
        }
        if (diagnostics.empty()) {
            std::println(stderr, "用法：voc gold --diagnostics <诊断.tsv> --media <媒体文件> [--script <台词.txt>]");
            return 1;
        }

        // 找媒体与台词：没给 --media 时按 --raw/--character 取最大的媒体文件
        auto is_media_extension = [](const std::string& ext) {
            static const char* kMedia[] = {".mp4", ".wav", ".mkv", ".m4a", ".mp3", ".flac", ".aac", ".wma"};
            for (const char* candidate : kMedia)
                if (ext == candidate) return true;
            return false;
        };
        if (media.empty()) {
            if (raw.empty() || character.empty()) {
                std::println(stderr, "需要 --media <媒体文件>，或 --raw <素材目录> + --character <角色>");
                return 1;
            }
            const std::string dir = voc::path_join(raw, character);
            for (const auto& entry : voc::list_directory(dir)) {
                if (entry.directory) continue;
                if (!is_media_extension(voc::path_extension(entry.name))) continue;
                if (media.empty() || voc::file_size(entry.path) > voc::file_size(media)) media = entry.path;
            }
        }
        if (script.empty() && !media.empty()) {
            for (const auto& entry : voc::list_directory(voc::path_parent(media))) {
                if (entry.directory) continue;
                if (voc::path_extension(entry.name) == ".txt") {
                    script = entry.path;
                    break;
                }
            }
        }

        std::vector<voc::vocsp::DiagnosticsRow> rows;
        std::string error;
        if (!voc::vocsp::read_diagnostics(diagnostics, rows, error)) {
            std::println(stderr, "{}", error);
            return 1;
        }
        std::vector<std::string> blocks;
        if (!script.empty()) blocks = voc::vocsp::split_blocks(voc::read_text_file(script));

        const auto picked = voc::vocsp::pick_cuts(rows, sample_count, seed, include_failures);
        if (out_sheet.empty()) out_sheet = voc::path_join(voc::path_parent(diagnostics), "gold.tsv");
        voc::ensure_directory(voc::path_parent(out_sheet));
        if (!voc::write_text_file(out_sheet, voc::vocsp::build_cut_sheet(rows, blocks, picked))) {
            std::println(stderr, "标注表写入失败：{}", out_sheet);
            return 1;
        }

        std::println("媒体：{}", media.empty() ? "(未找到)" : media);
        std::println("台词：{}（{} 段）", script.empty() ? "(未找到)" : script, blocks.size());
        std::println("诊断：{} 行", rows.size());
        if (!blocks.empty() && blocks.size() > rows.size())
            std::println("      台词比诊断多 {} 段（未匹配，单独计入覆盖率）", blocks.size() - rows.size());
        std::println("标注表：{}（全 {} 行，其中抽样 pick=1 的 {} 条）", out_sheet, rows.size(), picked.size());
        std::println("");
        std::println("  idx   cut_s   dur_s  decision   text");
        std::map<int, const voc::vocsp::DiagnosticsRow*> by_idx;
        for (const auto& row : rows) by_idx[row.idx] = &row;
        for (const int idx : picked) {
            const auto it = by_idx.find(idx);
            if (it == by_idx.end()) continue;
            const auto* row = it->second;
            const std::string text = (idx >= 0 && static_cast<std::size_t>(idx) < blocks.size())
                                         ? voc::shorten_utf8(blocks[static_cast<std::size_t>(idx)], 24)
                                         : std::string();
            std::println("  {:>3}  {:6.2f}  {:5.2f}  {:<9}  {}", row->idx, row->end, row->end - row->start,
                         row->decision, text);
        }

        if (no_audio) {
            std::println("");
            std::println("已跳过音频导出（--no-audio）");
            return 0;
        }
        if (media.empty()) {
            std::println(stderr, "没有可解码的媒体文件，探针未生成");
            return 0;
        }

        if (probes_dir.empty()) probes_dir = voc::path_join(voc::path_parent(out_sheet), "probes");
        if (work_wav.empty()) work_wav = voc::path_join(voc::path_parent(out_sheet), "work_24k.wav");
        const auto audio = voc::vocsp::decode_audio(media, 24000);
        if (audio.empty()) {
            std::println(stderr, "解码失败：{}", media);
            return 1;
        }

        constexpr int kRate = 24000;
        constexpr double kProbePad = 1.6;   // 切点固定落在探针 1.6s 处
        voc::ensure_directory(voc::path_parent(work_wav));
        voc::vocsp::write_wav(work_wav, audio.mono, kRate);
        std::println("");
        std::println("整轨：{}（{:.1f}s，24k 单声道，与管线同一套解码）", work_wav, audio.seconds());

        voc::ensure_directory(probes_dir);
        int probe_count = 0;
        const auto total = static_cast<std::ptrdiff_t>(audio.mono.size());
        for (const int idx : picked) {
            const auto it = by_idx.find(idx);
            if (it == by_idx.end()) continue;
            const double cut = it->second->end;
            auto first = static_cast<std::ptrdiff_t>(std::llround(std::max(0.0, cut - kProbePad) * kRate));
            auto last = static_cast<std::ptrdiff_t>(std::llround(std::min(audio.seconds(), cut + kProbePad) * kRate));
            first = std::clamp<std::ptrdiff_t>(first, 0, total);
            last = std::clamp<std::ptrdiff_t>(last, 0, total);
            if (last - first < kRate / 10) continue;
            const std::vector<float> slice(audio.mono.begin() + first, audio.mono.begin() + last);
            const std::string probe = voc::path_join(probes_dir, std::format("probe_{:03d}.wav", idx));
            voc::vocsp::write_wav(probe, slice, kRate);
            ++probe_count;
        }
        std::println("探针：{} 个 → {}（每个 3.2s，切点在正中间 1.600s）", probe_count, probes_dir);
        std::println("");
        std::println("下一步：只标 pick=1 的行 —— 在探针里听到的位置（0–3.2s，切点在 1.600s）");
        std::println("        直接填进 gold_cut_s 即可，工具会自动换算成整轨时间；填绝对时间也认。");
        std::println("  然后：voc score --gold \"{}\"", out_sheet);
        return 0;
    }

    if (command == "review") {
        std::string voices;
        std::string out_path;
        for (std::size_t i = 1; i < args.size(); ++i) {
            std::string value;
            if (args[i] == "--voices" && next_value(args, i, value)) voices = value;
            else if (args[i] == "--out" && next_value(args, i, value)) out_path = value;
        }
        if (voices.empty() || out_path.empty()) {
            std::println(stderr, "用法：voc review --voices <音色库> --out <gold.tsv>");
            return 1;
        }
        const std::string sheet = voc::vocsp::build_gold_template(voices);
        if (!voc::write_text_file(out_path, sheet)) {
            std::println(stderr, "写入失败：{}", out_path);
            return 1;
        }
        std::println("已导出标注模板：{}（填 gold_start_s / gold_end_s / verdict 后再跑 score）", out_path);
        return 0;
    }

    if (command == "score") {
        std::string gold;
        std::string run;
        for (std::size_t i = 1; i < args.size(); ++i) {
            std::string value;
            if (args[i] == "--gold" && next_value(args, i, value)) gold = value;
            else if (args[i] == "--run" && next_value(args, i, value)) run = value;
        }
        if (gold.empty()) {
            std::println(stderr, "用法：voc score --gold <gold.tsv> [--run <诊断.tsv>]");
            return 1;
        }

        const std::string head = voc::vocsp::read_first_line(gold);
        const bool cut_mode = head.find("gold_cut_s") != std::string::npos;
        if (!cut_mode) {
            // ---- 旧口径（按音色包 start/end，keep 记 0 偏乐观）----
            const auto rows = voc::vocsp::read_gold(gold);
            const auto score = voc::vocsp::score_gold(rows);
            std::println("标注 {} 行，已标边界 {} 行，人工判 reject {} 行", score.rows, score.scored,
                         score.rejected_marked);
            std::println("边界误差：median {:.0f}ms  P95 {:.0f}ms", score.median_ms, score.p95_ms);
            std::println("命中率：≤50ms {:.0f}%  ≤100ms {:.0f}%  ≤300ms {:.0f}%",
                         score.scored ? 100.0 * score.within_50 / score.scored : 0.0,
                         score.scored ? 100.0 * score.within_100 / score.scored : 0.0,
                         score.scored ? 100.0 * score.within_300 / score.scored : 0.0);
            return score.scored > 0 ? 0 : 1;
        }

        // ---- 切点口径 ----
        std::vector<voc::vocsp::GoldCutRow> rows;
        std::string error;
        if (!voc::vocsp::read_cut_sheet(gold, rows, error)) {
            std::println(stderr, "{}", error);
            return 1;
        }
        int overridden = 0;
        if (!run.empty()) {
            std::vector<voc::vocsp::DiagnosticsRow> diagnostics;
            if (!voc::vocsp::read_diagnostics(run, diagnostics, error)) {
                std::println(stderr, "{}", error);
                return 1;
            }
            std::map<int, double> cut_of;
            for (const auto& row : diagnostics) cut_of[row.idx] = row.end;
            for (auto& row : rows) {
                const auto it = cut_of.find(row.idx);
                if (it == cut_of.end()) continue;
                row.cut = it->second;
                ++overridden;
            }
            std::println("把 {} 的切点对到 gold 上：{} / {} 行", voc::path_filename(run), overridden, rows.size());
        }

        const auto score = voc::vocsp::score_cuts(rows);
        std::println("标注表：{} 行（其中抽样 pick=1 的 {} 行）；已标 {} 行；masked 排除 {} 行", score.rows,
                     score.sampled_rows, score.annotated, score.masked);
        if (score.annotated == 0) {
            std::println(stderr, "还没有填 gold_cut_s —— 先把 gold.tsv 里 pick=1 的行标完再跑");
            return 1;
        }
        auto pct = [&](int n) {
            return score.annotated > 0 ? 100.0 * static_cast<double>(n) / static_cast<double>(score.annotated) : 0.0;
        };
        std::println("切点误差：median {:.0f}ms  P95 {:.0f}ms", score.median_ms, score.p95_ms);
        std::println("有符号偏差：mean {:+.0f}ms（正 = 管线比 gold 切晚了）", score.mean_signed_ms);
        std::println("命中率：≤50ms {:.0f}%  ≤100ms {:.0f}%  ≤300ms {:.0f}%", pct(score.within_50),
                     pct(score.within_100), pct(score.within_300));
        if (score.converted > 0)
            std::println("探针内时间自动换算：{} 行（探针中心 {:.3f}s）", score.converted, voc::vocsp::kGoldProbeCenter);
        if (score.suspicious > 0) {
            std::println("可疑行（|gold_cut − cut| > 1.7s，可能是填错）：{} 行", score.suspicious);
            std::string idx_list;
            for (const int idx : score.suspicious_idx) {
                if (!idx_list.empty()) idx_list += ",";
                idx_list += std::to_string(idx);
            }
            std::println("  idx: {}", idx_list);
        }
        if (!score.decisions.empty()) {
            std::println("按 v5 决策：");
            for (const auto& item : score.decisions)
                std::println("  {:<10} n={:<3} median {:.0f}ms  bias {:+.0f}ms", item.name, item.n, item.median_ms,
                             item.signed_ms);
        }
        if (!score.strata.empty()) {
            std::println("分层（stratum 列）：");
            for (const auto& item : score.strata)
                std::println("  {:<10} n={:<3} median {:.0f}ms  bias {:+.0f}ms", item.name, item.n, item.median_ms,
                             item.signed_ms);
        }
        int missing = 0;
        for (const auto& row : rows) {
            if (!row.pick || row.gold_cut >= 0.0) continue;
            if (row.note.find("masked") != std::string::npos) continue;
            ++missing;
        }
        if (missing > 0) std::println("提示：pick=1 里还有 {} 行没填 gold_cut_s（不影响上面的结果）", missing);
        return 0;
    }

    if (command == "ctc") {
        std::string model_dir;
        std::string probe;
        bool dump = false;
        int seconds = 20;
        for (std::size_t i = 1; i < args.size(); ++i) {
            std::string value;
            if (args[i] == "--model-dir" && next_value(args, i, value)) model_dir = value;
            else if (args[i] == "--probe" && next_value(args, i, value)) probe = value;
            else if (args[i] == "--seconds" && next_value(args, i, value)) seconds = std::atoi(value.c_str());
            else if (args[i] == "--dump") dump = true;
        }
        if (model_dir.empty()) {
            std::println(stderr, "--model-dir 必填（HF 缓存里的 wav2vec2 目录）");
            return 1;
        }
        std::string error;
        auto model = voc::vocsp::Wav2Vec2Ctc::load(model_dir, error);
        if (!model) {
            std::println(stderr, "加载失败：{}", error);
            return 1;
        }
        std::println("vocab={} 帧率=50fps", model->vocab_size());
        if (dump) {
            std::print("{}", model->describe());
            return 0;
        }
        if (probe.empty()) {
            std::println(stderr, "需要 --probe 指定音频才能跑前向");
            return 1;
        }

        std::vector<std::string> id_to_token;
        if (!voc::vocsp::load_vocab(model_dir, id_to_token, error)) {
            std::println(stderr, "vocab 读取失败：{}", error);
            return 1;
        }

        auto audio = voc::vocsp::decode_audio(probe, 16000);
        std::println("解码：{} Hz，{} 采样（{:.2f}s）", audio.sample_rate, audio.mono.size(), audio.seconds());
        const std::size_t limit = std::min<std::size_t>(audio.mono.size(), static_cast<std::size_t>(seconds) * 16000);
        const std::vector<float> head(audio.mono.begin(), audio.mono.begin() + static_cast<std::ptrdiff_t>(limit));

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<float> lp;
        int frames = 0;
        if (!model->log_probs(head, lp, frames, error)) {
            std::println(stderr, "前向失败：{}", error);
            return 1;
        }
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        std::println("前向完成：{} 帧 / {}ms（{:.1f}x 实时）", frames, ms,
                     ms > 0 ? (1000.0 * static_cast<double>(limit) / 16000.0 / static_cast<double>(ms)) : 0.0);
        // 诊断：argmax 分布（全 blank 说明前向有问题）
        {
            const int vocab = model->vocab_size();
            std::vector<int> histogram(static_cast<std::size_t>(vocab), 0);
            float max_lp = -1e9f;
            for (int t = 0; t < frames; ++t) {
                const float* row = lp.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(vocab);
                const int best = static_cast<int>(std::max_element(row, row + vocab) - row);
                histogram[static_cast<std::size_t>(best)] += 1;
                max_lp = std::max(max_lp, row[best]);
            }
            std::vector<std::pair<int, int>> top;
            for (int i = 0; i < vocab; ++i)
                if (histogram[static_cast<std::size_t>(i)] > 0) top.emplace_back(i, histogram[static_cast<std::size_t>(i)]);
            std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
            std::println("argmax 分布（帧数 {}，最高 logp {:.2f}）：", frames, max_lp);
            for (std::size_t i = 0; i < top.size() && i < 8; ++i) {
                const auto id = static_cast<std::size_t>(top[i].first);
                std::println("  id={:<5} 帧={:<4} token='{}'", top[i].first, top[i].second,
                             id < id_to_token.size() ? id_to_token[id] : std::string("?"));
            }
        }
        std::println("CTC 贪心解码：{}", voc::vocsp::greedy_decode(lp, frames, model->vocab_size(), id_to_token));
        return 0;
    }

    print_usage();
    return 1;
}
