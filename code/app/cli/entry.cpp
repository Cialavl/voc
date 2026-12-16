module;
// voc —— 单程序双入口：控制台命令行模式（与 GUI 共用同一套核心库）
//
//   无参数启动 GUI；带子命令时由 voc.exe 以控制台模式调用本文件。
//
//   voc selftest [--probe <媒体文件>]
//   voc vocsp   --raw <素材目录> --voices <音色库目录> [--character 名称]
//               [--dry-run] [--cpu] [--min-seconds 1.5]

#include <windows.h>
#include <shellapi.h>

#include <cstdio>

module voc.cli;
import std;
import voc.inference.whisper;
import voc.foundation.text;

void print_usage() {
    std::println("  voc gsv-models [--group all|base|g2pw|uvr|asr] [--root 工作区] [--hub V5/G2PW/UVR 镜像地址]");
    std::println("voc —— 声匠工具集");
    print_separation_usage();
    std::println("");
    std::println("  voc selftest [--probe <媒体文件>]");
    std::println("      自检：WAV 往返 / 文本处理 / 能量谷 / profile.pt / 媒体解码 / 分割");
    std::println("  voc selftest --gsv-cancel --models <模型目录> --ref <WAV> --ref-text <TXT> --out <空目录> --device cpu|cuda");
    std::println("  voc selftest --gsv-train s1|s2-lora --dataset <目录> --frontend <目录> --graphs <目录> --out <目录>");
    std::println("      [--base <S2底模>] [--resume-from <断点>] [--epochs 1] [--max-steps 5] [--device cpu|cuda] [--save-weights 0|1] [--expect-no-update 0|1]");
    std::println("  voc selftest --rvc-train --media <音频> --rvc-root <目录> --base <权重> --out <目录>");
    std::println("      [--device cpu|cuda] [--resume 0|1] [--epochs N] [--expect-no-update 0|1]");
    std::println("  voc selftest --rvc-duplex --rvc-root <目录> --rvc-model <权重> --out <日志前缀> [--seconds 8] [--device cpu|cuda]");
    std::println("");
    std::println("  voc models");
    std::println("      打印模型加载路径解析结果（工作区 models 自动探测 / 手动指定）与区块状态");
    std::println("");
    std::println("  voc slice --raw <素材目录> --out <切片输出目录> [--preset quick|standard|high] [--whisper <模型>] [--asr-cache <目录>] [--diagnostics <诊断.tsv>] [--cpu]");
    std::println("      只做语音切片：按台词/静音切分，输出 <out>/<角色>/<切片>/source.wav + source.txt（不生成音色包）");
    std::println("      --cpu 是全流程约束：能量分析、Whisper、Silero VAD、CTC 对齐都不尝试 GPU");
    std::println("");
    std::println("  voc ctc   --model-dir <wav2vec2 目录> [--dump] [--probe <媒体>] [--seconds 20]");
    std::println("      方案 C：wav2vec2 前向 + CTC 贪心解码（自检/强制对齐用；诊断命令直接加载模型，");
    std::println("      刻意绕过推理服务层，不属于常规工作流，见 commands/transcription.cpp 注释）");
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
    std::println("      --cpu 是全流程约束：能量分析、Whisper、Silero VAD、CTC 对齐都不尝试 GPU");
    std::println("");
    std::println("whisper 后端：{}", voc::vocsp::whisper_backend_available() ? "已启用" : "未启用");
}

bool next_value(const std::vector<std::string>& args, std::size_t& i, std::string& out) {
    if (i + 1 >= args.size()) return false;
    out = args[++i];
    return true;
}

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
    if (command == "separate") return separate_command(std::span(args).subspan(1));
    if (command == "--help" || command == "-h" || command == "help") {
        print_usage();
        return 0;
    }
    if (command == "gsv-models") return gsv_models_command(args);
    if (command == "gsv-asr") return gsv_asr_command(args);
    if (command == "selftest") return selftest_command(args);
    if (command == "slice") return slice_command(args);
    if (command == "models") return models_command(args);
    if (command == "vocsp") return vocsp_command(args);
    if (command == "eval") return eval_command(args);
    if (command == "transcribe") return transcribe_command(args);
    if (command == "clip") return clip_command(args);
    if (command == "synth") return synth_command(args);
    if (command == "ctc-refine") return ctc_refine_command(args);
    if (command == "gold") return gold_command(args);
    if (command == "review") return review_command(args);
    if (command == "score") return score_command(args);
    if (command == "ctc") return ctc_command(args);

    print_usage();
    return 1;
}
