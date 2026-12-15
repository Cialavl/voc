module;
#include <cstdio>

module voc.cli;
import std;
import voc.audio.codec;
import voc.workflows.settings.config;
import voc.workflows.workshop.slicing;
import voc.tests.workshop;
import voc.workflows.workshop.voice_export;
import voc.workflows.workshop.annotation;
import voc.foundation.paths;
import voc.foundation.text;
import voc.inference.whisper;
import voc.inference.service.rvc;
import gsv.frontend.zh;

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

} // namespace

namespace {
bool check_onnx_models(const std::string& workspace, const std::string& input, const std::string& model) {
    const auto root = voc::to_path(workspace);
    const auto utf8 = [](const std::filesystem::path& path) {
        const auto text = path.u8string();
        return std::string(text.begin(), text.end());
    };
    if (input.empty() || model.empty())
        throw std::invalid_argument("ONNX 自检需要 --probe <语音> 和 --rvc-model <权重>");
    std::unique_ptr<gsv::frontend::zh::G2PWOnnx> g2pw;
    if (auto error = gsv::frontend::zh::G2PWOnnx::load(root / "models/gsv/frontend", &g2pw))
        throw std::runtime_error(error->message);
    std::vector<std::string> readings;
    if (auto error = g2pw->predict("银行", {1}, &readings)) throw std::runtime_error(error->message);
    if (readings != std::vector<std::string>{"hang2"})
        throw std::runtime_error("G2PW 对“银行”的读音与预期不符");

    const auto output = root / "out/tmp/vocsp_selftest/rvc-ort.wav";
    std::filesystem::create_directories(output.parent_path());
    voc::RvcOptions options;
    options.rvc_root = utf8(root / "models/rvc");
    options.model_path = model;
    options.input_wav = input;
    options.output_wav = utf8(output);
    options.use_directml = true;
    options.seed = 2026;
    options.index_rate = 0.0f;
    bool directml_selected = false;
    voc::RvcConversionEvents events;
    events.log = [&](const std::string& line, int) {
        std::println("{}", line);
        if (line.starts_with("DirectML · ")) directml_selected = true;
    };
    voc::RvcConversionSession session;
    const auto outcome = session.run(std::move(options), events);
    if (!outcome.ok) throw std::runtime_error(outcome.error);
    if (!directml_selected) throw std::runtime_error("RVC 自检未确认 DirectML 执行提供程序");
    if (auto error = g2pw->predict("银行", {1}, &readings)) throw std::runtime_error(error->message);
    const bool ok = readings == std::vector<std::string>{"hang2"} && outcome.audio_seconds > 0.0f;
    std::println("[{}] G2PW 与 RVC DirectML 同进程", ok ? "OK" : "FAIL");
    return ok;
}
}

int selftest_command(const std::vector<std::string>& args) {
    if (args.size() > 1 && (args[1] == "--gsv-cancel" || args[1] == "--gsv-train" || args[1] == "--rvc-train" ||
                            args[1] == "--rvc-duplex"))
        return integration_selftest(std::span(args).subspan(1));
    std::string probe;
    std::string whisper_model;
    std::string ort_workspace;
    std::string rvc_model;
    for (std::size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--probe") next_value(args, i, probe);
        else if (args[i] == "--whisper") next_value(args, i, whisper_model);
        else if (args[i] == "--ort") next_value(args, i, ort_workspace);
        else if (args[i] == "--rvc-model") next_value(args, i, rvc_model);
    }
    const int status = voc::vocsp::self_test(make_events(), probe, whisper_model);
    if (status || ort_workspace.empty()) return status == 0 ? 0 : 1;
    try {
        return check_onnx_models(ort_workspace, probe, rvc_model) ? 0 : 1;
    } catch (const std::exception& error) {
        std::println(stderr, "[FAIL] ONNX 模型自检：{}", error.what());
        return 1;
    }
}

int slice_command(const std::vector<std::string>& args) {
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
        } else if (args[i] == "--asr-cache" && next_value(args, i, value)) {
            options.asr_cache_dir = value;
        } else if (args[i] == "--diagnostics" && next_value(args, i, value)) {
            options.diagnostics_path = value;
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
        std::println(stderr, "用法：voc slice --raw <素材目录> --out <切片输出目录> [--preset quick|standard|high] [--whisper <模型>] [--asr-cache <目录>] [--diagnostics <诊断.tsv>] [--cpu]");
        std::println(stderr, "  --cpu：全流程强制 CPU（能量分析、Whisper ASR、Silero VAD、CTC 对齐都不尝试 GPU）");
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
    // R20：--cpu 贯穿全流程；阶段开关统一由 Options::cpu_only 表达，避免只关部分引擎。
    options.cpu_only = cpu_only;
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

int vocsp_command(const std::vector<std::string>& args) {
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
    // R20：--cpu 同时关闭 asr_gpu（Whisper）并约束 VAD/CTC；与 slice 子命令同一语义。
    options.cpu_only = force_cpu;
    options.use_cuda = !force_cpu;
    options.asr_gpu = !force_cpu;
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

int eval_command(const std::vector<std::string>& args) {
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
        whisper_model = voc::AppConfig::load().whisper_model;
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

int clip_command(const std::vector<std::string>& args) {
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
