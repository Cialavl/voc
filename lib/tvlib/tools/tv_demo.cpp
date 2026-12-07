// tv_demo —— tvlib 的最小命令行封装：既是用法示例，也是构建后的验证工具。
//
//   tv_demo --selftest                     不加载模型，验证文本规范化 / WAV 写出 / 静音裁剪
//   tv_demo --models <目录> --voice <目录> --text <台词> [--out <wav>] [--steps N] [--guidance G] [--cfg]
//
// 入口用 wmain：Windows 给的是 UTF-16 命令行，中文路径/台词必须自己转 UTF-8，
// 走 main(int, char**) 会被 CRT 按 ANSI 代码页截断。
//
// 退出码：0 成功，2 参数错误，3 生成失败。
#include "tvlib/engine.h"
#include "tvlib/tts.h"

#include "detail/aoti_static/dit_lt256_dispatch.h"
#include "detail/audio_io.h"
#include "detail/text_norm.h"
#include "detail/text_plan.h"
#include "detail/text_split.h"
#include "support/fsutil.h"
#include "support/text.h"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <print>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Args {
    bool        selftest = false;
    std::string models;
    std::string voice;
    std::string text;
    std::string out;
    std::string encoder = "vae_encoder.pt";
    int         steps   = 32;
    float       guidance = 4.0f;
    bool        use_apg = true;
    int         repeat  = 1;      // 同一台词生成几次（验证常驻引擎）
    bool        oneshot = false;  // 用一次性 synthesize()（每次重新加载模型）
};

void usage() {
    std::println("tvlib demo —— 文本生成音频（24 kHz / 16 bit / 单声道 WAV）");
    std::println("");
    std::println("用法：");
    std::println("  tv_demo --selftest");
    std::println("  tv_demo --models <模型目录> --voice <音色包目录> --text <台词> [选项]");
    std::println("");
    std::println("选项：");
    std::println("  --models    <dir>     模型根目录（text_encoder.pt / vae_*.pt / dit_lt*_pkg / umt5_spiece.model）");
    std::println("  --voice     <dir>     音色包目录（profile.pt / source.txt）");
    std::println("  --text      <text>    台词（UTF-8）");
    std::println("  --out       <wav>     输出路径，默认 out/output_audio/tv_demo.wav");
    std::println("  --steps     <n>       采样步数，默认 32（4 可用于冒烟）");
    std::println("  --guidance  <f>       引导强度，默认 4.0");
    std::println("  --cfg                 用经典 CFG 代替 APG");
    std::println("  --encoder   <name>    vae 编码器权重，默认 vae_encoder.pt");
    std::println("  --repeat    <n>       同一台词连续生成 n 次（模型只加载一次），默认 1");
    std::println("  --oneshot             用一次性 synthesize()，每次都重新加载模型（对照用）");
}

std::string default_output_path() {
    return (std::filesystem::current_path() / "out" / "output_audio" / "tv_demo.wav").string();
}

int fail_usage(const std::string& why) {
    std::println("参数错误：{}", why);
    return 2;
}

bool parse_args(const std::vector<std::string>& argv, Args& args, std::string& error) {
    for (std::size_t i = 1; i < argv.size(); ++i) {
        const std::string_view a = argv[i];
        auto value = [&](std::string& dst) {
            if (i + 1 >= argv.size()) return false;
            dst = argv[++i];
            return true;
        };
        if (a == "--selftest") {
            args.selftest = true;
        } else if (a == "--models") {
            if (!value(args.models)) { error = "--models 缺少取值"; return false; }
        } else if (a == "--voice") {
            if (!value(args.voice)) { error = "--voice 缺少取值"; return false; }
        } else if (a == "--text") {
            if (!value(args.text)) { error = "--text 缺少取值"; return false; }
        } else if (a == "--out") {
            if (!value(args.out)) { error = "--out 缺少取值"; return false; }
        } else if (a == "--encoder") {
            if (!value(args.encoder)) { error = "--encoder 缺少取值"; return false; }
        } else if (a == "--steps") {
            std::string v;
            if (!value(v)) { error = "--steps 缺少取值"; return false; }
            args.steps = std::atoi(v.c_str());
        } else if (a == "--guidance") {
            std::string v;
            if (!value(v)) { error = "--guidance 缺少取值"; return false; }
            args.guidance = static_cast<float>(std::atof(v.c_str()));
        } else if (a == "--cfg") {
            args.use_apg = false;
        } else if (a == "--repeat") {
            std::string v;
            if (!value(v)) { error = "--repeat 缺少取值"; return false; }
            args.repeat = std::max(1, std::atoi(v.c_str()));
        } else if (a == "--oneshot") {
            args.oneshot = true;
        } else if (a == "-h" || a == "--help") {
            usage();
            std::exit(0);
        } else {
            error = "未知参数：" + std::string(a);
            return false;
        }
    }
    return true;
}

const char* level_tag(tvlib::Level level) {
    switch (level) {
    case tvlib::Level::Info: return "[ ]";
    case tvlib::Level::Stage: return "[>]";
    case tvlib::Level::Step: return "[-]";
    case tvlib::Level::Warning: return "[!]";
    case tvlib::Level::Error: return "[x]";
    case tvlib::Level::Success: return "[+]";
    }
    return "[ ]";
}

const char* stage_name(tvlib::Stage stage) {
    switch (stage) {
    case tvlib::Stage::Idle: return "Idle";
    case tvlib::Stage::Loading: return "Loading";
    case tvlib::Stage::Encoding: return "Encoding";
    case tvlib::Stage::LoadingDit: return "LoadingDit";
    case tvlib::Stage::Sampling: return "Sampling";
    case tvlib::Stage::Decoding: return "Decoding";
    case tvlib::Stage::Saving: return "Saving";
    case tvlib::Stage::Done: return "Done";
    case tvlib::Stage::Failed: return "Failed";
    case tvlib::Stage::Cancelled: return "Cancelled";
    }
    return "?";
}

// —— 自检：不依赖模型，覆盖文本规范化 / 编码计数 / WAV 写出 / 尾部静音裁剪 ——
int run_selftest() {
    using namespace tvlib::detail;
    int failures = 0;
    auto check = [&](bool ok, std::string_view what) {
        std::println("{} {}", ok ? "[ok]  " : "[FAIL]", what);
        if (!ok) ++failures;
    };

    check(text::normalize("Hello World") == "hello world", "normalize：ASCII 大写转小写");
    check(text::normalize("A\t  B") == "a b", "normalize：连续空白压成一个空格");
    check(text::normalize("\u201Ca\u201D") == " a ", "normalize：弯引号替换为空格");
    check(text::normalize("甲\n乙") == "甲\n乙", "normalize：换行保留为句界（不压成空格）");
    check(std::abs(text::approx_seconds("你好", 100.0) - 0.42) < 1e-9, "approx_seconds：中文 0.21s/字");
    check(utf8_count("爱莉希雅abc") == 7, "utf8_count：中文 4 + ASCII 3");
    check(trim_copy("  x  ") == "x", "trim_copy：去掉首尾空白");

    // —— 长文本切分：句界 → 子句 → 字符级逐级降级，永不丢字 ——
    auto strip_spaces = [](std::string_view s) {
        std::string out;
        for (char c : s)
            if (c != ' ' && c != '\n' && c != '\t') out += c;
        return out;
    };
    check(text::split_sentences("第一句。第二句！第三句？").size() == 3, "split_sentences：。！？ 都切句");
    check(text::split_sentences("他说：“好。”然后走了。").size() == 2, "split_sentences：收尾引号跟随前句");
    check(text::split_sentences("Hello world. Next one.").size() == 2, "split_sentences：英文句号（点后空格）切句");
    check(text::split_sentences("版本 3.5 发布了").size() == 1, "split_sentences：小数点不切句");

    std::string hard_text;
    for (int i = 0; i < 40; ++i) hard_text += "字";
    const auto hard_seg = text::segment(hard_text, 3.0);
    std::string hard_joined;
    for (const auto& u : hard_seg.units) hard_joined += u;
    check(hard_seg.units.size() > 1 && hard_joined == hard_text,
          "segment：超长无标点句按字符硬切、不丢字");

    const std::string clause_text = "这是一个很长的句子，它有很多分句，但是没有任何句号用来结束";
    const auto clause_seg = text::segment(clause_text, 3.0);
    check(clause_seg.units.size() > 1 && clause_seg.clause_splits > 0, "segment：超长句优先在逗号处拆");

    // 换行是句界，拼接后要保留一个空格（多行文本不能被读成一整句）
    std::string nl_joined;
    for (const auto& u : text::segment("甲\n乙", 100.0).units) nl_joined += u;
    check(nl_joined == "甲 乙", "segment：换行句界拼接后保留空格");

    // —— 分段规划：每段时长 / token / 帧数都在容量内，且不丢字 ——
    text::PlanLimits limits;
    limits.max_latent_frames = 256;
    limits.prompt_frames = 29;
    limits.max_text_tokens = 256;
    limits.speed_ratio = 1.0;
    const auto fake_tokens = [](std::string_view t) { return static_cast<std::int64_t>(t.size() / 2 + 1); };
    std::string script;
    for (int i = 0; i < 30; ++i) script += "今天天气真好。";
    const auto plan = text::make_plan(limits, script, fake_tokens);
    const std::int64_t max_frames = limits.max_latent_frames - limits.prompt_frames;
    bool all_fit = true;
    std::string plan_joined;
    for (const auto& c : plan.chunks) {
        all_fit = all_fit && c.seconds <= plan.max_chunk_seconds && c.frames <= max_frames &&
                  fake_tokens(c.text) + 1 <= limits.max_text_tokens;
        plan_joined += c.text;
    }
    check(plan.chunks.size() > 1 && all_fit, "make_plan：每段时长/token/帧数都在容量内");
    check(strip_spaces(plan_joined) == strip_spaces(script), "make_plan：分段不丢字、保持顺序");

    // 1.5s：前 1s 440Hz 正弦，后 0.5s 静音
    constexpr int kRate = audio::kSampleRate;
    const std::int64_t total = kRate * 3 / 2;
    std::vector<float> samples(static_cast<std::size_t>(total), 0.0f);
    for (int i = 0; i < kRate; ++i)
        samples[static_cast<std::size_t>(i)] = static_cast<float>(0.25 * std::sin(2.0 * kPi * 440.0 * i / kRate));

    const auto kept = audio::trim_tail(samples.data(), total, kRate);
    check(kept > kRate && kept < total, "trim_tail：裁掉尾部静音，保留有声段 + 余量");

    const std::string wav = (std::filesystem::current_path() / "out" / "output_audio" / "_selftest.wav").string();
    ensure_directory(path_parent(wav));
    bool wrote = true;
    try {
        audio::write_wav(wav, samples.data(), kept, kRate);
    } catch (const std::exception& e) {
        wrote = false;
        std::println("[FAIL] write_wav 抛异常：{}", e.what());
    }
    if (wrote) {
        std::error_code ec;
        const auto bytes = std::filesystem::file_size(to_path(wav), ec);
        check(!ec && bytes == 44u + static_cast<std::uint64_t>(kept) * 2u,
              "write_wav：文件大小 = 44 字节头 + PCM16 采样数 × 2");
        std::println("       {}", wav);
    } else {
        ++failures;
    }

    // —— DiT 内核 ISA 检测（纯 CPUID，不加载模型；VOC_CPU_ISA=avx512|avx2 可强制）——
    const std::string_view isa = aoti_active_isa_name();
    check(isa == "AVX512" || isa == "AVX2", "AOTI：检测到可用的 DiT 内核 ISA（AVX512/AVX2）");
    std::println("       DiT 内核 ISA：{}", isa);

    std::println("");
    if (failures == 0) {
        std::println("[+] 自检通过");
        return 0;
    }
    std::println("[x] 自检失败：{} 项", failures);
    return 3;
}

// 批量输出时给文件名加序号：a.wav -> a_2.wav
std::string insert_index(const std::string& path, int index) {
    const auto dot = path.find_last_of('.');
    if (dot == std::string::npos) return path + "_" + std::to_string(index);
    return path.substr(0, dot) + "_" + std::to_string(index) + path.substr(dot);
}

template <typename R>
int report_failure(const R& result) {
    if (result.cancelled) {
        std::println("[tvlib] 已取消");
        return 3;
    }
    std::println("[tvlib] 失败：{}", result.error);
    return 3;
}

} // namespace

int wmain(int argc, wchar_t** argv) {
    SetConsoleOutputCP(CP_UTF8);

    std::vector<std::string> args_utf8;
    args_utf8.reserve(static_cast<std::size_t>(argc));
    for (int i = 0; i < argc; ++i) args_utf8.push_back(tvlib::detail::wide_to_utf8(argv[i]));

    Args args;
    std::string error;
    if (!parse_args(args_utf8, args, error)) {
        fail_usage(error);
        usage();
        return 2;
    }
    if (args.selftest) return run_selftest();

    if (args.models.empty() || args.voice.empty() || args.text.empty()) {
        fail_usage("必须同时给出 --models / --voice / --text（或用 --selftest）");
        usage();
        return 2;
    }
    if (args.out.empty()) args.out = default_output_path();

    tvlib::Request request;
    request.models_dir = args.models;
    request.voice_dir = args.voice;
    request.text = args.text;
    request.out_wav = args.out;
    request.encoder = args.encoder;
    request.steps = args.steps;
    request.guidance = args.guidance;
    request.use_apg = args.use_apg;

    tvlib::Events events;
    events.log = [](tvlib::Level level, std::string_view line) {
        std::println("{} {}", level_tag(level), line);
    };
    events.stage = [](tvlib::Stage stage) {
        std::println("[stage] {}", stage_name(stage));
    };
    events.step = [](int step, int total, double seconds) {
        std::println("   第 {}/{} 步（{:.3f}s）", step, total, seconds);
    };
    events.plan = [](int chunks, double total_seconds) {
        std::println("[plan] {} 段 · 预计 {:.1f}s", chunks, total_seconds);
    };
    events.chunk = [](int index, int count, double seconds) {
        std::println("[chunk] {}/{} · 预计 {:.1f}s", index, count, seconds);
    };
    events.saved = [](std::string_view wav, double seconds) {
        std::println("[+] 已保存 {}（{:.2f}s）", wav, seconds);
    };

    auto now = [] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };

    if (args.oneshot) {
        // 对照：关掉缓存，每次都冷启动加载模型
        tvlib::set_cache_enabled(false);
        for (int i = 0; i < args.repeat; ++i) {
            request.out_wav = args.repeat > 1 ? insert_index(args.out, i + 1) : args.out;
            std::println("[tvlib] 第 {}/{} 次：一次性 synthesize()（每次重新加载模型）", i + 1, args.repeat);
            const double t0 = now();
            const auto result = tvlib::synthesize(request, events);
            if (!result.ok) return report_failure(result);
            std::println("[tvlib] 完成：{}（音频 {:.2f}s，总耗时 {:.1f}s）", result.out_wav, result.seconds,
                         now() - t0);
        }
        return 0;
    }

    // 默认路径：synthesize() 自带进程级缓存 —— 第一次加载模型，之后直接复用
    for (int i = 0; i < args.repeat; ++i) {
        request.out_wav = args.repeat > 1 ? insert_index(args.out, i + 1) : args.out;
        std::println("[tvlib] 第 {}/{} 次：synthesize()（模型缓存默认开启）", i + 1, args.repeat);
        const double t0 = now();
        const auto result = tvlib::synthesize(request, events);
        if (!result.ok) return report_failure(result);
        std::println("[tvlib] 完成：{}（音频 {:.2f}s，耗时 {:.1f}s）", result.out_wav, result.seconds, now() - t0);
    }
    tvlib::release_cache();
    std::println("[tvlib] 全部完成（已释放缓存）");
    return 0;
}
