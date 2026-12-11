module;
#include <cstdio>

module voc.cli;
import std;
import voc.audio.codec;
import voc.inference.whisper;
import voc.workflows.transcription.gsv_asr;
import voc.workflows.settings.config;
import voc.models.wav2vec2.zh_ctc.wav2vec2;
import voc.inference.service.wav2vec2.ctc_align;
import voc.foundation.paths;
import voc.foundation.text;
import voc.workflows.workshop.annotation;
import voc.workflows.workshop.slicing;

int gsv_asr_command(const std::vector<std::string>& args) {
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

int transcribe_command(const std::vector<std::string>& args) {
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

int ctc_command(const std::vector<std::string>& args) {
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
