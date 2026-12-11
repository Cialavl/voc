module;
#include <cstdio>

module voc.cli;
import std;
import voc.synthesis.longcat;
import voc.foundation.paths;
import voc.foundation.text;
import voc.audio.codec;
import voc.workflows.settings.config;

int synth_command(const std::vector<std::string>& args) {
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
