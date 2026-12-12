#include <cmath>
import std;
import voc.workflows;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc {

bool App::start_factory() {
    if (factory.running)
        return false;
    if (slice.running) {
        toast("语音切片正在运行，等它结束再生成音色");
        return false;
    }
    if (!is_directory(cfg.raw_dir)) {
        toast("素材目录不存在：" + cfg.raw_dir);
        return false;
    }
    if (!is_directory(cfg.voices_dir)) {
        toast("音色库目录不存在：" + cfg.voices_dir);
        return false;
    }
    const bool use_asr = !cfg.whisper_model.empty() && path_exists(cfg.whisper_model);
    if (!use_asr && !cfg.whisper_model.empty())
        toast("找不到 ASR 模型，将退回启发式分割（质量较差）");

    vocsp::Options options;
    options.raw_dir = cfg.raw_dir;
    options.voices_dir = cfg.voices_dir;
    options.use_cuda = true;
    options.asr_gpu = cfg.asr_gpu;
    options.min_confidence = static_cast<float>(cfg.min_confidence);
    options.whisper_model = use_asr ? cfg.whisper_model : std::string();
    options.vad_model = path_exists(cfg.vad_model) ? cfg.vad_model : std::string();
    const bool use_ctc = path_exists(cfg.ctc_model) && path_exists(cfg.ctc_vocab);
    options.ctc_model = use_ctc ? cfg.ctc_model : std::string();
    options.ctc_vocab = use_ctc ? cfg.ctc_vocab : std::string();
    options.segment_asr = cfg.segment_asr;
    options.recover_missed = cfg.recover_missed;
    options.aligner = cfg.aligner;
    options.strict_quality = cfg.strict_quality;
    options.vad_padding = cfg.vad_padding;
    options.vad_min_gap = cfg.vad_min_gap;
    options.vad_min_speech = cfg.vad_min_speech;

    factory = FactoryState{};
    factory.running = true;
    factory.phase = use_asr ? "转写 + 对齐" : "启发式分割";
    append_log("--- 音色工厂开始 ---", 1);
    append_log("素材：" + cfg.raw_dir, 0);
    append_log(use_asr ? "对齐：Whisper 全局单调对齐" : "对齐：启发式（未启用 ASR）", 0);
    append_log(use_ctc ? "对齐：CTC 强制对齐精修（wav2vec2）" : "对齐：仅岛级 DP（未找到 CTC 模型）", 0);
    if (use_asr)
        append_log(std::string("文本证据：") + (cfg.segment_asr ? "逐段转写" : "全档切片") +
                       (cfg.recover_missed ? " + 未匹配回收" : ""),
                   0);

    if (!factory_runner.start(options)) {
        factory.running = false;
        toast("工厂线程启动失败");
        return false;
    }
    set_status("音色工厂运行中");
    return true;
}

void App::cancel_factory() {
    if (!factory.running)
        return;
    factory_runner.cancel();
    factory.phase = "已请求取消";
    append_log("已请求取消音色工厂", 3);
}

void App::poll_factory() {
    for (const auto &line : factory_runner.drain_lines()) {
        LogLine l;
        l.text = line.text;
        l.level = line.level;
        l.at = now_since_start();
        factory.lines.push_back(std::move(l));
        while (factory.lines.size() > 400)
            factory.lines.pop_front();
        if (line.level >= 3)
            append_log(line.text, line.level);
    }

    if (FactoryProgress progress; factory_runner.take_progress(progress)) {
        factory.done = progress.done;
        factory.total = progress.total;
        factory.character = progress.character;
    }

    if (vocsp::Summary summary; factory_runner.take_summary(summary)) {
        factory.running = false;
        factory.voices = summary.voices;
        factory.blocks = summary.blocks;
        factory.skipped_confidence = summary.skipped_low_confidence;
        factory.skipped_short = summary.skipped_short;
        factory.skipped_quality = summary.skipped_quality;
        factory.failed = summary.failed;
        factory.mean_confidence = summary.mean_confidence;
        factory.median_confidence = summary.median_confidence;
        factory.phase = summary.failed > 0 ? "有失败" : "完成";
        rescan_library();
        if (!selected_voice.empty())
            select_voice(selected_voice);
        toast("音色工厂完成 · 新增 " + std::to_string(summary.voices) + " 个音色");
        append_log("--- 音色工厂完成：音色 " + std::to_string(summary.voices) + " · 置信度中位数 " +
                       std::to_string(static_cast<int>(summary.median_confidence * 100)) + "% ---",
                   5);
        for (const auto &error : summary.errors)
            append_log("  " + error, 4);
    }
}

bool App::start_slicing(vocsp::EditorInput editor) {
    if (slice.running)
        return false;
    if (factory.running) {
        toast("音色工厂正在运行，等它结束再切片");
        return false;
    }
    const std::string input = slice_input.empty() ? cfg.raw_dir : slice_input;
    const std::string output =
        slice_output.empty() ? path_join(path_join(cfg.output_dir, "longcat"), "slices") : slice_output;
    if (!is_directory(input)) {
        toast("原始素材目录不存在：" + input);
        return false;
    }
    ensure_directory(output);

    const bool use_asr = !cfg.whisper_model.empty() && path_exists(cfg.whisper_model);
    if (!use_asr && !cfg.whisper_model.empty())
        toast("找不到 ASR 模型，将退回启发式分割（质量较差）");

    vocsp::Options options;
    options.raw_dir = input;
    options.voices_dir = output;
    options.slice_only = true;
    if (editor.pcm) options.asr_cache_dir = path_join(output, ".asr-cache");
    options.character = editor.character;
    options.editor = std::move(editor);
    options.use_cuda = true;
    options.asr_gpu = cfg.asr_gpu;
    options.min_confidence = static_cast<float>(cfg.min_confidence);
    options.whisper_model = use_asr ? cfg.whisper_model : std::string();
    options.vad_model = path_exists(cfg.vad_model) ? cfg.vad_model : std::string();
    const bool use_ctc = path_exists(cfg.ctc_model) && path_exists(cfg.ctc_vocab);
    options.ctc_model = use_ctc ? cfg.ctc_model : std::string();
    options.ctc_vocab = use_ctc ? cfg.ctc_vocab : std::string();
    options.segment_asr = cfg.segment_asr;
    options.recover_missed = cfg.recover_missed;
    options.aligner = cfg.aligner;
    options.strict_quality = cfg.strict_quality;
    options.vad_padding = cfg.vad_padding;
    options.vad_min_gap = cfg.vad_min_gap;
    options.vad_min_speech = cfg.vad_min_speech;

    slice = FactoryState{};
    slice.running = true;
    slice.phase = use_asr ? "转写 + 对齐" : "启发式分割";
    append_log("--- 语音切片开始 ---", 1);
    append_log("素材：" + input, 0);
    append_log("输出：" + output, 0);
    if (!slice_runner.start(options)) {
        slice.running = false;
        toast("切片线程启动失败");
        return false;
    }
    set_status("语音切片运行中");
    return true;
}

void App::cancel_slicing() {
    if (!slice.running)
        return;
    slice_runner.cancel();
    slice.phase = "已请求取消";
    append_log("已请求取消语音切片", 3);
}

void App::poll_slicing() {
    for (const auto &line : slice_runner.drain_lines()) {
        LogLine l;
        l.text = line.text;
        l.level = line.level;
        l.at = now_since_start();
        slice.lines.push_back(std::move(l));
        while (slice.lines.size() > 400)
            slice.lines.pop_front();
        if (line.level >= 3)
            append_log(line.text, line.level);
    }
    if (FactoryProgress progress; slice_runner.take_progress(progress)) {
        slice.done = progress.done;
        slice.total = progress.total;
        slice.character = progress.character;
    }
    if (auto partials = slice_runner.take_partials(); !partials.empty()) {
        slice.partial_cuts.insert(slice.partial_cuts.end(), partials.begin(), partials.end());
        if (slice.partial_cuts.size() > 2000)
            slice.partial_cuts.erase(slice.partial_cuts.begin(), slice.partial_cuts.begin() + 500);
        const auto &last_partial = partials.back();
        if (last_partial.stage >= 2) {
            slice.done = last_partial.done;
            slice.total = last_partial.total;
        }
    }
    if (vocsp::Summary summary; slice_runner.take_summary(summary)) {
        slice.running = false;
        slice.cancelled = summary.cancelled;
        slice.cuts = std::move(summary.cuts);
        slice.excluded = std::move(summary.excluded);
        slice.voices = summary.voices;
        slice.blocks = summary.blocks;
        slice.skipped_confidence = summary.skipped_low_confidence;
        slice.skipped_short = summary.skipped_short;
        slice.skipped_quality = summary.skipped_quality;
        slice.failed = summary.failed;
        slice.mean_confidence = summary.mean_confidence;
        slice.median_confidence = summary.median_confidence;
        slice.phase = summary.cancelled ? "已取消" : summary.failed > 0 ? "有失败" : "完成";
        toast(summary.cancelled ? "已取消语音切片" : "语音切片完成 · 新增 " + std::to_string(summary.voices) + " 个切片");
        append_log("--- 语音切片完成：切片 " + std::to_string(summary.voices) + " 个 ---", 5);
        for (const auto &error : summary.errors)
            append_log("  " + error, 4);
    }
}

} // namespace voc
