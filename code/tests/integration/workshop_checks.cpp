module;
#include <torch/torch.h>
#include <torch/script.h>

#include <cmath>
#include <cstdint>

module voc.tests.workshop;
import std;
import voc.longcat.profile;
import voc.audio.codec;
import voc.audio.wav;
import voc.audio.buffer.audio_clip;
import voc.workflows.workshop.slicing;
import voc.workflows.workshop.voice_export;
import voc.workshop.emotion;

import voc.inference.whisper;
import voc.foundation.file_identity;
import voc.foundation.paths;
import voc.foundation.text;
import voc.foundation.similarity;
import voc.foundation.text_blocks;

extern "C++" {
namespace voc::vocsp {
namespace {

int failures = 0;

void report(const Events& events, bool ok, std::string_view name, std::string_view detail = {}) {
    if (!ok) ++failures;
    if (events.log)
        events.log(ok ? Level::Success : Level::Error,
                   detail.empty() ? std::format("[{}] {}", ok ? "OK" : "FAIL", name)
                                  : std::format("[{}] {} — {}", ok ? "OK" : "FAIL", name, detail));
}

std::string temp_dir() {
    return voc::path_join(voc::path_join(std::string("out"), "tmp"), "vocsp_selftest");
}

std::vector<float> synth_speech_like(int sample_rate) {
    // 4 秒：有声段 [0,1.0) [1.4,2.2) [2.6,4.0)，其余为静音；有声段用 220Hz + 谐波
    std::vector<float> signal(static_cast<std::size_t>(4 * sample_rate), 0.0f);
    auto fill = [&](double from, double to) {
        const auto begin = static_cast<std::size_t>(from * sample_rate);
        const auto end = std::min<std::size_t>(signal.size(), static_cast<std::size_t>(to * sample_rate));
        for (auto i = begin; i < end; ++i) {
            const double t = static_cast<double>(i) / sample_rate;
            signal[i] = static_cast<float>(0.3 * std::sin(2.0 * 3.14159265358979 * 220.0 * t) +
                                           0.1 * std::sin(2.0 * 3.14159265358979 * 440.0 * t));
        }
    };
    fill(0.0, 1.0);
    fill(1.4, 2.2);
    fill(2.6, 4.0);
    return signal;
}

bool has_valley_near(const EnergyTrace& trace, double t, double tolerance) {
    for (const double v : trace.valleys)
        if (std::abs(v - t) <= tolerance) return true;
    return false;
}

void check_wav_format(const Events& events, const std::string& path, std::uint16_t format,
                      std::uint16_t bits, std::span<const char> samples, std::span<const float> expected) {
    {
        std::ofstream file(voc::to_path(path), std::ios::binary);
        const auto put = [&](auto value) { file.write(reinterpret_cast<const char*>(&value), sizeof(value)); };
        const auto size = static_cast<std::uint32_t>(samples.size());
        file.write("RIFF", 4);
        put(std::uint32_t{36} + size);
        file.write("WAVEfmt ", 8);
        put(std::uint32_t{16});
        put(format);
        put(std::uint16_t{1});
        put(std::uint32_t{16000});
        put(std::uint32_t{16000} * (bits / 8));
        put(static_cast<std::uint16_t>(bits / 8));
        put(bits);
        file.write("data", 4);
        put(size);
        file.write(samples.data(), size);
    }
    try {
        const auto decoded = read_wav(path);
        voc::AudioClip preview;
        const bool ok = decoded.sample_rate == 16000 && std::ranges::equal(decoded.mono, expected) &&
                        preview.load(path) && preview.source_channels == 1 &&
                        std::ranges::equal(preview.samples, expected);
        report(events, ok, std::format("WAV {}{} 预览和公共解码", format == 1 ? "PCM" : "float", bits));
    } catch (const std::exception& error) {
        report(events, false, "WAV 采样格式", error.what());
    }
}

void check_multichannel_wav(const Events& events, const std::string& dir) {
    try {
        const auto path = voc::to_path(voc::path_join(dir, "stereo-pcm24.wav"));
        constexpr std::int32_t pcm[] = {-8388608, 4194304, 2097152, 0};
        audio::write_wav_pcm24(path, pcm, 24000, 2);
        const auto stereo = audio::read_wav_interleaved(path);
        const auto mono = audio::read_wav_mono_precise(path);
        constexpr float expected_stereo[] = {-1.0f, 0.5f, 0.25f, 0.0f};
        constexpr float expected_mono[] = {-0.25f, 0.125f};
        report(events, stereo.header.channels == 2 && stereo.header.frames == 2 &&
                           stereo.header.bits == 24 && stereo.header.sample_rate == 24000 &&
                           std::ranges::equal(stereo.samples, expected_stereo) &&
                           std::ranges::equal(mono.samples, expected_mono), "双声道 PCM24 和混音");

        const auto odd = voc::to_path(voc::path_join(dir, "odd-pcm24.wav"));
        audio::write_wav_pcm24(odd, std::span{pcm}.first(3), 24000);
        report(events, std::filesystem::file_size(odd) == 54 &&
                           audio::read_wav_header(odd).frames == 3, "WAV 奇数字节补齐");

        const auto fp = voc::to_path(voc::path_join(dir, "stereo-float32.wav"));
        constexpr float floats[] = {-1.25f, 0.25f, 1.5f, -0.5f};
        audio::write_wav_float32(fp, floats, 48000, 2);
        const auto decoded = audio::read_wav_interleaved(fp);
        report(events, decoded.header.format == 3 && decoded.header.channels == 2 &&
                           std::ranges::equal(decoded.samples, floats), "双声道 float32 幅值保留");
    } catch (const std::exception& error) {
        report(events, false, "多声道 WAV", error.what());
    }
}

void check_editing(const Events& events, const std::string& tmp) {
    SliceProject p;
    p.pcm = SliceSamples::analyze(synth_speech_like(SliceProject::kEditRate));
    p.character = "test";
    whisper::AsrResult words;
    words.tokens = {{"一", 0.1, 1.0}, {"二。", 1.4, 2.2}, {"三", 2.6, 3.7}};
    const auto standalone = slice_analysis::segment_transcript(*p.pcm, words, {});
    report(events, standalone.size() == 2 && standalone[0].text == "一二。" && standalone[0].confidence < 0 &&
        standalone[0].end > 2.2 && standalone[0].end <= 2.35 && standalone[1].start >= 2.45 &&
        standalone[1].start < 2.6, "独立 ASR 低谷保护尾音并保留长停顿");
    const std::vector<float> speech(140, 1.f);
    const auto uncertain = slice_analysis::segment_transcript(*p.pcm, words, speech);
    report(events, uncertain.size() == 2 && uncertain[0].end == 2.2 && uncertain[1].start == 2.6 &&
        !uncertain[0].review_reason.empty(), "VAD 否决切点时保留词边界并提示复核");
    words.tokens = {{std::string("华").substr(0, 1), .1, .3}, {std::string("华").substr(1), 1., 1.3}};
    const auto joined = slice_analysis::segment_transcript(*p.pcm, words, {});
    report(events, joined.size() == 1 && joined.front().text == "华", "转写断句不切开 UTF-8 字符");
    words.tokens = {{"甲", .1, 2.21}, {"乙", 2.5, 3.9}, {"丙", 3.9, 6.1}, {"丁", 6.1, 7.0}};
    auto signal = synth_speech_like(24000);
    signal.resize(8 * 24000, .25f);
    auto long_pcm = SliceSamples::analyze(std::move(signal));
    const auto long_line = slice_analysis::segment_transcript(*long_pcm, words, {});
    report(events, long_line.size() == 2 && long_line[0].text == "甲" && long_line[1].text == "乙丙丁",
        "超长句回找较早的自然停顿");
    p.cuts = {{1, 0, 1, "A"}, {2, 1, 2, "B"}, {3, 2.25, 3, "C"}};
    p.recheck();
    int row = 1;
    std::string error;
    SliceEdit edit{SliceAction::Adjust, 1, 24001, 48001, "B"};
    const bool adjusted = p.apply(edit, row, error);
    report(events, adjusted && p.cuts[0].end == 1.0 && p.cuts[2].start == 2.25, "独立边界不改邻段");
    edit.first = 23999;
    edit.link_shared = true;
    report(events, !p.apply(edit, row, error) && SliceProject::sample(p.cuts[1].start) == 24001,
           "禁止跨越间隙造成单采样重叠");
    edit.first = 24000;
    p.apply(edit, row, error);
    edit.first = 23760;
    report(events, p.apply(edit, row, error) && p.cuts[0].end == p.cuts[1].start && p.cuts[2].start == 2.25,
           "只联动原本共用的边界");
    edit.last = 96001;
    const bool past = !p.apply(edit, row, error);
    edit.last = edit.first;
    report(events, past && !p.apply(edit, row, error), "拒绝越界和空区间");
    edit = {SliceAction::Split, 1, 36000, 0, "B"};
    const bool rejected = !p.apply(edit, row, error);
    edit.right_text = "D";
    report(events, rejected && p.apply(edit, row, error) && p.cuts[1].text == "B" && p.cuts[2].text == "D",
           "切分须确认两段文本");
    auto merged = p;
    report(events, merged.apply({SliceAction::MergePrevious, 2}, row, error) &&
           merged.cuts[1].text == "B D" && SliceProject::sample(merged.cuts[1].end) == 48001, "合并保留两段文本");
    report(events, p.apply({SliceAction::Remove, 2}, row, error) && p.cuts[1].end == 1.5 && p.cuts[2].start == 2.25,
           "删除保留原空档");
    auto overlap = p;
    overlap.cuts = {{1, 0, 3, "A"}, {2, 0, 1, "B"}, {3, 1, 2, "C"}, {4, 2, 2.5, "D"}, {5, 3, 4, "E"}};
    overlap.recheck();
    const auto overlapping = [](const SliceCut& cut) {
        return std::ranges::any_of(cut.issues, [](const auto& issue) { return issue.code == "overlap"; });
    };
    report(events, std::ranges::count_if(overlap.cuts, overlapping) == 4 && !overlapping(overlap.cuts.back()) &&
        !overlap.validate_export(error), "同起点、嵌套、跨多段重叠与相接边界");

    p.cuts = {{1, SliceProject::seconds(1), SliceProject::seconds(24578), "test"}};
    p.cuts.front().source_block = 7;
    p.cuts.front().recognized_text = "heard";
    p.excluded = {"漏句"};
    p.recheck();
    const auto path = path_join(tmp, "edit.json");
    SliceProject loaded;
    report(events, p.save_json(path, error) && loaded.load_json(path, error) &&
        loaded.cuts.size() == 1 && loaded.cuts.front().start == p.cuts.front().start &&
        loaded.cuts.front().end == p.cuts.front().end && !loaded.cuts.front().approximate &&
        loaded.excluded == p.excluded && loaded.cuts.front().source_block == 7 &&
        loaded.cuts.front().text == "test" && loaded.cuts.front().recognized_text == "heard",
        "JSON 采样序号、原文段号、导出台词与独立转写往返");
    write_text_file(path, R"({"version":1,"cuts":[{"start":0.2,"end":1.6,"text":"legacy"}]})");
    report(events, loaded.load_json(path, error) && loaded.cuts.front().approximate &&
        loaded.cuts.front().end == 1.6, "旧 JSON 保留近似标记");
    const auto dir = path_join(tmp, "edit");
    const auto gsv = path_join(tmp, "gsv");
    const bool saved = p.export_longcat(dir, "test", error) && p.export_gsv(gsv, "test", "zh", error);
    report(events, saved && read_wav(path_join(dir, "test/1_0ms/source.wav")).mono.size() == 24577 &&
        std::abs(static_cast<double>(read_wav(path_join(gsv, "test_1.wav")).mono.size()) - 24577.0 * 4 / 3) <= 1,
        "原始 WAV 及 GSV 样本数");
    report(events, saved && loaded.import_slice_output(dir, "test", error) && !loaded.cuts[0].approximate &&
        loaded.cuts[0].start == p.cuts[0].start && loaded.cuts[0].end == p.cuts[0].end &&
        loaded.cuts[0].source_block == 7, "切片目录采样范围与原文段号往返");

    // 修改识别文本：只更新文字，不改采样区间；识别展示与导出同时采用修订后的文本。
    int edited_row = 0;
    SliceProject edited = p;
    error.clear();
    const SliceEdit text_edit{SliceAction::EditText, 0, 0, 0, "  人工修订的识别文本  ", {}};
    const bool text_edited = edited.apply(text_edit, edited_row, error);
    report(events, text_edited && edited_row == 0 && edited.cuts[0].text == "人工修订的识别文本" &&
        edited.cuts[0].recognized_text == "人工修订的识别文本" && edited.cuts[0].confirmed &&
        edited.cuts[0].start == p.cuts[0].start && edited.cuts[0].end == p.cuts[0].end &&
        edited.cuts[0].source_block == 7, "修改识别文本同步展示与导出台词且保留区间", error);
    const auto text_root = path_join(tmp, "edit_text_export");
    const auto text_longcat = path_join(text_root, "longcat");
    const auto text_gsv = path_join(text_root, "gsv");
    const auto text_voices = path_join(text_root, "voices");
    int text_packs = 0;
    error.clear();
    const bool text_exported = edited.export_longcat(text_longcat, "test", error) &&
        edited.export_gsv(text_gsv, "test", "zh", error) &&
        edited.export_voice_pack(text_voices, "test", text_packs, error);
    bool pack_text_matches = false;
    for (const auto& entry : list_directory(text_voices)) {
        if (!entry.directory) continue;
        pack_text_matches = trim_copy(read_text_file(path_join(entry.path, "source.txt"))) == "人工修订的识别文本";
        break;
    }
    report(events, text_exported && text_packs == 1 &&
        trim_copy(read_text_file(path_join(text_longcat, "test/1_0ms/source.txt"))) == "人工修订的识别文本" &&
        read_text_file(path_join(text_gsv, "slices.list")).find("|zh|人工修订的识别文本") != std::string::npos &&
        pack_text_matches, "龙猫切片、GSV 清单与音色包导出采用修改后的识别文本", error);

    // 仅调整边界时保留分析时的识别转写；在调整面板手动改台词时，识别展示也同步为修订文本。
    int boundary_row = 0;
    const auto first_sample = SliceProject::sample(p.cuts[0].start);
    const auto last_sample = SliceProject::sample(p.cuts[0].end);
    SliceEdit boundary_edit{SliceAction::Adjust, 0, first_sample, last_sample, "test", {}};
    SliceProject boundary_only = p;
    error.clear();
    const bool boundary_kept = boundary_only.apply(boundary_edit, boundary_row, error);
    report(events, boundary_kept && boundary_only.cuts[0].text == "test" &&
        boundary_only.cuts[0].recognized_text == "heard", "仅调整边界不改写识别转写", error);
    SliceProject manual_fix = p;
    boundary_edit.text = "手动修订的导出台词";
    error.clear();
    const bool fix_applied = manual_fix.apply(boundary_edit, boundary_row, error);
    report(events, fix_applied && manual_fix.cuts[0].text == "手动修订的导出台词" &&
        manual_fix.cuts[0].recognized_text == "手动修订的导出台词", "调整时手动修改台词同步识别文本", error);

    // 工作台提交只读 PCM 后不应再尝试从虚拟文件名解码。
    Options options;
    options.raw_dir = path_join(tmp, "raw");
    options.voices_dir = path_join(tmp, "generated");
    options.slice_only = true;
    options.character = "test";
    options.min_confidence = options.min_seconds = options.min_snr_db = 0;
    ensure_directory(path_join(options.raw_dir, options.character));
    options.editor = {options.character, "already-decoded.wav", path_join(tmp, "transcript.txt"), p.pcm};
    const auto role = path_join(options.raw_dir, options.character);
    write_text_file(path_join(role, "notes.txt"), "备注");
    write_text_file(path_join(role, "test.txt"), "角色台词");
    write_text_file(path_join(role, "take.txt"), "媒体台词");
    report(events, slice_analysis::find_transcript(role, "take.wav", "test", error) == path_join(role, "take.txt") &&
        slice_analysis::find_transcript(role, "unknown.wav", "test", error) == path_join(role, "test.txt") &&
        slice_analysis::find_transcript(role, "unknown.wav", "other", error).empty() && !error.empty(),
        "台词优先同名媒体、角色名，多份无匹配时不猜测");
    const std::string verbatim = "第“ABC”段测试。";
    write_text_file(options.editor.transcript, verbatim + "\n\n" + verbatim + "\n");
    const auto summary = generate(options, {});
    const bool roundtrip = loaded.import_slice_output(options.voices_dir, "test", error);
    report(events, summary.failed == 0 && !summary.cuts.empty() && roundtrip &&
        summary.cuts.size() + summary.excluded.size() == 2 &&
        std::ranges::equal(summary.cuts, loaded.cuts, [&](const SliceCut& a, const SliceCut& b) {
            return a.start == b.start && a.end == b.end && a.text == verbatim && b.text == verbatim &&
                   a.source_block > 0 && a.source_block == b.source_block;
        }), "同文不同段按原文编号交付，保留引号和大小写");
    options.min_seconds = 100;
    const auto filtered = generate(options, {});
    report(events, filtered.cuts.empty() && filtered.excluded.size() == 2 &&
        filtered.excluded[0].starts_with("原文 1") && filtered.excluded[1].starts_with("原文 2") &&
        filtered.excluded[1].ends_with(verbatim), "未收录台词依原文顺序逐条保留");
}

void check_script_recovery(const Events& events) {
    // 两秒对白，只有首尾各 100 ms 和句内 60 ms 为停顿。两端静音本身不能证明底噪低。
    constexpr int frame = 480;
    std::vector<float> audio(100 * frame, .10f);
    std::fill_n(audio.begin(), 5 * frame, .001f);
    std::fill_n(audio.end() - 5 * frame, 5 * frame, .001f);
    QualityOptions options;
    options.verify_dense_speech = true;
    report(events, !measure_quality(audio, 24000, options).ok, "只补首尾静音不能绕过信噪比检查");
    std::fill_n(audio.begin() + 46 * frame, 3 * frame, .003f);
    const auto dense = measure_quality(audio, 24000, options);
    report(events, !measure_quality(audio, 24000, {}).ok && dense.ok && dense.used_pause_noise &&
                   dense.snr_db > 30 && dense.snr_db < 31, "密集对白按首尾和句内三处停顿复测底噪");
    options.min_snr_db = 35;
    report(events, !measure_quality(audio, 24000, options).ok, "停顿复测保留配置的信噪比下限");
    options.min_snr_db = 10;
    std::fill_n(audio.begin() + 46 * frame, 3 * frame, .045f);
    report(events, !measure_quality(audio, 24000, options).ok, "句中持续噪声不得按安静停顿放行");

    EnergyTrace trace;
    trace.frames.resize(201, 0.f);
    std::fill_n(trace.frames.begin() + 50, 100, .1f);
    const std::vector<float> vad(64, .94f);
    const std::vector<SpeechIsland> islands{{0, 2}};
    const std::vector<std::string> blocks{"一二三四", "五六七八"};
    AlignV5Result aligned;
    auto& row = aligned.segments.emplace_back();
    row.start = 0;
    row.end = 48000;
    row.quality.text = 1;
    row.quality.vad = .94f;
    auto evaluate = [&] { rescore_alignment(aligned, blocks, islands, trace, &vad, {}); };
    evaluate();
    const bool unverified = row.quality.decision != Decision::Accepted;
    row.quality.ctc_available = true;
    row.quality.ctc = .75f;
    evaluate();
    const bool verified = row.quality.decision == Decision::Accepted && row.start == 0 && row.end == 48000;
    row.quality.text = .3f;
    evaluate();
    report(events, unverified && verified && row.quality.decision == Decision::Rejected,
           "慢句复测须有原文覆盖证据，保留原始边界且不放行错词");
}

void check_profile_tail(const Events& events, const std::string& tmp) {
    torch::NoGradGuard guard;
    std::optional<torch::jit::Module> encoder;
    if (const auto* path = std::getenv("VOC_TEST_LONGCAT_ENCODER"); path && *path)
        encoder.emplace(torch::jit::load(path, torch::kCPU));
    for (int size : {2047, 2048, 2049}) {
        const auto path = path_join(tmp, std::format("tail-{}.pt", size));
        std::vector<float> audio(size, 0.1f);
        audio.back() = .75f;
const auto info = voc::longcat::profile::write_profile(audio, 2048, 3, path);
        const auto module = torch::jit::load(path, torch::kCPU);
        const auto wav = module.attr("prompt_wav").toTensor();
        const auto frames = module.attr("prompt_dur").toTensor().item<std::int64_t>();
        const auto expected = (size + 2047) / 2048;
        const bool exact = frames == expected && info.padding_samples == expected * 2048 - size &&
            wav.size(2) == (expected + 3) * 2048 && wav.data_ptr<float>()[size - 1] == .75f &&
            wav.slice(2, size).count_nonzero().item<int>() == 0;
        report(events, exact, std::format("参考音 {} 采样保留末样本并补零", size));
        if (encoder) {
            const auto latent = encoder->forward({wav}).toTensor().slice(2, 0, -3);
            report(events, latent.size(2) == frames, std::format("VAE 实际编码 {} 采样", size));
        }
    }
}

// —— 快照导出原子性（审查 R08）——
// 目标：任何一项失败都不得留下半成品或截断旧快照；临时文件必须清理；清单分隔符要能定位到段。

bool has_staged_leftovers(const std::string& dir) {
    std::error_code ec;
    for (std::filesystem::recursive_directory_iterator it(voc::to_path(dir), ec), end; !ec && it != end;
         it.increment(ec)) {
        const auto name = it->path().filename().u8string();
        if (name.find(u8".tmp") != std::u8string::npos || name.find(u8".bak") != std::u8string::npos) return true;
    }
    return false;
}

bool pack_complete(const std::string& dir) {
    const auto profile = path_join(dir, "profile.pt");
    std::error_code ec;
    const auto profile_size = std::filesystem::file_size(voc::to_path(profile), ec);
    return !ec && profile_size > 0 && path_exists(path_join(dir, "source.wav")) &&
           !trim_copy(read_text_file(path_join(dir, "source.txt"))).empty() &&
           !trim_copy(read_text_file(path_join(dir, "from.txt"))).empty();
}

void check_export_atomicity(const Events& events, const std::string& tmp) {
    const std::string root = path_join(tmp, "export_atomic");
    // 自检可重复运行：先清掉上次的测试目录（仅限本用例自己的 out/tmp 子目录）。
    {
        std::error_code ignored;
        std::filesystem::remove_all(voc::to_path(root), ignored);
    }
    SliceProject p;
    p.pcm = SliceSamples::analyze(synth_speech_like(SliceProject::kEditRate));
    p.character = "test";
    p.cuts = {{1, 0.0, 1.0, "第一段台词"}, {2, 1.2, 2.2, "第二段台词"}, {3, 2.6, 3.6, "第三段台词"}};
    p.recheck();
    std::string error;

    // 1) GSV 基线：结构化计数与提交。
    const std::string gsv = path_join(root, "gsv");
    SliceExportReport baseline;
    const bool baseline_ok = p.export_gsv(gsv, "spk", "zh", error, baseline);
    report(events, baseline_ok && baseline.ok() && baseline.total == 3 && baseline.staged == 3 && baseline.failed == 0 &&
                       baseline.committed && baseline.manifest_written,
           "GSV 导出基线（结构化计数与整批提交）", error);
    const auto list_path = path_join(gsv, "slices.list");
    const auto cuts_path = path_join(gsv, "cuts.json");
    const auto wav1_path = path_join(gsv, "spk_1.wav");
    const auto list_identity = voc::file_identity(list_path);
    const auto wav1_identity = voc::file_identity(wav1_path);

    // 2) 清单/工程快照目标为目录：写入失败必须整批放弃并指出具体路径。
    std::filesystem::remove(voc::to_path(cuts_path));
    ensure_directory(cuts_path);
    error.clear();
    SliceExportReport blocked_cuts;
    const bool blocked_ok = p.export_gsv(gsv, "spk", "zh", error, blocked_cuts);
    report(events, !blocked_ok && !blocked_cuts.ok() && !blocked_cuts.committed && blocked_cuts.failed > 0 &&
                       !blocked_cuts.failures.empty() && error.find("cuts.json") != std::string::npos,
           "GSV cuts.json 不可写时整批失败并给出具体路径", error);
    report(events, voc::file_identity(list_path) == list_identity && voc::file_identity(wav1_path) == wav1_identity &&
                       !has_staged_leftovers(gsv),
           "GSV 失败时旧清单/音频不变且清理临时文件");
    std::filesystem::remove(voc::to_path(cuts_path));

    // 3) 重复导出：正常替换且不留临时文件。
    error.clear();
    SliceExportReport repeated;
    const bool repeated_ok = p.export_gsv(gsv, "spk", "zh", error, repeated);
    report(events, repeated_ok && repeated.ok() && voc::file_identity(list_path) != list_identity &&
                       !has_staged_leftovers(gsv),
           "GSV 重复导出替换清单且不留临时文件", error);

    // 4) 清单分隔符（竖线/换行）在写清单前被拒绝，并指出段号。
    SliceProject bad = p;
    bad.cuts[1].text = "第二段|台词";
    const auto list_after_repeat = voc::file_identity(list_path);
    const auto wav2_identity = voc::file_identity(path_join(gsv, "spk_2.wav"));
    error.clear();
    SliceExportReport separator;
    const bool separator_ok = bad.export_gsv(gsv, "spk", "zh", error, separator);
    report(events, !separator_ok && !separator.committed && !separator.failures.empty() &&
                       error.find("分隔符") != std::string::npos && error.find("第 2 段") != std::string::npos,
           "GSV 台词分隔符被拒绝并指出段号", error);
    report(events, voc::file_identity(list_path) == list_after_repeat &&
                       voc::file_identity(path_join(gsv, "spk_2.wav")) == wav2_identity && !has_staged_leftovers(gsv),
           "GSV 分隔符失败不改动旧产物");
    error.clear();
    SliceExportReport bad_speaker;
    report(events, !p.export_gsv(gsv, "spk|bad", "zh", error, bad_speaker) && error.find("说话人") != std::string::npos,
           "GSV 说话人分隔符被拒绝", error);
    error.clear();
    SliceExportReport bad_language;
    report(events, !p.export_gsv(gsv, "spk", "zh\nbad", error, bad_language) && error.find("语种") != std::string::npos,
           "GSV 语种分隔符被拒绝", error);

    // 5) 龙猫导出：工程快照失败同样整批放弃。
    const std::string longcat = path_join(root, "longcat");
    error.clear();
    SliceExportReport longcat_report;
    const bool longcat_ok = p.export_longcat(longcat, "test", error, longcat_report);
    report(events, longcat_ok && longcat_report.ok() && longcat_report.total == 3 && longcat_report.failed == 0 &&
                       longcat_report.manifest_written,
           "龙猫导出基线", error);
    const auto slice_text_path = path_join(longcat, "test/1_0ms/source.txt");
    const auto slice_identity = voc::file_identity(slice_text_path);
    const auto longcat_cuts = path_join(longcat, "test/cuts.json");
    std::filesystem::remove(voc::to_path(longcat_cuts));
    ensure_directory(longcat_cuts);
    error.clear();
    SliceExportReport longcat_blocked;
    const bool longcat_blocked_ok = p.export_longcat(longcat, "test", error, longcat_blocked);
    report(events, !longcat_blocked_ok && !longcat_blocked.committed && longcat_blocked.failed > 0 &&
                       error.find("cuts.json") != std::string::npos,
           "龙猫 cuts.json 不可写时整批放弃", error);
    report(events, voc::file_identity(slice_text_path) == slice_identity && !has_staged_leftovers(longcat),
           "龙猫失败时旧切片不变且清理临时文件");
    std::filesystem::remove(voc::to_path(longcat_cuts));

    // 6) 音色包部分失败：整批放弃、不留半成品；修复后重试成功且四件齐全。
    const std::string voices = path_join(root, "voices");
    const auto first_tag = classify_emotion(p.cuts[0].text);
    const std::string blocked_pack = path_join(voices, "test_" + first_tag.emotion + "_" + first_tag.scene);
    report(events, ensure_directory(voices) && write_text_file(blocked_pack, "occupied-by-file"),
           "音色包失败场景准备（占位文件）");
    error.clear();
    SliceExportReport pack_blocked;
    int written = 0;
    const bool pack_blocked_ok = p.export_voice_pack(voices, "test", written, error, pack_blocked);
    report(events, !pack_blocked_ok && !pack_blocked.committed && written == 0 && pack_blocked.failed > 0 &&
                       error.find("无法创建音色包目录") != std::string::npos,
           "音色包目标被占用时整批失败并给出原因", error);
    report(events, !has_staged_leftovers(voices) && !path_exists(blocked_pack + "_2"),
           "音色包部分失败时不留半成品");
    std::filesystem::remove(voc::to_path(blocked_pack));
    error.clear();
    written = 0;
    SliceExportReport pack_retry;
    const bool pack_retry_ok = p.export_voice_pack(voices, "test", written, error, pack_retry);
    int packs = 0;
    bool complete = true;
    for (const auto& entry : list_directory(voices)) {
        if (!entry.directory) continue;
        ++packs;
        complete = complete && pack_complete(entry.path);
    }
    report(events, pack_retry_ok && pack_retry.ok() && written == 3 && packs == 3 && complete,
           "音色包修复后重试成功且每个包四件齐全", error);

    // 7) 导出期间编辑工程：导出使用调用时快照，已导出内容不受影响。
    SliceProject snapshot = p;
    p.cuts[0].text = "导出后编辑的台词";
    const std::string edited = path_join(root, "edited");
    error.clear();
    SliceExportReport edited_report;
    const bool edited_ok = snapshot.export_longcat(edited, "test", error, edited_report);
    report(events, edited_ok && trim_copy(read_text_file(path_join(edited, "test/1_0ms/source.txt"))) == "第一段台词",
           "导出使用调用时快照，期间编辑不影响已导出内容");
    p.cuts[0].text = "第一段台词";

    // 8) 独立工程保存：原子替换；目标为目录时失败且不留临时文件。
    const std::string project_path = path_join(root, "project.json");
    error.clear();
    const bool saved = p.save_json(project_path, error);
    const auto saved_identity = voc::file_identity(project_path);
    const bool resaved = p.save_json(project_path, error);
    report(events, saved && resaved && voc::file_identity(project_path) != saved_identity &&
                       !has_staged_leftovers(root),
           "工程 JSON 原子替换保存", error);
    const std::string blocked_json = path_join(root, "blocked.json");
    ensure_directory(blocked_json);
    error.clear();
    report(events, !p.save_json(blocked_json, error) && !error.empty() && !has_staged_leftovers(root),
           "工程 JSON 目标为目录时保存失败", error);
}

} // namespace

int self_test(const Events& events, std::string_view media_probe, std::string_view whisper_model) {
    failures = 0;
    if (events.log) events.log(Level::Stage, "=== vocsp 自检 ===");

    // 1) 运行时环境
    report(events, true, "libtorch", TORCH_VERSION);
    report(events, true, "CUDA 可用", torch::cuda::is_available() ? "是" : "否（能量分析将走 CPU）");

    const std::string tmp = temp_dir();
    voc::ensure_directory(voc::path_join("out", "tmp"));
    voc::ensure_directory(tmp);
    check_editing(events, tmp);
    check_script_recovery(events);
    check_profile_tail(events, tmp);
    check_export_atomicity(events, tmp);

    // 2) WAV 往返
    {
        const std::string path = voc::path_join(tmp, "roundtrip.wav");
        const auto signal = synth_speech_like(24000);
        write_wav(path, signal, 24000);
        const auto back = read_wav(path);
        report(events, back.sample_rate == 24000 && back.mono.size() == signal.size(), "WAV 往返",
               std::format("{} Hz / {} 采样", back.sample_rate, back.mono.size()));
        constexpr unsigned char pcm8[] = {0, 128, 255, 64};
        constexpr float pcm_expected[] = {-1, 0, 0.9921875f, -0.5f};
        check_wav_format(events, voc::path_join(tmp, "pcm8.wav"), 1, 8,
            {reinterpret_cast<const char*>(pcm8), sizeof(pcm8)}, pcm_expected);
        constexpr double fp64[] = {-1, 0, 0.5, 0.25};
        constexpr float fp_expected[] = {-1, 0, 0.5f, 0.25f};
        check_wav_format(events, voc::path_join(tmp, "float64.wav"), 3, 64,
            {reinterpret_cast<const char*>(fp64), sizeof(fp64)}, fp_expected);
        check_multichannel_wav(events, tmp);
    }

    // 3) 文本处理
    {
        const auto blocks = split_blocks("第一段。\n第二行\n\n  \n第三段。\n");
        report(events, blocks.size() == 2, "空行分段", std::format("{} 段", blocks.size()));
        report(events, normalize_text("  “你好”  世界  ") == "你好 世界", "文本规范化",
               normalize_text("  “你好”  世界  "));
        report(events, count_chars("你好，世界！") == 4, "有效字数",
               std::to_string(count_chars("你好，世界！")));
    }

    // 4) 能量谷分析（CPU / CUDA 一致性 + 位置正确性）
    {
        const auto signal = synth_speech_like(24000);
        EnergyParams cpu_params;
        cpu_params.sample_rate = 24000;
        cpu_params.prefer_cuda = false;
        const auto cpu = analyze_energy(signal, cpu_params);

        report(events, has_valley_near(cpu, 1.2, 0.3) && has_valley_near(cpu, 2.4, 0.3), "能量谷定位",
               std::format("{} 个候选", cpu.valleys.size()));

        if (torch::cuda::is_available()) {
            EnergyParams gpu_params = cpu_params;
            gpu_params.prefer_cuda = true;
            std::string diagnostics;
            const auto gpu = analyze_energy(signal, gpu_params, &diagnostics);
            double max_diff = 0.0;
            if (gpu.frames.size() == cpu.frames.size())
                for (std::size_t i = 0; i < cpu.frames.size(); ++i)
                    max_diff = std::max(max_diff, std::abs(static_cast<double>(gpu.frames[i]) - cpu.frames[i]));
            report(events, gpu.on_cuda && gpu.frames.size() == cpu.frames.size() && max_diff < 1e-5,
                   "CUDA 与 CPU 结果一致",
                   std::format("{} 帧，最大偏差 {:.2e}（{}）", gpu.frames.size(), max_diff, diagnostics));
        }
    }

    // 5) profile.pt 写入 / 读取
    {
        const std::string path = voc::path_join(tmp, "profile_module.pt");
        const std::vector<float> chunk(24000, 0.1f);   // 1 秒
const auto info = voc::longcat::profile::write_profile(chunk, 2048, 3, path);
        std::string error;
const bool ok = voc::longcat::profile::verify_profile(path, info.frames, error);
        report(events, ok, "profile.pt 往返",
               ok ? std::format("{} 帧，格式 {}{}", info.frames,
info.format == voc::longcat::profile::ProfileFormat::ScriptModule ? "TorchScript 模块"
                                                                           : "张量向量（回退）",
                                info.detail.empty() ? std::string() : "：" + info.detail)
                  : error);
    }

    // 6) 兼容读取旧格式（张量元组）
    {
        const std::string path = voc::path_join(tmp, "profile_tuple.pt");
        auto wav = torch::zeros({1, 1, 2048 * 2 + 2048 * 3}, torch::kFloat32);
        auto dur = torch::tensor({2}, torch::kLong);
        torch::save(std::vector<torch::Tensor>{wav, dur}, path);
        std::string error;
report(events, voc::longcat::profile::verify_profile(path, 2, error), "张量向量格式兼容", error);
    }

    // 6.5) 文本相似度（difflib 口径）
    {
        const double same = sequence_ratio("你好世界", "你好世界");
        const double partial = sequence_ratio("你好世界", "你好朋友");
        report(events, std::abs(same - 1.0) < 1e-9 && std::abs(partial - 0.5) < 1e-9, "文本相似度",
               std::format("相同={:.2f} 部分={:.2f}", same, partial));
    }

    // 7) 真实媒体解码
    if (!media_probe.empty()) {
        try {
            const auto audio = decode_audio(std::string(media_probe), 24000);
            report(events, audio.sample_rate == 24000 && audio.seconds() > 1.0, "媒体解码",
                   std::format("{:.1f}s / {} 采样", audio.seconds(), audio.mono.size()));
        } catch (const std::exception& e) {
            report(events, false, "媒体解码", e.what());
        }
    }

    // 8) 端到端分割（合成音频 + 两段文本）
    {
        const auto signal = synth_speech_like(24000);
        EnergyParams params;
        params.sample_rate = 24000;
        const auto trace = analyze_energy(signal, params);
        const std::vector<std::string> blocks{"第一段测试。", "第二段测试。"};
        SegmentOptions options;
        options.sample_rate = 24000;
        const auto segments = segment_blocks(signal, blocks, trace, options);
        const bool ok = segments.size() == blocks.size() && segments[0].end > segments[0].start &&
                        segments[1].start == segments[0].end;
        report(events, ok, "顺序分割",
               std::format("{} 段，边界 {:.2f}s / {:.2f}s", segments.size(),
                           segments.empty() ? 0.0 : segments[0].end,
                           segments.size() > 1 ? segments[1].end : 0.0));
    }

    // 9) ASR 后端（需要模型文件）
    const auto* vad = std::getenv("VOC_TEST_SLICE_VAD");
    if (!whisper_model.empty() && !media_probe.empty() && vad && *vad) {
        try {
            SliceProject project;
            std::string error;
            if (!project.load_audio(std::string(media_probe), "test", "", error)) throw std::runtime_error(error);
            const auto cache = path_join(tmp, "asr-cache");
            const auto run = [&] {
                const auto start = std::chrono::steady_clock::now();
                auto result = slice_analysis::transcribe(*project.pcm, std::string(whisper_model), true, {},
                    [&](const auto& phase) { if (events.log) events.log(Level::Stage, phase); }, vad, cache);
                if (events.log) events.log(Level::Info, std::format("独立 ASR {} 段，耗时 {:.3f}s", result.size(),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()));
                return result;
            };
            project.cuts = run();
            const auto repeat = run();
            const bool same = std::ranges::equal(project.cuts, repeat, [](const SliceCut& a, const SliceCut& b) {
                return a.start == b.start && a.end == b.end && a.text == b.text && a.language == b.language;
            });
            project.recheck();
            const bool valid = project.validate_export(error) && project.save_json(path_join(tmp, "standalone.json"), error);
            report(events, valid && same, "整轨 ASR 复跑结果一致且区间可导出", error);
        } catch (const std::exception& e) {
            report(events, false, "整轨 ASR", e.what());
        }
    } else if (!whisper_model.empty()) {
        std::string error;
        auto asr = WhisperSession::open({.model_path = std::string(whisper_model)}, error);
        if (!asr) {
            report(events, false, "whisper 初始化", error);
        } else if (media_probe.empty()) {
            report(events, true, "whisper 初始化", asr->using_gpu() ? "GPU" : "CPU");
        } else {
            try {
                AudioBuffer audio = decode_audio(std::string(media_probe));
                resample_sinc(audio, 16000);
                const std::size_t head = std::min<std::size_t>(audio.mono.size(), 16000u * 20u);
                const std::vector<float> chunk(audio.mono.begin(), audio.mono.begin() + static_cast<std::ptrdiff_t>(head));
                AsrResult result;
                if (!asr->transcribe(chunk, "zh", result, error)) {
                    report(events, false, "whisper 转写", error);
                } else {
                    const auto preview = result.text.size() > 40 ? result.text.substr(0, 40) + "…" : result.text;
                    report(events, !result.tokens.empty(), "whisper 转写",
                           std::format("{} tokens / {:.1f}s / {}：{}", result.tokens.size(), result.seconds,
                                       asr->using_gpu() ? "GPU" : "CPU", preview));
                }
            } catch (const std::exception& e) {
                report(events, false, "whisper 转写", e.what());
            }
        }
    }

    if (events.log)
        events.log(failures == 0 ? Level::Success : Level::Error,
                   failures == 0 ? "自检全部通过" : std::format("自检失败 {} 项", failures));
    return failures;
}

} // namespace voc::vocsp
} // extern "C++"
