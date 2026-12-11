module;
#include <cstdio>

module voc.cli;
import std;
import voc.workflows.workshop.annotation;
import voc.foundation.paths;
import voc.foundation.text;
import voc.foundation.text_blocks;

int ctc_refine_command(const std::vector<std::string>& args) {
    voc::vocsp::CutRefineOptions options;
    std::string diagnostics;
    std::string raw;
    std::string character;
    std::string media;
    std::string script;
    std::string out_path;
    for (std::size_t i = 1; i < args.size(); ++i) {
        std::string value;
        if (args[i] == "--model" && next_value(args, i, value)) options.model_path = value;
        else if (args[i] == "--vocab" && next_value(args, i, value)) options.vocab_path = value;
        else if (args[i] == "--diagnostics" && next_value(args, i, value)) diagnostics = value;
        else if (args[i] == "--raw" && next_value(args, i, value)) raw = value;
        else if (args[i] == "--character" && next_value(args, i, value)) character = value;
        else if (args[i] == "--media" && next_value(args, i, value)) media = value;
        else if (args[i] == "--script" && next_value(args, i, value)) script = value;
        else if (args[i] == "--out" && next_value(args, i, value)) out_path = value;
        else if (args[i] == "--snap" && next_value(args, i, value)) options.snap_radius = std::atof(value.c_str());
        else if (args[i] == "--window" && next_value(args, i, value)) options.window = std::atof(value.c_str());
        else if (args[i] == "--tail-chars" && next_value(args, i, value)) options.tail_chars = std::atoi(value.c_str());
        else if (args[i] == "--head-chars" && next_value(args, i, value)) options.head_chars = std::atoi(value.c_str());
        else {
            std::println(stderr, "未知参数：{}", args[i]);
            return 1;
        }
    }
    if (options.model_path.empty() || options.vocab_path.empty() || diagnostics.empty()) {
        std::println(stderr, "用法：voc ctc-refine --model <pt> --vocab <json> --diagnostics <tsv> --media <媒体>");
        return 1;
    }

    if (media.empty() && (raw.empty() || character.empty())) {
        std::println(stderr, "需要 --media <媒体文件>，或 --raw + --character");
        return 1;
    }
    const auto source = voc::vocsp::find_annotation_source({std::move(media), std::move(script)}, raw, character);
    if (source.media.empty() || source.script.empty()) {
        std::println(stderr, "找不到媒体或台词文件");
        return 1;
    }
    const auto result = voc::vocsp::refine_cuts(source, diagnostics, options);
    if (!result) {
        std::println(stderr, "{}", result.error());
        return 1;
    }
    std::println("{}", result->model_description);
    std::println("诊断 {} 行 / 台词 {} 块 / 音频 {:.1f}s", result->row_count, result->block_count, result->audio_seconds);
    std::println("");
    std::println("  idx   v5切点   CTC原值   吸附后     Δ(ms)  标记");
    for (const auto& cut : result->refined) {
        const double delta = (cut.snapped - cut.original) * 1000.0;
        const char* mark = cut.fallback ? "回退(切点非静音)" : (cut.snapped_edge ? "吸附>120ms" : "");
        std::println("  {:>3}  {:7.2f}  {:8.2f}  {:8.2f}  {:+7.0f}  {}", cut.idx, cut.original, cut.raw,
                     cut.snapped, delta, mark);
    }
    if (const auto& stats = result->stats) {
        std::println("");
        std::println("精修 {} / {} 刀（其中 {} 刀切点非静音已回退）；|Δ| median {:.0f}ms  mean {:.0f}ms  max {:.0f}ms",
                     result->refined.size(), result->row_count, stats->fallback_count, stats->median_ms,
                     stats->mean_ms, stats->max_ms);
    }
    if (!out_path.empty()) {
        if (!voc::write_text_file(out_path, result->diagnostics_tsv)) {
            std::println(stderr, "写入失败：{}", out_path);
            return 1;
        }
        std::println("已写出精修后的诊断：{}", out_path);
    }
    return 0;
}

int gold_command(const std::vector<std::string>& args) {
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

    if (media.empty() && (raw.empty() || character.empty())) {
        std::println(stderr, "需要 --media <媒体文件>，或 --raw <素材目录> + --character <角色>");
        return 1;
    }
    const auto source = voc::vocsp::find_annotation_source({std::move(media), std::move(script)}, raw, character);
    std::vector<voc::vocsp::DiagnosticsRow> rows;
    std::string error;
    if (!voc::vocsp::read_diagnostics(diagnostics, rows, error)) {
        std::println(stderr, "{}", error);
        return 1;
    }
    std::vector<std::string> blocks;
    if (!source.script.empty()) blocks = voc::vocsp::split_blocks(voc::read_text_file(source.script));

    const auto picked = voc::vocsp::pick_cuts(rows, sample_count, seed, include_failures);
    if (out_sheet.empty()) out_sheet = voc::path_join(voc::path_parent(diagnostics), "gold.tsv");
    voc::ensure_directory(voc::path_parent(out_sheet));
    if (!voc::write_text_file(out_sheet, voc::vocsp::build_cut_sheet(rows, blocks, picked))) {
        std::println(stderr, "标注表写入失败：{}", out_sheet);
        return 1;
    }

    std::println("媒体：{}", source.media.empty() ? "(未找到)" : source.media);
    std::println("台词：{}（{} 段）", source.script.empty() ? "(未找到)" : source.script, blocks.size());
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
    if (source.media.empty()) {
        std::println(stderr, "没有可解码的媒体文件，探针未生成");
        return 0;
    }

    if (probes_dir.empty()) probes_dir = voc::path_join(voc::path_parent(out_sheet), "probes");
    if (work_wav.empty()) work_wav = voc::path_join(voc::path_parent(out_sheet), "work_24k.wav");
    const auto audio = voc::vocsp::export_gold_audio(source.media, rows, picked, work_wav, probes_dir);
    if (!audio) {
        std::println(stderr, "{}", audio.error());
        return 1;
    }
    std::println("");
    std::println("整轨：{}（{:.1f}s，24k 单声道，与管线同一套解码）", work_wav, audio->seconds);
    std::println("探针：{} 个 → {}（每个 3.2s，切点在正中间 1.600s）", audio->probes, probes_dir);
    std::println("");
    std::println("下一步：只标 pick=1 的行 —— 在探针里听到的位置（0–3.2s，切点在 1.600s）");
    std::println("        直接填进 gold_cut_s 即可，工具会自动换算成整轨时间；填绝对时间也认。");
    std::println("  然后：voc score --gold \"{}\"", out_sheet);
    return 0;
}

int review_command(const std::vector<std::string>& args) {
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

int score_command(const std::vector<std::string>& args) {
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
