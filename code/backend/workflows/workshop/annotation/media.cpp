module voc.workflows.workshop.annotation;
import std;
import voc.audio.codec;
import voc.foundation.paths;
import voc.foundation.text;
import voc.foundation.text_blocks;
import voc.inference.service.wav2vec2.ctc_align;

extern "C++" {
namespace voc::vocsp {
AnnotationSource find_annotation_source(AnnotationSource source, const std::string& raw,
                                        const std::string& character) {
    if (source.media.empty()) {
        constexpr std::string_view extensions[] = {".mp4", ".wav", ".mkv", ".m4a", ".mp3", ".flac", ".aac", ".wma"};
        for (const auto& entry : list_directory(path_join(raw, character))) {
            if (entry.directory || !std::ranges::contains(extensions, path_extension(entry.name))) continue;
            if (source.media.empty() || file_size(entry.path) > file_size(source.media)) source.media = entry.path;
        }
    }
    if (source.script.empty() && !source.media.empty()) {
        for (const auto& entry : list_directory(path_parent(source.media))) {
            if (!entry.directory && path_extension(entry.name) == ".txt") {
                source.script = entry.path;
                break;
            }
        }
    }
    return source;
}

std::expected<CutRefinement, std::string> refine_cuts(const AnnotationSource& source,
    const std::string& diagnostics, const CutRefineOptions& options) {
    std::vector<DiagnosticsRow> rows;
    std::string error;
    if (!read_diagnostics(diagnostics, rows, error)) return std::unexpected(std::move(error));
    const auto blocks = split_blocks(read_text_file(source.script));
    auto audio = decode_audio(source.media, 24000);
    if (audio.empty()) return std::unexpected("解码失败：" + source.media);
    const auto seconds = audio.seconds();
    resample_sinc(audio, 16000);

    const CtcAlignOptions align_options{options.model_path, options.vocab_path, options.window,
                                       options.snap_radius, options.tail_chars, options.head_chars};
    const auto aligner = CtcAligner::load(align_options, error);
    if (!aligner) return std::unexpected(std::move(error));

    CutRefinement result{aligner->describe(), rows.size(), blocks.size(), seconds};
    result.diagnostics_tsv = "idx\tstart_s\tend_s\talign\ttext\tdur\tbnd\tvad\tdecision\tflags\n";
    double previous = rows.empty() ? 0.0 : rows.front().start;
    std::vector<double> deltas;
    int fallbacks = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        CtcBoundary boundary;
        if (i + 1 < rows.size() && row.idx >= 0 && static_cast<std::size_t>(row.idx) + 1 < blocks.size() &&
            rows[i + 1].idx == row.idx + 1) {
            boundary = aligner->refine_boundary(blocks[row.idx], blocks[row.idx + 1], audio.mono, row.end);
        }
        double cut = boundary.ok ? boundary.snapped : row.end;
        if (i > 0 && cut <= previous + 0.05) cut = previous + 0.05;
        if (boundary.ok) {
            result.refined.push_back({row.idx, row.end, boundary.raw, cut, boundary.snapped_edge, boundary.fallback});
            deltas.push_back(std::abs((cut - row.end) * 1000.0));
            fallbacks += boundary.fallback;
        }
        result.diagnostics_tsv += std::format("{}\t{:.2f}\t{:.2f}\t0.00\t0.00\t0.00\t0.00\t0.00\t{}\t{}\n",
            row.idx, previous, cut, row.decision, boundary.ok ? "ctc" : "v5");
        previous = cut;
    }
    if (!deltas.empty()) {
        std::ranges::sort(deltas);
        const double sum = std::accumulate(deltas.begin(), deltas.end(), 0.0);
        result.stats = CutRefinementStats{fallbacks, deltas[deltas.size() / 2],
                                         sum / static_cast<double>(deltas.size()), deltas.back()};
    }
    return result;
}

std::expected<GoldAudio, std::string> export_gold_audio(const std::string& media,
    const std::vector<DiagnosticsRow>& rows, std::span<const int> picked,
    const std::string& work_wav, const std::string& probes_dir) {
    constexpr int rate = 24000;
    const auto audio = decode_audio(media, rate);
    if (audio.empty()) return std::unexpected("解码失败：" + media);
    ensure_directory(path_parent(work_wav));
    write_wav(work_wav, audio.mono, rate);
    ensure_directory(probes_dir);

    std::map<int, double> cuts;
    for (const auto& row : rows) cuts[row.idx] = row.end;
    const auto seconds = audio.seconds();
    const auto total = static_cast<std::ptrdiff_t>(audio.mono.size());
    int probe_count = 0;
    for (int idx : picked) {
        const auto cut = cuts.find(idx);
        if (cut == cuts.end()) continue;
        const auto first = std::clamp<std::ptrdiff_t>(
            std::llround(std::max(0.0, cut->second - kGoldProbeCenter) * rate), 0, total);
        const auto last = std::clamp<std::ptrdiff_t>(
            std::llround(std::min(seconds, cut->second + kGoldProbeCenter) * rate), 0, total);
        if (last - first < rate / 10) continue;
        const std::vector<float> slice(audio.mono.begin() + first, audio.mono.begin() + last);
        write_wav(path_join(probes_dir, std::format("probe_{:03d}.wav", idx)), slice, rate);
        ++probe_count;
    }
    return GoldAudio{seconds, probe_count};
}
}
}
