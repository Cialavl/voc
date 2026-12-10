#include "lib/workflows/workshop/annotation/evaluate.h"

#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"

#include "lib/audio/codec/audio_source.h"
#include "lib/foundation/text/similarity.h"
#include "lib/foundation/text/text_blocks.h"
#include "lib/audio/codec/wav_io.h"

#include <algorithm>
#include <format>
#include <numeric>
#include <string>
#include <vector>

import voc.inference.whisper;

namespace voc::vocsp {
namespace {

double percentile(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) return 0.0;
    const double pos = q * static_cast<double>(sorted.size() - 1);
    const auto lo = static_cast<std::size_t>(pos);
    const auto hi = std::min(lo + 1, sorted.size() - 1);
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

} // namespace

std::expected<EvalSummary, std::string> evaluate_voices(const std::string& voices_dir, const std::string& whisper_model,
    const Events& events, std::vector<EvalItem>* items, int limit) {
    std::string load_error;
    auto asr = WhisperSession::open({.model_path = whisper_model}, load_error);
    if (!asr) return std::unexpected(std::move(load_error));

    EvalSummary summary;
    if (!voc::is_directory(voices_dir)) {
        if (events.log) events.log(Level::Error, "音色库目录不存在：" + voices_dir);
        return summary;
    }

    std::vector<std::string> dirs;
    for (const auto& entry : voc::list_directory(voices_dir)) {
        if (!entry.directory) continue;
        if (!voc::path_exists(voc::path_join(entry.path, "source.wav"))) continue;
        dirs.push_back(entry.path);
    }
    std::sort(dirs.begin(), dirs.end());
    if (limit > 0 && static_cast<int>(dirs.size()) > limit) dirs.resize(static_cast<std::size_t>(limit));

    std::vector<double> ratios;
    ratios.reserve(dirs.size());
    double total_seconds = 0.0;

    for (const auto& dir : dirs) {
        const std::string name = voc::path_filename(dir);
        const std::string wav_path = voc::path_join(dir, "source.wav");
        const std::string text_path = voc::path_join(dir, "source.txt");

        EvalItem item;
        item.name = name;
        item.expected = voc::trim_copy(voc::read_text_file(text_path));

        try {
            AudioBuffer audio = read_wav(wav_path);
            item.seconds = audio.seconds();
            total_seconds += audio.seconds();
            resample_sinc(audio, 16000);

            AsrResult result;
            std::string error;
            if (!asr->transcribe(audio.mono, "zh", result, error)) {
                ++summary.failed;
                if (events.log) events.log(Level::Warning, name + "：转写失败 " + error);
                continue;
            }
            item.actual = voc::trim_copy(result.text);
            item.ratio = sequence_ratio(clean_for_match(item.expected), clean_for_match(item.actual));
            ratios.push_back(item.ratio);
            if (item.ratio < 0.6) ++summary.low;
        } catch (const std::exception& e) {
            ++summary.failed;
            if (events.log) events.log(Level::Warning, name + "：" + e.what());
            continue;
        }
        if (items) items->push_back(item);
    }

    summary.count = static_cast<int>(ratios.size());
    if (!ratios.empty()) {
        summary.mean = std::accumulate(ratios.begin(), ratios.end(), 0.0) / static_cast<double>(ratios.size());
        auto sorted = ratios;
        std::sort(sorted.begin(), sorted.end());
        summary.median = percentile(sorted, 0.5);
        summary.p25 = percentile(sorted, 0.25);
        summary.mean_seconds = total_seconds / static_cast<double>(dirs.size());
    }
    return summary;
}

} // namespace voc::vocsp
