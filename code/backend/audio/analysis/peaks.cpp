import std;
import voc.audio.buffer.audio_clip;

import voc.audio.waveform;

namespace voc {
Peaks compute_peaks(const std::vector<float>& mono, int buckets) {
    auto result = audio::measure_waveform(mono, buckets);
    return {std::move(result.values), result.rms};
}
}
