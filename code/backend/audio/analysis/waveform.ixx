export module voc.audio.waveform;
import std;

export namespace voc::audio {
struct Envelope {
    std::vector<float> values;
    float rms = 0.f;
};

Envelope measure_waveform(std::span<const float> samples, int buckets) {
    Envelope envelope;
    if (samples.empty() || buckets <= 0) return envelope;
    envelope.values.resize(buckets);
    const auto count = static_cast<std::size_t>(buckets);
    const auto width = samples.size() / count, extra = samples.size() % count;
    double squares = 0.;
    float peak = 0.f;
    std::size_t first = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto end = first + width + (i < extra);
        float local = 0.f;
        for (; first < end; ++first) {
            const float value = samples[first];
            local = std::max(local, std::abs(value));
            squares += static_cast<double>(value) * value;
        }
        envelope.values[i] = local;
        peak = std::max(peak, local);
    }
    if (peak > .0001f)
        for (auto& value : envelope.values) value = value / peak * .94f + .06f;
    envelope.rms = static_cast<float>(std::sqrt(squares / samples.size()));
    return envelope;
}
}
