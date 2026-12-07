#include <soxr.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <vector>

namespace {

// The official Python preprocessing path resamples to 32 kHz with FFmpeg's
// swresample and then decimates 32 kHz -> 16 kHz with soxr.  voc keeps the
// same two-stage shape but uses soxr for the first stage as well: downmix the
// interleaved input to mono and resample it to 32 kHz.
bool resample_mono(const float* input, std::size_t frames, int input_rate, float* output,
                   std::size_t capacity, std::size_t& produced) {
    if (input == nullptr || output == nullptr || frames == 0 || input_rate <= 0 || capacity == 0) return false;
    const char* error = nullptr;
    std::unique_ptr<struct soxr, decltype(&soxr_delete)> state(
        soxr_create(static_cast<double>(input_rate), 32000.0, 1, &error, nullptr, nullptr, nullptr),
        soxr_delete);
    if (!state || error != nullptr) return false;

    std::size_t used = 0;
    produced = 0;
    while (used < frames) {
        const std::size_t take = std::min<std::size_t>(frames - used, 96000);
        std::size_t read = 0;
        std::size_t written = 0;
        error = soxr_process(state.get(), input + used, take, &read, output + produced,
                             capacity - produced, &written);
        if (error != nullptr || read == 0) return false;
        used += read;
        produced += written;
        if (produced > capacity) return false;
    }

    std::size_t tail = 0;
    error = soxr_process(state.get(), nullptr, 0, nullptr, output + produced,
                         capacity - produced, &tail);
    if (error != nullptr) return false;
    produced += tail;
    return produced <= capacity;
}

} // namespace

// The caller owns both buffers.  Preserve the same float32 headroom contract
// as the original FFmpeg-based path.
extern "C" __declspec(dllexport) int gsv_hubert_mono32_v1(const float* input, int frames,
        int channels, unsigned mask, int rate, float* output, int capacity) noexcept {
    (void)mask;
    if (input == nullptr || output == nullptr || frames <= 0 || channels <= 0 || rate <= 0 ||
        capacity <= 0) {
        return -1;
    }

    std::vector<float> mono(static_cast<std::size_t>(frames));
    for (int i = 0; i < frames; ++i) {
        float sum = 0.0f;
        for (int c = 0; c < channels; ++c) sum += input[static_cast<std::size_t>(i) * channels + c];
        mono[static_cast<std::size_t>(i)] = sum / static_cast<float>(channels);
    }

    std::size_t produced = 0;
    if (!resample_mono(mono.data(), mono.size(), rate, output, static_cast<std::size_t>(capacity),
                       produced)) {
        return -1;
    }
    return static_cast<int>(produced);
}

extern "C" __declspec(dllexport) bool gsv_hubert_decimate_v1(const float* source, size_t frames,
                                                             float* output, size_t capacity) noexcept {
    const char* error = nullptr;
    // soxr_create defaults to interleaved float32 and HQ.
    std::unique_ptr<struct soxr, decltype(&soxr_delete)> resampler(
        soxr_create(32000, 16000, 1, &error, nullptr, nullptr, nullptr), soxr_delete);
    if (!resampler || error) return false;
    size_t produced = 0, used = 0;
    while (used < frames) {
        size_t read = 0, written = 0;
        error = soxr_process(resampler.get(), source + used, std::min<size_t>(96000, frames - used),
                             &read, output + produced, capacity - produced, &written);
        if (error || !read) return false;
        used += read;
        produced += written;
    }
    size_t tail = 0;
    error = soxr_process(resampler.get(), nullptr, 0, nullptr, output + produced, capacity - produced, &tail);
    return !error && produced + tail == (frames + 1) / 2;
}
