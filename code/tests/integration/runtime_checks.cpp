#include "lib/tasks/tasks.h"
#include "lib/audio/buffer/audio_clip.h"
#include "lib/audio/resample/soxr_resampler.h"
#include "lib/foundation/text/text.h"
#include "lib/inference/models/whisper/common/types.h"
#include "lib/inference/service/whisper/asr_cache.h"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace std::chrono_literals;
template<class Test>
void require(Test condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

auto completion(voc::tasks::Latest<int>& task) {
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    do {
        if (auto result = task.poll()) return *result;
        std::this_thread::sleep_for(1ms);
    } while (std::chrono::steady_clock::now() < deadline);
    throw std::runtime_error("task timed out");
}

void check_audio_resampling() {
    const std::vector<float> input(4800 * 2, 1.5f);
    std::vector<float> mono(3200), low_rate(1600);
    const auto mono_frames = voc::audio::resample_to_mono_soxr(input, 2, 48000, 32000, mono);
    require(mono_frames == mono.size(), "incorrect 32 kHz frame count");
    const auto frames = voc::audio::resample_mono_soxr(mono, 32000, 16000, low_rate);
    require(frames == low_rate.size(), "incorrect 16 kHz frame count");
    require(std::abs(low_rate[800] - 1.5f) < 0.01f, "resampler clipped float headroom");
    auto short_buffer = std::span(low_rate).first(low_rate.size() - 1);
    require(!voc::audio::resample_mono_soxr(mono, 32000, 16000, short_buffer),
            "resampler accepted truncated output");
}

void check_whisper_cache_keys() {
    namespace fs = std::filesystem;
    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    struct Fixture {
        fs::path root;
        ~Fixture() {
            std::error_code ignored;
            for (const auto& name : {"one", "two"}) {
                fs::remove(root / name / "model.bin", ignored);
                fs::remove(root / name, ignored);
            }
            fs::remove(root, ignored);
        }
    } fixture{fs::temp_directory_path() / ("voc-whisper-cache-" + std::to_string(tick))};
    const auto first = fixture.root / "one" / "model.bin";
    const auto second = fixture.root / "two" / "model.bin";
    for (const auto& path : {first, second}) {
        fs::create_directories(path.parent_path());
        std::ofstream(path) << "model";
    }
    const std::vector<float> audio = {0.0F, 0.5F, -0.5F};
    voc::whisper::WhisperDecodeOptions decode;
    const auto key = [&](const fs::path& model, std::string_view backend = "CPU") {
        return voc::vocsp::asr_cache_key(audio, voc::wide_to_utf8(model.wstring()), "zh", backend, decode);
    };
    const auto before = key(first);
    require(!before.empty(), "valid Whisper model did not produce a cache key");
    require(before == key(first.parent_path() / "." / first.filename()), "canonical model alias missed the cache");
    require(before != key(second), "Whisper cache mixed models with equal filenames");
    require(before != key(first, "CUDA"), "Whisper cache mixed CPU and CUDA");
    decode.beam_size = 4;
    require(before != key(first), "Whisper cache mixed decode options");
    decode.beam_size = 1;
    fs::last_write_time(first, fs::last_write_time(first) + 2s);
    require(before != key(first), "Whisper cache reused a replaced model");
    require(key(fixture.root / "missing.bin").empty(), "missing model produced a cache key");
}

int main() {
    voc::tasks::Latest<int> slow, independent;
    std::promise<void> entered, release;
    auto gate = release.get_future().share();
    slow.submit([&entered, gate](std::stop_token) {
        entered.set_value();
        gate.wait_for(5s);
        return 1;
    });
    require(entered.get_future().wait_for(5s) == std::future_status::ready, "worker did not start");
    independent.submit([](std::stop_token) { return 42; });
    require(completion(independent).first == 42, "independent page blocked");
    slow.submit([](std::stop_token) { return 2; });
    slow.submit([](std::stop_token) { return 3; });
    release.set_value();
    require(completion(slow).first == 3, "stale result published");
    slow.submit([](std::stop_token) -> int { throw std::runtime_error("test failure"); });
    require(bool(completion(slow).second), "worker exception lost");

    voc::tasks::Lane cancellable;
    std::promise<bool> cancelled;
    auto result = cancelled.get_future();
    cancellable.submit([&cancelled](std::stop_token stop) {
        const auto until = std::chrono::steady_clock::now() + 5s;
        while (!stop.stop_requested() && std::chrono::steady_clock::now() < until)
            std::this_thread::sleep_for(1ms);
        cancelled.set_value(stop.stop_requested());
    });
    cancellable.cancel();
    require(result.wait_for(6s) == std::future_status::ready && result.get(), "cancellation lost");
    const auto peaks = voc::compute_peaks({0, 0, 0, 0, 1}, 2);
    require(peaks.values.size() == 2 && peaks.values.back() == 1.f, "waveform lost its last sample");
    require(std::abs(peaks.threshold - std::sqrt(.2f)) < .0001f, "incorrect RMS");
    require(voc::compute_peaks({}, 5).values.empty(), "empty audio");
    if (voc::audio::soxr_resampling_available()) {
        check_audio_resampling();
        std::cout << "Static soxr downmix and resampling checks passed.\n";
    }
    check_whisper_cache_keys();
    std::cout << "Whisper model, backend and decode cache identity checks passed.\n";
    std::cout << "Independent pages, latest result, failure, cancellation and waveform checks passed.\n";
}
