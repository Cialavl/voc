#include "lib/training/synthesis/gsv/common/train/slice_audio.hpp"
#include "gsv/data_tools.h"

#include "core/audio_decode.hpp"
#include "core/log.hpp"
#include "core/utf8.hpp"
#include "core/wav.hpp"
#include "pipeline/decoder_mix.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <exception>
#include <mutex>
#include <optional>
#include <print>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace gsv::train {
namespace {

namespace fs = std::filesystem;
constexpr int kSampleRate = 32000;

struct Range {
    std::int64_t begin;
    std::int64_t end;
};

template <typename T>
T parse_number(std::string_view text, std::string_view flag) {
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || !std::isfinite(value)) {
        throw std::invalid_argument(std::format("{} 数值无效: {}", flag, text));
    }
    return value;
}

// Python round() for nonnegative integers expressed as a ratio.
std::int64_t round_frames(int ms, int hop_ms) {
    const auto whole = ms / hop_ms;
    const auto twice_remainder = 2LL * (ms % hop_ms);
    return whole + (twice_remainder > hop_ms || (twice_remainder == hop_ms && whole % 2 != 0));
}

std::vector<Range> find_slices(std::span<const float> samples, const SliceOptions& options,
                               const std::stop_token& stop) {
    const auto hop = std::int64_t{kSampleRate / 1000} * options.hop_ms;
    const auto window = std::min(std::int64_t{kSampleRate / 1000} * options.min_interval_ms, 4 * hop);
    const auto min_length = round_frames(options.min_length_ms, options.hop_ms);
    const auto min_interval = round_frames(options.min_interval_ms, options.hop_ms);
    const auto keep = round_frames(options.max_silence_ms, options.hop_ms);
    const auto sample_count = static_cast<std::int64_t>(samples.size());
    const auto frames = sample_count / hop + 1;
    const auto threshold = std::pow(10.0, options.threshold_db / 20.0);
    // Slicer2 returns the waveform without offsets at this boundary. The upstream
    // batch writer counts that file as failed and moves on to the next input.
    if (sample_count <= min_length) throw std::runtime_error("音频过短，切片缺少起止位置");

    std::vector<float> rms;
    rms.reserve(static_cast<std::size_t>(frames));
    for (std::int64_t frame = 0; frame < frames; ++frame) {
        if ((frame & 0xff) == 0 && stop.stop_requested()) return {};
        const auto begin = frame * hop - window / 2;
        const auto end = std::min(sample_count, begin + window);
        double power = 0;
        for (auto i = std::max<std::int64_t>(0, begin); i < end; ++i) {
            const float sample = samples[static_cast<std::size_t>(i)];
            power += sample * sample;
        }
        rms.push_back(std::sqrt(static_cast<float>(power / static_cast<double>(window))));
    }
    const auto argmin = [&](std::int64_t begin, std::int64_t end) {
        return std::min_element(rms.begin() + begin, rms.begin() + std::min(frames, end + 1)) - rms.begin();
    };

    std::vector<Range> silence;
    std::optional<std::int64_t> silence_start;
    std::int64_t clip_start = 0;
    for (std::int64_t i = 0; i < frames; ++i) {
        if ((i & 0xff) == 0 && stop.stop_requested()) return {};
        if (rms[static_cast<std::size_t>(i)] < threshold) {
            if (!silence_start) silence_start = i;
            continue;
        }
        if (!silence_start) continue;
        const auto start = *silence_start;
        silence_start.reset();
        const auto duration = i - start;
        const bool leading = start == 0 && duration > keep;
        const bool middle = duration >= min_interval && i - clip_start >= min_length;
        if (!leading && !middle) continue;

        if (duration <= keep) {
            const auto cut = argmin(start, i);
            silence.push_back({start == 0 ? 0 : cut, cut});
        } else {
            auto left = argmin(start, start + keep);
            auto right = argmin(i - keep, i);
            if (start != 0 && duration <= 2 * keep) {
                const auto center = argmin(i - keep, start + keep);
                left = std::min(left, center);
                right = std::max(right, center);
            }
            silence.push_back({start == 0 ? 0 : left, right});
        }
        clip_start = silence.back().end;
    }
    if (silence_start && frames - *silence_start >= min_interval) {
        silence.push_back({argmin(*silence_start, *silence_start + keep), frames + 1});
    }

    std::vector<Range> slices;
    const auto add_slice = [&](std::int64_t begin, std::int64_t end) {
        if (begin < end && begin * hop < sample_count) slices.push_back({begin * hop, end * hop});
    };
    clip_start = 0;
    for (const auto& tag : silence) {
        add_slice(clip_start, tag.begin);
        clip_start = tag.end;
    }
    // Retain the nominal hop boundary in the filename even when sample data ends earlier.
    add_slice(clip_start, frames);
    return slices;
}

std::vector<float> read_slice_input(const fs::path& path) {
    const auto resampled = pipeline::load_decoder_mono(path,kSampleRate);
    if (!resampled.numel()) return {};
    const auto* data = resampled.data_ptr<float>();
    return {data, data + resampled.numel()};
}

bool slice_file(const fs::path& path, const SliceOptions& options,
                const std::vector<fs::path>& inputs, const std::stop_token& stop,
                std::size_t& written) {
    if (stop.stop_requested()) return false;
    auto samples = read_slice_input(path);
    if (stop.stop_requested()) return false;
    if (std::ranges::any_of(samples, [](float sample) { return !std::isfinite(sample); })) {
        throw std::runtime_error("音频包含非有限采样值");
    }
    const auto slices = find_slices(samples, options, stop);
    if (stop.stop_requested()) return false;
    const auto name = utf8::to_utf8(path.filename());
    const auto normalized_gain = static_cast<float>(options.peak * options.alpha);
    const auto original_gain = static_cast<float>(1.0 - options.alpha);
    for (const auto [begin, end] : slices) {
        if (stop.stop_requested()) return false;
        const auto last = std::min(end, static_cast<std::int64_t>(samples.size()));
        const auto chunk = std::span(samples).subspan(static_cast<std::size_t>(begin),
                                                      static_cast<std::size_t>(last - begin));
        const auto target = options.output / utf8::to_path(std::format("{}_{:010}_{:010}.wav", name, begin, end));
        if (fs::exists(target) && std::ranges::any_of(inputs, [&](const fs::path& source) {
                return fs::equivalent(target, source);
            })) {
            throw std::runtime_error("输出与输入文件冲突: " + utf8::to_utf8(target));
        }
        float max_sample = 0;
        for (const float sample : chunk) max_sample = std::max(max_sample, std::abs(sample));
        for (float& sample : chunk) {
            if (max_sample > 1.0f) sample /= max_sample;
            if (max_sample > 0.0f) {
                sample = (sample / max_sample) * normalized_gain + original_gain * sample;
            }
            // The shared writer scales by 32768. Apply the source's float32 32767 scale first.
            sample = (sample * 32767.0f) / 32768.0f;
        }
        if (stop.stop_requested()) return false;
        core::write_wav_pcm16(target, chunk, chunk.size(), {kSampleRate, 1});
        ++written;
    }
    return true;
}

}  // namespace

SliceResult run_slice_audio(const SliceOptions& options, std::stop_token stop,
                            const SliceProgressFn& progress) {
    if (options.input.empty() || options.output.empty()) {
        throw std::invalid_argument("--slice-audio 需要 --input 和 --out");
    }
    if (options.hop_ms <= 0 || options.min_length_ms < options.min_interval_ms ||
        options.min_interval_ms < options.hop_ms || options.max_silence_ms < options.hop_ms) {
        throw std::invalid_argument("需要 min-length >= min-interval >= hop-size > 0，且 max-sil-kept >= hop-size");
    }
    if (!std::isfinite(options.peak) || !std::isfinite(options.alpha) ||
        options.peak < 0 || options.peak > 1 || options.alpha < 0 || options.alpha > 1 ||
        options.part < 0 || options.parts <= options.part) {
        throw std::invalid_argument("需要 max 和 alpha 在 [0, 1] 内，且 0 <= part < parts");
    }
    if (stop.stop_requested()) return {.cancelled = true};
    std::vector<fs::path> inputs;
    if (fs::is_regular_file(options.input)) {
        inputs.push_back(options.input);
    } else if (fs::is_directory(options.input)) {
        for (const auto& file : fs::directory_iterator(options.input)) {
            if (stop.stop_requested()) return {.cancelled = true};
            if (file.is_regular_file()) inputs.push_back(file.path());
        }
        std::ranges::sort(inputs, {}, [](const fs::path& path) { return utf8::to_utf8(path.filename()); });
    } else {
        throw std::invalid_argument("输入路径必须是音频文件或目录");
    }
    if (stop.stop_requested()) return {.cancelled = true};
    fs::create_directories(options.output);

    // --part/--parts 语义不变：本进程只处理 files[part], files[part+parts], ...
    std::vector<fs::path> assigned;
    for (auto index = static_cast<std::size_t>(options.part); index < inputs.size();
         index += static_cast<std::size_t>(options.parts)) {
        assigned.push_back(inputs[index]);
    }
    if (progress) progress({0, assigned.size()});
    SliceResult result;
    std::mutex report_mutex;
    std::exception_ptr callback_error;
    std::atomic<bool> callback_failed{false};
    std::atomic<std::size_t> next{0};
    const auto worker = [&] {
        while (!stop.stop_requested() && !callback_failed.load(std::memory_order_relaxed)) {
            const std::size_t index = next.fetch_add(1, std::memory_order_relaxed);
            if (index >= assigned.size()) return;
            SliceProgress item{.total = assigned.size(), .file = assigned[index]};
            bool completed = false;
            try {
                completed = slice_file(assigned[index], options, inputs, stop, item.slices);
            } catch (const std::exception& error) {
                item.error = error.what();
            }
            std::scoped_lock lock(report_mutex);
            result.slices += item.slices;
            if (!completed && item.error.empty()) return;
            if (item.error.empty()) ++result.files;
            else ++result.failed;
            item.finished = result.files + result.failed;
            if (progress && !callback_error) {
                try {
                    progress(item);
                } catch (...) {
                    callback_error = std::current_exception();
                    callback_failed.store(true, std::memory_order_relaxed);
                }
            }
        }
    };
    const auto workers = std::min(assigned.size(), static_cast<std::size_t>(std::clamp(options.n_process, 1, 32)));
    std::vector<std::jthread> threads;
    for (std::size_t i = 1; i < workers; ++i) threads.emplace_back(worker);
    worker();
    for (auto& thread : threads) thread.join();

    if (callback_error) std::rethrow_exception(callback_error);
    result.cancelled = stop.stop_requested();
    return result;
}

void print_slice_audio_usage() {
    std::println("  gsv_infer --slice-audio --input <文件或目录> --out <目录>");
    std::println("      [--threshold -34] [--min-length 4000] [--min-interval 300] [--hop-size 10]");
    std::println("      [--max-sil-kept 500] [--max 0.9] [--alpha 0.25] [--part 0] [--parts 1]");
    std::println("      [--n-process 4]  内置并行线程数（官方 webui 切片默认 4 进程；产物与串行逐字节一致）");
    std::println("      按 GPT-SoVITS Slicer2 切片。时长参数单位为毫秒，输出为 32 kHz PCM16 WAV。");
}

int run_slice_audio_cli(std::span<char*> args) {
    SliceOptions options;
    try {
        for (std::size_t i = 0; i < args.size(); ++i) {
            const std::string_view flag = args[i];
            if (flag == "--help" || flag == "-h") {
                print_slice_audio_usage();
                return 0;
            }
            if (++i == args.size()) throw std::invalid_argument(std::format("{} 需要一个值", flag));
            const std::string_view value = args[i];
            if (flag == "--input") options.input = utf8::to_path(value);
            else if (flag == "--out") options.output = utf8::to_path(value);
            else if (flag == "--threshold") options.threshold_db = parse_number<int>(value, flag);
            else if (flag == "--min-length") options.min_length_ms = parse_number<int>(value, flag);
            else if (flag == "--min-interval") options.min_interval_ms = parse_number<int>(value, flag);
            else if (flag == "--hop-size") options.hop_ms = parse_number<int>(value, flag);
            else if (flag == "--max-sil-kept") options.max_silence_ms = parse_number<int>(value, flag);
            else if (flag == "--max") options.peak = parse_number<double>(value, flag);
            else if (flag == "--alpha") options.alpha = parse_number<double>(value, flag);
            else if (flag == "--part") options.part = parse_number<int>(value, flag);
            else if (flag == "--parts") options.parts = parse_number<int>(value, flag);
            else if (flag == "--n-process") options.n_process = parse_number<int>(value, flag);
            else throw std::invalid_argument(std::format("未知切片参数: {}", flag));
        }
        const auto result = run_slice_audio(options, {}, [&](const SliceProgress& update) {
            if (update.file.empty()) {
                log::info("切片并行：{} 个文件，最多 {} 线程", update.total, std::clamp(options.n_process, 1, 32));
            } else if (update.error.empty()) {
                log::info("{}: {} 段", utf8::to_utf8(update.file.filename()), update.slices);
            } else {
                log::error("{}: {}", utf8::to_utf8(update.file), update.error);
            }
        });
        log::info("切片完成: {} 个文件 / {} 段 / {} 个失败", result.files, result.slices, result.failed);
        return result.failed == 0 ? 0 : 1;
    } catch (const std::invalid_argument& error) {
        log::error("{}", error.what());
        return 2;
    } catch (const std::exception& error) {
        log::error("切片失败: {}", error.what());
        return 1;
    }
}

}  // namespace gsv::train
