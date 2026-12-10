#include "lib/workflows/workshop/voice_export/vocsp.h"

#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"

#include "lib/workflows/workshop/slicing/align.h"
#include "lib/workflows/workshop/slicing/align_v5.h"
#include "lib/inference/service/whisper/asr_cache.h"
#include "lib/inference/service/wav2vec2/ctc_align.h"
#include "lib/audio/codec/audio_source.h"
#include "lib/workflows/workshop/voice_export/emotion.h"
#include "lib/workflows/workshop/slicing/energy.h"
#include "lib/workflows/workshop/voice_export/profile.h"
#include "lib/workflows/workshop/voice_export/quality.h"
#include "lib/foundation/text/similarity.h"
#include "lib/inference/models/silero_vad/vad.h"
#include "lib/workflows/workshop/slicing/segmenter.h"
#include "lib/foundation/text/text_blocks.h"
#include "lib/audio/codec/wav_io.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#endif
#include <cstddef>
#include <cstdint>
#include <format>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

import voc.inference.whisper;

namespace voc::vocsp {
namespace {

constexpr int kSampleRate = 24000;

void emit(const Events& events, Level level, std::string text) {
    if (events.log) events.log(level, text);
}

bool is_media_extension(const std::string& ext) {
    static const char* kMedia[] = {".mp4", ".wav", ".mkv", ".m4a", ".mp3", ".flac", ".aac", ".wma"};
    for (const char* candidate : kMedia)
        if (ext == candidate) return true;
    return false;
}

struct Source {
    std::string media;
    std::string text;
};

Source find_source(const std::string& dir) {
    Source source;
    for (const auto& entry : voc::list_directory(dir)) {
        if (entry.directory) continue;
        const auto ext = voc::path_extension(entry.name);
        if (is_media_extension(ext)) {
            if (source.media.empty() || voc::file_size(entry.path) > voc::file_size(source.media)) source.media = entry.path;
        } else if (ext == ".txt" && source.text.empty()) {
            source.text = entry.path;
        }
    }
    return source;
}

std::vector<std::string> list_characters(const std::string& raw_dir, const std::string& only) {
    std::vector<std::string> characters;
    for (const auto& entry : voc::list_directory(raw_dir)) {
        if (!entry.directory) continue;
        if (!only.empty() && entry.name != only) continue;
        characters.push_back(entry.name);
    }
    std::sort(characters.begin(), characters.end());
    return characters;
}

std::string from_text(const std::string& character, const std::string& media_name, double start, double end,
                      const std::string& emotion, const std::string& scene, double confidence) {
    return std::format("源: raw/{}/{}\n时间: [{:.1f}s-{:.1f}s]\n情绪: {}\n场景: {}\n对齐置信度: {:.2f}\n", character,
                       media_name, start, end, emotion, scene, confidence);
}

double median_of(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const std::size_t mid = values.size() / 2;
    return values.size() % 2 == 0 ? (values[mid - 1] + values[mid]) * 0.5 : values[mid];
}

struct AsrJobResult {
    bool ok = false;
    AsrResult result;
    std::string error;
};

// 一次分析内复用的 ASR 上下文池：primary 作为 worker 0，其余上下文按需创建一次，
// 岛级 ASR 和段级 ASR 共用，避免每一阶段重复加载模型。
class AsrContextPool {
public:
    AsrContextPool(WhisperSession& primary, const Options& options, const Events& events)
        : primary_(&primary), options_(&options), events_(&events) {}

    int ensure_gpu_extras(int count) {
        count = std::clamp(count, 0, 4);
        while (static_cast<int>(extras_.size()) < count) {
            std::string error;
            auto extra = WhisperSession::open({.model_path = options_->whisper_model}, error);
            if (!extra) {
                emit(*events_, Level::Warning,
                     "  GPU 额外 ASR 上下文创建失败：" + error + "，退回较少 worker");
                break;
            }
            extras_.push_back(std::move(extra));
        }
        return workers();
    }

    int workers() const { return 1 + static_cast<int>(extras_.size()); }

    WhisperSession& at(int index) {
        return index == 0 ? *primary_ : *extras_[static_cast<std::size_t>(index - 1)];
    }

private:
    WhisperSession* primary_ = nullptr;
    const Options* options_ = nullptr;
    const Events* events_ = nullptr;
    std::vector<std::unique_ptr<WhisperSession>> extras_;
};

struct GpuMemoryInfo {
    bool ok = false;
    std::uint64_t free_bytes = 0;
    std::uint64_t total_bytes = 0;
};

// 运行时动态查询 NVIDIA 显存（不链接 CUDA）：nvcuda.dll 由驱动提供。
GpuMemoryInfo query_gpu_memory() {
#if defined(_WIN32)
    HMODULE lib = LoadLibraryW(L"nvcuda.dll");
    if (lib == nullptr) return {};
    // nvcuda.dll 是 CUDA Driver API，不导出 runtime 的 cudaMemGetInfo。
    using CuInitFn = int (*)(unsigned int);
    using CuMemGetInfoFn = int (*)(std::size_t*, std::size_t*);
    const auto cu_init = reinterpret_cast<CuInitFn>(GetProcAddress(lib, "cuInit"));
    auto mem_get_info = reinterpret_cast<CuMemGetInfoFn>(GetProcAddress(lib, "cuMemGetInfo_v2"));
    if (mem_get_info == nullptr)
        mem_get_info = reinterpret_cast<CuMemGetInfoFn>(GetProcAddress(lib, "cuMemGetInfo"));
    if (cu_init == nullptr || mem_get_info == nullptr) {
        FreeLibrary(lib);
        return {};
    }
    if (cu_init(0) != 0) {
        FreeLibrary(lib);
        return {};
    }
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    const int rc = mem_get_info(&free_bytes, &total_bytes);
    FreeLibrary(lib);
    if (rc != 0 || total_bytes == 0) return {};
    GpuMemoryInfo info;
    info.ok = true;
    info.free_bytes = static_cast<std::uint64_t>(free_bytes);
    info.total_bytes = static_cast<std::uint64_t>(total_bytes);
    return info;
#else
    return {};
#endif
}

// 自动决定本机并行度：
//   - GPU：按模型大小和当前空闲显存自动算，最多 2 个上下文；
//   - 短音频（<60s）直接串行；
//   - CPU 看核数、可用物理内存、模型大小；
//   - 短音频（<60s）直接串行，避免额外上下文的模型加载把时间吃回去；
//   - VOCSP_ASR_WORKERS 可强制覆盖。
int auto_asr_workers(const WhisperSession& primary, const Options& options,
    double total_seconds, std::size_t jobs, const Events& events) {
    if (const char* env = std::getenv("VOCSP_ASR_WORKERS"); env != nullptr && *env != '\0')
        return std::clamp(std::atoi(env), 1, 4);

    if (primary.using_gpu()) {
        // 短音频不并行，避免额外上下文加载反噬。
        if (total_seconds < 60.0) {
            emit(events, Level::Info,
                 std::format("  GPU ASR 自动并行：音频 {:.1f}s < 60s → 1 worker", total_seconds));
            return 1;
        }
        const std::uint64_t raw_size = options.whisper_model.empty()
            ? 0ull
            : static_cast<std::uint64_t>(voc::file_size(options.whisper_model));
        const std::uint64_t per_context = std::max<std::uint64_t>(
            raw_size + raw_size / 8 + 512ull * 1024 * 1024, 2ull * 1024 * 1024 * 1024);
        constexpr std::uint64_t kGiB = 1024ull * 1024 * 1024;
        constexpr std::uint64_t kReserve = 1ull * kGiB;
        const GpuMemoryInfo memory = query_gpu_memory();
        int workers = 1;
        if (memory.ok) {
            const std::uint64_t spare = memory.free_bytes > kReserve ? memory.free_bytes - kReserve : 0;
            // 8GB 实测第二套 large-v3 上下文会争 GPU、线程减半，反而更慢；
            // 只有显存余量足够（通常 12GB+）才自动开 2。
            const int memory_cap = static_cast<int>(1ull + spare / per_context);
            const int workload_cap = total_seconds < 180.0 ? 2 : 2;
            const int job_cap = static_cast<int>(std::min<std::size_t>(jobs, 2));
            workers = std::clamp(std::min({2, memory_cap, workload_cap, job_cap}), 1, 2);
            emit(events, Level::Info,
                 std::format("  GPU ASR 自动并行：显存 {:.1f}/{:.1f} GB，模型 {} MB，音频 {:.1f}s → {} worker",
                             static_cast<double>(memory.free_bytes) / (1024.0 * 1024.0 * 1024.0),
                             static_cast<double>(memory.total_bytes) / (1024.0 * 1024.0 * 1024.0),
                             static_cast<int>(raw_size / (1024 * 1024)), total_seconds, workers));
        } else {
            emit(events, Level::Info, "  GPU ASR 自动并行：无法读取显存 → 保守 1 worker");
        }
        return workers;
    }

    // 仅 GPU 并行；CPU 主路径恢复串行，不再创建额外 CPU 上下文。
    emit(events, Level::Info, "  ASR 并行：CPU 主路径串行（仅 GPU 自动并行）");
    return 1;
}

// 在固定上下文池上并行转写：每个 worker 一个上下文，结果写回各自下标。
std::vector<AsrJobResult> run_parallel_asr(AsrContextPool& pool, const Options& options,
    const std::vector<std::vector<float>>& clips, std::stop_token stop, const Events& events,
    const std::function<void(std::size_t, const AsrResult&)>& on_done = {}) {
    (void)options;
    std::vector<AsrJobResult> results(clips.size());
    if (clips.empty()) return results;

    int workers = std::min({pool.workers(), static_cast<int>(clips.size()), 4});
    if (workers < 2) {
        for (std::size_t i = 0; i < clips.size(); ++i) {
            if (stop.stop_requested()) break;
            WhisperDecodeOptions decode;
            decode.beam_size = 1;
            decode.token_timestamps = true;
            decode.stop = stop;
            AsrResult result;
            std::string error;
            const bool ok = pool.at(0).transcribe(clips[i], "zh", result, error, decode);
            results[i].ok = ok;
            results[i].result = std::move(result);
            results[i].error = std::move(error);
            if (ok && on_done) on_done(i, results[i].result);
        }
        return results;
    }

    const unsigned hardware = std::max(1u, std::thread::hardware_concurrency());
    const int per_worker_threads = std::max(1, static_cast<int>(hardware) / workers);
    std::atomic<std::size_t> next{0};
    auto run_one = [&](WhisperSession& asr, std::size_t index) {
        WhisperDecodeOptions decode;
        decode.beam_size = 1;
        decode.token_timestamps = true;
        decode.num_threads = per_worker_threads;
        decode.stop = stop;
        AsrResult result;
        std::string error;
        const bool ok = asr.transcribe(clips[index], "zh", result, error, decode);
        results[index].ok = ok;
        results[index].result = std::move(result);
        results[index].error = std::move(error);
        if (ok && on_done) on_done(index, results[index].result);
    };

    emit(events, Level::Info, std::format("  ASR 并行：{} 个 worker（每 worker {} 线程）",
                                           workers, per_worker_threads));
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(workers));
    for (int worker = 0; worker < workers; ++worker) {
        threads.emplace_back([&, worker] {
            while (!stop.stop_requested()) {
                const std::size_t index = next.fetch_add(1, std::memory_order_relaxed);
                if (index >= clips.size()) break;
                run_one(pool.at(worker), index);
            }
        });
    }
    for (std::thread& thread : threads) thread.join();
    return results;
}

// 全档 ASR 的句子边界可用来拆分被 VAD 合并的相邻短句（例如两句话之间的停顿
// 小于 vad_min_gap，被并成一个语音岛，DP 只能匹配其中一句）。
// 只在句子标点后、且切点两侧都满足 min_speech 时拆分，避免把一句拆碎。
std::vector<SpeechIsland> split_islands_by_asr_boundaries(const std::vector<SpeechIsland>& islands,
    const AsrResult& result, double min_speech) {
    std::vector<double> cuts;
    for (std::size_t i = 0; i + 1 < result.tokens.size(); ++i) {
        const std::string& text = result.tokens[i].text;
        const bool sentence_end = text.find("。") != std::string::npos || text.find("！") != std::string::npos ||
            text.find("？") != std::string::npos || text.find('!') != std::string::npos ||
            text.find('?') != std::string::npos || text.find('.') != std::string::npos;
        if (!sentence_end) continue;
        const double end = result.tokens[i].end;
        const double next_start = result.tokens[i + 1].start;
        if (next_start <= end + 0.01) continue;
        cuts.push_back((end + next_start) * 0.5);
    }
    if (cuts.empty()) return islands;

    std::vector<SpeechIsland> out;
    out.reserve(islands.size() + cuts.size());
    for (const SpeechIsland& island : islands) {
        std::vector<double> inside;
        for (const double cut : cuts) {
            if (cut > island.start + min_speech && cut < island.end - min_speech) inside.push_back(cut);
        }
        std::sort(inside.begin(), inside.end());
        double start = island.start;
        for (const double cut : inside) {
            if (cut - start >= min_speech) {
                out.push_back(SpeechIsland{start, cut});
                start = cut;
            }
        }
        if (island.end - start >= min_speech) out.push_back(SpeechIsland{start, island.end});
    }
    return out;
}

} // namespace

Summary generate(const Options& options, const Events& events, std::stop_token stop) {
    Summary summary;
    if (!voc::is_directory(options.raw_dir)) {
        summary.errors.push_back("素材目录不存在：" + options.raw_dir);
        emit(events, Level::Error, summary.errors.back());
        return summary;
    }
    voc::ensure_directory(options.voices_dir);

    const auto characters = list_characters(options.raw_dir, options.character);
    summary.characters = static_cast<int>(characters.size());
    if (characters.empty()) {
        emit(events, Level::Warning, "没有找到角色目录：" + options.raw_dir);
        return summary;
    }
    emit(events, Level::Stage, std::format("发现 {} 个角色", characters.size()));

    const bool use_asr = !options.whisper_model.empty() && whisper_backend_available();
    if (!options.whisper_model.empty() && !whisper_backend_available())
        emit(events, Level::Warning, "本构建未启用 whisper 后端，退回启发式分割");

    int processed = 0;
    for (const auto& character : characters) {
        if (stop.stop_requested()) break;
        if (events.progress) events.progress(processed, static_cast<int>(characters.size()), character);
        ++processed;

        const std::string source_dir = voc::path_join(options.raw_dir, character);
        const auto source = find_source(source_dir);
        if (source.media.empty() || source.text.empty()) {
            emit(events, Level::Warning, std::format("{}：缺少媒体文件或台词文本，跳过", character));
            ++summary.failed;
            continue;
        }

        try {
            emit(events, Level::Stage, std::format("=== {} ===", character));
            AudioBuffer audio = decode_audio(source.media, kSampleRate);
            emit(events, Level::Info, std::format("  音频 {:.1f}s（{} Hz 单声道）", audio.seconds(), audio.sample_rate));

            const std::string text = voc::read_text_file(source.text);
            const auto blocks = split_blocks(text);
            summary.blocks += static_cast<int>(blocks.size());
            if (blocks.empty()) throw std::runtime_error("台词文本为空：" + source.text);
            emit(events, Level::Info, std::format("  文本 {} 字 / {} 段", voc::utf8_count(text), blocks.size()));

            EnergyParams energy_params;
            energy_params.sample_rate = kSampleRate;
            energy_params.prefer_cuda = options.use_cuda;
            const auto trace = analyze_energy(audio.mono, energy_params);

            // 语音岛：优先 Silero VAD（神经，能区分音乐/呼吸），否则退回能量法
            VadOptions vad_options;
            vad_options.padding = options.vad_padding;
            vad_options.min_gap = options.vad_min_gap;
            vad_options.min_speech = options.vad_min_speech;
            std::vector<SpeechIsland> islands;
            std::vector<float> vad_probs;
            if (!options.vad_model.empty()) {
                AudioBuffer vad_audio = audio;
                resample_sinc(vad_audio, 16000);
                std::string vad_error;
                if (silero_speech_probs(options.vad_model, vad_audio.mono, vad_probs, vad_error)) {
                    islands = islands_from_probs(vad_probs, vad_options);
                    summary.used_vad = true;
                } else {
                    emit(events, Level::Warning, "  VAD 失败，退回能量法：" + vad_error);
                }
            }
            if (islands.empty()) islands = islands_from_energy(trace.frames, vad_options);
            summary.islands = static_cast<int>(islands.size());
            emit(events, Level::Info,
                 std::format("  语音岛 {} 个（{}，外扩 {:.2f}s / 合并 {:.2f}s / 最短 {:.2f}s）", islands.size(),
                             summary.used_vad ? "Silero VAD" : "能量法", vad_options.padding, vad_options.min_gap,
                             vad_options.min_speech));

            std::vector<AlignedSegment> segments;
            if (use_asr) {
                AudioBuffer asr_audio = audio;
                resample_sinc(asr_audio, 16000);
                std::string error;
                auto asr = WhisperSession::open({.model_path = options.whisper_model,
                    .device = options.asr_gpu ? WhisperDevice::Auto : WhisperDevice::Cpu}, error);
                if (!asr) throw std::runtime_error("whisper 初始化失败：" + error);
                WhisperDecodeOptions decode;
                decode.stop = stop;
                AsrResult result;
                const std::string cache_key =
                    options.asr_cache_dir.empty()
                        ? std::string()
                        : asr_cache_key(asr_audio.mono, options.whisper_model, "zh", asr->backend_name(), decode);
                bool from_cache = !cache_key.empty() && load_asr_cache(options.asr_cache_dir, cache_key, result);
                if (from_cache) {
                    emit(events, Level::Info, std::format("  转写命中缓存：{} tokens", result.tokens.size()));
                } else {
                    if (!asr->transcribe(asr_audio.mono, "zh", result, error, decode))
                        throw std::runtime_error("whisper 转写失败：" + error);
                    if (!cache_key.empty()) save_asr_cache(options.asr_cache_dir, cache_key, result);
                    emit(events, Level::Info,
                         std::format("  转写 {} tokens / {}（{}）", result.tokens.size(),
                                     asr->using_gpu() ? "GPU" : "CPU", result.text.substr(0, 40)));
                }

                // 全档 ASR 的句子边界拆分被 VAD 合并的相邻短句，避免 DP 只能匹配其中一句。
                // vad_min_gap <= 0.11 时 VAD 已经足够细，不再额外拆岛/增加逐岛 ASR 调用。
                if (!islands.empty() && vad_options.min_gap > 0.11) {
                    const auto split = split_islands_by_asr_boundaries(islands, result, vad_options.min_speech);
                    if (split.size() > islands.size()) {
                        emit(events, Level::Info,
                             std::format("  ASR 句子边界拆分语音岛：{} → {}", islands.size(), split.size()));
                        islands = split;
                        summary.islands = static_cast<int>(islands.size());
                    }
                }

                // 全档 ASR 完成 → 先推一轮粗句草稿（stage 1），让工作台在全链路精修前就能看到文本/区间。
                if (events.partial && !result.tokens.empty()) {
                    std::vector<PartialCut> coarse;
                    std::string line;
                    double start = 0.0;
                    double end = 0.0;
                    const auto flush_coarse = [&] {
                        if (line.empty() || end <= start) {
                            line.clear();
                            return;
                        }
                        coarse.push_back(PartialCut{start, end, line, 0, 0, 1});
                        line.clear();
                    };
                    for (std::size_t i = 0; i < result.tokens.size(); ++i) {
                        std::string piece = result.tokens[i].text;
                        while (!piece.empty() && (piece.front() == ' ' || piece.front() == '\t' || piece.front() == '\n'))
                            piece.erase(piece.begin());
                        while (!piece.empty() && (piece.back() == ' ' || piece.back() == '\t' || piece.back() == '\n'))
                            piece.pop_back();
                        if (piece.empty()) continue;
                        if (line.empty()) start = result.tokens[i].start;
                        end = result.tokens[i].end;
                        line += piece;
                        const bool sentence_end = piece.find("。") != std::string::npos ||
                            piece.find("！") != std::string::npos || piece.find("？") != std::string::npos ||
                            piece.find('!') != std::string::npos || piece.find('?') != std::string::npos ||
                            piece.find('.') != std::string::npos;
                        const bool gap = i + 1 < result.tokens.size() && result.tokens[i + 1].start - end > 0.45;
                        const bool too_long = end - start > 12.0;
                        if (sentence_end || gap || too_long) flush_coarse();
                    }
                    flush_coarse();
                    for (std::size_t i = 0; i < coarse.size(); ++i) {
                        coarse[i].done = static_cast<int>(i + 1);
                        coarse[i].total = static_cast<int>(coarse.size());
                        events.partial(coarse[i]);
                    }
                }

                if (options.aligner == "v4") {
                    AlignOptions align_options;
                    align_options.min_confidence = options.min_confidence;
                    segments = align_blocks(blocks, result, islands, align_options);
                } else {
                    AlignV5Options v5_options;
                    v5_options.sample_rate = kSampleRate;
                    v5_options.miss_penalty = static_cast<float>(options.v5_miss_penalty);
                    v5_options.extra_penalty = static_cast<float>(options.v5_extra_penalty);
                    v5_options.reject_text = static_cast<float>(options.v5_reject_text);
                    v5_options.review_text = static_cast<float>(options.v5_review_text);
                    // 一次分析共用一个 ASR 上下文池：岛级和段级都复用它，避免重复加载模型。
                    // 短音频（<60s）自动保持串行；长音频才创建额外上下文。
                    std::unique_ptr<AsrContextPool> asr_pool;
                    if (asr) {
                        const int target = auto_asr_workers(*asr, options, audio.seconds(),
                                                            islands.size() + 8, events);
                        asr_pool = std::make_unique<AsrContextPool>(*asr, options, events);
                        if (asr->using_gpu() && target > 1)
                            asr_pool->ensure_gpu_extras(target - 1);
                    }
                    // —— 逐岛转写：给 DP 提供准确的文本证据（替代"全档转写按 token 中点切片"）——
                    std::vector<std::string> island_texts;
                    if (use_asr && options.island_asr && asr && asr_pool && !islands.empty()) {
                        AudioBuffer island_audio = audio;
                        resample_sinc(island_audio, 16000);
                        island_texts.resize(islands.size());
                        std::vector<std::vector<float>> island_clips;
                        std::vector<std::size_t> island_job_indices;
                        island_clips.reserve(islands.size());
                        island_job_indices.reserve(islands.size());
                        for (std::size_t island_index = 0; island_index < islands.size(); ++island_index) {
                            const auto& island = islands[island_index];
                            const double a = std::max(0.0, island.start - 0.08);
                            const double b = std::min(island_audio.seconds(), island.end + 0.08);
                            const auto sa = static_cast<std::size_t>(std::llround(a * 16000.0));
                            const auto sb = std::min<std::size_t>(island_audio.mono.size(),
                                                                  static_cast<std::size_t>(std::llround(b * 16000.0)));
                            if (sb <= sa + 1600) continue;
                            island_clips.emplace_back(island_audio.mono.begin() + static_cast<std::ptrdiff_t>(sa),
                                                      island_audio.mono.begin() + static_cast<std::ptrdiff_t>(sb));
                            island_job_indices.push_back(island_index);
                        }
                        auto island_results = run_parallel_asr(*asr_pool, options, island_clips, stop, events);
                        for (std::size_t job = 0; job < island_results.size() && job < island_job_indices.size(); ++job) {
                            if (island_results[job].ok)
                                island_texts[island_job_indices[job]] = island_results[job].result.text;
                        }
                        emit(events, Level::Info,
                             std::format("  逐岛转写 {} 个语音岛（DP 文本证据改用逐岛口径）", island_texts.size()));
                    }
                    auto v5 = align_blocks_v5(blocks, result, islands, trace,
                                              vad_probs.empty() ? nullptr : &vad_probs, v5_options,
                                              island_texts.empty() ? nullptr : &island_texts);
                    bool need_rescore = false;
                    // 被「未匹配行回收」补回来的台词下标：这些段的文本分用覆盖率口径算过了，段级转写时跳过
                    std::vector<char> is_recovered(blocks.size(), 0);
                    // —— CTC 强制对齐精修（作用于所有 matched 段，必须在决策过滤之前）——
                    if (!options.ctc_model.empty() && !options.ctc_vocab.empty() && v5.segments.size() > 1) {
                        CtcAlignOptions ctc_options;
                        ctc_options.model_path = options.ctc_model;
                        ctc_options.vocab_path = options.ctc_vocab;
                        std::string ctc_error;
                        auto aligner = CtcAligner::load(ctc_options, ctc_error);
                        if (!aligner) {
                            emit(events, Level::Warning, "  CTC 精修不可用：" + ctc_error);
                        } else {
                            emit(events, Level::Info, aligner->using_gpu()
                                ? "  CTC 边界精修：GPU（gsv_gpu.dll）"
                                : "  CTC 边界精修：CPU");
                            AudioBuffer refine_audio = audio;
                            resample_sinc(refine_audio, 16000);
                            const std::size_t count = v5.segments.size();
                            // 第一遍：逐刀独立精修（不能用「下一段的 end」当上界——v5 的下一段 end 本身可能就是错的）
                            std::vector<std::int64_t> cuts(count, 0);
                            std::vector<char> refined_flag(count, 0);
                            // 原始边界 + 段间是否有「音频空档」（中间有未匹配的行时会出现）。
                            // 有空档时：不精修这一刀，也不把下一段的 start 链到这一刀上——
                            // 否则会把空档里的语音（未匹配行的内容）吞进下一段，导致后面整段错位。
                            std::vector<std::int64_t> orig_start(count, 0);
                            std::vector<std::int64_t> orig_end(count, 0);
                            std::vector<char> has_gap(count, 0);
                            for (std::size_t i = 0; i < count; ++i) {
                                orig_start[i] = v5.segments[i].start;
                                orig_end[i] = v5.segments[i].end;
                                cuts[i] = orig_end[i];
                            }
                            // 实测教训：想用「段间空档里有没有语音岛」来识别"中间藏着未匹配行"，在本素材上不成立
                            // （VAD 岛边界与段边界不重合，正常句间也会判出语音），会把精修误伤成只剩 91 刀、
                            // 入库从 103 掉到 99。这里保持"全链传播"——未匹配行的补偿交给后续的文本归属修复，
                            // 不用边界启发式去硬修（那是 DP 层的问题）。
                            for (std::size_t i = 0; i + 1 < count; ++i) has_gap[i] = 0;
                            // 段 idx → 原始（未精修、未链式改写）边界：未匹配行回收要用它算真实空档
                            std::map<int, std::pair<std::int64_t, std::int64_t>> orig_bounds;
                            for (std::size_t i = 0; i < count; ++i)
                                orig_bounds[v5.segments[i].index] = {orig_start[i], orig_end[i]};
                            int fallback = 0;
                            const bool skip_refine = std::getenv("VOC_CTC_SKIP") != nullptr;
                            // 期望时长（与 align_v5 同口径）：顺序传播时用它预测下一个窗口中心
                            std::vector<double> block_chars(blocks.size(), 0.0);
                            double total_chars = 0.0;
                            for (std::size_t i = 0; i < blocks.size(); ++i) {
                                block_chars[i] = static_cast<double>(std::max<std::int64_t>(1, count_chars(blocks[i])));
                                total_chars += block_chars[i];
                            }
                            double total_speech = 0.0;
                            for (const auto& island : islands) total_speech += island.duration();
                            auto expected_duration_of = [&](int block_index) {
                                if (block_index < 0 || total_chars <= 0.0 ||
                                    static_cast<std::size_t>(block_index) >= blocks.size())
                                    return 2.0;
                                const double value =
                                    block_chars[static_cast<std::size_t>(block_index)] / total_chars * total_speech;
                                return std::max(value, 0.35);
                            };
                            // 顺序传播：窗口中心 = 已精修的上一刀 + 本行期望时长（而不是过时的粗切点）。
                            // 级联漂移时（v5 整体早 3~4 秒），用粗切点做窗口会把相邻两刀吸到同一个静音上。
                            double prev_cut = static_cast<double>(v5.segments.front().start) / kSampleRate;
                            for (std::size_t i = 0; !skip_refine && i + 1 < count; ++i) {
                                const auto& cur = v5.segments[i];
                                if (v5.segments[i + 1].index != cur.index + 1 || has_gap[i] != 0) {
                                    prev_cut = has_gap[i] != 0 ? static_cast<double>(orig_start[i + 1]) / kSampleRate
                                                               : static_cast<double>(cuts[i]) / kSampleRate;
                                    continue;
                                }
                                if (cur.index < 0 || static_cast<std::size_t>(cur.index + 1) >= blocks.size()) continue;
                                const double expected = expected_duration_of(cur.index);
                                const double predicted = prev_cut + expected;
                                const auto boundary = aligner->refine_boundary(
                                    blocks[static_cast<std::size_t>(cur.index)],
                                    blocks[static_cast<std::size_t>(cur.index + 1)], refine_audio.mono, predicted);
                                if (!boundary.ok || boundary.fallback) {
                                    if (boundary.ok) ++fallback;
                                    prev_cut = static_cast<double>(cuts[i]) / kSampleRate;
                                    continue;
                                }
                                // 用期望时长夹住，避免吸到相邻的静音上（塌缩或跨句）
                                const double snapped = std::clamp(boundary.snapped, prev_cut + 0.45 * expected,
                                                                  prev_cut + 2.2 * expected);
                                cuts[i] = static_cast<std::int64_t>(std::llround(snapped * kSampleRate));
                                refined_flag[i] = 1;
                                prev_cut = snapped;
                            }
                            // 第二遍：单调化（相邻切点至少隔 50ms），再写回
                            for (std::size_t i = 1; i < count; ++i) {
                                if (has_gap[i - 1] != 0) continue;   // 有空档的一组不强制单调
                                if (cuts[i] < cuts[i - 1] + 1200) cuts[i] = cuts[i - 1] + 1200;
                            }
                            int refined = 0;
                            std::vector<double> deltas;
                            for (std::size_t i = 0; i < count; ++i) {
                                if (refined_flag[i] != 0) {
                                    ++refined;
                                    deltas.push_back(std::fabs(static_cast<double>(cuts[i] - v5.segments[i].end)) /
                                                     kSampleRate * 1000.0);
                                }
                                v5.segments[i].end = cuts[i];
                                if (i + 1 < count && has_gap[i] == 0) v5.segments[i + 1].start = cuts[i];
                            }
                            double median_delta = 0.0;
                            if (!deltas.empty()) {
                                std::sort(deltas.begin(), deltas.end());
                                median_delta = deltas[deltas.size() / 2];
                            }
                            need_rescore = refined > 0;
                            emit(events, Level::Info,
                                 std::format("  CTC 精修 {} 刀（回退 {}）；|Δ| median {:.0f}ms", refined, fallback,
                                             median_delta));

                            // —— 未匹配行回收：把 miss 的台词用 CTC 贴到相邻空档，段级转写验证通过才插入 ——
                            if (options.recover_missed && use_asr && asr && !v5.unmatched_blocks.empty()) {
                                std::vector<double> miss_chars(blocks.size(), 0.0);
                                double miss_total_chars = 0.0;
                                for (std::size_t i = 0; i < blocks.size(); ++i) {
                                    miss_chars[i] =
                                        static_cast<double>(std::max<std::int64_t>(1, count_chars(blocks[i])));
                                    miss_total_chars += miss_chars[i];
                                }
                                double miss_total_speech = 0.0;
                                for (const auto& island : islands) miss_total_speech += island.duration();
                                auto expected_of = [&](int block_index) {
                                    if (block_index < 0 || miss_total_chars <= 0.0 ||
                                        static_cast<std::size_t>(block_index) >= blocks.size())
                                        return 2.0;
                                    return std::max(miss_chars[static_cast<std::size_t>(block_index)] /
                                                        miss_total_chars * miss_total_speech,
                                                    0.35);
                                };

                                std::vector<int> recovered;
                                std::vector<double> recovered_sims;
                                for (const int miss : v5.unmatched_blocks) {
                                    if (miss < 0 || static_cast<std::size_t>(miss) >= blocks.size()) continue;
                                    const AlignedSegmentV5* prev = nullptr;
                                    const AlignedSegmentV5* next = nullptr;
                                    for (const auto& seg : v5.segments) {
                                        if (seg.index < miss && (prev == nullptr || seg.index > prev->index)) prev = &seg;
                                        if (seg.index > miss && (next == nullptr || seg.index < next->index)) next = &seg;
                                    }
                                    // 空档必须用**原始边界**：写回时已经把 next.start 链到上一刀，
                                    // 直接用当前值会让空档恒为 0，未匹配行永远没机会回收。
                                    auto orig_of = [&](int block_index) {
                                        const auto it = orig_bounds.find(block_index);
                                        if (it != orig_bounds.end()) return it->second;
                                        return std::make_pair<std::int64_t, std::int64_t>(0, 0);
                                    };
                                    const double gap_begin = prev != nullptr
                                                                 ? static_cast<double>(orig_of(prev->index).second) /
                                                                       kSampleRate
                                                                 : 0.0;
                                    const double gap_end =
                                        next != nullptr
                                            ? static_cast<double>(orig_of(next->index).first) / kSampleRate
                                            : audio.seconds();
                                    if (gap_end - gap_begin < 0.3) continue;
                                    const double expected = expected_of(miss);
                                    // 放宽搜索窗：允许向两侧各探一点（未匹配行的音频常常跨过"空档"边界，
                                    // 因为邻居的 span 已经把中间那行吞掉一部分）
                                    const double search_begin = std::max(0.0, gap_begin - 0.30);
                                    const double search_end = std::min(refine_audio.seconds(), gap_end + 0.80);
                                    const auto span = aligner->align_span(blocks[static_cast<std::size_t>(miss)],
                                                                          refine_audio.mono, search_begin);
                                    if (!span.ok) continue;
                                    const double span_begin = std::clamp(span.begin, search_begin, search_end);
                                    const double span_end = std::clamp(span.end, span_begin + 0.3, search_end);
                                    const double duration = span_end - span_begin;
                                    if (duration < 0.35 * expected || duration > 2.5 * expected) continue;
                                    const auto sa = static_cast<std::size_t>(std::llround(
                                        std::max(0.0, span_begin - options.segment_asr_pad) * 16000.0));
                                    const auto sb = std::min<std::size_t>(
                                        refine_audio.mono.size(),
                                        static_cast<std::size_t>(std::llround(
                                            std::min(refine_audio.seconds(), span_end + options.segment_asr_pad) *
                                            16000.0)));
                                    if (sb <= sa + 800) continue;
                                    const std::vector<float> slice(
                                        refine_audio.mono.begin() + static_cast<std::ptrdiff_t>(sa),
                                        refine_audio.mono.begin() + static_cast<std::ptrdiff_t>(sb));
                                    AsrResult recovery_result;
                                    std::string recovery_error;
                                    if (!asr->transcribe(slice, "zh", recovery_result, recovery_error)) continue;
                                    // 回收用覆盖率口径：短句/带拖音时 sequence_ratio 会被 ASR 的重复字压垮
                                    const double similarity = coverage_ratio(
                                        clean_for_match(blocks[static_cast<std::size_t>(miss)]),
                                        clean_for_match(recovery_result.text));
                                    if (similarity < options.recover_missed_text) continue;

                                    AlignedSegmentV5 segment;
                                    segment.index = miss;
                                    segment.start = static_cast<std::int64_t>(std::llround(span_begin * kSampleRate));
                                    segment.end = static_cast<std::int64_t>(std::llround(span_end * kSampleRate));
                                    segment.text = blocks[static_cast<std::size_t>(miss)];
                                    segment.island_first = -1;
                                    segment.island_last = -1;
                                    segment.quality.text = static_cast<float>(std::clamp(similarity, 0.0, 1.0));
                                    v5.segments.push_back(std::move(segment));
                                    recovered.push_back(miss);
                                    recovered_sims.push_back(similarity);
                                    is_recovered[static_cast<std::size_t>(miss)] = 1;
                                }
                                if (!recovered.empty()) {
                                    std::sort(v5.segments.begin(), v5.segments.end(),
                                              [](const AlignedSegmentV5& a, const AlignedSegmentV5& b) {
                                                  return a.index < b.index;
                                              });
                                    std::vector<int> left;
                                    for (const int miss : v5.unmatched_blocks) {
                                        bool found = false;
                                        for (const int done : recovered)
                                            if (done == miss) {
                                                found = true;
                                                break;
                                            }
                                        if (!found) left.push_back(miss);
                                    }
                                    v5.unmatched_blocks = std::move(left);
                                    need_rescore = true;
                                    emit(events, Level::Info,
                                         std::format("  未匹配行回收 {} 条（文本相似度 {:.2f}~{:.2f}），剩余未匹配 {}",
                                                     recovered.size(),
                                                     *std::min_element(recovered_sims.begin(), recovered_sims.end()),
                                                     *std::max_element(recovered_sims.begin(), recovered_sims.end()),
                                                     v5.unmatched_blocks.size()));
                                }
                            }
                        }
                    }
                    // —— 段级转写：用精修后的边界单独转写每一段，替换掉"全档切片"的文本证据 ——
                    if (use_asr && options.segment_asr && asr && !v5.segments.empty()) {
                        AudioBuffer segment_audio = audio;
                        resample_sinc(segment_audio, 16000);
                        std::vector<double> before;
                        std::vector<double> after;
                        std::vector<std::vector<float>> segment_clips;
                        std::vector<std::size_t> segment_job_indices;
                        std::vector<double> segment_starts;
                        std::vector<double> segment_ends;
                        for (std::size_t segment_index = 0; segment_index < v5.segments.size(); ++segment_index) {
                            const auto& seg = v5.segments[segment_index];
                            if (seg.index < 0 || static_cast<std::size_t>(seg.index) >= blocks.size()) continue;
                            // 回收来的段已经用覆盖率口径验证过，别再用 sequence_ratio 覆盖掉
                            if (is_recovered[static_cast<std::size_t>(seg.index)] != 0) continue;
                            const double start = static_cast<double>(seg.start) / kSampleRate;
                            const double end = static_cast<double>(seg.end) / kSampleRate;
                            // 短片段容易被 whisper 吞字/重复，给它更多上下文（<=2s 的段用 0.45s）
                            const double pad = (end - start) < 2.0
                                                   ? std::max(options.segment_asr_pad, 0.45)
                                                   : options.segment_asr_pad;
                            const double a = std::max(0.0, start - pad);
                            const double b = std::min(segment_audio.seconds(), end + pad);
                            const auto sa = static_cast<std::size_t>(std::llround(a * 16000.0));
                            const auto sb = std::min<std::size_t>(segment_audio.mono.size(),
                                                                  static_cast<std::size_t>(std::llround(b * 16000.0)));
                            if (sb <= sa + 800) continue;
                            segment_clips.emplace_back(segment_audio.mono.begin() + static_cast<std::ptrdiff_t>(sa),
                                                       segment_audio.mono.begin() + static_cast<std::ptrdiff_t>(sb));
                            segment_job_indices.push_back(segment_index);
                            segment_starts.push_back(start);
                            segment_ends.push_back(end);
                        }
                        std::atomic<int> stream_done{0};
                        auto on_segment_done = [&](std::size_t job, const AsrResult&) {
                            if (!events.partial) return;
                            const std::size_t segment_index = segment_job_indices[job];
                            const auto& seg = v5.segments[segment_index];
                            PartialCut partial;
                            partial.start = segment_starts[job];
                            partial.end = segment_ends[job];
                            partial.text = blocks[static_cast<std::size_t>(seg.index)];
                            partial.done = stream_done.fetch_add(1, std::memory_order_relaxed) + 1;
                            partial.total = static_cast<int>(segment_clips.size());
                            partial.stage = 2;
                            events.partial(partial);
                        };
                        auto segment_results = run_parallel_asr(*asr_pool, options, segment_clips, stop, events,
                                                               on_segment_done);
                        for (std::size_t job = 0; job < segment_results.size() && job < segment_job_indices.size(); ++job) {
                            if (!segment_results[job].ok) continue;
                            auto& seg = v5.segments[segment_job_indices[job]];
                            // 覆盖率口径（LCS / len(期望文本)）：对短片段 ASR 的重复/插入稳健，
                            // 直接回答"这段音频有没有把这句台词说出来"；sequence_ratio 会被 ASR 的重复字拖低。
                            const double similarity = coverage_ratio(
                                clean_for_match(blocks[static_cast<std::size_t>(seg.index)]),
                                clean_for_match(segment_results[job].result.text));
                            before.push_back(seg.quality.text);
                            seg.quality.text = static_cast<float>(std::clamp(similarity, 0.0, 1.0));
                            after.push_back(seg.quality.text);
                        }
                        if (!after.empty()) {
                            emit(events, Level::Info,
                                 std::format("  段级转写 {} 段：文本相似度 median {:.2f}（全档切片口径 {:.2f}）",
                                             after.size(), median_of(after), median_of(before)));
                            need_rescore = true;
                        }
                    }
                    if (need_rescore)
                        voc::vocsp::rescore_alignment(v5, blocks, islands, trace,
                                                      vad_probs.empty() ? nullptr : &vad_probs, v5_options);
                    if (!options.diagnostics_path.empty())
                        voc::append_text_file(options.diagnostics_path, describe_alignment(v5));
                    emit(events, Level::Info,
                         std::format("  B v5：{} 段，未匹配台词 {}，多余语音岛 {}，平均对齐置信 {:.2f}",
                                     v5.segments.size(), v5.unmatched_blocks.size(), v5.extra_islands,
                                     v5.mean_alignment));
                    segments.reserve(v5.segments.size());
                    int rejected = 0, reviewed = 0;
                    for (const auto& seg : v5.segments) {
                        // 决策分档落地：rejected 不入库；严格模式下 review 也不入库
                        if (seg.quality.decision == Decision::Rejected ||
                            (options.strict_quality && seg.quality.decision == Decision::Review)) {
                            ++rejected;
                            continue;
                        }
                        if (seg.quality.decision == Decision::Review) ++reviewed;
                        segments.push_back(AlignedSegment{seg.index, static_cast<double>(seg.start) / kSampleRate,
                                                          static_cast<double>(seg.end) / kSampleRate,
                                                          seg.quality.alignment, seg.text});
                    }
                    summary.skipped_low_confidence += rejected;
                    if (reviewed > 0) emit(events, Level::Info, std::format("  其中 {} 段标记为 review", reviewed));
                    summary.unmatched_blocks = static_cast<int>(v5.unmatched_blocks.size());
                    summary.extra_islands = v5.extra_islands;
                }
            } else {
                SegmentOptions segment_options;
                segment_options.sample_rate = kSampleRate;
                const auto heuristic = segments_from_islands(blocks, islands);
                segments.reserve(heuristic.size());
                for (const auto& seg : heuristic)
                    segments.push_back(AlignedSegment{seg.index, seg.start, seg.end, seg.score, seg.text});
            }

            std::vector<double> confidences;
            for (const auto& segment : segments) confidences.push_back(segment.confidence);
            summary.mean_confidence = confidences.empty()
                                          ? 0.0
                                          : std::accumulate(confidences.begin(), confidences.end(), 0.0) /
                                                static_cast<double>(confidences.size());
            summary.median_confidence = median_of(confidences);
            emit(events, Level::Info,
                 std::format("  对齐置信度 mean={:.2f} median={:.2f}", summary.mean_confidence,
                             summary.median_confidence));

            std::map<std::string, int> counters;
            for (const auto& segment : segments) {
                if (stop.stop_requested()) break;
                if (segment.end <= segment.start) continue;

                if (segment.confidence < options.min_confidence) {
                    ++summary.skipped_low_confidence;
                    emit(events, Level::Warning,
                         std::format("  跳过（置信度 {:.2f}）：{}", segment.confidence, segment.text.substr(0, 20)));
                    continue;
                }

                const auto first = static_cast<std::size_t>(std::max(0.0, segment.start) * kSampleRate);
                const auto last = std::min<std::size_t>(audio.mono.size(),
                                                        static_cast<std::size_t>(segment.end * kSampleRate));
                if (last <= first) continue;
                std::vector<float> chunk(audio.mono.begin() + static_cast<std::ptrdiff_t>(first),
                                         audio.mono.begin() + static_cast<std::ptrdiff_t>(last));
                if (static_cast<double>(chunk.size()) < options.min_seconds * kSampleRate) {
                    ++summary.skipped_short;
                    continue;
                }

                // 质量闸门：削波 / 静音占比 / 信噪比 / 音量
                QualityOptions quality_options;
                quality_options.min_snr_db = options.min_snr_db;
                const auto quality = measure_quality(chunk, kSampleRate, quality_options);
                if (!quality.ok) {
                    ++summary.skipped_quality;
                    emit(events, Level::Warning,
                         std::format("  跳过（{}）：{}", quality.reason, segment.text.substr(0, 18)));
                    continue;
                }
                if (options.normalize) normalize_audio(chunk, kSampleRate, NormalizeOptions{});

                const auto tag = classify_emotion(segment.text);
                const std::string base = character + "_" + tag.emotion + "_" + tag.scene;
                const int ordinal = ++counters[base];
                const std::string name = ordinal == 1 ? base : base + "_" + std::to_string(ordinal);
                const std::string voice_dir = voc::path_join(options.voices_dir, name);

                if (options.dry_run) {
                    emit(events, Level::Info,
                         std::format("  [dry] {} [{:.1f}s-{:.1f}s] conf={:.2f}", name, segment.start, segment.end,
                                     segment.confidence));
                    ++summary.voices;
                    continue;
                }

                // 语音切片模式：只写切片 wav + 台词，不生成 profile.pt / 音色包元数据
                if (options.slice_only) {
                    const std::string character_dir = voc::path_join(options.voices_dir, character);
                    voc::ensure_directory(character_dir);   // ensure_directory 只建一级：先角色目录再切片目录
                    const std::string slice_dir = voc::path_join(character_dir, name);
                    voc::ensure_directory(slice_dir);
                    const auto slice_usable =
                        chunk.size() / static_cast<std::size_t>(options.hop) * static_cast<std::size_t>(options.hop);
                    chunk.resize(slice_usable);
                    write_wav(voc::path_join(slice_dir, "source.wav"), chunk, kSampleRate);
                    voc::write_text_file(voc::path_join(slice_dir, "source.txt"), normalize_text(segment.text) + "\n");
                    voc::write_text_file(voc::path_join(slice_dir, "from.txt"),
                                         from_text(character, voc::path_filename(source.media), segment.start, segment.end,
                                                   tag.emotion, tag.scene, segment.confidence));
                    ++summary.voices;
                    continue;
                }

                voc::ensure_directory(voice_dir);
                const auto usable = chunk.size() / static_cast<std::size_t>(options.hop) * static_cast<std::size_t>(options.hop);
                chunk.resize(usable);

                const auto info = write_profile(chunk, options.hop, options.offset, voc::path_join(voice_dir, "profile.pt"));
                write_wav(voc::path_join(voice_dir, "source.wav"), chunk, kSampleRate);
                voc::write_text_file(voc::path_join(voice_dir, "source.txt"), normalize_text(segment.text) + "\n");
                voc::write_text_file(voc::path_join(voice_dir, "from.txt"),
                                     from_text(character, voc::path_filename(source.media), segment.start, segment.end,
                                               tag.emotion, tag.scene, segment.confidence));

                std::string verify_error;
                if (!verify_profile(voc::path_join(voice_dir, "profile.pt"), info.frames, verify_error)) {
                    ++summary.failed;
                    summary.errors.push_back(name + "：" + verify_error);
                    emit(events, Level::Error, "  profile 校验失败：" + name + " (" + verify_error + ")");
                } else {
                    ++summary.voices;
                }
            }
        } catch (const std::exception& e) {
            ++summary.failed;
            summary.errors.push_back(character + "：" + e.what());
            emit(events, Level::Error, std::format("  {} 处理失败：{}", character, e.what()));
        }
    }

    if (events.progress) events.progress(static_cast<int>(characters.size()), static_cast<int>(characters.size()), {});
    emit(events, summary.failed == 0 ? Level::Success : Level::Warning,
         std::format("完成：{} 段文本 → {} 个{}（置信度不足 {}，过短 {}，质量不过关 {}{}）", summary.blocks,
                     summary.voices, options.slice_only ? "切片" : "音色", summary.skipped_low_confidence,
                     summary.skipped_short, summary.skipped_quality,
                     summary.failed ? std::format("，失败 {}", summary.failed) : std::string()));
    return summary;
}

} // namespace voc::vocsp
