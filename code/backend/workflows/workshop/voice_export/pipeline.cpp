#include <cmath>
#include <cstdlib>

#if defined(_WIN32)
#include <windows.h>
#endif
#include <cstddef>
#include <cstdint>
import std;
import voc.inference.service.asr_auxiliary;
import tvlib.profile;
import voc.audio.codec;
import voc.inference.service.wav2vec2.ctc_align;
import voc.inference.service.whisper.asr_cache;
import voc.workflows.workshop.slicing;
import voc.workflows.workshop.voice_export;
import voc.workshop.emotion;

import voc.inference.whisper;
import voc.foundation.paths;
import voc.foundation.text;
import voc.foundation.similarity;
import voc.foundation.text_blocks;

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

Source find_source(const std::string& dir, const std::string& role, std::string& error) {
    Source source;
    for (const auto& entry : voc::list_directory(dir)) {
        if (entry.directory) continue;
        const auto ext = voc::path_extension(entry.name);
        if (is_media_extension(ext)) {
            if (source.media.empty() || voc::file_size(entry.path) > voc::file_size(source.media)) source.media = entry.path;
        }
    }
    if (!source.media.empty()) source.text = slice_analysis::find_transcript(dir, source.media, role, error);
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

std::string from_text(const std::string& character, const std::string& media_name, std::size_t first, std::size_t last,
                      const std::string& emotion, const std::string& scene, double confidence, int block) {
    return std::format("源: raw/{}/{}\n时间: [{:.6f}s-{:.6f}s]\nsamples@24000={},{}\n情绪: {}\n场景: {}\n对齐置信度: {:.6f}\nsource_block={}\n",
                       character, media_name, SliceProject::seconds(first), SliceProject::seconds(last),
                       first, last, emotion, scene, confidence, block);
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
    std::vector<AsrJobResult> results(clips.size());
    if (clips.empty()) return results;

    int workers = std::min({pool.workers(), static_cast<int>(clips.size()), 4});
    const unsigned hardware = std::max(1u, std::thread::hardware_concurrency());
    const int per_worker_threads = std::max(1, static_cast<int>(hardware) / workers);
    std::atomic<std::size_t> next{0};
    auto run_one = [&](WhisperSession& asr, std::size_t index) {
        WhisperDecodeOptions decode;
        decode.beam_size = 1;
        decode.token_timestamps = true;
        if (workers > 1) decode.num_threads = per_worker_threads;
        decode.stop = stop;
        AsrResult result;
        std::string error;
        const auto key = options.asr_cache_dir.empty() ? std::string{} :
            asr_cache_key(clips[index], options.whisper_model, "zh", asr.backend_name(), decode);
        bool ok = !key.empty() && load_asr_cache(options.asr_cache_dir, key, result);
        if (!ok) {
            ok = asr.transcribe(clips[index], "zh", result, error, decode);
            if (ok && !key.empty() && !stop.stop_requested()) save_asr_cache(options.asr_cache_dir, key, result);
        }
        results[index].ok = ok;
        results[index].result = std::move(result);
        results[index].error = std::move(error);
        if (ok && on_done) on_done(index, results[index].result);
    };

    if (workers < 2) {
        for (std::size_t i = 0; i < clips.size() && !stop.stop_requested(); ++i)
            run_one(pool.at(0), i);
        return results;
    }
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

// Whisper 有时在相邻窗口间切换简繁，归一化仅用于验证，不改写源文本。
std::string match_script(std::string_view text) {
    auto normalized = clean_for_match(text);
#if defined(_WIN32)
    const auto wide = voc::utf8_to_wide(normalized);
    if (!wide.empty()) {
        std::wstring mapped(wide.size(), L'\0');
        const int n = LCMapStringEx(L"zh-CN", LCMAP_SIMPLIFIED_CHINESE, wide.data(), static_cast<int>(wide.size()),
                                    mapped.data(), static_cast<int>(mapped.size()), nullptr, nullptr, 0);
        if (n > 0) return voc::wide_to_utf8(mapped.substr(0, n));
    }
#endif
    return normalized;
}

// CTC 标签对应音节中的一帧。只能在上一句末字与下一句首字之间的低能量段落刀。
std::optional<std::int64_t> interline_pause(std::span<const float> audio, double left, double right) {
    constexpr int hop = 80;  // 5 ms
    const auto first = std::max(0LL, std::llround(left * 16000));
    const auto last = std::min<long long>(audio.size(), std::llround(right * 16000));
    std::optional<std::int64_t> result;
    auto start = first;
    for (auto i = first; i <= last; i += hop) {
        double sum = 0;
        if (i + hop <= last) {
            for (auto k = i; k < i + hop; ++k) sum += audio[k] * audio[k];
            if (sum < hop * .006 * .006) continue;
        }
        if (i - start >= 10 * hop) {
            const auto center = (start + i) / 2;
            // 句末发音后的第一处停顿，避免把下一句的笑声、吸气或语气词带入上一句。
            if (i - start >= 16 * hop) return (center * 3 + 1) / 2;
            if (!result) result = (center * 3 + 1) / 2;
        }
        start = i + hop;
    }
    return result;
}

// 对漏句和低分连段做局部强制对齐。借入左右各一句作为锚点，外边界固定。
// 一次验证整个区间，避免向旧切点之间直接插入新句造成重叠或时间倒序。
void recover_script(AlignV5Result& v5, const std::vector<std::string>& blocks, const CtcAligner& aligner,
                    const std::vector<float>& audio, const std::vector<SpeechIsland>& islands,
                    const EnergyTrace& trace, const std::vector<float>& vad, const AlignV5Options& scoring,
                    AsrContextPool& pool, const Options& options, std::stop_token stop, const Events& events,
                    std::map<int, std::string>& review) {
    const int count = static_cast<int>(blocks.size());
    std::vector<const AlignedSegmentV5*> original(count);
    for (const auto& seg : v5.segments) original.at(seg.index) = &seg;
    std::vector<std::pair<int, int>> ranges;
    for (int i = 0; i < count; ++i) {
        if (original[i] && original[i]->quality.decision == Decision::Accepted) continue;
        const int a = std::max(0, i - 1), b = std::min(count - 1, i + 1);
        if (ranges.empty() || ranges.back().second < a) ranges.emplace_back(a, b);
        else ranges.back().second = b;
    }

    std::map<int, AlignedSegmentV5> replacements;
    for (auto [a, b] : ranges) {
        if (stop.stop_requested()) return;
        if (b - a >= 120) continue;  // 60 s 的局部模型窗，不为超长失配段分配转写任务
        const auto start = a == 0 ? 0 : original[a]->start;
        const auto end = b == count - 1 ? static_cast<std::int64_t>(audio.size() * 3 / 2) : original[b]->end;
        if (end - start < (b - a + 1) * kSampleRate / 4 || end - start > 60LL * kSampleRate) continue;
        std::vector<std::string> targets;
        for (int j = a; j <= b; ++j) targets.push_back(match_script(blocks[j]));
        const auto spans = aligner.align_sequence(targets, audio, double(start) / kSampleRate,
                                                  double(end) / kSampleRate, stop);
        if (spans.size() != targets.size()) continue;
        if (!options.diagnostics_path.empty())
            for (std::size_t j = 0; j < spans.size(); ++j)
                emit(events, Level::Info, std::format("  标签 {} {:.3f}–{:.3f} {}/{}", a + j + 1,
                     spans[j].begin, spans[j].end, spans[j].supported, spans[j].labels));
        std::vector<std::int64_t> edges{start};
        for (std::size_t j = 1; j < spans.size(); ++j) {
            auto cut = interline_pause(audio, spans[j - 1].end, spans[j].begin);
            if (!cut) {
                const auto mid = (spans[j - 1].end + spans[j].begin) * .5;
                cut = interline_pause(audio, std::max(spans[j - 1].begin, mid - .35),
                                      std::min(spans[j].end, mid + .55));
            }
            if (!cut) break;
            const int id = a + static_cast<int>(j);
            // 原切点已在同一停顿中时保持不动，包括尚未收录的下一句。
            if (original[id - 1]) {
                const auto old = original[id - 1]->end;
                const auto lo = std::min(old, *cut) * 2 / 3 - 160;
                const auto hi = std::max(old, *cut) * 2 / 3 + 160;
                if (lo >= 0 && hi <= static_cast<std::int64_t>(audio.size()) && hi - lo < 16000 &&
                    std::all_of(audio.begin() + lo, audio.begin() + hi, [](float x) { return std::abs(x) < .015f; }))
                    cut = old;
            }
            edges.push_back(*cut);
        }
        if (edges.size() != spans.size()) {
            emit(events, Level::Info, std::format("  原文 {}–{} 缺少可靠停顿，保留原区间", a + 1, b + 1));
            continue;
        }
        edges.push_back(end);
        if (a == 0) edges.front() = std::max<std::int64_t>(0, SliceProject::sample(spans.front().begin - .4));
        if (b == count - 1) edges.back() = std::min<std::int64_t>(end, SliceProject::sample(spans.back().end + .4));
        std::vector<std::vector<float>> clips;
        for (std::size_t k = 0; k < spans.size(); ++k) {
            const auto lo = edges[k] * 2 / 3, hi = edges[k + 1] * 2 / 3;
            if (lo < 0 || hi > static_cast<std::int64_t>(audio.size()) || hi - lo < 4000 || hi - lo > 16 * 16000)
                break;
            clips.emplace_back(audio.begin() + lo, audio.begin() + hi);
        }
        if (clips.size() != spans.size()) continue;
        auto checks = run_parallel_asr(pool, options, clips, stop, events);
        if (checks.size() != spans.size() || !std::ranges::all_of(checks, &AsrJobResult::ok)) continue;
        // 原稿可能把只说了一次的话写了两遍。两段都缺失、分开都不合格时，再听完整范围。
        // 只有合起来恰好命中一遍才保留前一个段号，不复用同一段音频。
        std::vector<bool> duplicate(spans.size(), false);
        for (std::size_t k = 1; k < spans.size(); ++k) {
            if (duplicate[k - 1] || targets[k - 1] != targets[k] || original[a + k - 1] || original[a + k] ||
                coverage_ratio(targets[k], match_script(checks[k - 1].result.text)) >= scoring.review_text ||
                coverage_ratio(targets[k], match_script(checks[k].result.text)) >= scoring.review_text) continue;
            auto combined = clips[k - 1];
            combined.insert(combined.end(), clips[k].begin(), clips[k].end());
            if (combined.size() > 16 * 16000) continue;
            auto merged = run_parallel_asr(pool, options, {combined}, stop, events);
            if (!merged.front().ok || match_script(merged.front().result.text) != targets[k]) continue;
            clips[k - 1] = std::move(combined);
            checks[k - 1] = std::move(merged.front());
            edges[k] = edges[k + 1];
            duplicate[k] = true;
        }
        AlignV5Result proposal;
        for (std::size_t k = 0; k < spans.size(); ++k) {
            if (duplicate[k]) continue;
            const int id = a + static_cast<int>(k);
            auto& seg = proposal.segments.emplace_back();
            seg.index = id;
            seg.text = blocks[id];
            seg.recognized_text = checks[k].result.text;
            seg.start = edges[k];
            seg.end = edges[k + 1];
            auto& q = seg.quality;
            q.text = static_cast<float>(coverage_ratio(targets[k], match_script(checks[k].result.text)));
            q.ctc_available = true;
            const bool merged = k + 1 < duplicate.size() && duplicate[k + 1];
            q.ctc = merged ? float(spans[k].supported + spans[k + 1].supported) / (spans[k].labels + spans[k + 1].labels)
                           : float(spans[k].supported) / spans[k].labels;
            // 重新统计候选范围内的真实 VAD 证据。旧的漏句没有岛索引，不能让它继承零分。
            double speech = 0;
            int active = 0;
            for (std::size_t p = 0; p + 160 <= clips[k].size(); p += 160) {
                double sum = 0;
                for (auto t = p; t < p + 160; ++t) sum += clips[k][t] * clips[k][t];
                if (sum < 160 * .01 * .01) continue;
                const auto frame = (static_cast<std::size_t>(seg.start * 2 / 3) + p + 80) / 512;
                speech += frame < vad.size() ? vad[frame] : std::min(1.0, std::sqrt(sum / 160) * 20);
                ++active;
            }
            q.vad = active ? static_cast<float>(speech / active) : 0.f;
            for (int u = 0; u < static_cast<int>(islands.size()); ++u) {
                if (islands[u].end <= SliceProject::seconds(seg.start) ||
                    islands[u].start >= SliceProject::seconds(seg.end)) continue;
                if (seg.island_first < 0) seg.island_first = u;
                seg.island_last = u;
            }
        }
        if (proposal.segments.empty()) continue;
        rescore_alignment(proposal, blocks, islands, trace, vad.empty() ? nullptr : &vad, scoring);
        bool safe = true;
        int gained = 0;
        for (const auto& seg : proposal.segments) {
            const auto* old = original[seg.index];
            const auto& q = seg.quality;
            const bool trusted = old && old->quality.decision == Decision::Accepted;
            if (trusted && (q.decision != Decision::Accepted || q.text + .15f < old->quality.text)) safe = false;
            if (!trusted && q.decision == Decision::Accepted) ++gained;
            if (!old) {
                // 短句可能全部落在 CTC 的 blank 峰内。只有无外扩转写逐字相等、VAD 支持，
                // 且有足够字符区分单字语气声时，才用独立识别作为替代证据。
                const auto k = seg.index - a;
                const bool exact = count_chars(targets[k]) >= 4 && q.vad >= .8f &&
                                   targets[k] == match_script(checks[k].result.text);
                if (q.text < options.recover_missed_text || (q.ctc < .25f && !exact)) safe = false;
            }
            if (!options.diagnostics_path.empty())
                emit(events, Level::Info, std::format("  候选 {} {:.3f}–{:.3f} ASR {:.2f} CTC {:.2f} 时长 {:.2f} VAD {:.2f} {}",
                    seg.index + 1, SliceProject::seconds(seg.start), SliceProject::seconds(seg.end), q.text,
                    q.ctc, q.duration, q.vad, q.decision == Decision::Accepted ? "通过" : "复核"));
        }
        if (!safe || gained == 0) continue;
        emit(events, Level::Info, std::format("  原文 {}–{} 联合对齐，新增通过 {} 句", a + 1, b + 1, gained));
        for (auto& seg : proposal.segments) {
            const auto* old = original[seg.index];
            if (!old || old->quality.decision != Decision::Accepted)
                review[seg.index] = "原文联合对齐回收，请连听核对";
            replacements.emplace(seg.index, std::move(seg));
        }
    }
    if (replacements.empty()) return;
    AlignV5Result updated;
    updated.extra_islands = v5.extra_islands;
    for (int i = 0; i < count; ++i) {
        if (replacements.contains(i)) updated.segments.push_back(std::move(replacements.at(i)));
        else if (original[i]) updated.segments.push_back(*original[i]);
        else updated.unmatched_blocks.push_back(i);
    }
    rescore_alignment(updated, blocks, islands, trace, vad.empty() ? nullptr : &vad, scoring);
    v5 = std::move(updated);
}

// 段级转写带上下文，即使切断尾字也可能得到高分。只对疑似断尾的相邻句，
// 用不带上下文的两个独立片段核对新边界。无法确认的切点保留，并在编辑器提示。
void review_tails(std::vector<AlignedSegmentV5>& segments,
                  const std::vector<float>& audio16, AsrContextPool& pool, const Options& options,
                  std::stop_token stop, const Events& events, std::map<int, std::string>& review) {
    constexpr std::int64_t step = 160;  // 10 ms
    const auto limit = static_cast<std::int64_t>(audio16.size());
    auto power = [&](std::int64_t offset) {
        double sum = 0;
        for (auto i = offset; i < offset + step; ++i) sum += audio16[i] * audio16[i];
        return sum / step;
    };
    for (std::size_t i = 1; i < segments.size() && !stop.stop_requested(); ++i) {
        auto& l = segments[i - 1];
        auto& r = segments[i];
        if (l.end != r.start || r.index != l.index + 1 || l.index < 0)
            continue;
        const auto from = l.start * 2 / 3, at = l.end * 2 / 3, to = r.end * 2 / 3;
        if (from < 0 || to > limit || at - from < 50 * step || to - at < 80 * step) continue;
        const bool voiced = power(at - step) > .00016 && power(at) > .00016;
        const auto comma = l.text.rfind("，");
        const bool isolated = comma != std::string::npos && l.quality.text < .85f &&
                              count_chars(clean_for_match(l.text.substr(comma + 3))) == 1;
        if (!voiced && !isolated) continue;
        review[l.index] = review[r.index] = voiced ? "切点处有人声，请连听尾音" : "句末单字归属待核对";
        // 只跨过一个短音节，遇到第一处稳定停顿就停止搜索。
        std::int64_t onset = at, quiet = 0;
        while (onset < at + 15 * step && power(onset) < .00016) onset += step;
        if (onset >= at + 15 * step) continue;
        std::int64_t candidate = 0;
        for (auto t = onset; t < at + 75 * step; t += step) {
            if (power(t) < .000025) {
                if (!quiet) quiet = t;
            } else if (quiet && t - quiet >= 14 * step) {
                candidate = (quiet + t) / 2;
                break;
            } else quiet = 0;
        }
        if (!candidate && quiet && at + 75 * step - quiet >= 14 * step)
            candidate = (quiet + at + 75 * step) / 2;
        if (!candidate || candidate + 50 * step > to || quiet - onset < 5 * step) continue;
        std::vector<std::vector<float>> clips;
        clips.emplace_back(audio16.begin() + from, audio16.begin() + candidate);
        clips.emplace_back(audio16.begin() + candidate, audio16.begin() + to);
        const auto parts = run_parallel_asr(pool, options, clips, stop, events);
        if (!parts[0].ok || !parts[1].ok) continue;
        const auto left = clean_for_match(l.text), right = clean_for_match(r.text);
        const auto heard = clean_for_match(parts[0].result.text);
        const double a = coverage_ratio(left, heard);
        const double b = coverage_ratio(right, clean_for_match(parts[1].result.text));
        const bool tail = !left.empty() && heard.ends_with(take_last_chars(left, 1));
        if (a + 1e-5 < l.quality.text || b + 1e-5 < r.quality.text || b < options.v5_review_text ||
            (!tail && !(isolated && a >= .8 && a > l.quality.text + .15)) || a < options.v5_review_text)
            continue;
        emit(events, Level::Info, std::format("  双侧复核 {:.3f}s → {:.3f}s，文本覆盖 {:.2f}/{:.2f}",
                                             double(at) / 16000, double(candidate) / 16000, a, b));
        l.end = r.start = candidate * 3 / 2;
        l.recognized_text = parts[0].result.text;
        r.recognized_text = parts[1].result.text;
        l.quality.text = static_cast<float>(a);
        r.quality.text = static_cast<float>(b);
        review[l.index] = review[r.index] = "尾字已按两侧转写调整，请连听确认";
    }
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
        const auto& editor = options.editor;
        const bool editing = editor.pcm && editor.character == character;
        std::string source_error;
        const auto source = editing ? Source{editor.media, editor.transcript} : find_source(source_dir, character, source_error);
        if (!source_error.empty()) {
            emit(events, Level::Warning, character + "：" + source_error);
            ++summary.failed;
            continue;
        }
        std::map<int, std::string> skipped;
        const auto exclude = [&](std::string_view why, int index, const std::string& line) {
            if (editing) skipped[index] = std::format("原文 {} · {} · {}", index + 1, why, line);
        };
        if (source.media.empty() || source.text.empty()) {
            emit(events, Level::Warning, std::format("{}：缺少媒体文件或台词文本，跳过", character));
            ++summary.failed;
            continue;
        }

        try {
            emit(events, Level::Stage, std::format("=== {} ===", character));
            AudioBuffer decoded;
            if (!editing) decoded = decode_audio(source.media, kSampleRate);
            const auto& mono = editing ? editor.pcm->mono : decoded.mono;
            const double seconds = SliceProject::seconds(mono.size());
            emit(events, Level::Info, std::format("  音频 {:.1f}s（{} Hz 单声道）", seconds, kSampleRate));
            AudioBuffer audio16;
            if (!options.vad_model.empty() || use_asr) {
                audio16.mono = mono;
                resample_sinc(audio16, 16000);
            }

            const std::string text = voc::read_text_file(source.text);
            const auto blocks = split_blocks(text);
            summary.blocks += static_cast<int>(blocks.size());
            if (blocks.empty()) throw std::runtime_error("台词文本为空：" + source.text);
            emit(events, Level::Info, std::format("  文本 {} 字 / {} 段", voc::utf8_count(text), blocks.size()));

            EnergyParams energy_params;
            energy_params.sample_rate = kSampleRate;
            energy_params.prefer_cuda = options.use_cuda;
            const auto trace = analyze_energy(mono, energy_params);

            // 语音岛：优先 Silero VAD（神经，能区分音乐/呼吸），否则退回能量法
            VadOptions vad_options;
            vad_options.padding = options.vad_padding;
            vad_options.min_gap = options.vad_min_gap;
            vad_options.min_speech = options.vad_min_speech;
            std::vector<SpeechIsland> islands;
            std::vector<float> vad_probs;
            if (!options.vad_model.empty()) {
                std::string vad_error;
                if (inference::speech_probabilities(options.vad_model, audio16.mono, vad_probs, vad_error)) {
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
            std::map<int, std::string> review, recognized;
            std::set<int> verified_speech;
            if (use_asr) {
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
                        : asr_cache_key(audio16.mono, options.whisper_model, "zh", asr->backend_name(), decode);
                bool from_cache = !cache_key.empty() && load_asr_cache(options.asr_cache_dir, cache_key, result);
                if (from_cache) {
                    emit(events, Level::Info, std::format("  转写命中缓存：{} tokens", result.tokens.size()));
                } else {
                    if (!asr->transcribe(audio16.mono, "zh", result, error, decode))
                        throw std::runtime_error("whisper 转写失败：" + error);
                    if (!stop.stop_requested() && !cache_key.empty()) save_asr_cache(options.asr_cache_dir, cache_key, result);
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
                        const int target = auto_asr_workers(*asr, options, seconds,
                                                            islands.size() + 8, events);
                        asr_pool = std::make_unique<AsrContextPool>(*asr, options, events);
                        if (asr->using_gpu() && target > 1)
                            asr_pool->ensure_gpu_extras(target - 1);
                    }
                    // —— 逐岛转写：给 DP 提供准确的文本证据（替代"全档转写按 token 中点切片"）——
                    std::vector<std::string> island_texts;
                    if (use_asr && options.island_asr && asr && asr_pool && !islands.empty()) {
                        island_texts.resize(islands.size());
                        std::vector<std::vector<float>> island_clips;
                        std::vector<std::size_t> island_job_indices;
                        island_clips.reserve(islands.size());
                        island_job_indices.reserve(islands.size());
                        for (std::size_t island_index = 0; island_index < islands.size(); ++island_index) {
                            const auto& island = islands[island_index];
                            const double a = std::max(0.0, island.start - 0.08);
                            const double b = std::min(audio16.seconds(), island.end + 0.08);
                            const auto sa = static_cast<std::size_t>(std::llround(a * 16000.0));
                            const auto sb = std::min<std::size_t>(audio16.mono.size(),
                                                                  static_cast<std::size_t>(std::llround(b * 16000.0)));
                            if (sb <= sa + 1600) continue;
                            island_clips.emplace_back(audio16.mono.begin() + static_cast<std::ptrdiff_t>(sa),
                                                      audio16.mono.begin() + static_cast<std::ptrdiff_t>(sb));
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
                    std::unique_ptr<CtcAligner> aligner;
                    // —— CTC 强制对齐精修（作用于所有 matched 段，必须在决策过滤之前）——
                    if (!options.ctc_model.empty() && !options.ctc_vocab.empty() &&
                        (v5.segments.size() > 1 || options.recover_missed)) {
                        CtcAlignOptions ctc_options;
                        ctc_options.model_path = options.ctc_model;
                        ctc_options.vocab_path = options.ctc_vocab;
                        std::string ctc_error;
                        aligner = CtcAligner::load(ctc_options, ctc_error);
                        if (!aligner) {
                            emit(events, Level::Warning, "  CTC 精修不可用：" + ctc_error);
                        } else if (v5.segments.size() > 1) {
                            emit(events, Level::Info, aligner->using_gpu()
                                ? "  CTC 边界精修：GPU（gsv_gpu.dll）"
                                : "  CTC 边界精修：CPU");
                            const std::size_t count = v5.segments.size();
                            // 第一遍：逐刀独立精修（不能用「下一段的 end」当上界——v5 的下一段 end 本身可能就是错的）
                            std::vector<std::int64_t> cuts(count, 0);
                            std::vector<char> refined_flag(count, 0);
                            for (std::size_t i = 0; i < count; ++i) cuts[i] = v5.segments[i].end;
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
                            // 预测用的时长约束可能把已找到的静音中点拉回人声中。保留可信候选，
                            // 待相邻两刀均已确定后再复核，不把修正量传播到后面的预测窗口。
                            std::vector<std::int64_t> quiet_candidates(count, -1);
                            const auto power = [&](std::int64_t center) {
                                constexpr int radius = kSampleRate * 15 / 1000;
                                if (center < radius || center + radius > static_cast<std::int64_t>(mono.size()))
                                    return 0.0;
                                double sum = 0;
                                for (auto p = center - radius; p < center + radius; ++p) sum += mono[p] * mono[p];
                                return sum / (2 * radius);
                            };
                            double prev_cut = static_cast<double>(v5.segments.front().start) / kSampleRate;
                            for (std::size_t i = 0; !skip_refine && i + 1 < count; ++i) {
                                const auto& cur = v5.segments[i];
                                if (v5.segments[i + 1].index != cur.index + 1) {
                                    prev_cut = static_cast<double>(cuts[i]) / kSampleRate;
                                    continue;
                                }
                                if (cur.index < 0 || static_cast<std::size_t>(cur.index + 1) >= blocks.size()) continue;
                                const double expected = expected_duration_of(cur.index);
                                const double predicted = prev_cut + expected;
                                const auto boundary = aligner->refine_boundary(
                                    blocks[static_cast<std::size_t>(cur.index)],
                                    blocks[static_cast<std::size_t>(cur.index + 1)], audio16.mono, predicted);
                                if (!boundary.ok || boundary.fallback) {
                                    if (boundary.ok) ++fallback;
                                    prev_cut = static_cast<double>(cuts[i]) / kSampleRate;
                                    continue;
                                }
                                // 用期望时长夹住，避免吸到相邻的静音上（塌缩或跨句）
                                const double snapped = std::clamp(boundary.snapped, prev_cut + 0.45 * expected,
                                                                  prev_cut + 2.2 * expected);
                                cuts[i] = static_cast<std::int64_t>(std::llround(snapped * kSampleRate));
                                if (options.segment_asr && snapped != boundary.snapped &&
                                    std::abs(snapped - boundary.snapped) <= .7 && boundary.silence_width >= .06 &&
                                    boundary.tail_labels > 0 && boundary.head_labels > 0) {
                                    const auto candidate = std::llround(boundary.snapped * kSampleRate);
                                    const double here = power(cuts[i]);
                                    if (here > .00016 && power(candidate) < here / 16)
                                        quiet_candidates[i] = candidate;
                                }
                                refined_flag[i] = 1;
                                prev_cut = snapped;
                            }
                            for (std::size_t i = 0; i + 1 < count; ++i) {
                                const auto candidate = quiet_candidates[i];
                                const auto left = i == 0 ? v5.segments.front().start : cuts[i - 1];
                                if (candidate < left + kSampleRate / 4 || candidate > cuts[i + 1] - kSampleRate / 4)
                                    continue;
                                emit(events, Level::Info, std::format("  CTC 避开人声 {:.3f}s → {:.3f}s",
                                     double(cuts[i]) / kSampleRate, double(candidate) / kSampleRate));
                                cuts[i] = candidate;
                            }
                            // 第二遍：单调化（相邻切点至少隔 50ms），再写回
                            for (std::size_t i = 1; i < count; ++i) {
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
                                if (i + 1 < count) v5.segments[i + 1].start = cuts[i];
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

                        }
                    }
                    // —— 段级转写：用精修后的边界单独转写每一段，替换掉"全档切片"的文本证据 ——
                    if (use_asr && options.segment_asr && asr && !v5.segments.empty()) {
                        std::vector<double> before;
                        std::vector<double> after;
                        std::vector<std::vector<float>> segment_clips;
                        std::vector<std::size_t> segment_job_indices;
                        std::vector<double> segment_starts;
                        std::vector<double> segment_ends;
                        for (std::size_t segment_index = 0; segment_index < v5.segments.size(); ++segment_index) {
                            const auto& seg = v5.segments[segment_index];
                            if (seg.index < 0 || static_cast<std::size_t>(seg.index) >= blocks.size()) continue;
                            const double start = static_cast<double>(seg.start) / kSampleRate;
                            const double end = static_cast<double>(seg.end) / kSampleRate;
                            // 短片段容易被 whisper 吞字/重复，给它更多上下文（<=2s 的段用 0.45s）
                            const double pad = (end - start) < 2.0
                                                   ? std::max(options.segment_asr_pad, 0.45)
                                                   : options.segment_asr_pad;
                            const double a = std::max(0.0, start - pad);
                            const double b = std::min(audio16.seconds(), end + pad);
                            const auto sa = static_cast<std::size_t>(std::llround(a * 16000.0));
                            const auto sb = std::min<std::size_t>(audio16.mono.size(),
                                                                  static_cast<std::size_t>(std::llround(b * 16000.0)));
                            if (sb <= sa + 800) continue;
                            segment_clips.emplace_back(audio16.mono.begin() + static_cast<std::ptrdiff_t>(sa),
                                                       audio16.mono.begin() + static_cast<std::ptrdiff_t>(sb));
                            segment_job_indices.push_back(segment_index);
                            segment_starts.push_back(start);
                            segment_ends.push_back(end);
                        }
                        std::atomic<int> stream_done{0};
                        auto on_segment_done = [&](std::size_t job, const AsrResult& heard) {
                            if (!events.partial) return;
                            const std::size_t segment_index = segment_job_indices[job];
                            const auto& seg = v5.segments[segment_index];
                            PartialCut partial;
                            partial.start = segment_starts[job];
                            partial.end = segment_ends[job];
                            partial.text = heard.text;
                            partial.source_block = seg.index + 1;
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
                            seg.recognized_text = segment_results[job].result.text;
                            before.push_back(seg.quality.text);
                            seg.quality.text = static_cast<float>(std::clamp(similarity, 0.0, 1.0));
                            after.push_back(seg.quality.text);
                        }
                        if (!after.empty()) {
                            emit(events, Level::Info,
                                 std::format("  段级转写 {} 段：文本相似度 median {:.2f}（全档切片口径 {:.2f}）",
                                             after.size(), median_of(after), median_of(before)));
                            review_tails(v5.segments, audio16.mono, *asr_pool, options, stop, events, review);
                            need_rescore = true;
                        }
                    }
                    if (need_rescore)
                        voc::vocsp::rescore_alignment(v5, blocks, islands, trace,
                                                      vad_probs.empty() ? nullptr : &vad_probs, v5_options);
                    if (aligner && options.recover_missed && asr_pool && std::getenv("VOC_CTC_SKIP") == nullptr &&
                        !stop.stop_requested())
                        recover_script(v5, blocks, *aligner, audio16.mono, islands, trace, vad_probs, v5_options,
                                       *asr_pool, options, stop, events, review);
                    // 保留原有 V5 决策。用边界两侧的段级覆盖率、邻段分差和人声证据增加人工复核提示。
                    if (editing) {
                        for (std::size_t j = 1; j < v5.segments.size(); ++j) {
                            const auto& l = v5.segments[j - 1];
                            const auto& r = v5.segments[j];
                            if (r.start - l.end > kSampleRate * .3) continue;
                            const bool abrupt = std::abs(l.quality.text - r.quality.text) > .3f;
                            const bool short_line = std::min(l.end - l.start, r.end - r.start) < kSampleRate * 1.5;
                            const bool uncertain = std::min(l.quality.text, r.quality.text) < options.v5_review_text;
                            const bool speech = std::min(l.quality.boundary, r.quality.boundary) < .35f;
                            if (!abrupt && !speech && !uncertain && !short_line) continue;
                            const auto reason = speech ? "边界疑似切入人声" : abrupt ? "邻句文本分差较大" :
                                                uncertain ? "邻句覆盖不足" : "短句连读";
                            const auto message = std::format("{}，请连听前后句", reason);
                            review.try_emplace(l.index, message);
                            review.try_emplace(r.index, message);
                        }
                    }
                    if (!options.diagnostics_path.empty())
                        voc::append_text_file(options.diagnostics_path, describe_alignment(v5));
                    emit(events, Level::Info,
                         std::format("  B v5：{} 段，未匹配台词 {}，初始多余语音岛 {}，平均对齐置信 {:.2f}",
                                     v5.segments.size(), v5.unmatched_blocks.size(), v5.extra_islands,
                                     v5.mean_alignment));
                    segments.reserve(v5.segments.size());
                    for (int index : v5.unmatched_blocks)
                        if (index >= 0 && index < static_cast<int>(blocks.size())) exclude("疑似漏句", index, blocks[index]);
                    int rejected = 0, reviewed = 0;
                    for (const auto& seg : v5.segments) {
                        // 决策分档落地：rejected 不入库；严格模式下 review 也不入库
                        if (seg.quality.decision == Decision::Rejected ||
                            (options.strict_quality && seg.quality.decision == Decision::Review)) {
                            const auto reason = std::ranges::contains(seg.quality.flags, "duration_outlier") ?
                                "语音时长偏离预估" : seg.quality.decision == Decision::Rejected ?
                                "对齐未通过" : "高质量模式过滤";
                            exclude(reason, seg.index, seg.text);
                            ++rejected;
                            continue;
                        }
                        if (seg.quality.decision == Decision::Review) {
                            ++reviewed;
                            review.try_emplace(seg.index, std::format("对齐待复核，文本相似度 {:.2f}", seg.quality.text));
                        }
                        if (options.recover_missed && options.segment_asr && seg.quality.decision == Decision::Accepted &&
                            seg.quality.text >= .85f && seg.quality.vad >= .7f)
                            verified_speech.insert(seg.index);
                        if (editing && !seg.recognized_text.empty())
                            recognized.emplace(seg.index, seg.recognized_text);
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

            // 转写只参与对齐与打分。写回时用源段号取原文，保留标点、大小写和重复台词。
            for (auto& segment : segments) segment.text = blocks.at(segment.index);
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
                if (segment.end <= segment.start) { exclude("区间无效", segment.index, segment.text); continue; }

                if (segment.confidence < options.min_confidence) {
                    exclude("置信度偏低", segment.index, segment.text);
                    ++summary.skipped_low_confidence;
                    emit(events, Level::Warning,
                         std::format("  跳过（置信度 {:.2f}）：{}", segment.confidence, segment.text.substr(0, 20)));
                    continue;
                }

                const auto first = static_cast<std::size_t>(SliceProject::sample(std::clamp(segment.start, 0.0, seconds)));
                const auto last = static_cast<std::size_t>(SliceProject::sample(std::clamp(segment.end, 0.0, seconds)));
                if (last <= first) { exclude("区间无效", segment.index, segment.text); continue; }
                std::vector<float> chunk(mono.begin() + static_cast<std::ptrdiff_t>(first),
                                         mono.begin() + static_cast<std::ptrdiff_t>(last));
                if (static_cast<double>(chunk.size()) < options.min_seconds * kSampleRate) {
                    exclude("时长过短", segment.index, segment.text);
                    ++summary.skipped_short;
                    continue;
                }

                // 质量闸门：削波 / 静音占比 / 信噪比 / 音量
                QualityOptions quality_options;
                quality_options.min_snr_db = options.min_snr_db;
                quality_options.verify_dense_speech = verified_speech.contains(segment.index);
                const auto quality = measure_quality(chunk, kSampleRate, quality_options);
                if (quality.used_pause_noise) {
                    emit(events, Level::Info, std::format("  原文 {} 密集语音，停顿复测信噪比 {:.1f} dB",
                                                         segment.index + 1, quality.snr_db));
                    review.try_emplace(segment.index, "密集对白，信噪比按停顿复测，请听底噪");
                }
                if (!quality.ok) {
                    exclude(quality.reason, segment.index, segment.text);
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
                    write_wav(voc::path_join(slice_dir, "source.wav"), chunk, kSampleRate);
                    voc::write_text_file(voc::path_join(slice_dir, "source.txt"), segment.text + "\n");
                    voc::write_text_file(voc::path_join(slice_dir, "from.txt"),
                                         from_text(character, voc::path_filename(source.media), first, last,
                                                   tag.emotion, tag.scene, segment.confidence, segment.index + 1));
                    if (editing) {
                        SliceCut cut;
                        cut.start = SliceProject::seconds(first);
                        cut.end = SliceProject::seconds(last);
                        cut.source_block = segment.index + 1;
                        cut.text = segment.text;
                        if (auto it = recognized.find(segment.index); it != recognized.end())
                            cut.recognized_text = std::move(it->second);
                        cut.confidence = segment.confidence;
                        if (review.contains(segment.index)) cut.review_reason = review.at(segment.index);
                        summary.cuts.push_back(std::move(cut));
                    }
                    ++summary.voices;
                    continue;
                }

                voc::ensure_directory(voice_dir);

                const auto info = tvlib::profile::write_profile(chunk, options.hop, options.offset, voc::path_join(voice_dir, "profile.pt"));
                write_wav(voc::path_join(voice_dir, "source.wav"), chunk, kSampleRate);
                voc::write_text_file(voc::path_join(voice_dir, "source.txt"), segment.text + "\n");
                voc::write_text_file(voc::path_join(voice_dir, "from.txt"),
                                     from_text(character, voc::path_filename(source.media), first, last,
                                               tag.emotion, tag.scene, segment.confidence, segment.index + 1) +
                                     std::format("valid_samples={}\npadding_samples={}\n", chunk.size(), info.padding_samples));

                std::string verify_error;
                if (!tvlib::profile::verify_profile(voc::path_join(voice_dir, "profile.pt"), info.frames, verify_error)) {
                    ++summary.failed;
                    summary.errors.push_back(name + "：" + verify_error);
                    emit(events, Level::Error, "  profile 校验失败：" + name + " (" + verify_error + ")");
                } else {
                    ++summary.voices;
                }
            }
            if (editing && !stop.stop_requested()) {
                std::vector<bool> present(blocks.size(), false);
                for (const auto& cut : summary.cuts)
                    if (cut.source_block > 0) present.at(cut.source_block - 1) = true;
                // 漏掉的短句可能落入相邻的已收录区间。原文段号不连续时，两边都需要连听。
                for (auto& cut : summary.cuts) {
                    const auto i = static_cast<std::size_t>(cut.source_block - 1);
                    if (i >= present.size()) continue;
                    if ((i > 0 && !present[i - 1]) || (i + 1 < present.size() && !present[i + 1])) {
                        if (!cut.review_reason.empty()) cut.review_reason += "。";
                        cut.review_reason += "相邻原文未收录，请连听检查串句";
                    }
                }
                for (int i = 0; i < static_cast<int>(blocks.size()); ++i) {
                    if (present[i]) continue;
                    if (!skipped.contains(i)) exclude("未匹配", i, blocks[i]);
                    summary.excluded.push_back(std::move(skipped.at(i)));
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
