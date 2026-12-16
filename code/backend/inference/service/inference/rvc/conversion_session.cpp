#include <windows.h>

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "rvc_item_events.h"
#include "backend/compute/rvc/contracts/rvc_offline_rules.h"
import std;
import rvc.index;
import rvc.io.format;
import voc.inference.service.rvc;
import voc.inference.service.rvc.rules;
import voc.rvc.backend;
import voc.inference.service.rvc.cache;
import voc.foundation.paths;
import voc.foundation.text;

namespace voc {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// 取值或抛出错误字符串（接口返回 std::expected）
template<class T>
T unwrap(std::expected<T, std::string> value, const std::string& what) {
    if (!value) throw std::runtime_error(what + "：" + value.error());
    return std::move(*value);
}

// UTF-8 路径 ↔ std::filesystem::path（中文路径必须走 u8string，不能用 ANSI 解释）
std::string to_utf8_path(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.c_str()), text.size());
}

std::string lower_extension(const std::filesystem::path& path) {
    std::string ext = to_utf8_path(path.extension());
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext;
}

/// 批量转换支持的输入扩展名（与 RVC CLI、变声页对话框一致）。
bool is_supported_batch_input(const std::filesystem::path& path) {
    const std::string ext = lower_extension(path);
    return rvc_batch_input_supported(ext);
}

// —— 输出格式规格（项目合同枚举；实际编码在推理后端）——
struct OutputFormatSpec {
    rvc::io::AudioFormat format = rvc::io::AudioFormat::Wav;
    int wav_bits = 16;
    const char* extension = ".wav";
    const char* label = "WAV 16-bit";
};

OutputFormatSpec format_spec(int code) {
    switch (code) {
    case 1: return {rvc::io::AudioFormat::Wav, 24, ".wav", "WAV 24-bit"};
    case 2: return {rvc::io::AudioFormat::Wav, 32, ".wav", "WAV 32-bit float"};
    case 3: return {rvc::io::AudioFormat::Flac, 16, ".flac", "FLAC"};
    case 4: return {rvc::io::AudioFormat::Mp3, 16, ".mp3", "MP3"};
    case 5: return {rvc::io::AudioFormat::M4a, 16, ".m4a", "M4A"};
    default: return {};
    }
}

/// 收集批量输入并做整批预检（R03）：目录批处理使用源版的 <stem>.<fmt>，递归时保留相对子目录；
/// 任一输出命中任一输入、或批内重名（自动追加 _2、_3…）由纯规则 plan_rvc_batch_outputs 决定，
/// 冲突时在开始推理前抛出，整批不写任何文件。
voc::RvcBatchPlan collect_batch_jobs(const RvcOptions& options) {
    namespace fs = std::filesystem;
    const fs::path input_dir = to_path(options.input_wav);
    std::error_code ec;
    if (options.input_files.empty() && !fs::is_directory(input_dir, ec)) {
        throw std::runtime_error("批量输入不是目录：" + options.input_wav);
    }
    if (options.output_dir.empty()) {
        throw std::runtime_error("批量转换缺少输出目录（--out-dir）");
    }
    const fs::path output_dir = to_path(options.output_dir);
    if (fs::exists(output_dir, ec) && !fs::is_directory(output_dir, ec)) {
        throw std::runtime_error("批量输出路径已存在且不是目录：" + options.output_dir);
    }
    std::vector<std::pair<fs::path, fs::path>> files;   // (file, relative_parent)
    if (!options.input_files.empty()) {
        for (const auto& path : options.input_files) files.emplace_back(to_path(path), fs::path{});
    } else if (options.recursive) {
        for (auto it = fs::recursive_directory_iterator(
                     input_dir, fs::directory_options::skip_permission_denied, ec);
             it != fs::recursive_directory_iterator(); it.increment(ec)) {
            if (ec) break;
            if (!it->is_regular_file(ec)) continue;
            if (!is_supported_batch_input(it->path())) continue;
            const auto relative = fs::relative(it->path(), input_dir, ec);
            files.emplace_back(it->path(), ec ? fs::path{} : relative.parent_path());
        }
    } else {
        for (auto it = fs::directory_iterator(
                     input_dir, fs::directory_options::skip_permission_denied, ec);
             it != fs::directory_iterator(); it.increment(ec)) {
            if (ec) break;
            if (!it->is_regular_file(ec)) continue;
            if (is_supported_batch_input(it->path())) files.emplace_back(it->path(), fs::path{});
        }
    }
    if (files.empty()) {
        throw std::runtime_error(
            "目录里没有受支持的音频文件（wav/flac/mp3/m4a/aac/wma/mp4）：" + options.input_wav);
    }
    std::sort(files.begin(), files.end(),
        [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
    files.erase(std::unique(files.begin(), files.end()), files.end());

    const std::string output_ext = format_spec(options.output_format).extension;
    std::vector<voc::RvcBatchSource> sources;
    sources.reserve(files.size());
    for (const auto& [file, relative_parent] : files) {
        sources.push_back(voc::RvcBatchSource{to_utf8_path(file), to_utf8_path(relative_parent)});
    }
    auto plan = voc::plan_rvc_batch_outputs(std::span<const voc::RvcBatchSource>(sources), options.output_dir,
                                            output_ext, options.overwrite);
    if (!plan) throw std::runtime_error(plan.error());
    return std::move(*plan);
}

rvc_backend::OfflineBackendRequest make_backend_request(const RvcOptions& options) {
    rvc_backend::OfflineBackendRequest request;
    request.rvc_root = options.rvc_root;
    request.model_path = options.model_path;
    request.index_path = options.index_path;
    request.f0_method = options.f0_method;
    request.pitch = options.pitch;
    request.index_rate = options.index_rate;
    request.protect = options.protect;
    request.rms_mix = options.rms_mix;
    request.resample_sr = options.resample_sr;
    request.sid = options.sid;
    request.output_format = options.output_format;
    request.bitrate_kbps = options.bitrate_kbps;
    request.use_cuda = options.use_cuda;
    request.automatic_device = options.automatic_device;
    request.use_directml = options.use_directml;
    request.device_index = options.device_index;
    request.use_fp16 = options.use_fp16;
    request.fp16_mode = options.fp16_mode;
    request.x_pad = options.x_pad;
    request.x_query = options.x_query;
    request.x_center = options.x_center;
    request.x_max = options.x_max;
    request.seed = options.seed;
    return request;
}

} // namespace

struct RvcConversionSession::Cache {
    inference::ConversionKey key;
    // 真正持有模型/索引/精度与执行状态的对象属于推理后端；服务只保留项目元数据。
    std::unique_ptr<rvc_backend::OfflineBackend> backend;
    int target_sample_rate = 48000;
    int speaker_count = 0;
    bool model_has_f0 = true;
    bool dml_active = false;
    bool cuda = false;
    bool fp16 = false;
    int device_index = 0;
    // 设备档默认切段参数（来自后端 load；不是上一次请求覆盖后的值）。
    int x_pad = 1;
    int x_query = 6;
    int x_center = 38;
    int x_max = 41;
    RvcExecutionDevice actual_device;
    std::vector<rvc_backend::OfflineSpeaker> speakers;
};

RvcConversionSession::RvcConversionSession() = default;
RvcConversionSession::~RvcConversionSession() = default;

void RvcConversionSession::clear() {
    // 后端析构按原 clear 顺序释放模型，并在曾加载 CUDA 模型时归还缓存显存。
    cache_.reset();
}

RvcOutcome RvcConversionSession::run(RvcOptions options, const RvcConversionEvents& events) {
    struct Cancelled {};
    const auto started = Clock::now();
    RvcOutcome outcome;
    bool batch_mode = false;
    const auto cancelled = [&] { return events.cancelled && events.cancelled(); };
    const auto push_line = [&](const std::string& message, int level) {
        if (events.log) events.log(message, level);
    };
    const auto push_progress = [&](float fraction, const std::string& stage) {
        if (events.progress) events.progress(fraction, stage);
    };
    const auto fail = [&](std::string message) {
        outcome.ok = false;
        outcome.error = std::move(message);
        push_line("RVC 失败：" + outcome.error, 4);
    };

    try {
        auto backend_request = make_backend_request(options);
        // —— 设备/精度决策由推理后端完成（分配探测、自动/显式回退语义不在服务层）——
        auto plan_result = rvc_backend::resolve_offline_device(backend_request, push_line);
        if (!plan_result) throw std::runtime_error(plan_result.error());
        const auto plan = std::move(*plan_result);
        options.use_cuda = backend_request.use_cuda;
        options.device_index = backend_request.device_index;
        push_line("[audit] 精度：" + plan.precision_mode_name + " → " + plan.precision_reason, 3);

        // —— 索引解析（官方 infer/cli.py::resolve_index + get_index_path_from_model）——
        std::string resolved_index_path;
        if (options.index_rate > 0.0F) {
            if (!options.index_path.empty()) {
                const std::filesystem::path explicit_path =
                    rvc::index::resolve_added_index_path(to_path(options.index_path));
                if (!path_exists(to_utf8_path(explicit_path))) {
                    throw std::runtime_error("索引不存在：" + to_utf8_path(explicit_path) +
                                             "（需指向 added_*.index；trained 名会自动替换成 added）");
                }
                resolved_index_path = to_utf8_path(explicit_path);
                push_line("索引（显式）：" + resolved_index_path, 1);
            } else {
                rvc::index::IndexMatchOptions match_options;
                match_options.roots =
                    rvc::index::default_index_roots(to_path(options.rvc_root), to_path(options.model_path));
                match_options.speaker_id = options.sid;
                const auto match = rvc::index::find_matching_index(options.model_path, match_options);
                if (match.path.empty()) {
                    // 自动匹配未命中按官方语义不使用索引继续；显式缺失仍报错。
                    std::string roots_text;
                    for (const auto& root : match_options.roots) {
                        roots_text += "\n  - " + to_utf8_path(root);
                    }
                    push_line("[warn] 未找到与模型 " + path_filename(options.model_path) +
                                  "（experiment=\"" + match.experiment + "\"）和说话人 " +
                                  std::to_string(options.sid) +
                                  " 匹配的 added 索引，将不使用索引继续推理（检索已跳过）。已搜索：" +
                                  roots_text,
                              4);
                } else {
                    resolved_index_path = to_utf8_path(match.path);
                    push_line("[audit] 索引：自动匹配 → " + resolved_index_path +
                                  "（experiment=" + match.experiment + "）",
                              3);
                }
            }
        } else if (!options.index_path.empty()) {
            push_line("索引率 0：忽略已选索引（官方 resolve_index 语义）", 3);
        }

        // —— 模型加载（缓存命中则复用；实际模型缓存与设备/精度状态在后端对象内）——
        std::string device_tag = plan.use_cuda ? "cuda" : plan.use_directml ?
            (options.automatic_device ? "dml-auto" : "dml") : "cpu";
        if (plan.use_directml && options.f0_method == "rmvpe") device_tag += "-rmvpe";
        const std::string precision_tag = plan.use_fp16 ? "fp16" : "fp32";
        const auto key = inference::conversion_key(options.rvc_root, options.model_path, resolved_index_path,
                                                   device_tag, options.device_index, precision_tag);
        if (!cache_ || cache_->key != key) {
            push_progress(0.02F, "释放旧模型");
            clear();
            if (cancelled()) throw Cancelled{};

            auto backend = std::make_unique<rvc_backend::OfflineBackend>();
            auto loaded = backend->load(backend_request, plan, resolved_index_path, push_line, push_progress);
            if (!loaded) throw std::runtime_error(loaded.error());
            auto info = std::move(*loaded);
            auto cache = std::make_unique<Cache>();
            cache->key = key;
            cache->backend = std::move(backend);
            cache->target_sample_rate = info.target_sample_rate;
            cache->speaker_count = info.speaker_count;
            cache->model_has_f0 = info.model_has_f0;
            cache->dml_active = info.dml_active;
            cache->cuda = info.cuda;
            cache->fp16 = info.fp16;
            cache->device_index = options.device_index;
            cache->x_pad = info.x_pad;
            cache->x_query = info.x_query;
            cache->x_center = info.x_center;
            cache->x_max = info.x_max;
            cache->speakers = std::move(info.speakers);
            if (info.dml_active) {
                cache->actual_device = RvcExecutionDevice{RvcExecutionBackend::DirectMl, options.device_index};
            } else if (info.cuda) {
                cache->actual_device = RvcExecutionDevice{RvcExecutionBackend::Cuda, options.device_index};
            } else {
                cache->actual_device = RvcExecutionDevice{RvcExecutionBackend::Cpu, 0};
            }
            // 精度标签：DirectML fp32 / CUDA fp16 / CUDA fp32 / CPU fp32（审计行）。
            const std::string precision_label = info.dml_active ? "DirectML fp32" :
                info.cuda ? (info.fp16 ? "CUDA fp16" : "CUDA fp32") : "CPU fp32";
            push_line("[audit] 模型就绪 · 采样率 " + std::to_string(info.target_sample_rate) + " · " +
                          precision_label,
                      3);
            cache_ = std::move(cache);
        } else {
            push_progress(0.55F, "复用已加载模型");
            push_line("复用已加载模型（换音频不重新加载）", 0);
        }

        if (cancelled()) throw Cancelled{};

        // —— 说话人 ID 校验（项目元数据）——
        {
            const auto& speakers = cache_->speakers;
            std::vector<std::int64_t> declared_ids;
            declared_ids.reserve(speakers.size());
            for (const auto& entry : speakers) declared_ids.push_back(entry.id);
            if (auto valid = validate_rvc_speaker_id(options.sid, cache_->speaker_count, declared_ids); !valid) {
                throw std::runtime_error(valid.error());
            }
        }

        // R02：面向用户的审计日志按“本次请求”的有效值输出（f0 / x_* 覆盖与设备档默认 / sid / 实际输出采样率）；
        // 缓存复用（命中）时同样反映本次请求，而不是首次加载时固化的参数。
        const voc::RvcChunkProfile chunk_defaults{cache_->x_pad, cache_->x_query, cache_->x_center, cache_->x_max};
        const voc::RvcEffectivePipelineOptions effective =
            voc::rvc_effective_pipeline_options(options, cache_->model_has_f0, chunk_defaults);
        const std::string effective_f0_method = effective.f0_method;
        const int output_sample_rate =
            voc::rvc_effective_output_sample_rate(cache_->target_sample_rate, effective.resample_sr);
        push_line("[audit] 本次请求：f0 " + effective_f0_method +
                      " · 切段 x_pad=" + std::to_string(effective.x_pad) +
                      " x_query=" + std::to_string(effective.x_query) +
                      " x_center=" + std::to_string(effective.x_center) +
                      " x_max=" + std::to_string(effective.x_max) +
                      " · 说话人 " + std::to_string(options.sid) +
                      " · 输出采样率 " + std::to_string(output_sample_rate) + " Hz",
                  3);

        // 单文件/批量共用的单文件处理：解码 → 16k → 峰值归一化 → 推理 → 写输出。
        // base/span：该文件在整体进度区间里的起点与占比（批量时按文件数均分）。
        // 返回输出音频时长（秒）；失败抛异常（批量模式下由调用方收集，不中断整批）。
        auto process_one = [&](const std::string& input_path, const std::string& output_path, float base,
                               float span) -> float {
            push_progress(base + span * 0.02F, "读取音频");
            auto audio = unwrap(cache_->backend->load_audio(input_path), "读取输入音频");
            {
                std::string ext = path_extension(input_path);
                for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                push_line("输入：" + (ext.empty() ? std::string("音频") : ext) + "，"
                        + std::to_string(audio.sample_rate) + " Hz，"
                        + std::to_string(audio.samples.size()) + " 采样",
                        0);
            }
            if (cancelled()) throw Cancelled{};

            if (audio.sample_rate != 16000) {
                push_progress(base + span * 0.14F, "重采样到 16 kHz");
                audio = unwrap(cache_->backend->resample_input(audio), "输入重采样");
                push_line("已重采样到 16 kHz", 0);
            }

            // 官方 vc_single：16k 后按峰值归一化，峰值 > 0.95 才衰减。
            {
                auto normalized = cache_->backend->normalize_input_peak(audio, 0.95);
                const double peak_before = normalized.peak_before;
                audio = std::move(normalized.audio);
                if (peak_before > 0.95) {
                    char line[96];
                    std::snprintf(line, sizeof(line), "输入峰值 %.3f > 0.95，已按官方口径归一化",
                        peak_before);
                    push_line(line, 0);
                }
            }

            if (cancelled()) throw Cancelled{};

            push_progress(base + span * 0.28F, "推理中（大段音频需要数十秒）");
            auto converted = cache_->backend->convert(audio, backend_request, push_line);
            if (!converted) throw std::runtime_error(converted.error());
            const int out_sr = converted->sample_rate;
            push_progress(base + span * 0.92F, "写输出音频");

            if (cancelled()) throw Cancelled{};

            if (!output_path.empty()) {
                // 批量产物可能保留多级相对子目录（--recursive），必须递归创建。
                const std::string parent = path_parent(output_path);
                if (!parent.empty()) {
                    std::error_code directory_error;
                    std::filesystem::create_directories(to_path(parent), directory_error);
                }
            }
            const OutputFormatSpec output_spec = format_spec(options.output_format);
            if (auto saved = rvc_backend::write_host_audio_file(
                    output_path, converted->samples, out_sr, output_spec.format,
                    output_spec.wav_bits, options.bitrate_kbps);
                !saved) {
                throw std::runtime_error("写输出音频：" + saved.error());
            }
            return converted->audio_seconds;
        };

        const bool batch = options.batch || !options.input_files.empty() || std::filesystem::is_directory(to_path(options.input_wav));
        {
            const OutputFormatSpec output_spec = format_spec(options.output_format);
            std::string format_line = std::string("[audit] 输出格式：") + output_spec.label;
            if (output_spec.format == rvc::io::AudioFormat::Mp3 ||
                output_spec.format == rvc::io::AudioFormat::M4a) {
                format_line += "，码率 " + std::to_string(options.bitrate_kbps) + " kbps";
            }
            format_line += std::string("（扩展名 ") + output_spec.extension + "）";
            push_line(format_line, 3);
        }
        if (options.seed >= 0) {
            push_line("[audit] 随机种子 = " + std::to_string(options.seed) + "（每个文件推理前重置）", 3);
        }

        if (!batch) {
            // —— 单文件（行为与改造前一致）——
            push_line("[audit] 开始推理：音高 " + std::to_string(options.pitch) + " 半音 · f0 "
                    + effective_f0_method + " · 索引率 " + std::to_string(options.index_rate)
                    + " · 保护 " + std::to_string(options.protect)
                    + " · RMS 混合 " + std::to_string(options.rms_mix),
                    3);
            const float seconds = process_one(options.input_wav, options.output_wav, 0.58F, 0.40F);
            outcome.ok = true;
            outcome.out_path = options.output_wav;
            outcome.audio_seconds = seconds;
            outcome.batch_total = 1;
            outcome.batch_ok = 1;
            outcome.out_paths.push_back(options.output_wav);
            push_line("完成：" + options.output_wav, 5);
        } else {
            // —— 目录/多选批处理（模型只加载一次；整批预检先行；单项失败不中断整批）——
            const auto plan = collect_batch_jobs(options);
            batch_mode = true;
            for (const auto& rename : plan.renames) push_line("[warn] " + rename, 3);
            outcome.batch = true;
            const std::size_t total = plan.items.size();
            outcome.batch_total = static_cast<int>(total);
            push_line("批量转换：" + std::to_string(total) + " 个文件 → " + options.output_dir
                    + (options.recursive ? "（递归子目录）" : "")
                    + (options.overwrite ? "，覆盖已存在" : "，跳过已存在"),
                    1);
            push_line("[audit] 开始推理：音高 " + std::to_string(options.pitch) + " 半音 · f0 "
                    + effective_f0_method + " · 索引率 " + std::to_string(options.index_rate)
                    + " · 保护 " + std::to_string(options.protect)
                    + " · RMS 混合 " + std::to_string(options.rms_mix),
                    3);
            for (std::size_t i = 0; i < total; ++i) {
                if (cancelled()) throw Cancelled{};
                const voc::RvcBatchItem& job = plan.items[i];
                const std::string prefix =
                    "(" + std::to_string(i + 1) + "/" + std::to_string(total) + ") ";
                const float base = 0.58F + 0.40F * static_cast<float>(i) / static_cast<float>(total);
                const float span = 0.40F / static_cast<float>(total);
                if (rvc_batch_should_skip_existing(options.overwrite, path_exists(job.output))) {
                    ++outcome.batch_skipped;
                    push_line(prefix + "跳过（输出已存在）：" + job.output, 3);
                    voc::notify_rvc_item_observer(voc::RvcItemEvent{i, &job.input, &job.output, 1, nullptr});
                } else {
                    try {
                        // 防御性保留：整批预检已保证输出不命中任何输入；这里再核对一次当前项。
                        std::error_code identity_error;
                        if (std::filesystem::equivalent(to_path(job.input), to_path(job.output), identity_error))
                            throw std::runtime_error("输出路径指向输入音频，请选择其他输出目录");
                        const float seconds = process_one(job.input, job.output, base, span);
                        ++outcome.batch_ok;
                        outcome.audio_seconds += seconds;
                        outcome.out_paths.push_back(job.output);
                        if (outcome.out_path.empty()) outcome.out_path = job.output;
                        push_line(prefix + "完成：" + path_filename(job.input) + " → " + job.output, 0);
                        voc::notify_rvc_item_observer(voc::RvcItemEvent{i, &job.input, &job.output, 0, nullptr});
                    } catch (const std::exception& error) {
                        ++outcome.batch_failed;
                        const std::string reason = error.what();
                        outcome.failures.push_back(job.input + "：" + reason);
                        push_line(prefix + "失败：" + job.input + "：" + reason, 4);
                        voc::notify_rvc_item_observer(voc::RvcItemEvent{i, &job.input, &job.output, 2, &reason});
                    }
                }
                push_progress(0.58F + 0.40F * static_cast<float>(i + 1) / static_cast<float>(total),
                    "批量转换 " + std::to_string(i + 1) + "/" + std::to_string(total));
                if (total >= 10 && (i + 1) % std::max<std::size_t>(1, total / 10) == 0) {
                    push_line("进度 " + std::to_string(i + 1) + "/" + std::to_string(total)
                            + "：成功 " + std::to_string(outcome.batch_ok) + "，跳过 "
                            + std::to_string(outcome.batch_skipped) + "，失败 "
                            + std::to_string(outcome.batch_failed),
                            1);
                }
            }
            {
                char line[192];
                std::snprintf(line, sizeof(line), "汇总：共 %d 个文件，成功 %d，跳过 %d，失败 %d",
                    outcome.batch_total, outcome.batch_ok, outcome.batch_skipped, outcome.batch_failed);
                push_line(line, outcome.batch_failed == 0 ? 5 : 4);
            }
            outcome.ok = outcome.batch_failed == 0;
        }

        push_progress(1.0F, "完成");
    } catch (const Cancelled&) {
        outcome.cancelled = true;
    } catch (const std::exception& error) {
        fail(error.what());
    } catch (...) {
        fail("未知异常");
    }
    outcome.elapsed_seconds = seconds_since(started);
    // 实际设备只描述本次运行真实完成的工作：单文件必须成功写出；批量必须至少一个文件真实完成。
    const bool actual_device_known = cache_ != nullptr;
    RvcExecutionDevice actual_device;
    if (cache_ != nullptr) actual_device = cache_->actual_device;
    outcome.device = rvc_outcome_device_token(outcome.ok, outcome.batch, outcome.batch_ok,
                                              actual_device_known, actual_device);
    // R04：单文件模式的逐项事件（成功/失败各 1 项；批量项已在循环内逐项通知）。观察者只在当前线程有效。
    if (!batch_mode) {
        if (outcome.ok) {
            voc::notify_rvc_item_observer(voc::RvcItemEvent{0, &options.input_wav, &options.output_wav, 0, nullptr});
        } else if (!outcome.cancelled) {
            voc::notify_rvc_item_observer(voc::RvcItemEvent{0, &options.input_wav, &options.output_wav, 2, &outcome.error});
        }
    }
    return outcome;
}

} // namespace voc
