#include "rvc_train/rvc_train_runner.h"
#include "rvc_train/rvc_train_gpu_api.h"

#include "core/fsutil.h"
#include "core/text.h"

#include "tools/vocsp/audio_source.h"
#include "tools/vocsp/wav_io.h"

#include "rvc/core/precision.hpp"
#include "rvc/index/index_naming.hpp"
#include "rvc/index/index_writer.hpp"
#include "rvc/io/checkpoint.hpp"
#include "rvc/train/base_model.hpp"
#include "rvc/train/dataset.hpp"
#include "rvc/train/trainer.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <windows.h>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <regex>
#include <string>
#include <vector>

namespace {

using RvcTrainGpuRunFn = VocRvcTrainGpuRunFn;

RvcTrainGpuRunFn load_rvc_train_gpu_run() {
    static const RvcTrainGpuRunFn fn = []() -> RvcTrainGpuRunFn {
        std::vector<std::string> candidates;
        if (const char* env = std::getenv("VOC_RVC_TRAIN_GPU_DLL"); env != nullptr && *env != '\0')
            candidates.emplace_back(env);
        candidates.push_back(voc::path_join(voc::exe_directory(), "rvc_train_gpu.dll"));
        for (const std::string& candidate : candidates) {
            if (!voc::path_exists(candidate)) continue;
            HMODULE module = LoadLibraryW(voc::to_path(candidate).c_str());
            if (module == nullptr) continue;
            auto run = reinterpret_cast<RvcTrainGpuRunFn>(GetProcAddress(module, "voc_rvc_train_gpu_run"));
            if (run != nullptr) return run;
            FreeLibrary(module);
        }
        return nullptr;
    }();
    return fn;
}

} // namespace

namespace voc {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

bool is_media_container(const std::string& path) {
    const std::string ext = path_extension(path);
    return ext == ".mp4" || ext == ".mkv" || ext == ".m4a" || ext == ".mp3" || ext == ".aac" || ext == ".mov"
           || ext == ".flv" || ext == ".webm";
}

struct ModelMeta {
    int sample_rate = 48000;
    int if_f0 = 1;
    std::string version = "v2";
    std::string layout_note;   // 官方 download 布局推断说明（savee 布局时为空）
    bool download_layout = false;
};

ModelMeta read_model_meta(const std::string& path) {
    ModelMeta meta;
    auto checkpoint = rvc::io::load_checkpoint(path);
    if (!checkpoint) return meta;
    // P1-3：支持官方 download 布局（{'model': ...}，无 config、float16），从权重推断
    // version/sr/f0/config；savee 布局直接读 metadata。归一化失败时回退旧 metadata 逻辑。
    auto info = rvc::train::normalize_training_base(*checkpoint, path);
    if (info) {
        meta.sample_rate = static_cast<int>(info->sample_rate);
        meta.if_f0 = static_cast<int>(info->if_f0);
        meta.version = info->version;
        meta.layout_note = info->layout_note;
        meta.download_layout = info->download_layout;
        return meta;
    }
    const auto get_int = [&](const char* key) -> int64_t {
        const auto it = checkpoint->metadata.find(key);
        if (it == checkpoint->metadata.end()) return -1;
        try {
            return it->second.as_int();
        } catch (...) {
            return -1;
        }
    };
    const auto get_string = [&](const char* key) -> std::string {
        const auto it = checkpoint->metadata.find(key);
        if (it == checkpoint->metadata.end()) return {};
        try {
            return it->second.as_string();
        } catch (...) {
            return {};
        }
    };
    if (const int64_t sr = get_int("sr"); sr > 0) meta.sample_rate = static_cast<int>(sr);
    if (const int64_t f0 = get_int("f0"); f0 >= 0) meta.if_f0 = static_cast<int>(f0);
    if (const std::string version = get_string("version"); !version.empty()) meta.version = version;
    return meta;
}

// ============================================================================
// faiss index 工作流辅助（对齐官方 train/train_index.py）
// ============================================================================

// 官方 get_index_path_from_model 用 experiment_name = 模型名去掉 _e<N>_s<N> 后缀；
// 我们训练导出的模型名同样去掉该后缀，保证 added_..._<exp>_<version>.index 能被官方
// get_index_path_from_model 的 "standard_match"（含 "_<exp>_v1|v2"）命中。
std::string index_experiment_name(const std::string& model_path) {
    static const std::regex suffix(R"(_e[0-9]+_s[0-9]+$)", std::regex::icase);
    const std::string stem = path_stem(model_path);
    return std::regex_replace(stem, suffix, "");
}

// 官方 savee 的 version 只有 v1/v2；底模 metadata 缺失/未知时训练链默认 v2。
std::string index_version_string(const ModelMeta& meta) { return meta.version == "v1" ? "v1" : "v2"; }

bool equals_ignore_case(const std::string& lhs, const std::string& rhs) {
    if (lhs.size() != rhs.size()) return false;
    for (size_t i = 0; i < lhs.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(lhs[i])) != std::tolower(static_cast<unsigned char>(rhs[i]))) {
            return false;
        }
    }
    return true;
}

// 在目录中找匹配官方命名的最新 added/trained 索引。
//   speaker_id = nullopt：官方 target_speaker_id is None 语义，只匹配**不带** _spkidN 的文件；
//   speaker_id 有值：只匹配 _spkid<N> 相同的文件（官方逐说话人分支）。
// 返回绝对/相对路径字符串（空 = 没有）。
std::string find_matching_index(const std::string& directory, const std::string& experiment, const std::string& version,
                                bool want_trained, std::optional<int64_t> speaker_id,
                                std::filesystem::file_time_type current_features) {
    if (directory.empty() || !is_directory(directory)) return {};
    std::error_code error;
    std::string best;
    std::filesystem::file_time_type best_time{};
    bool has_best = false;
    for (const auto& entry : std::filesystem::directory_iterator(to_path(directory), error)) {
        if (error) break;
        if (!entry.is_regular_file()) continue;
        const auto filename = entry.path().filename().u8string();
        const std::string name(filename.begin(), filename.end());
        if (path_extension(name) != ".index") continue;
        const auto parsed = rvc::index::parse_ivf_index_name(name);
        if (!parsed.has_value() || parsed->trained != want_trained) continue;
        if (parsed->speaker_id != speaker_id) continue;
        if (!equals_ignore_case(parsed->experiment, experiment)) continue;
        if (!equals_ignore_case(parsed->version, version)) continue;
        const auto modified = entry.last_write_time(error);
        if (error) { error.clear(); continue; }
        if (modified < current_features) continue;
        if (!has_best || modified > best_time) {
            has_best = true;
            best_time = modified;
            best = path_join(directory, name);
        }
    }
    return best;
}

// 硬链接（Windows os.link 等价）；跨卷/权限不允许时回退为拷贝。目标存在则先删。
bool link_or_copy_file(const std::string& source, const std::string& target, std::string& error) {
    const auto source_path = to_path(source);
    const auto target_path = to_path(target);
    std::error_code remove_error;
    std::filesystem::remove(target_path, remove_error);
    std::error_code link_error;
    std::filesystem::create_hard_link(source_path, target_path, link_error);
    if (!link_error) return true;
    std::error_code copy_error;
    std::filesystem::copy_file(source_path, target_path, std::filesystem::copy_options::overwrite_existing, copy_error);
    if (copy_error) {
        error = copy_error.message();
        return false;
    }
    return true;
}

// 官方 link_added_index：把 added 索引硬链接到外部索引目录（Windows os.link；失败回退拷贝），
// 目标名 <exp>_<added_name>。失败只记日志、不影响训练结果。
bool link_index_outside(const std::string& added_path, const std::string& outside_root, const std::string& experiment,
                        std::string& error) {
    auto linked = rvc::index::link_external_index(to_path(added_path), to_path(outside_root), to_path(experiment));
    if (!linked) error = linked.error();
    return linked.has_value();
}

// ---- 断点续训 / 梯度裁剪：训练页会话开关 + ckpt 目录推导 ----
std::atomic<bool> g_rvc_train_resume_enabled{true};
std::atomic<bool> g_rvc_train_grad_clip_enabled{false};

// ckpt 目录 = <输出目录>/ckpt_<时间戳>。时间戳沿用输出模型名里的 rvc_<stamp>；
// 解析不到时退回 "run"（同一输出目录仍稳定）。
std::string derive_checkpoint_dir(const std::string& output_model) {
    std::string stamp = path_stem(output_model);
    const std::string prefix = "rvc_";
    if (stamp.rfind(prefix, 0) == 0) stamp = stamp.substr(prefix.size());
    if (stamp.empty()) stamp = "run";
    std::string parent = path_parent(output_model);
    if (parent.empty()) parent = ".";
    return path_join(parent, "ckpt_" + stamp);
}

// —— 跨重启续训定位 ——
// 每次训练用独立的 ckpt_<时间戳>/ 目录，但在输出目录留一个 ckpt_latest.txt 指针
// （3 行：ckpt 目录 / 素材路径 / 底模路径）。下次同配置训练时若指针存在且素材+底模
// 匹配、目录里已有 G_*.pth，就沿用该目录续训；否则新建时间戳目录。这样「中断→重开
// 应用→再训练」也能自动续上，同时不会误读其它素材/底模的检查点。
std::string ckpt_pointer_path(const std::string& output_model) {
    return path_join(path_parent(output_model), "ckpt_latest.txt");
}

bool has_generator_checkpoint(const std::string& dir) {
    if (!is_directory(dir)) return false;
    for (const auto& entry : list_directory(dir)) {
        if (entry.directory) continue;
        if (entry.name.rfind("G_", 0) == 0 && entry.name.size() > 4 &&
            entry.name.substr(entry.name.size() - 4) == ".pth") {
            return true;
        }
    }
    return false;
}

std::string read_pointer_line(std::ifstream& stream) {
    std::string line;
    std::getline(stream, line);
    while (!line.empty() && (line.back() == '\r')) line.pop_back();
    return line;
}

std::string choose_checkpoint_dir(const RvcTrainOptions& options) {
    const std::string preferred = options.checkpoint_dir.empty()
                                      ? derive_checkpoint_dir(options.output_model)
                                      : options.checkpoint_dir;
    if (!options.resume) return preferred;
    const std::string pointer = ckpt_pointer_path(options.output_model);
    if (!path_exists(pointer)) return preferred;
    std::ifstream stream(to_path(pointer));
    if (!stream) return preferred;
    const std::string dir = read_pointer_line(stream);
    const std::string media = read_pointer_line(stream);
    const std::string base = read_pointer_line(stream);
    // 只在「同一素材 + 同一底模」时沿用旧 ckpt 目录，避免串到别的训练。
    if (dir.empty() || media != options.media_path || base != options.base_model) return preferred;
    if (!has_generator_checkpoint(dir)) return preferred;
    return dir;
}

void write_ckpt_pointer(const std::string& output_model, const std::string& checkpoint_dir,
                        const std::string& media_path, const std::string& base_model) {
    std::ofstream stream(to_path(ckpt_pointer_path(output_model)), std::ios::trunc);
    if (!stream) return;
    stream << checkpoint_dir << "\n" << media_path << "\n" << base_model << "\n";
}

}  // namespace

bool rvc_train_resume_enabled() { return g_rvc_train_resume_enabled.load(std::memory_order_relaxed); }
void set_rvc_train_resume_enabled(bool enabled) { g_rvc_train_resume_enabled.store(enabled); }
bool rvc_train_grad_clip_enabled() { return g_rvc_train_grad_clip_enabled.load(std::memory_order_relaxed); }
void set_rvc_train_grad_clip_enabled(bool enabled) { g_rvc_train_grad_clip_enabled.store(enabled); }

bool rvc_train_cuda_available() { return torch::cuda::is_available(); }

std::string rvc_train_device_info() {
    std::string devices;
    const auto count = static_cast<int>(torch::cuda::device_count());
    for (int i = 0; i < count; ++i) {
        const auto card = rvc::core::query_cuda_device(i);
        if (!card.available) continue;
        if (!devices.empty()) devices += '\n';
        devices += std::format("CUDA {} · {} · {:.2f} GiB", i, card.name, card.total_memory_gb);
    }
    return devices.empty() ? "当前可用设备为 CPU" : devices;
}

RvcTrainRunner::RvcTrainRunner() = default;

RvcTrainRunner::~RvcTrainRunner() {
    stop_.request_stop();
    if (thread_.joinable()) thread_.join();
}

bool RvcTrainRunner::start(RvcTrainOptions options) {
    if (running_.load(std::memory_order_acquire)) return false;
    if (thread_.joinable()) thread_.join();
    // 训练页的两个会话开关是 UI 的权威值：续训关闭 = 不读/不写 ckpt；梯度裁剪关闭 = 官方口径（0）。
    options.resume = options.resume && rvc_train_resume_enabled();
    if (!rvc_train_grad_clip_enabled()) options.grad_clip = 0.0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        lines_.clear();
        diagnostics_ = {};
        progress_ = RvcTrainProgress{};
        has_progress_ = false;
        outcome_ = RvcTrainOutcome{};
        has_outcome_ = false;
    }
    stop_ = std::stop_source{};
    running_.store(true, std::memory_order_release);
    thread_ = std::thread([this, opts = std::move(options)]() mutable {
        run(std::move(opts), stop_.get_token());
    });
    return true;
}

void RvcTrainRunner::cancel() {
    stop_.request_stop();
}

const char* rvc_train_stage_name(RvcTrainStage stage) {
    switch (stage) {
    case RvcTrainStage::Preprocess: return "预处理";
    case RvcTrainStage::Features: return "提取特征";
    case RvcTrainStage::Model: return "训练模型";
    case RvcTrainStage::Index: return "构建索引";
    default: return "一键训练";
    }
}

std::string rvc_prepared_manifest(const std::string& dataset_dir) {
    const auto staged = path_join(dataset_dir, "dataset/manifest.json");
    const auto one_click = path_join(dataset_dir, "manifest.json");
    std::error_code staged_error;
    std::error_code one_click_error;
    auto staged_time = std::filesystem::last_write_time(to_path(staged), staged_error);
    std::error_code preprocess_error;
    const auto latest_preprocess = std::filesystem::last_write_time(
        to_path(path_join(dataset_dir, "preprocessed/manifest.json")), preprocess_error);
    if (!preprocess_error) {
        staged_time = std::max(staged_time, latest_preprocess);
        staged_error.clear();
    }
    const auto one_click_time = std::filesystem::last_write_time(to_path(one_click), one_click_error);
    return !staged_error && (one_click_error || staged_time >= one_click_time) ? staged : one_click;
}

std::string rvc_speaker_source_path(const std::string& dataset_dir) {
    return path_join(dataset_dir, "multispeaker_source.json");
}

void RvcTrainRunner::run(RvcTrainOptions options, std::stop_token token) {
    const auto started = Clock::now();
    RvcTrainOutcome outcome;
    outcome.stage = options.stage;
    const bool all = options.stage == RvcTrainStage::All;
    const bool preprocess = all || options.stage == RvcTrainStage::Preprocess;
    const bool extract = all || options.stage == RvcTrainStage::Features;
    const bool train_model = all || options.stage == RvcTrainStage::Model;
    const bool index_only = options.stage == RvcTrainStage::Index;
    auto finish = [&](bool ok, std::string error) {
        outcome.ok = ok;
        outcome.error = std::move(error);
        outcome.seconds = seconds_since(started);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            outcome_ = outcome;
            has_outcome_ = true;
        }
        running_.store(false, std::memory_order_release);
    };

#ifndef VOC_RVC_TRAIN_GPU_MODULE
    if (options.use_cuda) {
        if (RvcTrainGpuRunFn run_gpu = load_rvc_train_gpu_run()) {
            push_line("[GPU] 使用运行时模块 rvc_train_gpu.dll", 0);
            struct CallbackContext {
                RvcTrainRunner* self = nullptr;
                std::stop_token token;
            } context{this, token};
            const auto log_callback = [](void* user, const char* text, int level) {
                static_cast<CallbackContext*>(user)->self->push_line(text == nullptr ? "" : text, level);
            };
            const auto progress_callback = [](void* user, const char* stage, float fraction, int epoch, int epochs) {
                RvcTrainProgress progress;
                progress.stage = stage == nullptr ? "" : stage;
                progress.fraction = fraction;
                progress.epoch = epoch;
                progress.epochs = epochs;
                static_cast<CallbackContext*>(user)->self->push_progress(std::move(progress));
            };
            const auto loss_callback = [](void* user, long long step, float loss, float mel_loss) {
                static_cast<CallbackContext*>(user)->self->push_diagnostic(RvcTrainLossPoint{step, loss, mel_loss});
            };
            const auto cancel_callback = [](void* user) -> int {
                return static_cast<CallbackContext*>(user)->token.stop_requested() ? 1 : 0;
            };
            VocRvcTrainGpuOptions gpu_options{};
            gpu_options.media_path = options.media_path.c_str();
            gpu_options.dataset_dir = options.dataset_dir.c_str();
            gpu_options.assets_root = options.assets_root.c_str();
            gpu_options.base_model = options.base_model.c_str();
            gpu_options.discriminator_base = options.discriminator_base.c_str();
            gpu_options.output_model = options.output_model.c_str();
            gpu_options.epochs = options.epochs;
            gpu_options.batch_size = options.batch_size;
            gpu_options.learning_rate = options.learning_rate;
            gpu_options.max_segments = options.max_segments;
            gpu_options.min_seconds = options.min_seconds;
            gpu_options.max_seconds = options.max_seconds;
            gpu_options.max_minutes = options.max_minutes;
            gpu_options.use_cuda = options.use_cuda ? 1 : 0;
            gpu_options.all_cuda_devices = options.all_cuda_devices ? 1 : 0;
            gpu_options.f0_method = options.f0_method.c_str();
            gpu_options.save_every_epoch = options.save_every_epoch;
            gpu_options.save_latest = options.save_latest ? 1 : 0;
            gpu_options.save_weights = options.save_weights ? 1 : 0;
            gpu_options.amp_init_scale = options.amp_init_scale;
            gpu_options.amp_mode = options.amp_mode;
            gpu_options.n_process = options.n_process;
            gpu_options.feature_devices = options.feature_devices.c_str();
            gpu_options.pitch_devices = options.pitch_devices.c_str();
            gpu_options.dataset_mode = options.dataset_mode;
            gpu_options.single_speaker_id = options.single_speaker_id;
            gpu_options.use_gan = options.use_gan ? 1 : 0;
            gpu_options.build_index = options.build_index ? 1 : 0;
            gpu_options.index_nlist = options.index_nlist;
            gpu_options.hf_teacher = options.hf_teacher ? 1 : 0;
            gpu_options.hf_weight = options.hf_weight;
            gpu_options.official_slicer = options.official_slicer ? 1 : 0;
            gpu_options.index_skip_if_exists = options.index_skip_if_exists ? 1 : 0;
            gpu_options.index_reuse_trained = options.index_reuse_trained ? 1 : 0;
            gpu_options.index_precluster_threshold = options.index_precluster_threshold;
            gpu_options.index_precluster_clusters = options.index_precluster_clusters;
            gpu_options.index_precluster_max_iter = options.index_precluster_max_iter;
            gpu_options.index_precluster_tolerance = options.index_precluster_tolerance;
            gpu_options.index_save_total_features = options.index_save_total_features ? 1 : 0;
            gpu_options.outside_index_root = options.outside_index_root.c_str();
            gpu_options.index_legacy_alias = options.index_legacy_alias ? 1 : 0;
            gpu_options.checkpoint_dir = options.checkpoint_dir.c_str();
            gpu_options.resume = options.resume ? 1 : 0;
            gpu_options.grad_clip = options.grad_clip;
            gpu_options.use_amp = options.use_amp ? 1 : 0;
            gpu_options.cache_data_on_device = options.cache_data_on_device ? 1 : 0;
            gpu_options.cache_data_max_mb = options.cache_data_max_mb;
            gpu_options.stage = static_cast<int>(options.stage);
            char gpu_error[2048]{};
            char gpu_model[2048]{};
            char gpu_index[2048]{};
            char gpu_manifest[2048]{};
            char gpu_checkpoint[2048]{};
            int gpu_segments = 0;
            int gpu_speakers = 1;
            double gpu_seconds = 0.0;
            const int ok = run_gpu(&gpu_options, &context, log_callback, progress_callback, loss_callback,
                cancel_callback, gpu_error, static_cast<int>(sizeof(gpu_error)),
                gpu_model, static_cast<int>(sizeof(gpu_model)), gpu_index, static_cast<int>(sizeof(gpu_index)),
                gpu_manifest, static_cast<int>(sizeof(gpu_manifest)), gpu_checkpoint,
                static_cast<int>(sizeof(gpu_checkpoint)), &gpu_segments, &gpu_speakers, &gpu_seconds);
            if (ok != 0) {
                outcome.model_path = gpu_model;
                outcome.index_path = gpu_index;
                outcome.dataset_manifest = gpu_manifest;
                outcome.checkpoint_dir = gpu_checkpoint;
                outcome.segments = gpu_segments;
                outcome.speaker_count = gpu_speakers;
                outcome.seconds = gpu_seconds;
                finish(true, {});
                return;
            }
            if (token.stop_requested()) {
                outcome.cancelled = true;
                finish(false, "已取消");
                return;
            }
            push_line(std::string("RVC 训练 GPU 模块失败，回退 CPU：") +
                (gpu_error[0] == '\0' ? "未知错误" : gpu_error), 3);
        }
    }
#endif

    try {
        // —— 0. 输入检查 ——
        if (preprocess && (options.media_path.empty() || !path_exists(options.media_path))) {
            finish(false, "输入素材不存在：" + options.media_path);
            return;
        }
        if (extract && (options.assets_root.empty() || !is_directory(options.assets_root))) {
            finish(false, "RVC 包根目录无效：" + options.assets_root);
            return;
        }
        if (options.base_model.empty() || !path_exists(options.base_model)) {
            finish(false, "初始模型不存在：" + options.base_model);
            return;
        }
        ensure_directory(options.dataset_dir);
        if (!options.output_model.empty()) ensure_directory(path_parent(options.output_model));

        const std::string hubert_bin = path_join(path_join(options.assets_root, "assets/hubert_base"),
                                                 "pytorch_model.bin");
        const std::string hubert_cfg = path_join(path_join(options.assets_root, "assets/hubert_base"), "config.json");
        const std::string rmvpe_pt = path_join(path_join(options.assets_root, "assets/rmvpe"), "rmvpe.pt");
        if (extract && (!path_exists(hubert_bin) || !path_exists(hubert_cfg))) {
            finish(false, "RVC assets 不完整（需要 assets/hubert_base/pytorch_model.bin 和 config.json）");
            return;
        }

        // —— 训练精度/性能开关：探测实际 CUDA；AMP 默认走官方 get_training_dtype 自动规则 ——
        const bool cuda_available = torch::cuda::is_available();
        const bool use_cuda_actual = options.use_cuda && cuda_available;
        if (options.all_cuda_devices && torch::cuda::device_count() < 2)
            throw std::invalid_argument("同步多卡训练需要至少两张 CUDA 显卡");
        if (options.use_cuda && !cuda_available) {
            push_line("[audit] CUDA 不可用，训练回退 CPU（AMP 自动规则 → fp32；GPU 数据缓存关闭）", 3);
        }
        const std::string amp_mode_text =
            options.use_amp ? std::string("On(use_amp)")
                            : (options.amp_mode == 1
                                   ? std::string("On")
                                   : (options.amp_mode == 2
                                          ? std::string("Off")
                                          : std::string("Auto（官方 configs/config.py:21-66 "
                                                        "get_training_dtype：CUDA 且 SM>6.1、非 16 系、"
                                                        "显存>=4GiB → fp16，否则 fp32）")));
        push_line("[audit] 训练精度/性能：AMP=" + amp_mode_text +
                      " · GPU数据缓存=" + (options.cache_data_on_device ? "开" : "关") +
                      "（预算 " + std::to_string(options.cache_data_max_mb) + " MB）· 设备 " +
                      (use_cuda_actual ? "CUDA" : "CPU"),
                  3);

        const ModelMeta meta = read_model_meta(options.base_model);
        if (all && meta.if_f0 && options.f0_method == "rmvpe" && !path_exists(rmvpe_pt)) {
            finish(false, "RMVPE 训练音高提取需要 assets/rmvpe/rmvpe.pt");
            return;
        }
        push_line("底模：" + path_filename(options.base_model) + " · " + meta.version + " · "
                      + std::to_string(meta.sample_rate) + " Hz · if_f0=" + std::to_string(meta.if_f0)
                      + (meta.download_layout ? "（官方 download 布局，已从权重自动推断 config）" : ""),
                  2);
        if (!meta.layout_note.empty() && meta.download_layout) {
            push_line("底模布局：" + meta.layout_note, 2);
        }

        // —— 断点续训 / 梯度裁剪（P0-1 / P1-4）：ckpt 目录 = 输出目录下 ckpt_<stamp>/ ——
        // 续训开时优先沿用「同素材+同底模」的上次 ckpt 目录（跨应用重启也能续），否则新建。
        const std::string checkpoint_dir = train_model ? choose_checkpoint_dir(options) : std::string{};
        const bool resume_dir_reused = train_model && options.resume &&
                                       checkpoint_dir != options.checkpoint_dir &&
                                       has_generator_checkpoint(checkpoint_dir);
        outcome.checkpoint_dir = checkpoint_dir;
        if (train_model && options.resume) {
            write_ckpt_pointer(options.output_model, checkpoint_dir, options.media_path,
                               options.base_model);
            push_line(std::string("[audit] 断点续训：已启用 → ") + checkpoint_dir +
                          (resume_dir_reused ? "（沿用上次检查点目录，自动续训）"
                                             : "（本次新建；中断后再次训练会自动续）") +
                          "；每 epoch 约 G 431MB + D 817MB @48k，注意磁盘",
                      3);
        } else if (train_model) {
            push_line("[audit] 断点续训：关闭（不写 G_/D_ 检查点，只导出 savee 模型）", 3);
        }
        push_line(options.grad_clip > 0.0
                      ? ("[audit] 梯度裁剪：开启（" + std::to_string(options.grad_clip) + "）")
                      : std::string("[audit] 梯度裁剪：关闭（官方口径：只统计并打印 grad norm）"),
                  3);

        // —— 素材目录模式（官方 webui.py:2229-2235 训练集类型单选：单/多说话人）——
        //   dataset_mode = 0 自动：先按多说话人根扫描（子文件夹 名称_ID_重复次数），不是多说话人根
        //                     则按单说话人目录处理（避免"选了普通音频文件夹就扫描失败"）；
        //                 1 单说话人目录（官方 webui.py:2262-2266「输入训练文件夹路径」）；
        //                 2 多说话人根（官方 tools/multispeaker.py，扫描失败直接报错）。
        const bool media_is_directory = preprocess && is_directory(options.media_path);
        const bool from_manifest = preprocess && options.dataset_mode == 3;
        std::optional<rvc::train::MultispeakerManifest> scanned_multi;
        if (from_manifest) {
            auto loaded = rvc::train::read_multispeaker_manifest(options.media_path);
            if (!loaded) {
                finish(false, "多说话人训练集清单无效：" + loaded.error());
                return;
            }
            scanned_multi = std::move(*loaded);
        } else if (media_is_directory && options.dataset_mode != 1) {
            auto scanned = rvc::train::scan_multispeaker_root(options.media_path);
            if (scanned) {
                scanned_multi = std::move(*scanned);
            } else if (options.dataset_mode == 2) {
                finish(false, "多说话人训练集扫描失败：" + scanned.error());
                return;
            } else {
                push_line("[audit] 素材目录不是多说话人根（" + scanned.error() +
                              "）→ 自动按单说话人目录处理",
                          3);
            }
        }
        bool multispeaker = scanned_multi.has_value();
        const bool single_directory = media_is_directory && !multispeaker;
        std::vector<std::pair<int64_t, std::string>> speaker_pairs;
        if (multispeaker) {
            int64_t repeat_total = 0;
            for (const auto& entry : scanned_multi->entries) {
                repeat_total += entry.repeat;
            }
            for (const auto& speaker : scanned_multi->speakers) {
                speaker_pairs.emplace_back(speaker.id, speaker.name);
            }
            std::string speaker_list;
            for (const auto& [id, name] : speaker_pairs) {
                if (!speaker_list.empty()) speaker_list += "、";
                speaker_list += std::format("{}={}", id, name);
            }
            // 官方口径：多说话人训练 emb_g 固定 110 行（webui.py:1291-1296），
            // 不再按 max(id)+1（那是 P1-10 修正前的行为）。
            push_line(std::format("[audit] 多说话人训练：{} 个说话人（{}）· {} 个音频 · repeat 总权重 {} · "
                                  "emb_g 官方口径 {} 行（未使用的行保留初始化值）",
                                  speaker_pairs.size(), speaker_list, scanned_multi->entries.size(),
                                  repeat_total, rvc::train::kOfficialSpkEmbedDim),
                      3);
        } else if (single_directory) {
            push_line("[audit] 单说话人目录训练：目录内音频作为一个单说话人数据集（官方 "
                      "webui.py:2262-2266；C++ 递归子目录）",
                      3);
        }

        // —— 1. 解码素材 ——
        std::string wav_path = options.media_path;
        if (preprocess && !multispeaker && is_media_container(options.media_path)) {
            push_progress(RvcTrainProgress{"解码素材（Media Foundation）", 0.01F});
            push_line("解码素材：" + options.media_path, 2);
            // 非 WAV 素材解码（Media Foundation 动态加载）是审计点：落盘可见（每轮一次）
            const std::string media_ext = path_extension(options.media_path);
            push_line("[audit] 非 WAV 素材解码：" + (media_ext.empty() ? std::string("未知扩展名") : media_ext) +
                          " → Media Foundation 解码到 48k WAV（vocsp::decode_audio）",
                      3);
            const auto audio = vocsp::decode_audio(options.media_path, 48000);
            if (token.stop_requested()) {
                outcome.cancelled = true;
                finish(false, "已取消");
                return;
            }
            if (audio.empty()) {
                finish(false, "素材解码失败（文件无音轨或格式不支持）");
                return;
            }
            wav_path = path_join(options.dataset_dir, "source_48k.wav");
            vocsp::write_wav(wav_path, audio.mono, audio.sample_rate);
            push_line("已解码 " + format_clock(audio.seconds()) + " → " + wav_path, 2);
        }
        if (token.stop_requested()) {
            outcome.cancelled = true;
            finish(false, "已取消");
            return;
        }

        // —— 2. 构建数据集 ——
        push_progress(RvcTrainProgress{"构建训练数据集", 0.03F});
        rvc::train::DatasetOptions dataset_options;
        dataset_options.dataset_dir = options.dataset_dir;
        dataset_options.single_speaker_id = options.single_speaker_id;
        const auto mute_dir = path_join(options.assets_root, "logs/mute");
        if (path_exists(mute_dir)) dataset_options.mute_dir = mute_dir;
        if (from_manifest) {
            dataset_options.speaker_manifest = options.media_path;
        } else if (multispeaker) {
            dataset_options.speaker_root = options.media_path;
        } else if (single_directory) {
            // 官方 webui.py:2262-2266 单说话人「训练文件夹」：目录内音频作为一个单说话人数据集。
            // 非 WAV 音频由 rvc::core::load_audio 走 Media Foundation 解码，不需要预先转 WAV。
            dataset_options.input_dir = options.media_path;
            dataset_options.input_dir_recursive = true;
        } else if (preprocess) {
            dataset_options.wavs = {wav_path};
        }
        dataset_options.hubert_weights = hubert_bin;
        dataset_options.hubert_config = hubert_cfg;
        dataset_options.rmvpe_weights = rmvpe_pt;
        dataset_options.sample_rate = meta.sample_rate;
        dataset_options.if_f0 = meta.if_f0 != 0;
        dataset_options.f0_method = options.f0_method;
        if (dataset_options.if_f0) push_line("[audit] 训练 f0 方法：" + options.f0_method, 3);
        dataset_options.version = meta.version;
        dataset_options.min_seconds = options.min_seconds;
        dataset_options.max_seconds = options.max_seconds;
        dataset_options.max_seconds_total = options.max_minutes > 0 ? options.max_minutes * 60 : 0;
        dataset_options.official_slicer = options.official_slicer;
        dataset_options.overwrite = true;
        dataset_options.stop = token;
        dataset_options.publish_snapshot = all;
        dataset_options.n_process = options.n_process;
        dataset_options.feature_devices = options.feature_devices;
        dataset_options.pitch_devices = options.pitch_devices;
        dataset_options.device = use_cuda_actual ? torch::Device(torch::kCUDA, 0) : torch::Device(torch::kCPU);
        // 官方布局产物（0_gt_wavs/1_16k_wavs/2a_f0/2b-f0nsf/3_feature* + filelist.txt）：
        // 默认写出，训练目录即可被官方 train.py/train_index.py 直接读取（官方 webui.py:1169-1273）。
        dataset_options.emit_official_layout = true;
        {
            const std::string config_name = std::to_string(meta.sample_rate / 1000) + "k";
            const std::string config_template =
                path_join(path_join(path_join(options.assets_root, "configs"),
                                    meta.version == "v1" ? "v1" : "v2"),
                          config_name + ".json");
            if (path_exists(config_template)) {
                dataset_options.official_config_template = config_template;
            }
            push_line("[audit] 官方布局产物：dataset 目录写 0_gt_wavs/1_16k_wavs/2a_f0/2b-f0nsf/"
                      "3_feature*/filelist.txt（config.json 模板：" +
                          (dataset_options.official_config_template.empty()
                               ? std::string("缺失，跳过")
                               : dataset_options.official_config_template) +
                          "）",
                      3);
            push_line(std::format("[audit] 数据处理并行：n_process={}（0=自动 ceil(n_cpu/1.5)，"
                                  "官方 webui.py:2207-2214 np7）",
                                  options.n_process),
                      3);
        }
        const double dataset_started = seconds_since(started);
        const auto log_dataset = [this](int level, const std::string& text) {
            push_line(text, level <= 0 ? 4 : (level == 1 ? 3 : 2));
        };
        using rvc::train::DatasetStage;
        auto dataset = [&]() -> std::expected<rvc::train::DatasetSummary, std::string> {
            if (all) {
                auto built = rvc::train::build_dataset(dataset_options, {}, log_dataset);
                if (!built || token.stop_requested()) return built;
                auto checked = rvc::train::validate_prepared_dataset(built->manifest_path, true);
                if (!checked) return std::unexpected(checked.error());
                built->read_lock = std::move(checked->read_lock);
                return built;
            }
            if (preprocess) return rvc::train::run_dataset_stage(dataset_options, DatasetStage::Preprocess, log_dataset);
            if (extract) {
                const auto uses_f0 = rvc::train::preprocessed_dataset_uses_f0(options.dataset_dir);
                if (!uses_f0) return std::unexpected(uses_f0.error());
                if (*uses_f0) {
                    push_progress(RvcTrainProgress{"提取 F0 特征", 0.10F});
                    const auto pitch = rvc::train::run_dataset_stage(dataset_options, DatasetStage::Pitch, log_dataset);
                    if (!pitch) return std::unexpected(pitch.error());
                    if (token.stop_requested()) return std::unexpected("已取消");
                }
                push_progress(RvcTrainProgress{"提取 HuBERT 特征", 0.40F});
                const auto hubert = rvc::train::run_dataset_stage(dataset_options, DatasetStage::Hubert, log_dataset);
                if (!hubert) return std::unexpected(hubert.error());
                if (token.stop_requested()) return std::unexpected("已取消");
                push_progress(RvcTrainProgress{"组装数据集", 0.75F});
                return rvc::train::run_dataset_stage(dataset_options, DatasetStage::Assemble, log_dataset);
            }
            const auto manifest = rvc_prepared_manifest(options.dataset_dir);
            const bool staged = manifest == path_join(options.dataset_dir, "dataset/manifest.json");
            auto prepared = rvc::train::validate_prepared_dataset(manifest, staged);
            if (!prepared) return std::unexpected(prepared.error());
            for (const auto& speaker : prepared->speakers) speaker_pairs.emplace_back(speaker.id, speaker.name);
            multispeaker = !prepared->speakers.empty();
            return prepared;
        }();
        if (token.stop_requested()) {
            outcome.cancelled = true;
            finish(false, "已取消");
            return;
        }
        if (!dataset) {
            finish(false, "数据集构建失败：" + dataset.error());
            return;
        }
        const int segments = dataset->segments;
        push_line("数据集：" + std::to_string(dataset->segments) + " 段 · " + std::to_string(dataset->seconds) + " 秒 · "
                      + std::to_string(seconds_since(started) - dataset_started) + "s",
                  2);
        if (multispeaker && !dataset->multispeaker_manifest_path.empty()) {
            push_line("[audit] 多说话人数据集：" + std::to_string(dataset->speaker_count) + " 个说话人 · " +
                          std::to_string(dataset->speakers.size()) + " 个声明；multispeaker_manifest=" +
                          dataset->multispeaker_manifest_path,
                      3);
        }
        outcome.speaker_count = dataset->speaker_count;
        if (segments <= 0) {
            finish(false, "数据集为空（素材太短或切分失败）");
            return;
        }
        outcome.dataset_manifest = dataset->manifest_path;
        outcome.dataset_modified = std::filesystem::last_write_time(to_path(dataset->manifest_path));
        outcome.segments = segments;
        if (!all && (preprocess || extract)) {
            push_progress(RvcTrainProgress{"完成", 1.0F});
            finish(true, {});
            return;
        }

        // —— 3. 训练 ——
        if (train_model) {
            push_progress(RvcTrainProgress{"训练中", 0.25F});
            rvc::train::TrainOptions train_options;
            train_options.manifest_path = dataset->manifest_path;
            train_options.base_model = options.base_model;
            train_options.discriminator_base = options.discriminator_base;
            train_options.output_model = options.output_model;
            train_options.epochs = std::max(1, options.epochs);
            train_options.batch_size = std::max(1, options.batch_size);
            train_options.learning_rate = options.learning_rate;
            train_options.max_segments = options.max_segments;
            train_options.checkpoint_dir = checkpoint_dir;
            train_options.resume = options.resume ? rvc::train::TrainResumeMode::Auto
                                                  : rvc::train::TrainResumeMode::Off;
            train_options.grad_clip = options.grad_clip;
            // 官方 webui.py:2389-2396 save_every_epoch slider 1..50（默认 5）。
            train_options.save_every_epoch = std::clamp(options.save_every_epoch, 1, 50);
            train_options.if_latest = options.save_latest;
            train_options.save_every_weights = options.save_weights;
            train_options.device = dataset_options.device;
            if (options.all_cuda_devices) {
                const auto count = torch::cuda::device_count();
                for (int i = 0; i < count; ++i) train_options.devices.emplace_back(torch::kCUDA, i);
            }
            train_options.seed = 1234;
            train_options.use_gan = options.use_gan;
            // 多说话人：n_spk=0（Auto）→ 官方固定 110 行（webui.py:1291-1296）；
            // 单说话人不调整底模 emb_g 行数（与旧行为一致）。
            if (multispeaker) {
                train_options.speakers = speaker_pairs;
            }
            train_options.lambda_hf = options.hf_teacher ? options.hf_weight : 0.0F;
            // 训练精度：兼容旧 use_amp（true=On）；否则 amp_mode 三态（0=Auto 官方规则）。
            train_options.use_amp = options.use_amp;
            train_options.amp_mode =
                options.amp_mode == 1
                    ? rvc::train::TrainAmpMode::On
                    : (options.amp_mode == 2 ? rvc::train::TrainAmpMode::Off
                                             : rvc::train::TrainAmpMode::Auto);
            train_options.amp_init_scale =
                std::clamp(options.amp_init_scale, 1.0F, 1.0e9F);
            train_options.cache_data_on_device = options.cache_data_on_device && use_cuda_actual;
            train_options.cache_data_max_mb = std::max(0, options.cache_data_max_mb);
            train_options.mel_preview_interval = 10;
            auto metrics_path = to_path(options.output_model);
            metrics_path.replace_extension(".loss.csv");
            std::ofstream metrics(metrics_path, std::ios::binary);
            if (metrics) metrics << "step,epoch,batch,total_loss,mel_l1\n";
            auto trained = rvc::train::train(
                train_options,
                [this, &metrics](const rvc::train::TrainProgress& progress) {
                    RvcTrainProgress mapped;
                    mapped.stage = progress.stage.empty() ? "训练" : progress.stage;
                    mapped.fraction = 0.25F + 0.72F * std::clamp(progress.fraction, 0.0F, 1.0F);
                    mapped.epoch = progress.epoch;
                    mapped.epochs = progress.epochs;
                    push_progress(std::move(mapped));
                    if (progress.global_step <= 0) return;
                    if (metrics) {
                        metrics << std::format("{},{},{},{:.9g},{:.9g}\n", progress.global_step,
                                               progress.epoch, progress.step, progress.loss, progress.mel_loss);
                    }
                    std::lock_guard<std::mutex> lock(mutex_);
                    diagnostics_.points.push_back({progress.global_step, progress.loss, progress.mel_loss});
                    if (diagnostics_.points.size() > kRvcLossHistory) diagnostics_.points.pop_front();
                    if (progress.preview) diagnostics_.mel = progress.preview;
                },
                [this](int level, const std::string& text) {
                    int mapped = level <= 0 ? 4 : (level == 1 ? 3 : 2);
                    // 判别器版本（MPD V1/V2）是训练可审计信息：提升到 level 3 + [audit] 前缀
                    if (text.starts_with("GAN 已启用：MPD") || text.starts_with("已加载判别器底模：")) {
                        push_line("[audit] " + text, 3);
                        return;
                    }
                    push_line(text, mapped);
                },
                token);
            if (metrics.is_open()) metrics.close();
            if (!metrics) push_line("训练指标 CSV 写入失败", 3);
            if (!trained) {
                if (token.stop_requested()) {
                    outcome.cancelled = true;
                    finish(false, "已取消");
                } else {
                    finish(false, "训练失败：" + trained.error());
                }
                return;
            }
            outcome.model_path = trained->out_path.empty() ? options.output_model : trained->out_path;
            outcome.dataset_manifest = dataset->manifest_path;
            outcome.segments = segments;
            // 实际生效结果（audit 行；AMP 决策理由/emb_g 行数/缓存 MB 来自 trainer summary）
            push_line(std::string("[audit] 训练性能结果：AMP=") + (trained->amp_enabled ? "已启用" : "未启用") +
                          "（" + trained->amp_reason + "）" +
                          " · GPU数据缓存=" + std::to_string(trained->cached_data_mb) + " MB" +
                          " · AMP 跳过 step=" + std::to_string(trained->amp_skipped_steps) +
                          " · 生成器 step=" + std::to_string(trained->generator_steps_applied),
                      3);
            push_line(std::format("[audit] emb_g={} 行 · multispeaker={} · 数据源={}",
                                  trained->speaker_rows, trained->multispeaker ? "true" : "false",
                                  trained->dataset_source),
                      3);
            push_line(std::format("模型已保存 · {} epochs · loss={:.4f} · {:.2f}s",
                                  trained->epochs_done, trained->last_loss, trained->seconds), 5);
        }

        // —— 4. 构建 faiss IVF index（对齐官方 train/train_index.py）——
        //   官方流程：读取 3_feature{N}/*.npy →（>200000 条先 MiniBatchKMeans 10000 中心预聚类）
        //   → n_ivf=max(1,min(16*sqrt(N),N/39)) →（已有 trained 索引则复用 centroids，否则训练并写
        //   trained_IVF*.index）→ 写 added_IVF*.index（8192 条一批 add 的等价文件）→ 可选硬链接到
        //   外部索引目录；added/trained 已存在时跳过（官方 skip 分支）。
        if (index_only || (all && options.build_index)) {
            try {
                push_progress(RvcTrainProgress{"构建 index（faiss IVF）", 0.94F});
                push_line("构建 index：读取数据集 HuBERT 特征…", 2);
                const size_t count = rvc::train::sample_count(dataset->manifest_path);
                std::vector<torch::Tensor> features;
                std::vector<int64_t> row_speaker_ids;   // 与 features 行一一对应的 speaker_id
                features.reserve(count);
                row_speaker_ids.reserve(count);
                int64_t dim = 0;
                for (size_t i = 0; i < count; ++i) {
                    if (token.stop_requested()) break;
                    auto sample = rvc::train::load_sample(dataset->manifest_path, i);
                    if (!sample) continue;
                    if (sample->training_repeat || sample->hubert.numel() == 0) continue;
                    dim = sample->hubert.size(1);
                    features.push_back(sample->hubert.to(torch::kFloat32).contiguous());
                    row_speaker_ids.push_back(sample->speaker_id);
                }
                if (features.empty() || dim <= 0) {
                    push_line("index：没有可用 HuBERT 特征，跳过", 3);
                } else {
                    if (multispeaker) {
                        push_line("index：多说话人分组构建（每说话人一个 added 索引，_spkid<id> 后缀）", 2);
                    }
                    const auto& model_name = index_only ? options.output_model : outcome.model_path;
                    const std::string experiment = index_experiment_name(model_name);
                    const std::string version = index_version_string(meta);
                    const std::string index_dir = path_parent(model_name);
                    const auto feature_time = outcome.dataset_modified;
                    std::string outside_root = options.outside_index_root;
                    if (outside_root.empty()) {
                        if (const char* value = std::getenv("RVC_OUTSIDE_INDEX_ROOT"); value != nullptr && *value != 0) {
                            outside_root = value;
                        } else if (const char* legacy = std::getenv("outside_index_root"); legacy != nullptr && *legacy != 0) {
                            outside_root = legacy;
                        } else {
                            outside_root = path_join(options.assets_root, "assets/indices");
                        }
                    }
                    const auto log_index = [this](int done, int total, float loss, const std::string& stage) {
                        if (total <= 0) return;
                        RvcTrainProgress progress;
                        progress.stage = "构建 index（" + stage + "）";
                        progress.fraction = 0.945F + 0.045F * (static_cast<float>(done) / static_cast<float>(total));
                        push_progress(progress);
                        if (done == total || (done > 0 && done % 10 == 0)) {
                            push_line("index " + stage + " " + std::to_string(done) + "/" + std::to_string(total) +
                                          " loss=" + std::to_string(loss), 2);
                        }
                    };
                    // 逐说话人分组（官方 train_index.py feature_groups）：单说话人 1 组、多说话人按 id 分组。
                    for (const auto& group : rvc::train::group_index_features(features, row_speaker_ids,
                                                                               !dataset->speakers.empty())) {
                        if (token.stop_requested()) break;
                        if (!group.features.defined() || group.features.numel() == 0) continue;
                        torch::Tensor group_vectors = group.features.to(torch::kCPU).contiguous();
                        if (options.index_save_total_features) {
                            auto saved = rvc::index::prepare_experiment_features(
                                group_vectors, to_path(index_dir), group.speaker_id, token);
                            if (token.stop_requested()) break;
                            if (!saved) {
                                push_line("index 特征落盘失败：" + saved.error(), 3);
                                continue;
                            }
                            group_vectors = std::move(*saved);
                        }
                        const std::string speaker_suffix =
                            group.speaker_id.has_value() ? ("_spkid" + std::to_string(*group.speaker_id)) : std::string();
                        // 1) 已有匹配 added 索引 → 官方行为：跳过构建 + 链接外部目录。
                        const std::string existing_added =
                            find_matching_index(index_dir, experiment, version, false, group.speaker_id, feature_time);
                        if (!existing_added.empty() && options.index_skip_if_exists) {
                            push_line("[索引训练][跳过] added索引已存在：" + path_filename(existing_added), 3);
                            if (!outside_root.empty()) {
                                std::string link_error;
                                if (link_index_outside(existing_added, outside_root, experiment, link_error)) {
                                    push_line("[索引训练] 已链接索引到外部目录：" + outside_root, 2);
                                } else {
                                    push_line("[索引训练][失败] 无法链接索引到外部目录：" + link_error, 3);
                                }
                            }
                            outcome.index_path = existing_added;
                            push_line("index 复用已存在：" + existing_added, 5);
                            continue;
                        }
                        // 2) 官方 >200000 预聚类：MiniBatchKMeans(10000, init=random, batch=256*n_cpu)。
                        torch::Tensor index_vectors = group_vectors;
                        const int64_t source_rows = index_vectors.size(0);
                        if (options.index_precluster_threshold > 0 &&
                            source_rows > static_cast<int64_t>(options.index_precluster_threshold)) {
                            rvc::index::PreclusterOptions precluster;
                            precluster.threshold = options.index_precluster_threshold;
                            precluster.clusters = options.index_precluster_clusters;
                            precluster.max_iter = options.index_precluster_max_iter;
                            precluster.tolerance = options.index_precluster_tolerance;
                            precluster.stop = token;
                            push_line("正在将 " + std::to_string(source_rows) + " 条特征聚类为 " +
                                          std::to_string(precluster.clusters) + " 个中心（MiniBatchKMeans）",
                                      2);
                            const double precluster_started = seconds_since(started);
                            auto clustered = rvc::index::precluster_features(group_vectors, precluster, log_index);
                            if (token.stop_requested()) break;
                            if (!clustered) {
                                push_line("index 预聚类失败（将使用原始特征继续）：" + clustered.error(), 3);
                            } else if (clustered->clustered) {
                                index_vectors = clustered->features;
                                push_line("预聚类完成：" + std::to_string(source_rows) + " → " +
                                              std::to_string(clustered->cluster_count) + " 个中心 · " +
                                              std::to_string(seconds_since(started) - precluster_started) + "s",
                                          2);
                            }
                        }
                        const int64_t index_rows = index_vectors.size(0);
                        // 3) 官方 n_ivf = max(1, min(16*sqrt(N), N/39))；N 取预聚类后的行数。
                        int nlist = options.index_nlist;
                        if (nlist <= 0) {
                            const int64_t by_sqrt = static_cast<int64_t>(16.0 * std::sqrt(static_cast<double>(index_rows)));
                            const int64_t by_div = index_rows / 39;
                            nlist = static_cast<int>(std::max<int64_t>(1, std::min(by_sqrt, by_div)));
                        }
                        if (nlist > index_rows) nlist = static_cast<int>(index_rows);
                        if (nlist < 1) nlist = 1;
                        rvc::index::IvfBuildOptions ivf;
                        ivf.nlist = nlist;
                        ivf.kmeans_iters = 25;  // 对齐 faiss Clustering 默认 niter=25
                        ivf.seed = 1234;
                        ivf.nprobe = 1;
                        ivf.stop = token;
                        // 4) trained：已有则复用其 centroids（官方 existing_trained_path 分支），否则训练并落盘。
                        torch::Tensor centroids;
                        const std::string existing_trained =
                            find_matching_index(index_dir, experiment, version, true, group.speaker_id, feature_time);
                        if (!existing_trained.empty() && options.index_reuse_trained) {
                            auto loaded_centroids = rvc::index::load_trained_centroids(existing_trained);
                            if (loaded_centroids) {
                                centroids = *loaded_centroids;
                                ivf.nlist = static_cast<int>(centroids.size(0));
                                push_line("[索引训练][跳过] trained索引已存在：" + path_filename(existing_trained), 3);
                            } else {
                                push_line("index：trained 索引复用失败，重新训练：" + loaded_centroids.error(), 3);
                            }
                        }
                        if (!centroids.defined()) {
                            const std::string trained_name = rvc::index::make_ivf_index_name(rvc::index::IvfIndexNameParts{
                                true, nlist, 1, experiment, version, group.speaker_id});
                            const std::string trained_path = path_join(index_dir, trained_name);
                            push_line("正在训练索引：" + trained_name, 2);
                            auto trained = rvc::index::train_ivf(index_vectors, ivf, to_path(trained_path), log_index);
                            if (token.stop_requested()) break;
                            if (!trained) {
                                push_line("index 构建失败（不影响模型）：" + trained.error(), 3);
                                continue;
                            }
                            centroids = *trained;
                            push_line("trained 索引完成：" + path_filename(trained_path), 2);
                        }
                        // 5) added：把特征写进倒排表（官方 8192 条一批 add 的等价文件，ID 稠密 0..N-1）。
                        const int final_nlist = static_cast<int>(centroids.size(0));
                        const std::string added_name = rvc::index::make_ivf_index_name(rvc::index::IvfIndexNameParts{
                            false, final_nlist, 1, experiment, version, group.speaker_id});
                        const std::string added_path = path_join(index_dir, added_name);
                        auto built = rvc::index::build_ivf_index_from_centroids(
                            index_vectors, centroids, to_path(added_path), ivf, log_index);
                        if (token.stop_requested()) break;
                        if (!built) {
                            push_line("index 构建失败（不影响模型）：" + built.error(), 3);
                            continue;
                        }
                        outcome.index_path = added_path;
                        push_line("index 完成：" + added_name + "（" + std::to_string(index_rows) + " 向量 · nlist=" +
                                      std::to_string(final_nlist) + "）" + speaker_suffix, 5);
                        // 7) 外部索引目录硬链接（官方 link_added_index）。
                        if (!outside_root.empty()) {
                            std::string link_error;
                            if (link_index_outside(added_path, outside_root, experiment, link_error)) {
                                push_line("[索引训练] 已链接索引到外部目录：" + outside_root, 5);
                            } else {
                                push_line("[索引训练][失败] 无法链接索引到外部目录：" + link_error, 3);
                            }
                        }
                        // 8) 兼容别名 <模型名>.index（硬链接，失败回退拷贝；旧文档/路径仍可用）。
                        if (options.index_legacy_alias && !group.speaker_id.has_value()) {
                            const std::string alias_path = path_join(index_dir, path_stem(model_name) + ".index");
                            std::string alias_error;
                            if (link_or_copy_file(added_path, alias_path, alias_error)) {
                                push_line("index 兼容别名：" + path_filename(alias_path), 2);
                            } else {
                                push_line("index 兼容别名创建失败：" + alias_error, 3);
                            }
                        }
                    }
                }
            } catch (const std::exception& error) {
                if (index_only) {
                    finish(false, std::string("索引构建失败：") + error.what());
                    return;
                }
                push_line(std::string("index 构建异常（不影响模型）：") + error.what(), 3);
            }
        }
        if (token.stop_requested()) {
            outcome.cancelled = true;
            finish(false, "已取消");
            return;
        }
        if (index_only && outcome.index_path.empty()) {
            finish(false, "没有生成可用的索引");
            return;
        }

        push_progress(RvcTrainProgress{"完成", 1.0F});
        finish(true, {});
    } catch (const std::exception& error) {
        finish(false, std::string("训练异常：") + error.what());
    } catch (...) {
        finish(false, "训练异常：未知错误");
    }
}

std::vector<RvcTrainLogLine> RvcTrainRunner::drain_lines() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<RvcTrainLogLine> out;
    out.swap(lines_);
    return out;
}

RvcTrainDiagnostics RvcTrainRunner::drain_diagnostics() {
    RvcTrainDiagnostics result;
    std::lock_guard<std::mutex> lock(mutex_);
    result.points.swap(diagnostics_.points);
    result.mel = std::move(diagnostics_.mel);
    return result;
}

bool RvcTrainRunner::take_progress(RvcTrainProgress& out) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!has_progress_) return false;
    out = progress_;
    has_progress_ = false;
    return true;
}

bool RvcTrainRunner::take_outcome(RvcTrainOutcome& out) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!has_outcome_) return false;
        out = std::move(outcome_);
        has_outcome_ = false;
    }
    if (thread_.joinable()) thread_.join();
    return true;
}

void RvcTrainRunner::push_line(std::string text, int level) {
    std::lock_guard<std::mutex> lock(mutex_);
    lines_.push_back(RvcTrainLogLine{std::move(text), level});
    while (lines_.size() > 300) lines_.erase(lines_.begin());
}

void RvcTrainRunner::push_diagnostic(const RvcTrainLossPoint& point) {
    std::lock_guard<std::mutex> lock(mutex_);
    diagnostics_.points.push_back(point);
    while (diagnostics_.points.size() > kRvcLossHistory) diagnostics_.points.pop_front();
}

void RvcTrainRunner::push_progress(RvcTrainProgress progress) {
    std::lock_guard<std::mutex> lock(mutex_);
    progress.fraction = std::clamp(progress.fraction, 0.0F, 1.0F);
    progress_ = std::move(progress);
    has_progress_ = true;
}

}  // namespace voc
