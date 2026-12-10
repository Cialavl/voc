#include <gsv/training.h>

#include "core/utf8.hpp"
#include "core/paths.hpp"
#include "core/log.hpp"
#include "lib/training/synthesis/gsv/common/train/amp.hpp"
#include "replica_group.hpp"
#include "lib/training/synthesis/gsv/common/train/s1_data.hpp"
#include "lib/training/synthesis/gsv/common/train/s1_finetune.hpp"
#include "lib/training/synthesis/gsv/common/train/s2_data.hpp"
#include "lib/training/synthesis/gsv/common/train/s2_finetune.hpp"

#include <windows.h>

#include <atomic>
#include <algorithm>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>

namespace gsv::train {
namespace {

namespace fs = std::filesystem;

std::wstring nonce() {
    static std::atomic<unsigned> counter{0};
    return std::to_wstring(GetCurrentProcessId()) + L"-" + std::to_wstring(++counter);
}

class OutputLock {
public:
    explicit OutputLock(const fs::path& output) {
        fs::create_directories(output);
        file_ = CreateFileW((output / L".gsv-train.lock").c_str(), GENERIC_WRITE | DELETE, 0, nullptr,
                            OPEN_ALWAYS, FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) {
            throw std::system_error(GetLastError(), std::system_category(), "无法锁定训练输出目录");
        }
    }
    ~OutputLock() { CloseHandle(file_); }
    OutputLock(const OutputLock&) = delete;
    OutputLock& operator=(const OutputLock&) = delete;

private:
    HANDLE file_;
};

class FeatureDirectory {
public:
    explicit FeatureDirectory(const fs::path& output) {
        do {
            path = output / (L".gsv-features-" + nonce());
        } while (!fs::create_directory(path));
    }
    ~FeatureDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
    FeatureDirectory(const FeatureDirectory&) = delete;
    FeatureDirectory& operator=(const FeatureDirectory&) = delete;

    fs::path path;
};

void require_file(const fs::path& path) {
    if (!fs::is_regular_file(path)) {
        throw std::runtime_error("缺少训练文件：" + utf8::to_utf8(path));
    }
}

int build_experiment_features(bool s1, const fs::path& dataset, const fs::path& frontend,
                              const fs::path& models, const fs::path& destination, const TrainingControl& control,
                              const S1FinetuneOptions* s1_options = nullptr) {
    if (s1) {
        S1DataOptions data{.exp_dir=dataset, .data_dir=frontend, .out_dir=destination, .val_every=0};
        if (s1_options) {
            data.phoneme_path = s1_options->phoneme_path;
            data.semantic_path = s1_options->semantic_path;
            if (s1_options->max_sec) data.max_sec = *s1_options->max_sec;
        }
        return run_s1_build_data(data,control);
    }
    return run_s2_build_data({.exp_dir=dataset, .data_dir=frontend, .out_dir=destination,
                              .mel_basis=models/s2_mel_basis_filename(S2MelProfile::v4_32k), .val_every=0},control);
}

template<class Options, class Trainer>
int train_from_dataset(Options& options, const fs::path& dataset, const fs::path& frontend,
                       TrainingKind kind, TrainingVersion version, int rank, Trainer train) {
    if (!fs::is_directory(dataset)) throw std::invalid_argument("训练实验目录不存在：" + utf8::to_utf8(dataset));
    if (options.out_dir.empty()) options.out_dir = training_log_directory(dataset,kind,version,rank);
    if (fs::is_directory(options.out_dir) && fs::equivalent(options.out_dir,dataset))
        throw std::invalid_argument("训练输出目录必须与数据集目录分开");
    const OutputLock lock(options.out_dir);
    const FeatureDirectory features(options.out_dir);
    options.features_dir = features.path;
    const S1FinetuneOptions* s1 = nullptr;
    if constexpr (std::is_same_v<Options,S1FinetuneOptions>) s1 = &options;
    int status = build_experiment_features(kind == TrainingKind::S1,dataset,
        frontend.empty() ? core::default_models_dir("frontend") : frontend,options.train_models,features.path,{},s1);
    return status == 0 ? train(options,{}) : status;
}

} // namespace

fs::path training_log_directory(const fs::path& experiment, TrainingKind kind, TrainingVersion version, int rank) {
    const std::string stem = version == TrainingVersion::Dev ? "v5dev" : "v5turbo";
    if (kind == TrainingKind::S1) return experiment / ("logs_s1_" + stem);
    if (kind == TrainingKind::S2Lora) return experiment / ("logs_s2_" + stem + "_lora_" + std::to_string(rank));
    return experiment / ("logs_s2_" + stem);
}

int run_experiment_finetune(S1FinetuneOptions options, const fs::path& experiment, const fs::path& frontend) {
    const auto version = options.version == "v5dev" ? TrainingVersion::Dev : TrainingVersion::Turbo;
    return train_from_dataset(options,experiment,frontend,TrainingKind::S1,version,0,run_s1_finetune);
}

int run_experiment_finetune(S2FinetuneOptions options, const fs::path& experiment, const fs::path& frontend) {
    const auto version = options.lora_version == "v5dev" ? TrainingVersion::Dev : TrainingVersion::Turbo;
    const auto kind = options.lora_rank ? TrainingKind::S2Lora : TrainingKind::S2Full;
    return train_from_dataset(options,experiment,frontend,kind,version,options.lora_rank,run_s2_finetune);
}

void validate_experiment_name(std::string_view name) {
    if (name.empty() || name == "." || name == ".." || name.find_first_of("<>:\"/\\|?*") != name.npos ||
        std::ranges::any_of(name, [](unsigned char c) { return c < 32; }))
        throw std::invalid_argument("实验名称须为有效文件名");
}

void publish_training_file(const fs::path& path, const std::function<void(std::ostream&)>& write) {
    const auto temporary = path.parent_path() / (L".gsv-saving-" + nonce() + L".tmp");
    try {
        std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
        stream.exceptions(std::ios::badbit | std::ios::failbit);
        write(stream);
        stream.close();
        if (!MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            throw std::system_error(GetLastError(), std::system_category(), "发布训练文件");
        }
    } catch (...) {
        std::error_code ignored;
        fs::remove(temporary, ignored);
        throw;
    }
}

void publish_checkpoint_alias(const fs::path& saved, const fs::path& alias) {
    const auto temp = alias.parent_path() / (L".gsv-saving-" + nonce() + L".tmp");
    try {
        std::error_code ec;
        fs::create_hard_link(saved,temp,ec);
        if (ec) fs::copy_file(saved,temp);
        if (!MoveFileExW(temp.c_str(),alias.c_str(),MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            throw std::system_error(GetLastError(),std::system_category(),"发布最新训练断点");
    } catch (...) {
        std::error_code ec;
        fs::remove(temp,ec);
        throw;
    }
}

fs::path publish_inference_weight(const fs::path& saved, const fs::path& directory,
    std::string_view family, std::string_view version, const std::string& filename) {
    if (version != "v5dev" && version != "v5turbo") throw std::invalid_argument("无效的 V5 权重版本");
    if (filename.find_first_of("<>:\"/\\|?*") != filename.npos)
        throw std::invalid_argument("无效的训练权重文件名");
    auto dir = directory.empty() ? core::project_root() / (std::string(family) + "_weights_" + std::string(version)) : directory;
    fs::create_directories(dir);
    const auto target = dir / utf8::to_path(filename);
    if (fs::exists(target) && fs::equivalent(saved,target)) return target;
    const auto temp = dir / (L".gsv-saving-" + nonce() + L".tmp");
    try {
        fs::copy_file(saved,temp);
        if (!MoveFileExW(temp.c_str(),target.c_str(),MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            throw std::system_error(GetLastError(),std::system_category(),"发布公共推理权重");
    } catch (...) {
        std::error_code ec;
        fs::remove(temp,ec);
        throw;
    }
    return target;
}

void prune_training_checkpoints(const fs::path& keep, std::string_view prefix, std::string_view suffix) {
    for (const auto& entry : fs::directory_iterator(keep.parent_path())) {
        if (entry.path() == keep || !entry.is_regular_file() || entry.is_symlink()) continue;
        const auto name = utf8::to_utf8(entry.path().filename());
        if (!name.starts_with(prefix) || !name.ends_with(suffix) || name.size() <= prefix.size() + suffix.size()) continue;
        const auto digits = std::string_view(name).substr(prefix.size(), name.size() - prefix.size() - suffix.size());
        if (!std::ranges::all_of(digits, [](char c) { return c >= '0' && c <= '9'; })) continue;
        std::error_code error;
        fs::remove(entry.path(), error);
        if (error) log::warn("无法清理旧训练检查点：{} ({})", utf8::to_utf8(entry.path()), error.value());
    }
}

TrainingJobResult run_training_job(const TrainingJobOptions& options, std::stop_token stop,
                                  const TrainingProgressFn& progress) {
    if (stop.stop_requested()) return {.cancelled = true};
    if (options.dataset.empty() || options.output.empty() || options.frontend.empty() ||
        options.train_models.empty() || options.epochs < 1 || options.batch < 1 ||
        options.save_every < 1 || options.max_steps < 0) {
        throw std::invalid_argument("请提供训练数据集、模型目录、文本前端、输出目录及正数训练参数");
    }
    const bool s1 = options.kind == TrainingKind::S1;
    const bool lora = options.kind == TrainingKind::S2Lora;
    if (lora && options.lora_rank != 16 && options.lora_rank != 32 &&
        options.lora_rank != 64 && options.lora_rank != 128) {
        throw std::invalid_argument("V5 S2 LoRA 的 rank 可选 16、32、64 或 128");
    }
    const fs::path output = fs::absolute(options.output);
    if (fs::is_directory(output) && fs::equivalent(output, options.dataset)) {
        throw std::invalid_argument("训练输出目录必须与数据集目录分开");
    }
    require_file(options.dataset / "2-name2text.txt");
    require_file(options.frontend / "symbols.bin");
    if (!options.devices.empty()) rvc::train::parse_training_devices(options.devices);
    const auto graph = resolve_train_graph(options.train_models, s1 ? "s1_train_fwd" : "s2_train_fwd",
                                           resolve_train_amp(options.amp, options.cuda).enabled);
    require_file(graph.path);
    if (!options.resume_from.empty()) require_file(options.resume_from);

    const auto mel_basis = options.train_models / s2_mel_basis_filename(S2MelProfile::v4_32k);
    if (s1) {
        require_file(options.dataset / "6-name2semantic.tsv");
    } else {
        require_file(options.sovits_base);
        require_file(mel_basis);
    }
    static std::mutex training_mutex;
    const std::unique_lock training_lock(training_mutex, std::try_to_lock);
    if (!training_lock.owns_lock()) throw std::runtime_error("已有 V5 训练任务正在运行");
    const OutputLock lock(output);
    const FeatureDirectory features(output);
    TrainingJobResult result;
    const TrainingControl control{stop, [&](const TrainingProgress& update) {
        if (!update.checkpoint.empty()) result.checkpoint = update.checkpoint;
        if (!update.weights.empty()) result.weights = update.weights;
        if (progress) progress(update);
    }};
    control.notify({.stage = TrainingStage::Features});
    int status = build_experiment_features(s1,options.dataset,options.frontend,options.train_models,features.path,control);
    if (status == kTrainingCancelled || stop.stop_requested()) return {.cancelled = true};
    if (status != 0) throw std::runtime_error("训练特征构建失败，请检查数据集的样本与训练日志");

    const auto train_with_report = [&](const auto& train, auto trainer) {
        try {
            return trainer(train, control);
        } catch (const std::exception& error) {
            std::ofstream report(output / "train_report.txt", std::ios::binary | std::ios::app);
            report << "\nerror: " << error.what() << '\n';
            throw;
        }
    };
    if (s1) {
        S1FinetuneOptions train;
        train.experiment_name = utf8::to_utf8(fs::weakly_canonical(options.dataset).filename());
        train.version = options.version == TrainingVersion::Dev ? "v5dev" : "v5turbo";
        train.dpo = options.dpo;
        train.features_dir = features.path;
        train.train_models = options.train_models;
        train.out_dir = output;
        train.epochs = options.epochs;
        train.batch = options.batch;
        train.cuda = options.cuda;
        train.devices = options.devices;
        train.amp = options.amp;
        train.max_steps = options.max_steps;
        train.resume = options.resume;
        train.resume_from = options.resume_from;
        train.full_ckpt_every_epochs = options.save_every;
        train.keep_latest_ckpt = options.keep_latest;
        train.save_half_ckpt = options.save_weights;
        status = train_with_report(train, run_s1_finetune);
    } else {
        S2FinetuneOptions train;
        const auto experiment = fs::weakly_canonical(options.dataset).filename();
        if (!experiment.empty()) train.experiment_name = utf8::to_utf8(experiment);
        train.features_dir = features.path;
        train.train_models = options.train_models;
        train.out_dir = output;
        train.epochs = options.epochs;
        train.batch = options.batch;
        train.cuda = options.cuda;
        train.devices = options.devices;
        train.amp = options.amp;
        train.max_steps = options.max_steps;
        train.resume = options.resume;
        train.resume_from = options.resume_from;
        train.full_ckpt_every_epochs = options.save_every;
        train.keep_latest_ckpt = options.keep_latest;
        train.lora_rank = lora ? options.lora_rank : 0;
        train.lora_version = options.version == TrainingVersion::Dev ? "v5dev" : "v5turbo";
        if (lora) train.lora_base = options.sovits_base;
        else train.full_base = options.sovits_base;
        train.save_inference_weights = options.save_weights;
        train.lora_weights_at_checkpoint = true;
        train.use_grad_ckpt = options.grad_checkpointing;
        status = train_with_report(train, run_s2_finetune);
    }
    if (status != 0 && status != kTrainingCancelled) {
        throw std::runtime_error("训练失败，请检查设备、模型与训练日志");
    }
    result.cancelled = status == kTrainingCancelled;
    return result;
}

} // namespace gsv::train
