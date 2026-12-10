#include "training.hpp"

#ifdef RVC_API_WITH_TRAIN

#include "params.hpp"
#include "service.hpp"
#include "rvc/core/utf8_path.hpp"
#include "rvc/index/index_naming.hpp"
#include "rvc/index/index_writer.hpp"
#include "rvc/models/dml/dml_assets.hpp"
#include "rvc/train/dataset.hpp"
#include "rvc/train/multispeaker.hpp"
#include "rvc/train/trainer.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <optional>

namespace rvc::api {
namespace {
namespace fs = std::filesystem;
namespace json = boost::json;
using core::utf8_path;
using train::DatasetStage;

std::string path_text(const fs::path& path) {
    const auto value = path.u8string();
    return std::string(value.begin(), value.end());
}

ApiResponse result_response(int status, const json::object& payload) {
    return {status, "application/json", json::serialize(payload), {}};
}

std::string experiment(const Params& params) {
    auto name = params.string("experiment", params.string("exp_dir", params.string("exp_name")));
    if (!name.empty() && (name == "." || name == ".." || name.find_first_of("/\\:") != name.npos)) {
        fail(400, "experiment 必须是单个目录名");
    }
    return name;
}

fs::path experiment_directory(const Params& params, const ServerOptions& server) {
    const auto explicit_dir = params.string("dataset_dir");
    if (!explicit_dir.empty()) return utf8_path(explicit_dir);
    const auto name = experiment(params);
    if (name.empty()) fail(400, "需要 experiment 或 dataset_dir");
    return server.rvc_root / "logs" / utf8_path(name);
}

int integer(const Params& params, std::string_view key, int fallback, int minimum) {
    const auto value = params.integer(key, fallback);
    if (value < minimum || value > std::numeric_limits<int>::max()) {
        fail(400, std::format("参数 {} 超出范围", key));
    }
    return static_cast<int>(value);
}

int sample_rate(const Params& params) {
    const auto rate = params.string("sample_rate", params.string("sr", "48000"));
    if (rate == "32k" || rate == "32000") return 32000;
    if (rate == "40k" || rate == "40000") return 40000;
    if (rate == "48k" || rate == "48000") return 48000;
    fail(400, "sample_rate 须为 32000、40000 或 48000");
}

std::string read_f0_method(const Params& params) {
    auto method = params.string("f0_method", params.string("f0method", "rmvpe"));
    if (method == "rmvpe_gpu") method = "rmvpe";
    if (method != "rmvpe" && method != "pm" && method != "none") {
        fail(400, "训练 f0_method 须为 rmvpe、pm 或 none");
    }
    return params.boolean("if_f0", true) ? method : "none";
}

std::string read_feature_version(const Params& params) {
    auto version = params.string("version", params.string("version19", "v2"));
    if (version != "v1" && version != "v2") fail(400, "version 须为 v1 或 v2");
    return version;
}

torch::Device training_device(const std::string& device) {
    if (device != "cpu" && device != "cuda" && !device.starts_with("cuda:")) {
        fail(400, "训练设备须为 cpu 或 cuda[:N]");
    }
    try {
        auto parsed = torch::Device(device);
        if (parsed.is_cuda() && (!torch::cuda::is_available() ||
                (parsed.has_index() && parsed.index() >= torch::cuda::device_count()))) {
            fail(400, "CUDA 训练设备不可用");
        }
        return parsed;
    } catch (const c10::Error&) {
        fail(400, "训练设备格式无效");
    }
}

train::DatasetOptions dataset_options(const Params& params, const ServerOptions& server,
                                      const fs::path& directory, bool input, bool features) {
    train::DatasetOptions options;
    options.dataset_dir = path_text(directory);
    options.overwrite = params.boolean("overwrite", true);
    options.n_process = integer(params, "n_process", integer(params, "np7", 0, 0), 0);
    options.hubert_weights = path_text(server.hubert_dir / "pytorch_model.bin");
    const auto mute = server.hubert_dir.parent_path().parent_path() / "logs/mute";
    options.mute_dir = params.string("mute_dir", fs::is_directory(mute) ? path_text(mute) : "");
    options.hubert_config = path_text(server.hubert_dir / "config.json");
    options.rmvpe_weights = path_text(server.rmvpe_path);
    if (features) {
        const auto device = params.string("feature_device", params.string("device", server.device));
        options.feature_devices = params.string("feature_devices", params.string("gpus6"));
        options.pitch_devices = params.string("pitch_devices", params.string("gpus_rmvpe"));
        options.directml_onnx_dir = params.string("onnx_dir", path_text(server.onnx_dir));
        if (const auto adapter = models::dml::parse_adapter(device)) {
            options.directml_adapter = *adapter;
        } else {
            options.device = training_device(device);
        }
    }
    if (!input) {
        if (features && (params.contains("f0_method") || params.contains("f0method") || params.contains("if_f0"))) {
            options.staged_f0_method = read_f0_method(params);
        }
        if (features && (params.contains("version") || params.contains("version19"))) {
            options.staged_feature_version = read_feature_version(params);
        }
        return options;
    }

    options.official_slicer = true;
    options.official_per_seconds = 3.0;
    options.official_tail_seconds = options.official_per_seconds + options.official_overlap_seconds;
    options.sample_rate = sample_rate(params);
    options.version = read_feature_version(params);
    options.f0_method = read_f0_method(params);
    options.if_f0 = options.f0_method != "none";
    options.input_dir = params.string("input_dir", params.string("trainset_dir"));
    const auto speaker_id = params.integer("speaker_id", params.integer("spk_id5", 0));
    if (speaker_id < 0 || speaker_id > 109)
        fail(400, "单说话人 ID 需要在 0 到 109 之间");
    options.single_speaker_id = static_cast<int>(speaker_id);
    options.speaker_root = params.string("speaker_root");
    options.speaker_manifest = params.string("speaker_manifest");
    if (params.boolean("multispeaker", false) && options.speaker_root.empty() && options.speaker_manifest.empty()) {
        const auto submitted = directory / "multispeaker_source.json";
        if (fs::is_regular_file(submitted)) {
            options.speaker_manifest = path_text(submitted);
            options.input_dir.clear();
        } else {
            options.speaker_root = std::exchange(options.input_dir, {});
        }
    }
    const int input_count = !options.input_dir.empty() + !options.speaker_root.empty() + !options.speaker_manifest.empty();
    if (input_count != 1) fail(400, "需要一个输入目录、说话人根目录或多说话人清单");
    return options;
}

train::TrainOptions model_options(const Params& params, const ServerOptions& server,
                                  const fs::path& directory) {
    train::TrainOptions options;
    options.base_model = params.string("base_model", params.string("pretrained_G"));
    if (options.base_model.empty() || !fs::is_regular_file(utf8_path(options.base_model))) {
        fail(400, "需要有效的 base_model G 底模");
    }
    const auto name = experiment(params);
    const auto output = name.empty() ? directory / "model.pth" : server.models_dir / utf8_path(name + ".pth");
    options.output_model = params.string("output_model", path_text(output));
    if (options.output_model.empty()) fail(400, "输出模型路径不能为空");
    if (fs::exists(utf8_path(options.output_model)) &&
        fs::equivalent(utf8_path(options.output_model), utf8_path(options.base_model))) {
        fail(400, "输出模型与底模指向同一文件");
    }
    options.discriminator_base = params.string("discriminator_base", params.string("pretrained_D"));
    options.checkpoint_dir = params.string("checkpoint_dir", path_text(directory));
    options.epochs = integer(params, "epochs", integer(params, "total_epoch", options.epochs, 1), 1);
    options.batch_size = integer(params, "batch_size", options.batch_size, 1);
    options.save_every_epoch = integer(params, "save_every_epoch", options.save_every_epoch, 1);
    options.save_every = options.save_every_epoch;
    options.if_latest = params.boolean("if_save_latest", false);
    options.save_every_weights = params.boolean("if_save_every_weights", false);
    options.cache_data_on_device = params.boolean("if_cache_data_in_gpu", false);
    options.use_gan = params.boolean("gan", options.use_gan);
    const auto ranks = params.string("devices", params.string("gpus"));
    if (!ranks.empty()) {
        try { options.devices = train::parse_training_devices(ranks); }
        catch (const std::exception& e) { fail(400, e.what()); }
        options.device = options.devices.front();
    } else options.device = training_device(params.string("device", server.device));
    const auto resume = params.string("resume", "auto");
    if (resume == "auto") options.resume = train::TrainResumeMode::Auto;
    else if (resume == "on") options.resume = train::TrainResumeMode::On;
    else if (resume != "off") fail(400, "resume 须为 auto、on 或 off");
    const auto amp = params.string("amp", "auto");
    if (amp == "off") options.amp_mode = train::TrainAmpMode::Off;
    else if (amp == "on") options.amp_mode = train::TrainAmpMode::On;
    else if (amp != "auto") fail(400, "amp 须为 auto、on 或 off");
    options.manifest_path = params.string("manifest");
    options.filelist_path = params.string("filelist");
    if (!options.manifest_path.empty() && !options.filelist_path.empty()) {
        fail(400, "manifest 和 filelist 只能选一个");
    }
    return options;
}

ApiResponse write_speaker_manifest(const Params& params, const fs::path& directory) {
    const auto* rows = params.raw().if_contains("rows");
    if (!rows || !rows->is_array()) fail(400, "需要 rows JSON 数组");
    std::vector<train::MultispeakerRow> input;
    for (const auto& value : rows->as_array()) {
        if (!value.is_object()) fail(400, "rows 中每项须为 JSON 对象");
        const Params row(value.as_object());
        input.push_back({row.string("path"), row.string("speaker_name"),
                         row.integer("speaker_id", -1), row.integer("repeat", 0)});
    }
    auto manifest = train::build_multispeaker_rows(input);
    if (!manifest) fail(400, manifest.error());
    fs::create_directories(directory);
    const auto path = path_text(directory / "multispeaker_source.json");
    const auto saved = train::write_multispeaker_manifest(path, manifest->manifest);
    if (!saved) fail(500, saved.error());
    json::array invalid;
    for (const auto row : manifest->invalid_rows) invalid.emplace_back(row);
    return result_response(200, {{"manifest", path}, {"entries", manifest->manifest.entries.size()},
                                 {"invalid_rows", std::move(invalid)}});
}

json::array build_indexes(const std::string& manifest, const fs::path& directory, std::string name,
                          const fs::path& outside, json::array& warnings, std::stop_token stop) {
    const auto prepared = train::validate_prepared_dataset(manifest);
    if (!prepared) throw std::runtime_error(prepared.error());
    std::vector<torch::Tensor> features;
    std::vector<int64_t> ids;
    for (int index = 0; index < prepared->segments; ++index) {
        if (stop.stop_requested()) throw std::runtime_error("已取消索引构建");
        auto sample = train::load_sample(manifest, static_cast<std::size_t>(index));
        if (!sample) throw std::runtime_error(sample.error());
        if (sample->training_repeat) continue;
        features.push_back(std::move(sample->hubert));
        ids.push_back(sample->speaker_id);
    }
    json::array written;
    for (auto& group : train::group_index_features(features, ids, !prepared->speakers.empty())) {
        auto all_rows = index::prepare_experiment_features(group.features, directory, group.speaker_id, stop);
        if (!all_rows) throw std::runtime_error(all_rows.error());
        auto& vectors = *all_rows;
        const auto rows = vectors.size(0);
        index::IvfBuildOptions ivf;
        ivf.stop = stop;
        index::PreclusterOptions precluster;
        precluster.stop = stop;
        auto training_features = vectors;
        if (rows > precluster.threshold) {
            auto clustered = index::precluster_features(vectors, precluster);
            if (!clustered) throw std::runtime_error(clustered.error());
            training_features = std::move(clustered->features);
        }
        const auto index_rows = training_features.size(0);
        ivf.nlist = static_cast<int>(std::max<int64_t>(
            1, std::min(static_cast<int64_t>(16.0 * std::sqrt(static_cast<double>(index_rows))), index_rows / 39)));
        const auto version = vectors.size(1) == 256 ? "v1" : "v2";
        const auto index_path = [&](bool trained) {
            return directory / utf8_path(index::make_ivf_index_name(
                {trained, ivf.nlist, ivf.nprobe, name, version, group.speaker_id}));
        };
        const auto centroids = index::train_ivf(training_features, ivf, index_path(true));
        if (!centroids) throw std::runtime_error(centroids.error());
        const auto added = index_path(false);
        const auto built = index::build_ivf_index_from_centroids(training_features, *centroids, added, ivf);
        if (!built) throw std::runtime_error(built.error());
        auto linked = index::link_external_index(added, outside, utf8_path(name));
        if (!linked) warnings.emplace_back(linked.error());
        written.emplace_back(path_text(added));
    }
    return written;
}

}  // namespace

ApiResponse TrainingJobs::handle(std::string_view route, const Params& params, const ServerOptions& server) {
    std::lock_guard lock(mutex_);
    if (route == "/train_status" || route == "/train_cancel") {
        if (params.contains("id") && params.integer("id", 0) != static_cast<int64_t>(next_id_)) {
            fail(404, "训练任务不存在");
        }
        if (route == "/train_cancel") {
            if (status_.at("state") != "running") fail(409, "没有正在运行的训练任务");
            worker_.request_stop();
            status_["cancel_requested"] = true;
        }
        return result_response(200, status_);
    }
    if (status_.at("state") == "running") fail(409, "已有训练任务正在运行");
    const auto directory = experiment_directory(params, server);
    if (route == "/multispeaker_manifest_submit") return write_speaker_manifest(params, directory);

    const bool preprocess = route == "/train_preprocess";
    const bool features = route == "/train_extract_f0_feature";
    const bool all = route == "/train_start_all";
    auto dataset = dataset_options(params, server, directory, preprocess || all, features || all);
    dataset.publish_snapshot = all;
    std::optional<train::TrainOptions> model;
    if (!preprocess && !features) model.emplace(model_options(params, server, directory));
    const auto outside = utf8_path(params.string("outside_index_root", path_text(server.rvc_root / "assets/indices")));
    if (worker_.joinable()) worker_.join();
    status_ = {{"state", "running"}, {"id", ++next_id_}, {"route", route}, {"stage", "开始"}};
    worker_ = std::jthread([this, directory, outside, dataset = std::move(dataset), model = std::move(model),
                            preprocess, features, all](std::stop_token stop) mutable {
        const auto update = [this](std::string_view key, const json::value& value) {
            std::lock_guard lock(mutex_);
            status_[key] = value;
        };
        const auto log = [&](int level, const std::string& message) {
            if (level < 3) update("message", json::value(message));
        };
        const auto run_dataset = [&](DatasetStage stage, const char* name) {
            update("stage", json::value(name));
            auto result = train::run_dataset_stage(dataset, stage, log);
            if (!result) throw std::runtime_error(result.error());
            return result;
        };
        try {
            json::object result;
            dataset.stop = stop;
            if (preprocess || features || all) {
                if (features) {
                    const auto needs_f0 = dataset.staged_f0_method
                        ? std::expected<bool, std::string>{*dataset.staged_f0_method != "none"}
                        : train::preprocessed_dataset_uses_f0(dataset.dataset_dir);
                    if (!needs_f0) throw std::runtime_error(needs_f0.error());
                    if (*needs_f0) (void)run_dataset(DatasetStage::Pitch, "提取 F0");
                    (void)run_dataset(DatasetStage::Hubert, "提取 HuBERT");
                }
                const auto prepared = run_dataset(all ? DatasetStage::All :
                    (preprocess ? DatasetStage::Preprocess : DatasetStage::Assemble), "准备数据集");
                result = {{"segments", prepared->segments}, {"seconds", prepared->seconds},
                          {"manifest", prepared->manifest_path}};
                if (all) model->manifest_path = prepared->manifest_path;
            }
            if (model) {
                update("stage", "训练");
                if (model->manifest_path.empty() && model->filelist_path.empty()) {
                    auto manifest = directory / "dataset/manifest.json";
                    if (!fs::is_regular_file(manifest)) manifest = directory / "manifest.json";
                    model->manifest_path = path_text(manifest);
                }
                const auto output_dir = utf8_path(model->output_model).parent_path();
                if (!output_dir.empty()) fs::create_directories(output_dir);
                std::optional<train::DatasetSummary> prepared;
                if (!model->manifest_path.empty()) {
                    auto checked = train::validate_prepared_dataset(model->manifest_path);
                    if (!checked) throw std::runtime_error(checked.error());
                    prepared.emplace(std::move(*checked));
                }
                const auto trained = train::train(*model, [&](const train::TrainProgress& progress) {
                    update("progress", progress.fraction);
                }, log, stop);
                if (!trained) throw std::runtime_error(trained.error());
                if (!fs::is_regular_file(utf8_path(trained->out_path))) {
                    throw std::runtime_error("训练完成时未找到输出模型");
                }
                result["model"] = trained->out_path;
                result["steps"] = trained->steps_done;
                result["epochs"] = trained->epochs_done;
                if (all) {
                    update("stage", "构建索引");
                    json::array warnings;
                    result["indexes"] = build_indexes(model->manifest_path, directory,
                        path_text(utf8_path(model->output_model).stem()), outside, warnings, stop);
                    if (!warnings.empty()) result["index_warnings"] = std::move(warnings);
                }
            }
            std::lock_guard lock(mutex_);
            status_["result"] = std::move(result);
            status_["state"] = "completed";
        } catch (const std::exception& error) {
            std::lock_guard lock(mutex_);
            status_["message"] = error.what();
            status_["state"] = stop.stop_requested() ? "cancelled" : "failed";
        }
    });
    return result_response(202, status_);
}

}  // namespace rvc::api

#endif
