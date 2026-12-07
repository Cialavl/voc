// rvc_test_train_multispeaker —— 多说话人训练链验收（扫描/清单/数据集/trainer/savee/推理）。
//
// 覆盖：
//   A. scan_multispeaker_root：官方 <名称>_<id>_<重复次数> 约定（id 0~109、repeat>=1、
//      同一 id 名称一致、目录需有音频），无效目录报错；output_key = ms%04d_s%03d_<sha1前10位>；
//      multispeaker_manifest.json 写出/读回一致。
//   B. build_dataset(speaker_root)：manifest.multispeaker/speakers/speaker_id 正确；
//      repeat=2 的说话人样本数 = 2 × repeat=1（同长度音频）；数据集目录落 multispeaker_manifest。
//   C. train(n_spk=3, speakers={0:Alice,2:Bob})：显式覆盖口径（旧 max(id)+1 兼容）——
//      底模 emb_g 扩到 3 行、按样本 sid 取行；导出 savee config[-3]=3 + speaker_info。
//   C2. train(n_spk=0 Auto)：官方口径（webui.py:1291-1296）——多说话人 emb_g 固定 110 行、
//      config[-3]=110、speaker_info 只声明实际说话人；rvc::io::load_checkpoint/parse_speaker_info 校验。
//   D. 推理：同一模型 sid=0 / sid=2 输出不同；未声明的 sid=1 也可用（数字行）。
//
// 模型/资产：RVC_ROOT（默认 Retrieval-based-Voice-Conversion-WebUI）：
//   assets/weights/f0G48k_infer.pth、assets/hubert_base/*、assets/rmvpe/rmvpe.pt。
// 输出：cwd/out/tmp/rvc_multispeaker_test（voc 根运行）。

#include "rvc/core/audio.hpp"
#include "rvc/core/utf8_path.hpp"
#include "rvc/io/checkpoint.hpp"
#include "rvc/models/hubert.hpp"
#include "rvc/models/rmvpe.hpp"
#include "rvc/models/synthesizer.hpp"
#include "rvc/pipeline/offline.hpp"
#include "rvc/train/dataset.hpp"
#include "rvc/train/trainer.hpp"
#include "test_util.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace {

constexpr const char* kDefaultRvcRoot =
    "Retrieval-based-Voice-Conversion-WebUI";
constexpr double kPi = 3.14159265358979323846;

std::string to_utf8(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

std::filesystem::path rvc_root() {
    if (const char* env = std::getenv("RVC_ROOT"); env != nullptr && *env != '\0') {
        return rvc::core::utf8_path(env);
    }
    return rvc::core::utf8_path(kDefaultRvcRoot);
}

std::filesystem::path output_root() {
    auto dir = rvc::core::utf8_path("out/tmp/rvc_multispeaker_test");
    std::error_code error;
    std::filesystem::create_directories(dir, error);
    return std::filesystem::absolute(dir);
}

/// 合成谐波音（f0 Hz，duration 秒，48 kHz PCM16 WAV）。
std::vector<float> make_voice(double f0_hz, double seconds) {
    const int sample_rate = 48000;
    const int64_t count = static_cast<int64_t>(seconds * sample_rate);
    std::vector<float> samples(static_cast<size_t>(count), 0.0F);
    double phase = 0.0;
    for (int64_t i = 0; i < count; ++i) {
        phase += 2.0 * kPi * f0_hz / sample_rate;
        double value = 0.0;
        for (int harmonic = 1; harmonic <= 4; ++harmonic) {
            value += 0.18 / harmonic * std::sin(static_cast<double>(harmonic) * phase);
        }
        samples[static_cast<size_t>(i)] = static_cast<float>(value);
    }
    return samples;
}

void write_wav(const std::filesystem::path& path, double f0_hz, double seconds) {
    const auto samples = make_voice(f0_hz, seconds);
    auto tensor = torch::from_blob(const_cast<float*>(samples.data()),
                                   {static_cast<int64_t>(samples.size())},
                                   torch::TensorOptions().dtype(torch::kFloat32))
                      .clone();
    auto saved = rvc::core::save_wav_pcm16(path, tensor, 48000);
    if (!saved) {
        std::printf("[FATAL] 写测试 wav 失败：%s\n", saved.error().c_str());
        std::exit(2);
    }
}

bool key_matches(const std::string& key) {
    // ms%04d_s%03d_<10 hex>
    if (key.size() < 14 || key.rfind("ms", 0) != 0) return false;
    const auto second = key.find('_', 2);
    const auto third = key.find('_', second + 1);
    if (second == std::string::npos || third == std::string::npos) return false;
    // 期望 ms<4 digits>_s<3 digits>_<10 hex>（官方 ms%04d_s%03d_%s）
    const std::string index_part = key.substr(2, second - 2);
    const std::string id_part = key.substr(second + 1, third - second - 1);
    const std::string digest = key.substr(third + 1);
    if (index_part.size() != 4 || id_part.size() != 4 || id_part[0] != 's' ||
        digest.size() != 10) {
        return false;
    }
    for (const char c : index_part) {
        if (c < '0' || c > '9') return false;
    }
    for (size_t i = 1; i < id_part.size(); ++i) {
        if (id_part[i] < '0' || id_part[i] > '9') return false;
    }
    for (const char c : digest) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

}  // namespace

int main() {
    rvc::test::Report report;
    const auto root = rvc_root();
    const auto out = output_root();
    const auto good_root = out / "good_root";
    const auto bad_root_no_suffix = out / "bad_root_no_suffix";
    const auto bad_root_id = out / "bad_root_id";
    const auto empty_root = out / "empty_root";
    for (const auto& dir : {good_root, bad_root_no_suffix, bad_root_id, empty_root}) {
        std::error_code error;
        std::filesystem::create_directories(dir, error);
    }

    // —— 准备素材 ——
    std::error_code error;
    std::filesystem::create_directories(good_root / "Alice_0_1", error);
    std::filesystem::create_directories(good_root / "Bob_2_2", error);
    std::filesystem::create_directories(bad_root_no_suffix / "NoSuffix", error);
    std::filesystem::create_directories(bad_root_id / "TooBig_110_1", error);
    write_wav(good_root / "Alice_0_1" / "a.wav", 180.0, 2.0);
    write_wav(good_root / "Bob_2_2" / "b.wav", 260.0, 2.0);
    write_wav(bad_root_no_suffix / "NoSuffix" / "x.wav", 200.0, 1.0);
    write_wav(bad_root_id / "TooBig_110_1" / "x.wav", 200.0, 1.0);

    // ================= A. 扫描 / 清单 =================
    {
        auto manifest = rvc::train::scan_multispeaker_root(to_utf8(good_root));
        report.check_condition("scan/ok", manifest.has_value());
        if (!manifest) {
            std::printf("[FAIL] %s\n", manifest.error().c_str());
        } else {
            report.check_condition("scan/speakers_size", manifest->speakers.size() == 2);
            report.check_condition("scan/speaker_ids",
                                   manifest->speakers.size() == 2 && manifest->speakers[0].id == 0 &&
                                       manifest->speakers[1].id == 2);
            report.check_condition("scan/speaker_names",
                                   manifest->speakers.size() == 2 &&
                                       manifest->speakers[0].name == "Alice" &&
                                       manifest->speakers[1].name == "Bob");
            report.check_condition("scan/entries_size", manifest->entries.size() == 2);
            std::map<int64_t, int64_t> repeat_by_id;
            for (const auto& entry : manifest->entries) {
                repeat_by_id[entry.speaker_id] = entry.repeat;
            }
            report.check_condition("scan/repeat", repeat_by_id[0] == 1 && repeat_by_id[2] == 2);
            bool keys_ok = true;
            for (const auto& entry : manifest->entries) {
                keys_ok = keys_ok && key_matches(entry.output_key);
            }
            report.check_condition("scan/output_key_format", keys_ok);
            auto second_scan = rvc::train::scan_multispeaker_root(to_utf8(good_root));
            bool deterministic = second_scan.has_value() &&
                                 second_scan->entries.size() == manifest->entries.size();
            if (deterministic) {
                for (size_t i = 0; i < manifest->entries.size(); ++i) {
                    deterministic = deterministic &&
                                    second_scan->entries[i].output_key == manifest->entries[i].output_key;
                }
            }
            report.check_condition("scan/output_key_deterministic", deterministic);

            // 写出/读回
            const auto ms_path = out / "good_root_manifest.json";
            auto written = rvc::train::write_multispeaker_manifest(to_utf8(ms_path), *manifest);
            report.check_condition("manifest/write", written.has_value());
            auto read_back = rvc::train::read_multispeaker_manifest(to_utf8(ms_path));
            report.check_condition("manifest/read", read_back.has_value());
            if (read_back) {
                report.check_condition("manifest/roundtrip_speakers",
                                       read_back->speakers.size() == 2 &&
                                           read_back->speakers[0].id == 0 &&
                                           read_back->speakers[1].name == "Bob");
                report.check_condition("manifest/roundtrip_entries",
                                       read_back->entries.size() == 2 &&
                                           read_back->entries[1].speaker_id == 2 &&
                                           read_back->entries[1].repeat == 2);
            }
        }
        auto bad1 = rvc::train::scan_multispeaker_root(to_utf8(bad_root_no_suffix));
        report.check_condition("scan/error_no_suffix", !bad1.has_value());
        auto bad2 = rvc::train::scan_multispeaker_root(to_utf8(bad_root_id));
        report.check_condition("scan/error_id_out_of_range", !bad2.has_value());
        auto bad3 = rvc::train::scan_multispeaker_root(to_utf8(empty_root));
        report.check_condition("scan/error_empty_root", !bad3.has_value());
        auto bad4 = rvc::train::scan_multispeaker_root(to_utf8(out / "not_exists_dir"));
        report.check_condition("scan/error_missing_root", !bad4.has_value());
    }

    // 手动行清单允许普通目录名，并且保留每行的训练配置。
    {
        const auto folder = out / rvc::core::utf8_path("音频目录") / "nested";
        std::filesystem::create_directories(folder);
        write_wav(folder / "sample.wav", 220.0, 2.0);
        const auto rows = rvc::train::build_multispeaker_rows({
            {to_utf8(folder.parent_path()), "甲", 5, 2},
            {to_utf8(folder), "冲突名称", 5, 1},
            {},
            {to_utf8(folder), "乙", 109, 1},
            {to_utf8(folder), "无效 ID", 110, 1},
        });
        report.check_condition("helper/validation", rows && rows->invalid_rows == std::vector<size_t>{2, 5});
        if (rows) {
            const auto source = to_utf8(out / "helper_manifest.json");
            const auto wrote = rvc::train::write_multispeaker_manifest(source, rows->manifest);
            const auto saved = rvc::train::read_multispeaker_manifest(source);
            report.check_condition("helper/roundtrip", wrote && saved && saved->rows.size() == 2 &&
                saved->rows[0].speaker_name == "甲" && saved->rows[0].repeat == 2 &&
                saved->entries.size() == 2 && saved->entries[0].output_key != saved->entries[1].output_key);
            rvc::train::DatasetOptions options;
            const auto fixture = out / "helper_dataset";
            std::filesystem::remove_all(fixture);
            options.dataset_dir = to_utf8(fixture);
            options.speaker_manifest = source;
            options.if_f0 = false;
            options.official_slicer = true;
            options.n_process = 1;
            const auto preprocessed = rvc::train::run_dataset_stage(options, rvc::train::DatasetStage::Preprocess);
            report.check_condition("helper/preprocess", preprocessed && preprocessed->segments == 3 &&
                preprocessed->speaker_count == 2 && preprocessed->speakers.back().id == 109);
        }
    }

    // ================= B. 数据集 =================
    const auto hubert_bin = root / "assets/hubert_base/pytorch_model.bin";
    const auto hubert_cfg = root / "assets/hubert_base/config.json";
    const auto rmvpe_pt = root / "assets/rmvpe/rmvpe.pt";
    const auto base_model = root / "assets/weights/f0G48k_infer.pth";
    const auto dataset_dir = out / "dataset";
    std::string manifest_path;
    {
        auto base = rvc::io::load_checkpoint(base_model);
        if (!base) {
            std::printf("[FATAL] 底模读取失败：%s\n", base.error().c_str());
            return 2;
        }
        std::string version = "v2";
        if (const auto it = base->metadata.find("version"); it != base->metadata.end()) {
            version = it->second.as_string();
        }
        const bool if_f0 = true;
        rvc::train::DatasetOptions options;
        options.dataset_dir = to_utf8(dataset_dir);
        options.speaker_root = to_utf8(good_root);
        options.hubert_weights = to_utf8(hubert_bin);
        options.hubert_config = to_utf8(hubert_cfg);
        options.rmvpe_weights = to_utf8(rmvpe_pt);
        options.sample_rate = 48000;
        options.if_f0 = if_f0;
        options.version = version;
        options.min_seconds = 1.0;
        options.max_seconds = 2.0;
        options.official_slicer = false;
        options.overwrite = true;
        options.device = torch::kCPU;

        const auto started = std::chrono::steady_clock::now();
        auto built = rvc::train::build_dataset(
            options, rvc::train::DatasetProgress{},
            [](int level, const std::string& text) {
                if (level <= 0 && text.find("跳过") == std::string::npos) {
                    std::printf("[dataset] %s\n", text.c_str());
                }
            });
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::printf("[time] build_dataset %.1fs\n", seconds);
        report.check_condition("dataset/build_ok", built.has_value());
        if (!built) {
            std::printf("[FAIL] %s\n", built.error().c_str());
        } else {
            manifest_path = built->manifest_path;
            report.check_condition("dataset/segments_positive", built->segments > 0);
            report.check_condition("dataset/speaker_count", built->speaker_count == 2);
            report.check_condition("dataset/speakers", built->speakers.size() == 2 &&
                                                        built->speakers[0].id == 0 &&
                                                        built->speakers[1].id == 2);
            report.check_condition("dataset/multispeaker_manifest_exists",
                                   std::filesystem::is_regular_file(
                                       rvc::core::utf8_path(built->multispeaker_manifest_path)));
            auto speakers = rvc::train::load_sample_speakers(built->manifest_path);
            report.check_condition("dataset/load_sample_speakers", speakers.has_value());
            if (speakers) {
                std::map<int64_t, int> counts;
                for (const int64_t id : *speakers) ++counts[id];
                report.check_condition("dataset/speaker_id_distribution",
                                       counts[0] == 1 && counts[2] == 2);
                std::printf("[dataset] speaker_id 分布：0=%d, 2=%d\n", counts[0], counts[2]);
            }
        }
    }

    // ================= C. 训练 + savee（显式覆盖 n_spk=3，向后兼容口径）=================
    const auto trained_model = out / "model" / "ms_trained.pth";
    {
        std::error_code dir_error;
        std::filesystem::create_directories(trained_model.parent_path(), dir_error);
        rvc::train::TrainOptions options;
        options.manifest_path = manifest_path;
        options.base_model = to_utf8(base_model);
        options.output_model = to_utf8(trained_model);
        options.epochs = 1;
        options.batch_size = 1;
        options.learning_rate = 1e-4;
        options.max_segments = 3;
        options.save_every = 1;
        options.use_gan = false;   // 只验证多说话人路径，GAN 由 train_smoke 覆盖
        options.grad_clip = 0.0;
        options.seed = 1234;
        options.device = torch::kCPU;
        options.n_spk = 3;   // 最大 id 2 + 1
        options.speakers = {{0, "Alice"}, {2, "Bob"}};
        std::vector<std::string> logs;
        const auto started = std::chrono::steady_clock::now();
        auto trained = rvc::train::train(options, nullptr,
                                         [&logs](int level, const std::string& text) {
                                             if (level <= 3) logs.push_back(text);
                                         });
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::printf("[time] train %.1fs\n", seconds);
        report.check_condition("train/ok", trained.has_value());
        if (!trained) {
            std::printf("[FAIL] %s\n", trained.error().c_str());
            for (const auto& line : logs) std::printf("        %s\n", line.c_str());
        } else {
            auto checkpoint = rvc::io::load_checkpoint(trained_model);
            report.check_condition("savee/load", checkpoint.has_value());
            if (checkpoint) {
                report.check_condition("savee/emb_g_rows",
                                       checkpoint->weight.contains("emb_g.weight") &&
                                           checkpoint->weight.at("emb_g.weight").size(0) == 3);
                report.check_condition("savee/config_size", checkpoint->config.size() == 18);
                report.check_condition("savee/config_spk_embed_dim",
                                       checkpoint->config.size() == 18 &&
                                           checkpoint->config[15].as_int() == 3);
                const auto speakers = rvc::io::parse_speaker_info(*checkpoint, 3);
                report.check_condition("savee/speaker_info_size", speakers.size() == 2);
                report.check_condition("savee/speaker_info_content",
                                       speakers.size() == 2 && speakers[0].id == 0 &&
                                           speakers[0].name == "Alice" && speakers[1].id == 2 &&
                                           speakers[1].name == "Bob");
                report.check_condition("savee/enc_q_removed",
                                       std::none_of(checkpoint->weight.begin(), checkpoint->weight.end(),
                                                    [](const auto& item) {
                                                        return item.first.rfind("enc_q", 0) == 0;
                                                    }));
            }
        }
    }

    // ================= C2. 官方口径（n_spk=0 Auto -> emb_g 固定 110 行）=================
    // 官方 81eed5e：多说话人训练 config 固定 spk_embed_dim=110（webui.py:1291-1296），
    // filelist 的 sid 逐样本传入 net_g（train/train.py:428-441）。
    // C++ TrainOptions.n_spk 默认 0 = Auto：数据集声明多说话人 -> 110 行（旧 max(id)+1 仅显式覆盖）。
    const auto official_model = out / "model" / "ms_official110.pth";
    {
        std::error_code dir_error;
        std::filesystem::create_directories(official_model.parent_path(), dir_error);
        rvc::train::TrainOptions options;
        options.manifest_path = manifest_path;
        options.base_model = to_utf8(base_model);
        options.output_model = to_utf8(official_model);
        options.epochs = 1;
        options.batch_size = 1;
        options.learning_rate = 1e-4;
        options.max_segments = 3;
        options.save_every = 1;
        options.use_gan = false;
        options.grad_clip = 0.0;
        options.seed = 1234;
        options.device = torch::kCPU;
        options.n_spk = 0;    // Auto：trainer 从数据集 speakers 判定多说话人
        options.speakers.clear();
        std::vector<std::string> logs;
        const auto started = std::chrono::steady_clock::now();
        auto trained = rvc::train::train(options, nullptr,
                                         [&logs](int level, const std::string& text) {
                                             if (level <= 3) logs.push_back(text);
                                         });
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::printf("[time] train(auto110) %.1fs\n", seconds);
        report.check_condition("auto110/ok", trained.has_value());
        if (!trained) {
            std::printf("[FAIL] %s\n", trained.error().c_str());
            for (const auto& line : logs) std::printf("        %s\n", line.c_str());
        } else {
            report.check_condition("auto110/summary_multispeaker", trained->multispeaker);
            report.check_condition(
                "auto110/summary_rows",
                trained->speaker_rows == rvc::train::kOfficialSpkEmbedDim);
            bool has_audit = false;
            for (const auto& line : logs) {
                if (line.find("[audit] emb_g 行数决策") != std::string::npos) has_audit = true;
            }
            report.check_condition("auto110/audit_logged", has_audit);
            auto checkpoint = rvc::io::load_checkpoint(official_model);
            report.check_condition("auto110/savee_load", checkpoint.has_value());
            if (checkpoint) {
                report.check_condition(
                    "auto110/savee_emb_g_rows",
                    checkpoint->weight.contains("emb_g.weight") &&
                        checkpoint->weight.at("emb_g.weight").size(0) ==
                            rvc::train::kOfficialSpkEmbedDim);
                report.check_condition("auto110/savee_config_size",
                                       checkpoint->config.size() == 18);
                report.check_condition(
                    "auto110/savee_config_spk_embed_dim",
                    checkpoint->config.size() == 18 &&
                        checkpoint->config[15].as_int() == rvc::train::kOfficialSpkEmbedDim);
                const auto speakers = rvc::io::parse_speaker_info(
                    *checkpoint, rvc::train::kOfficialSpkEmbedDim);
                report.check_condition("auto110/savee_speaker_info_size", speakers.size() == 2);
                report.check_condition("auto110/savee_speaker_info_content",
                                       speakers.size() == 2 && speakers[0].id == 0 &&
                                           speakers[0].name == "Alice" && speakers[1].id == 2 &&
                                           speakers[1].name == "Bob");
                report.check_condition(
                    "auto110/savee_enc_q_removed",
                    std::none_of(checkpoint->weight.begin(), checkpoint->weight.end(),
                                 [](const auto& item) {
                                     return item.first.rfind("enc_q", 0) == 0;
                                 }));
            }
        }
    }

    // ================= D. 推理：sid 0 / 1 / 2 =================
    {
        auto synth_ckpt = rvc::io::load_checkpoint(official_model);
        if (!synth_ckpt) {
            report.check_condition("infer/load_trained", false);
        } else {
            auto synth = rvc::models::Synthesizer::load(*synth_ckpt);
            auto hubert_ckpt = rvc::io::load_checkpoint(hubert_bin);
            auto hubert = hubert_ckpt ? rvc::models::HubertModel::load(*hubert_ckpt, hubert_cfg)
                                      : std::expected<std::unique_ptr<rvc::models::HubertModel>, std::string>(
                                            std::unexpected(hubert_ckpt.error()));
            auto rmvpe_ckpt = rvc::io::load_checkpoint(rmvpe_pt);
            auto rmvpe = rmvpe_ckpt ? rvc::models::Rmvpe::load(*rmvpe_ckpt)
                                    : std::expected<std::unique_ptr<rvc::models::Rmvpe>, std::string>(
                                          std::unexpected(rmvpe_ckpt.error()));
            report.check_condition("infer/load_models", synth.has_value() && hubert.has_value() &&
                                                            rmvpe.has_value());
            if (synth && hubert && rmvpe) {
                // 推理输入是 16 kHz（make_voice 生成的是 48 kHz 训练 wav，这里单独合成 16k）。
                // 3.5 s：RVC 离线管线对极短音频会切出空片段（官方 vc_single 也需要合理时长）。
                const int64_t count = 56000;
                std::vector<float> mono16(static_cast<size_t>(count));
                for (int64_t i = 0; i < count; ++i) {
                    mono16[static_cast<size_t>(i)] = static_cast<float>(
                        0.2 * std::sin(2.0 * kPi * 200.0 * static_cast<double>(i) / 16000.0));
                }
                const auto audio = torch::from_blob(mono16.data(), {count},
                                                    torch::TensorOptions().dtype(torch::kFloat32))
                                       .clone();
                std::vector<torch::Tensor> outputs;
                for (const int64_t sid : {int64_t{0}, int64_t{1}, int64_t{2}}) {
                    rvc::pipeline::OfflineOptions pipeline_options;
                    pipeline_options.f0_method = "rmvpe";
                    pipeline_options.sid = sid;
                    rvc::pipeline::OfflinePipeline pipeline(**hubert, **synth, **rmvpe,
                                                            pipeline_options);
                    auto converted = pipeline.process(audio.clone());
                    report.check_condition("infer/sid" + std::to_string(sid),
                                           converted.has_value() && converted->numel() > 0);
                    if (converted && converted->numel() > 0) outputs.push_back(converted->clone());
                }
                if (outputs.size() == 3) {
                    // 手动按元素求最大差（输出是 CPU float32；避免对空张量做 reduction）。
                    const auto a0 = outputs[0].to(torch::kCPU).contiguous();
                    const auto a1 = outputs[1].to(torch::kCPU).contiguous();
                    const auto a2 = outputs[2].to(torch::kCPU).contiguous();
                    report.check_condition("infer/output_lengths",
                                           a0.numel() == a1.numel() && a0.numel() == a2.numel());
                    double diff_0_2 = 0.0;
                    double diff_0_1 = 0.0;
                    const float* p0 = a0.data_ptr<float>();
                    const float* p1 = a1.data_ptr<float>();
                    const float* p2 = a2.data_ptr<float>();
                    for (int64_t i = 0; i < a0.numel(); ++i) {
                        diff_0_2 = std::max<double>(
                            diff_0_2, std::fabs(static_cast<double>(p0[i]) - static_cast<double>(p2[i])));
                        diff_0_1 = std::max<double>(
                            diff_0_1, std::fabs(static_cast<double>(p0[i]) - static_cast<double>(p1[i])));
                    }
                    report.check_condition("infer/sid_changes_output", diff_0_2 > 1e-5);
                    report.check_condition("infer/undeclared_sid_works",
                                           outputs[1].numel() > 0 && diff_0_1 > 0.0);
                    std::printf("[infer] max|sid0-sid2|=%.6f  max|sid0-sid1|=%.6f\n", diff_0_2,
                                diff_0_1);
                }
            }
        }
    }

    return report.exit_code();
}
