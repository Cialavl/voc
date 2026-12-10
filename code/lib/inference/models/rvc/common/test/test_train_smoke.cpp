// rvc_test_train_smoke —— RVC C++ 训练链端到端 smoke（P0-3 mel 口径 + P1 底模布局/判别器/导出）。
//
// 覆盖（数据驱动用例表）：
//   1) 48k v2（savee 训练底模 f0G48k_trainbase.pth）：mel 口径 [128, floor(N/hop)]、段长 36 帧、
//      MPD V2（9 个子判别器）、梯度默认不裁剪（日志 clip=off + grad_norm_g/d）；
//   2) 48k v1（官方 download 布局 assets/pretrained_v1/f0G48k.pth，无 config/float16）：
//      自动推断 config/version/sr/f0、MPD V1（7 个子判别器）、段长 24 帧、训练 + 导出；
//   3) 48k v2（官方 download 布局 assets/pretrained_v2/f0G48k.pth）：MPD V2（9）+ 显式 grad_clip=1.0
//      验证裁剪开关仍可用；
//   4) 32k v2（savee 训练底模 f0G32k_trainbase.pth）：n_mels=80、段长 40 帧；
//   5) P1-8（仅 CUDA）：AMP(fp16 autocast+GradScaler) / GPU 数据缓存基准 + task-30 小项：
//      wall time、cudaMalloc 池峰值（CUDACachingAllocator）、与 fp32 的 loss 一致性、
//      AMP 导出模型可重载、AMP + 断点续训可用；默认 amp_init_scale=65536 的 12-step 用例
//      断言 generator_steps_applied>0，amp_init_scale=512 的 4-step 短训练用例也断言出现
//      有效 step（并检查短训练告警日志）。
//   每个用例训练 1 epoch，并校验导出 savee 对齐官方 process_ckpt.savee：
//      weight 剔除 enc_q、全部 float16、config/sr/f0/version 字段正确，
//      rvc::io::load_checkpoint + NetG::load + 推理 Synthesizer::load/infer 均可加载。
//
// 依赖（缺任意一个 → 打印 [SKIP] 返回 0；RVC_TRAIN_SMOKE_REQUIRE=1 时返回 3）：
//   <RVC 仓库>/assets/weights/f0G48k_trainbase.pth、f0G32k_trainbase.pth
//   <RVC 仓库>/assets/pretrained_v1/f0G48k.pth、assets/pretrained_v2/f0G48k.pth
//   <RVC 仓库>/assets/hubert_base/{pytorch_model.bin,config.json}、assets/rmvpe/rmvpe.pt
//   一个 >= 8s 的 wav：<voc>/out/rvc_train/heldout_48k.wav 或 RVC 参考 wav
//
// 运行：out\bin\rvc_test_train_smoke.exe [输出目录]
//   RVC_ROOT / RVC_TRAIN_SMOKE_DIR / RVC_TRAIN_SMOKE_WAV / RVC_TRAIN_SMOKE_DEVICE=cpu

#include "rvc/io/checkpoint.hpp"
#include "rvc/models/synthesizer.hpp"
#include "rvc/train/dataset.hpp"
#include "rvc/train/features.hpp"
#include "rvc/train/trainer.hpp"
#include "lib/training/conversion/rvc/common/train/netg_train.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::string to_utf8(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

std::filesystem::path voc_root_from_exe(const char* argv0) {
    std::error_code error;
    const auto exe = std::filesystem::absolute(argv0 != nullptr ? argv0 : ".", error);
    if (error) {
        return {};
    }
    return exe.parent_path().parent_path().parent_path();
}

std::string env_or_empty(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr ? std::string{value} : std::string{};
}

bool path_exists(const std::filesystem::path& path) {
    std::error_code error;
    return std::filesystem::exists(path, error) && !error;
}

int g_failures = 0;

void check(const std::string& name, bool ok, const std::string& detail) {
    std::printf("[%s] %-36s %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
    if (!ok) {
        ++g_failures;
    }
}

std::string value_text(const rvc::io::Value& value) {
    switch (value.kind()) {
    case rvc::io::Value::Kind::Int:
        return std::to_string(value.as_int());
    case rvc::io::Value::Kind::Double: {
        char buffer[64];
        std::snprintf(buffer, sizeof(buffer), "%.6g", value.as_double());
        return buffer;
    }
    case rvc::io::Value::Kind::String:
        return value.as_string();
    case rvc::io::Value::Kind::Bool:
        return value.as_bool() ? "true" : "false";
    case rvc::io::Value::Kind::List:
    case rvc::io::Value::Kind::Tuple: {
        std::string text = "[";
        const auto& items = value.as_sequence();
        for (size_t index = 0; index < items.size(); ++index) {
            if (index != 0) {
                text += ",";
            }
            text += value_text(items[index]);
        }
        text += "]";
        return text;
    }
    default:
        return "?";
    }
}

std::string config_signature(const std::vector<rvc::io::Value>& config) {
    std::string text;
    for (size_t index = 0; index < config.size(); ++index) {
        if (index != 0) {
            text += ",";
        }
        text += value_text(config[index]);
    }
    return text;
}

bool contains(const std::vector<std::string>& logs, const std::string& needle) {
    return std::any_of(logs.begin(), logs.end(), [&](const std::string& line) {
        return line.find(needle) != std::string::npos;
    });
}

const rvc::io::Value* metadata_value(const rvc::io::Checkpoint& checkpoint, const std::string& key) {
    const auto found = checkpoint.metadata.find(key);
    return found == checkpoint.metadata.end() ? nullptr : &found->second;
}

struct SmokeCase {
    std::string name;
    std::string base_relative;   // 相对 RVC 仓库根
    bool download_layout = false;
    int sample_rate = 48000;
    std::string version = "v2";
    int expected_n_mels = 128;
    int expected_discriminators = 9;
    int64_t expected_segment_frames = 36;
    int expected_hubert_dim = 768;
    int expected_savee_tensors = 457;
    int max_segments = 2;
    double grad_clip = 0.0;
    /// 导出 savee 的官方 config 签名（process_ckpt.savee / configs/*.json 顺序）。
    std::string expected_config;
};

std::string dataset_key(const SmokeCase& test_case) {
    return std::to_string(test_case.sample_rate / 1000) + "k_" + test_case.version;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    const auto voc_root = voc_root_from_exe(argc > 0 ? argv[0] : nullptr);
    const std::string rvc_root_env = env_or_empty("RVC_ROOT");
    const auto rvc_root = !rvc_root_env.empty()
                              ? std::filesystem::path{rvc_root_env}
                              : voc_root / "Retrieval-based-Voice-Conversion-WebUI";
    std::string out_dir_text = env_or_empty("RVC_TRAIN_SMOKE_DIR");
    if (out_dir_text.empty() && argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
        out_dir_text = argv[1];
    }
    if (out_dir_text.empty()) {
        out_dir_text = to_utf8(voc_root / "out" / "rvc_train" / "smoke_p03");
    }
    const auto out_dir = std::filesystem::path{out_dir_text};
    const bool require = !env_or_empty("RVC_TRAIN_SMOKE_REQUIRE").empty();
    const bool use_cuda =
        env_or_empty("RVC_TRAIN_SMOKE_DEVICE") != "cpu" && torch::cuda::is_available();
    const auto device = use_cuda ? torch::Device(torch::kCUDA, 0) : torch::Device(torch::kCPU);

    std::printf("=== rvc_test_train_smoke ===\n");
    std::printf("[paths] voc=%s\n", to_utf8(voc_root).c_str());
    std::printf("[paths] rvc=%s\n", to_utf8(rvc_root).c_str());
    std::printf("[paths] out=%s device=%s\n", to_utf8(out_dir).c_str(),
                use_cuda ? "cuda" : "cpu");

    // ---- 输入资产 ----
    std::string wav_env = env_or_empty("RVC_TRAIN_SMOKE_WAV");
    std::vector<std::filesystem::path> wav_candidates = {
        wav_env.empty() ? std::filesystem::path{} : std::filesystem::path{wav_env},
        voc_root / "out" / "rvc_train" / "heldout_48k.wav",
        rvc_root / "rvc_cpp" / "out" / "ref" / "ab_compare" / "ako" / "python_run1.wav",
    };
    std::filesystem::path wav;
    for (const auto& candidate : wav_candidates) {
        if (!candidate.empty() && path_exists(candidate)) {
            wav = candidate;
            break;
        }
    }
    const auto hubert_bin = rvc_root / "assets" / "hubert_base" / "pytorch_model.bin";
    const auto hubert_config = rvc_root / "assets" / "hubert_base" / "config.json";
    const auto rmvpe_pt = rvc_root / "assets" / "rmvpe" / "rmvpe.pt";

    const std::vector<SmokeCase> cases = {
        {"48k_v2_savee",
         "assets/weights/f0G48k_trainbase.pth",
         false,
         48000,
         "v2",
         128,
         9,
         36,
         768,
         457,
         4,
         0.0,
         "1025,32,192,192,768,2,6,3,0,1,[3,7,11],[[1,3,5],[1,3,5],[1,3,5]],[12,10,2,2],512,[24,20,4,4],109,256,48000"},
        {"48k_v1_download",
         "assets/pretrained_v1/f0G48k.pth",
         true,
         48000,
         "v1",
         128,
         7,
         24,
         256,
         516,
         2,
         0.0,
         "1025,32,192,192,768,2,6,3,0,1,[3,7,11],[[1,3,5],[1,3,5],[1,3,5]],[10,6,2,2,2],512,[16,16,4,4,4],109,256,48000"},
        {"48k_v2_download_clip",
         "assets/pretrained_v2/f0G48k.pth",
         true,
         48000,
         "v2",
         128,
         9,
         36,
         768,
         457,
         2,
         1.0,
         "1025,32,192,192,768,2,6,3,0,1,[3,7,11],[[1,3,5],[1,3,5],[1,3,5]],[12,10,2,2],512,[24,20,4,4],109,256,48000"},
        {"32k_v2_savee",
         "assets/weights/f0G32k_trainbase.pth",
         false,
         32000,
         "v2",
         80,
         9,
         40,
         768,
         457,
         2,
         0.0,
         "513,32,192,192,768,2,6,3,0,1,[3,7,11],[[1,3,5],[1,3,5],[1,3,5]],[10,8,2,2],512,[20,16,4,4],109,256,32000"},
    };

    bool prerequisites_ok = !wav.empty() && path_exists(hubert_bin) &&
                            path_exists(hubert_config) && path_exists(rmvpe_pt);
    for (const auto& test_case : cases) {
        prerequisites_ok = prerequisites_ok && path_exists(rvc_root / test_case.base_relative);
    }
    if (!prerequisites_ok) {
        std::printf("[SKIP] 缺少 smoke 依赖：\n");
        std::printf("       wav=%s\n", wav.empty() ? "(未找到)" : to_utf8(wav).c_str());
        std::printf("       hubert=%s rmvpe=%s\n", path_exists(hubert_bin) ? "ok" : "missing",
                    path_exists(rmvpe_pt) ? "ok" : "missing");
        for (const auto& test_case : cases) {
            std::printf("       base[%s]=%s\n", test_case.name.c_str(),
                        path_exists(rvc_root / test_case.base_relative) ? "ok" : "missing");
        }
        return require ? 3 : 0;
    }
    std::printf("[paths] wav=%s\n", to_utf8(wav).c_str());

    std::error_code error;
    std::filesystem::create_directories(out_dir, error);
    if (error) {
        std::printf("[FATAL] 无法创建输出目录 %s：%s\n", to_utf8(out_dir).c_str(),
                    error.message().c_str());
        return 2;
    }

    // ---- 数据集缓存（按 采样率+版本；官方 Slicer2，最多 15s）----
    std::map<std::string, std::string> manifest_by_key;
    auto ensure_dataset = [&](const SmokeCase& test_case) -> std::string {
        const std::string key = dataset_key(test_case);
        if (const auto found = manifest_by_key.find(key); found != manifest_by_key.end()) {
            return found->second;
        }
        rvc::train::DatasetOptions dataset_options;
        dataset_options.dataset_dir = to_utf8(out_dir / ("dataset_" + key));
        dataset_options.wavs = {to_utf8(wav)};
        dataset_options.hubert_weights = to_utf8(hubert_bin);
        dataset_options.hubert_config = to_utf8(hubert_config);
        dataset_options.rmvpe_weights = to_utf8(rmvpe_pt);
        dataset_options.sample_rate = test_case.sample_rate;
        dataset_options.if_f0 = true;
        dataset_options.version = test_case.version;
        dataset_options.max_seconds_total = 15;
        dataset_options.official_slicer = true;
        dataset_options.overwrite = true;
        dataset_options.device = device;
        dataset_options.seed = 1234;
        const auto started = Clock::now();
        auto dataset = rvc::train::build_dataset(dataset_options, rvc::train::DatasetProgress{},
                                                 nullptr);
        if (!dataset) {
            check("build_dataset_" + key, false, dataset.error());
            return {};
        }
        check("build_dataset_" + key, dataset->segments >= 1,
              std::to_string(dataset->segments) + " 段 / " + std::to_string(dataset->seconds) +
                  "s / " + std::to_string(elapsed(started)) + "s");
        // spec 口径：n_mels 按采样率、帧数 = floor(N/hop)（允许 -2，见 test_train_dataset）。
        const auto params =
            rvc::train::training_mel_params_for_sample_rate(test_case.sample_rate);
        const size_t check_count =
            std::min<size_t>(2, static_cast<size_t>(std::max(0, dataset->segments)));
        for (size_t index = 0; index < check_count; ++index) {
            auto sample = rvc::train::load_sample(dataset->manifest_path, index);
            if (!sample) {
                check("load_sample_" + key + "_" + std::to_string(index), false,
                      sample.error());
                continue;
            }
            const int64_t floor_frames =
                sample->audio.numel() / params.hop_length;
            const int64_t spec_frames = sample->spec.size(1);
            check("spec_" + key + "_" + std::to_string(index),
                  sample->spec.size(0) == test_case.expected_n_mels && floor_frames > 0 &&
                      spec_frames <= floor_frames && spec_frames >= floor_frames - 2 &&
                      sample->hubert.size(0) * 2 == spec_frames &&
                      sample->hubert.size(1) == test_case.expected_hubert_dim,
                  "n_mels=" + std::to_string(sample->spec.size(0)) + " spec_frames=" +
                      std::to_string(spec_frames) + " floor(N/hop)=" +
                      std::to_string(floor_frames) + " hubert_dim=" +
                      std::to_string(sample->hubert.size(1)));
        }
        manifest_by_key.emplace(key, dataset->manifest_path);
        return dataset->manifest_path;
    };

    // ---- 每个用例：训练 1 epoch + 校验日志/导出 ----
    for (const auto& test_case : cases) {
        std::printf("\n==== %s（%d Hz / %s / download_layout=%d）====\n",
                    test_case.name.c_str(), test_case.sample_rate, test_case.version.c_str(),
                    static_cast<int>(test_case.download_layout));
        const std::string manifest = ensure_dataset(test_case);
        if (manifest.empty()) {
            check("train_" + test_case.name, false, "数据集构建失败");
            continue;
        }
        const auto params =
            rvc::train::training_mel_params_for_sample_rate(test_case.sample_rate);
        const std::string suffix = std::to_string(test_case.sample_rate / 1000) + "k_" +
                                   test_case.version;

        rvc::train::TrainOptions train_options;
        train_options.manifest_path = manifest;
        train_options.base_model = to_utf8(rvc_root / test_case.base_relative);
        train_options.output_model = to_utf8(out_dir / ("smoke_" + test_case.name + ".pth"));
        train_options.epochs = 1;
        train_options.batch_size = 2;
        train_options.max_segments = test_case.max_segments;
        train_options.learning_rate = 1e-4;
        train_options.grad_clip = test_case.grad_clip;
        train_options.seed = 1234;
        train_options.device = device;
        train_options.use_gan = true;
        train_options.gan_warmup_epochs = 0;   // 首轮就训练判别器（验证 V1/V2 选择与 D grad norm）
        train_options.use_kl = true;
        std::vector<std::string> logs;
        const auto train_started = Clock::now();
        auto trained = rvc::train::train(
            train_options, nullptr,
            [&logs](int /*level*/, const std::string& text) { logs.push_back(text); });
        const double train_seconds = elapsed(train_started);
        if (!trained) {
            check("train_" + test_case.name, false, trained.error());
            for (const auto& line : logs) {
                if (line.find("底模布局") != std::string::npos ||
                    line.find("GAN 已启用") != std::string::npos) {
                    std::printf("  [log] %s\n", line.c_str());
                }
            }
            continue;
        }
        check("train_" + test_case.name, true,
              "steps=" + std::to_string(trained->steps_done) + " mel_loss=" +
                  std::to_string(trained->last_mel_loss) + " loss=" +
                  std::to_string(trained->last_loss) + " / " +
                  std::to_string(train_seconds) + "s");

        // ---- 底模布局 / 判别器版本 / 段长 / 梯度裁剪日志 ----
        if (test_case.download_layout) {
            check("base_layout_" + test_case.name,
                  contains(logs, "底模布局：官方 download 布局") &&
                      contains(logs, "version=" + test_case.version),
                  "日志含「底模布局：官方 download 布局」且 version=" + test_case.version);
        }
        const std::string expected_disc =
            test_case.expected_discriminators == 7 ? "MPD V1（7 个子判别器"
                                                   : "MPD V2（9 个子判别器";
        check("discriminator_" + test_case.name, contains(logs, expected_disc), expected_disc);
        const std::string expected_segment =
            "训练段长 " + std::to_string(test_case.expected_segment_frames) + " 帧";
        check("segment_size_" + test_case.name, contains(logs, expected_segment),
              expected_segment);
        check("grad_norm_log_" + test_case.name,
              contains(logs, "grad_norm_g=") &&
                  contains(logs, "grad_norm_d="),
              "日志含 grad_norm_g= / grad_norm_d=");
        if (test_case.grad_clip > 0.0) {
            check("grad_clip_on_" + test_case.name, contains(logs, "clip=1.000000"),
                  "日志含 clip=1.000000");
        } else {
            check("grad_clip_official_default_" + test_case.name,
                  contains(logs, "clip=off(官方:只统计不裁剪)"),
                  "日志含 clip=off(官方:只统计不裁剪)");
        }
        const bool loss_ok = std::isfinite(trained->last_loss) &&
                             std::isfinite(trained->last_mel_loss) &&
                             trained->last_mel_loss > 0.0F;
        check("loss_finite_" + test_case.name, loss_ok,
              "last_loss=" + std::to_string(trained->last_loss) +
                  " last_mel_loss=" + std::to_string(trained->last_mel_loss));

        // ---- 导出 savee 对齐官方 process_ckpt.savee ----
        const auto model_path = std::filesystem::path{trained->out_path};
        auto exported = rvc::io::load_checkpoint(to_utf8(model_path));
        if (!exported) {
            check("export_load_" + test_case.name, false, exported.error());
            continue;
        }
        bool no_enc_q = true;
        bool all_half = true;
        for (const auto& [name, tensor] : exported->weight) {
            if (name.rfind("enc_q", 0) == 0) {
                no_enc_q = false;
            }
            if (tensor.scalar_type() != torch::kHalf) {
                all_half = false;
            }
        }
        check("export_no_enc_q_" + test_case.name, no_enc_q, "weight 里没有 enc_q.*");
        check("export_half_" + test_case.name, all_half, "weight 全部 float16（half storage）");
        check("export_weight_count_" + test_case.name,
              static_cast<int>(exported->weight.size()) == test_case.expected_savee_tensors,
              std::to_string(exported->weight.size()) + "（期望 " +
                  std::to_string(test_case.expected_savee_tensors) + "）");
        const std::string signature = config_signature(exported->config);
        check("export_config_" + test_case.name,
              exported->config.size() == 18 && signature == test_case.expected_config,
              "config=" + signature);
        const auto* sr_value = metadata_value(*exported, "sr");
        const auto* f0_value = metadata_value(*exported, "f0");
        const auto* version_value = metadata_value(*exported, "version");
        check("export_fields_" + test_case.name,
              sr_value != nullptr && sr_value->is_int() &&
                  sr_value->as_int() == test_case.sample_rate && f0_value != nullptr &&
                  f0_value->is_int() && f0_value->as_int() == 1 && version_value != nullptr &&
                  version_value->is_string() &&
                  version_value->as_string() == test_case.version,
              std::string("sr/f0/version = ") +
                  (sr_value ? std::to_string(sr_value->as_int()) : "?") + "/" +
                  (f0_value ? std::to_string(f0_value->as_int()) : "?") + "/" +
                  (version_value ? version_value->as_string() : "?"));
        auto netg = rvc::train::NetG::load(*exported, torch::Device(torch::kCPU));
        check("export_reload_netg_" + test_case.name, netg.has_value(),
              netg ? "sr=" + std::to_string((*netg)->sample_rate()) + " if_f0=" +
                         std::to_string((*netg)->if_f0())
                   : netg.error());
        auto synth = rvc::models::Synthesizer::load(*exported);
        if (!synth) {
            check("export_reload_infer_" + test_case.name, false, synth.error());
        } else try {
            (*synth)->to(torch::kCPU);
            // 推理 Synthesizer 的 phone 已是 100Hz 特征（offline pipeline 在调用前做 ×2 插值），
            // lengths/pitch/nsff0 都用 100Hz 帧数。
            const int64_t frames100 = 40;
            const torch::Tensor phone =
                torch::zeros({1, frames100, test_case.expected_hubert_dim},
                             torch::TensorOptions().dtype(torch::kFloat32));
            const torch::Tensor lengths =
                torch::tensor({frames100}, torch::TensorOptions().dtype(torch::kLong));
            const torch::Tensor pitch =
                torch::zeros({1, frames100}, torch::TensorOptions().dtype(torch::kLong));
            const torch::Tensor nsff0 =
                torch::zeros({1, frames100}, torch::TensorOptions().dtype(torch::kFloat32));
            const torch::Tensor sid =
                torch::tensor({0}, torch::TensorOptions().dtype(torch::kLong));
            const auto audio = (*synth)->infer(phone, lengths, pitch, nsff0, sid);
            const int64_t hop = test_case.sample_rate / 100;
            check("export_infer_" + test_case.name,
                  audio.numel() == frames100 * hop &&
                      torch::isfinite(audio).all().item<bool>(),
                  "infer audio numel=" + std::to_string(audio.numel()) + " dtype=" +
                      std::string(audio.scalar_type() == torch::kFloat32 ? "float32" : "other"));
        } catch (const std::exception& error) {
            check("export_reload_infer_" + test_case.name, false,
                  std::string("Synthesizer 加载/推理异常：") + error.what());
        }
        std::printf("[train] %s：n_mels=%lld segment=%lld subs=%d download=%d\n",
                    test_case.name.c_str(), static_cast<long long>(params.n_mels),
                    static_cast<long long>(test_case.expected_segment_frames),
                    test_case.expected_discriminators,
                    static_cast<int>(test_case.download_layout));
    }

    // ========================================================================
    // P1-8：AMP(fp16) / GPU 数据缓存 基准（仅 CUDA；默认关不影响上面 4 个用例）
    // ========================================================================
    if (!use_cuda) {
        std::printf("[SKIP] AMP / GPU 数据缓存基准需要 CUDA（当前 device=cpu）\n");
    } else {
        std::printf("\n---- P1-8: AMP / GPU 数据缓存基准（默认 12 steps；amp_scale512_short=4 steps；2 轮取最小）----\n");
        const auto peak_allocated_mb = [] {
            const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(0);
            const auto index = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
            return static_cast<double>(stats.allocated_bytes[index].peak) / (1024.0 * 1024.0);
        };
        const auto reset_peak_allocated = [] {
            c10::cuda::CUDACachingAllocator::resetPeakStats(0);
        };
        const auto manifest_it = manifest_by_key.find("48k_v2");
        if (manifest_it == manifest_by_key.end()) {
            check("perf_requires_48k_dataset", false, "48k_v2 数据集未构建");
        } else {
            struct PerfCase {
                const char* name;
                bool amp;
                bool cache;
                int epochs = 6;              // 6 epochs × 2 steps = 12 steps（AMP 需足够 step 才恢复）
                float amp_init_scale = 65536.0F;   // 官方默认；短训练可调低
            };
            const std::vector<PerfCase> perf_cases = {
                {"fp32", false, false, 6, 65536.0F},
                {"amp", true, false, 6, 65536.0F},
                {"cache", false, true, 6, 65536.0F},
                {"amp_cache", true, true, 6, 65536.0F},
                // task-30：极短训练（4 step）把初始 scale 降到 512，验证仍能产生有效 step。
                {"amp_scale512_short", true, false, 2, 512.0F},
            };
            struct PerfResult {
                std::string name;
                bool ok = false;
                double seconds = 0.0;
                double peak_mb = 0.0;
                float step1_loss = 0.0F;
                float step1_mel = 0.0F;
                bool amp_enabled = false;
                int64_t cached_mb = 0;
                int64_t amp_skips = 0;
                int64_t steps_applied = 0;
                float amp_init_scale = 65536.0F;
                std::string model_path;
            };
            std::vector<PerfResult> perf_results;
            const auto make_perf_options = [&](const PerfCase& perf_case, int epochs,
                                               const std::string& output_model) {
                rvc::train::TrainOptions options;
                options.manifest_path = manifest_it->second;
                options.base_model = to_utf8(rvc_root / "assets/weights/f0G48k_trainbase.pth");
                options.output_model = output_model;
                options.epochs = epochs;
                options.batch_size = 2;
                options.max_segments = 4;
                options.learning_rate = 1e-4;
                options.disc_lr = 1e-4F;
                options.seed = 1234;
                options.device = device;
                options.use_gan = true;
                options.gan_warmup_epochs = 0;
                options.use_kl = true;
                options.use_amp = perf_case.amp;
                options.amp_init_scale = perf_case.amp_init_scale;
                options.cache_data_on_device = perf_case.cache;
                return options;
            };
            for (const auto& perf_case : perf_cases) {
                // 预热一次（cudnn autotune / allocator 池 / 模型加载），再测正式 4 steps，
                // 避免「先跑的配置」承担一次性开销造成 wall time 顺序偏差。
                auto warm_options = make_perf_options(
                    perf_case, 1, to_utf8(out_dir / (std::string("perf_warm_") + perf_case.name + ".pth")));
                warm_options.max_segments = 2;
                (void)rvc::train::train(warm_options, nullptr, nullptr);
                // 2 轮计时取最小值（单轮 GPU 小样本噪声大；warmup 已消除一次性开销）。
                std::vector<std::string> perf_logs;
                std::map<std::pair<int, int>, float> perf_losses;
                std::map<std::pair<int, int>, float> perf_mels;
                PerfResult result;
                result.name = perf_case.name;
                result.amp_init_scale = perf_case.amp_init_scale;
                double best_seconds = std::numeric_limits<double>::max();
                for (int round = 0; round < 2; ++round) {
                    rvc::train::TrainOptions perf_options = make_perf_options(
                        perf_case, perf_case.epochs,
                        to_utf8(out_dir / (std::string("perf_") + perf_case.name + ".pth")));
                    reset_peak_allocated();
                    const auto perf_started = Clock::now();
                    auto perf_trained = rvc::train::train(
                        perf_options,
                        [&perf_losses, &perf_mels](const rvc::train::TrainProgress& progress) {
                            if (progress.stage == "训练") {
                                perf_losses[{progress.epoch, progress.step}] = progress.loss;
                                perf_mels[{progress.epoch, progress.step}] = progress.mel_loss;
                            }
                        },
                        [&perf_logs](int /*level*/, const std::string& text) {
                            perf_logs.push_back(text);
                        });
                    best_seconds = std::min(best_seconds, elapsed(perf_started));
                    result.peak_mb = std::max(result.peak_mb, peak_allocated_mb());
                    result.ok = perf_trained.has_value();
                    if (perf_trained) {
                        result.amp_enabled = perf_trained->amp_enabled;
                        result.cached_mb = perf_trained->cached_data_mb;
                        result.amp_skips = perf_trained->amp_skipped_steps;
                        result.steps_applied = perf_trained->generator_steps_applied;
                        result.model_path = perf_trained->out_path;
                        if (const auto it = perf_losses.find({1, 1}); it != perf_losses.end()) {
                            result.step1_loss = it->second;
                        }
                        if (const auto it = perf_mels.find({1, 1}); it != perf_mels.end()) {
                            result.step1_mel = it->second;
                        }
                    } else {
                        perf_logs.push_back("train error: " + perf_trained.error());
                        break;
                    }
                }
                result.seconds = best_seconds;
                check(std::string("perf_") + perf_case.name,
                      result.ok && std::isfinite(result.step1_loss),
                      result.ok ? ("seconds=" + std::to_string(result.seconds) +
                                  " peakMB=" + std::to_string(result.peak_mb) +
                                  " step1_loss=" + std::to_string(result.step1_loss) +
                                  " amp_skips=" + std::to_string(result.amp_skips) +
                                  " steps_applied=" + std::to_string(result.steps_applied))
                                : perf_logs.back());
                if (perf_case.amp) {
                    check(std::string("perf_amp_log_") + perf_case.name,
                          contains(perf_logs, "AMP：开启"), "日志含 AMP：开启");
                    // 12 步里允许前几步被 GradScaler 跳过，但必须至少真正执行过 optimizer.step。
                    check(std::string("perf_amp_steps_applied_") + perf_case.name,
                          result.steps_applied > 0,
                          "实际 optimizer.step 次数=" + std::to_string(result.steps_applied) +
                              "（跳过=" + std::to_string(result.amp_skips) + "）");
                    if (perf_case.amp_init_scale >= 65536.0F) {
                        // task-30：默认 init_scale 下连续跳过 >=5 且尚无有效 step 时必须告警。
                        check(std::string("perf_amp_short_warning_") + perf_case.name,
                              contains(perf_logs, "极短训练可能全部被 GradScaler 跳过"),
                              "默认 init_scale=65536 下出现「极短训练可能全部被跳过」告警");
                    } else {
                        // task-30：调低 amp_init_scale 后，短训练（4 step）也应出现有效 step。
                        check(std::string("perf_amp_init_scale_effective_") + perf_case.name,
                              result.steps_applied > 0 && result.amp_skips <= 4,
                              "init_scale=" + std::to_string(perf_case.amp_init_scale) +
                                  " → 有效 steps=" + std::to_string(result.steps_applied) +
                                  "（跳过=" + std::to_string(result.amp_skips) + "）");
                    }
                }
                if (perf_case.cache) {
                    check(std::string("perf_cache_log_") + perf_case.name,
                          contains(perf_logs, "GPU 数据缓存：已把"), "日志含 GPU 数据缓存：已把");
                }
                perf_results.push_back(std::move(result));
            }
            std::printf("[perf] %-18s %10s %10s %12s %10s %10s %10s %10s\n", "case", "seconds",
                        "peakMB", "step1_loss", "cachedMB", "amp_skips", "applied", "amp_init");
            for (const auto& result : perf_results) {
                std::printf("[perf] %-18s %10.3f %10.1f %12.4f %10lld %10lld %10lld %10.0f\n",
                            result.name.c_str(), result.seconds, result.peak_mb,
                            static_cast<double>(result.step1_loss),
                            static_cast<long long>(result.cached_mb),
                            static_cast<long long>(result.amp_skips),
                            static_cast<long long>(result.steps_applied),
                            static_cast<double>(result.amp_init_scale));
            }
            auto find_result = [&](const std::string& name) -> const PerfResult* {
                for (const auto& result : perf_results) {
                    if (result.name == name) return &result;
                }
                return nullptr;
            };
            const auto* fp32_result = find_result("fp32");
            const auto* amp_result = find_result("amp");
            const auto* cache_result = find_result("cache");
            const auto* amp_cache_result = find_result("amp_cache");
            const auto relative_diff = [](float lhs, float rhs) {
                const double base = std::max(1e-6, std::fabs(static_cast<double>(rhs)));
                return std::fabs(static_cast<double>(lhs) - static_cast<double>(rhs)) / base;
            };
            if (fp32_result && amp_result && fp32_result->ok && amp_result->ok) {
                const double diff = relative_diff(amp_result->step1_loss, fp32_result->step1_loss);
                check("perf_amp_loss_consistency", diff <= 0.02,
                      "step1_loss fp32=" + std::to_string(fp32_result->step1_loss) +
                          " amp=" + std::to_string(amp_result->step1_loss) +
                          " 相对差=" + std::to_string(diff * 100.0) + "%（判据 <2%）");
                check("perf_amp_enabled", amp_result->amp_enabled, "summary.amp_enabled=true");
                // AMP 导出的 savee 必须仍可被训练 NetG 重载，且 half/无 enc_q 的字段规则不变。
                auto amp_checkpoint = rvc::io::load_checkpoint(amp_result->model_path);
                bool amp_export_ok = false;
                if (amp_checkpoint) {
                    bool no_enc_q = true;
                    bool all_half = true;
                    for (const auto& [name, tensor] : amp_checkpoint->weight) {
                        if (name.rfind("enc_q", 0) == 0) no_enc_q = false;
                        if (tensor.scalar_type() != torch::kHalf) all_half = false;
                    }
                    auto reload = rvc::train::NetG::load(*amp_checkpoint, torch::Device(torch::kCPU));
                    amp_export_ok = no_enc_q && all_half && reload.has_value();
                }
                check("perf_amp_export_reload", amp_export_ok,
                      "AMP 训练导出的 savee 可重载（half/去 enc_q）");
            }
            if (fp32_result && cache_result && fp32_result->ok && cache_result->ok) {
                const double diff = relative_diff(cache_result->step1_loss, fp32_result->step1_loss);
                check("perf_cache_loss_consistency", diff <= 0.02,
                      "cache on/off step1_loss 相对差=" + std::to_string(diff * 100.0) +
                          "%（GPU 运行间噪声量级；cache 不改数学路径）");
                check("perf_cache_memory_reported", cache_result->cached_mb > 0,
                      "summary.cached_data_mb=" + std::to_string(cache_result->cached_mb) + " MB");
            }
            if (fp32_result && amp_cache_result && fp32_result->ok && amp_cache_result->ok) {
                const double diff =
                    relative_diff(amp_cache_result->step1_loss, fp32_result->step1_loss);
                check("perf_amp_cache_loss_consistency", diff <= 0.02,
                      "amp+cache step1_loss 相对差=" + std::to_string(diff * 100.0) + "%（<2%）");
            }
            if (amp_result && fp32_result) {
                std::printf("[perf] 显存峰值：fp32=%.1f MB / amp=%.1f MB / cache=%.1f MB\n",
                            fp32_result->peak_mb, amp_result->peak_mb,
                            cache_result ? cache_result->peak_mb : -1.0);
                std::printf("[perf] wall：fp32=%.3fs / amp=%.3fs / cache=%.3fs（默认 12 steps，GPU 小样本噪声大）\n",
                            fp32_result->seconds, amp_result->seconds,
                            cache_result ? cache_result->seconds : -1.0);
            }
            // —— AMP + 断点续训：1 epoch 存 G ckpt，再 resume 到 2 epoch ——
            const auto amp_ckpt_dir = out_dir / "perf_amp_resume_ckpt";
            std::filesystem::remove_all(amp_ckpt_dir, error);
            auto amp_resume_options = [&](int epochs, const std::string& model) {
                rvc::train::TrainOptions options;
                options.manifest_path = manifest_it->second;
                options.base_model = to_utf8(rvc_root / "assets/weights/f0G48k_trainbase.pth");
                options.output_model = model;
                options.epochs = epochs;
                options.batch_size = 2;
                options.max_segments = 2;
                options.seed = 1234;
                options.device = device;
                options.use_gan = true;
                options.gan_warmup_epochs = 0;
                options.use_kl = true;
                options.use_amp = true;
                options.checkpoint_dir = to_utf8(amp_ckpt_dir);
                options.resume = rvc::train::TrainResumeMode::Auto;
                return options;
            };
            auto amp_run1 = rvc::train::train(
                amp_resume_options(1, to_utf8(out_dir / "perf_amp_resume1.pth")), nullptr, nullptr);
            auto amp_run2 = rvc::train::train(
                amp_resume_options(2, to_utf8(out_dir / "perf_amp_resume2.pth")), nullptr, nullptr);
            check("perf_amp_resume",
                  amp_run1.has_value() && amp_run2.has_value() &&
                      amp_run2->resumed_from_epoch == 1,
                  amp_run1 && amp_run2
                      ? ("run1 epochs=" + std::to_string(amp_run1->epochs_done) +
                         " run2 resumed_from=" + std::to_string(amp_run2->resumed_from_epoch))
                      : (!amp_run1 ? amp_run1.error() : amp_run2.error()));

            // —— 边界：CPU 上开 AMP 自动回退 fp32；缓存预算不足自动回退 CPU ——
            auto edge_options = make_perf_options(perf_cases[0], 1,
                                                  to_utf8(out_dir / "perf_edge.pth"));
            edge_options.max_segments = 2;
            edge_options.use_amp = true;
            edge_options.device = torch::Device(torch::kCPU);
            std::vector<std::string> cpu_amp_logs;
            auto cpu_amp = rvc::train::train(
                edge_options, nullptr,
                [&cpu_amp_logs](int /*level*/, const std::string& text) {
                    cpu_amp_logs.push_back(text);
                });
            check("perf_amp_cpu_fallback",
                  cpu_amp.has_value() && !cpu_amp->amp_enabled &&
                      contains(cpu_amp_logs, "AMP 仅支持 CUDA"),
                  cpu_amp ? "CPU 上 amp_enabled=false 且日志含回退提示"
                          : cpu_amp.error());

            auto small_budget_options = make_perf_options(
                perf_cases[0], 1, to_utf8(out_dir / "perf_edge_cache.pth"));
            small_budget_options.max_segments = 2;
            small_budget_options.cache_data_on_device = true;
            small_budget_options.cache_data_max_mb = 1;   // 必然小于 3 段实际字节数
            std::vector<std::string> small_budget_logs;
            auto small_budget = rvc::train::train(
                small_budget_options, nullptr,
                [&small_budget_logs](int /*level*/, const std::string& text) {
                    small_budget_logs.push_back(text);
                });
            check("perf_cache_budget_fallback",
                  small_budget.has_value() && small_budget->cached_data_mb == 0 &&
                      contains(small_budget_logs, "GPU 数据缓存关闭"),
                  small_budget ? "预算 1MB 时回退 CPU（cached_data_mb=0）"
                               : small_budget.error());
        }
    }

    // P0-1 默认行为：未设置 checkpoint_dir / resume=Off 时不写官方 G_/D_ 检查点。
    {
        std::error_code checkpoint_error;
        bool found_checkpoint = false;
        if (path_exists(out_dir)) {
            for (const auto& entry :
                 std::filesystem::directory_iterator(out_dir, checkpoint_error)) {
                if (checkpoint_error) {
                    break;
                }
                const std::string name = entry.path().filename().string();
                if (name.rfind("G_", 0) == 0 || name.rfind("D_", 0) == 0) {
                    found_checkpoint = true;
                }
            }
        }
        check("default_no_train_checkpoints", !found_checkpoint,
              found_checkpoint ? "默认选项下出现了 G_/D_ 检查点文件"
                               : "默认选项下无 G_/D_ 检查点（旧行为不变）");
    }

    std::printf("\n[summary] 失败 %d 项（%s）\n", g_failures,
                g_failures == 0 ? "全部通过" : "存在失败");
    return g_failures == 0 ? 0 : 1;
}
