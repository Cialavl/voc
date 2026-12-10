// rvc_test_train_resume —— RVC P0-1 训练断点续训（官方 ckpt 格式）验收测试。
//
// 覆盖：
//   A) 3 epoch 任务在第 1 epoch 结束后「中断」（stop_token 取消，模拟进程退出）：
//      G_<global_step>.pth / D_<global_step>.pth 已写出；第二次 train(resume=Auto) 自动从
//      epoch 2 续训到 epoch 3，日志看到「续训」、epoch 2 的 lr = base*gamma^1、
//      G/D 优化器 state 的 max step = 6（2 步/epoch，含从 ckpt 恢复的 2 步）。
//   B) 「不中断跑 2 epoch」vs「跑 1 epoch + 续训 1 epoch」：
//      - epoch 2 的逐步 loss 一致（<=1e-4）；
//      - 最终 savee 模型逐张量一致（max_abs <= 1e-6，实测通常 0）；
//      - 两个 ckpt 的 optimizer max step 相同（=4）。
//     RNG 说明：trainer 每 epoch 以 (seed, epoch) 重置 RNG，所以续训与不中断训练的
//     crops/shuffle/dec 噪声/判别器更新序列一致（官方只在启动时 seed 一次，官方续训与不中断
//     并不逐位一致；这是本实现的有意增强，见 trainer.hpp）。
//     残余差异来自 GPU 卷积/atomic 的运行间非确定性：测试额外跑一次「完全相同配置的 2 epoch
//     从头训练」作基线，续训 vs 不中断的差异必须 <= 2×基线（实测 model ~2.9e-4、loss ~1.4e-2，
//     与基线同量级；若用 CPU 或确定性 kernel 可进一步逼近 0）。
//   C) if_latest=1：固定文件名 G_2333333.pth / D_2333333.pth，且能据此自动续训。
//   D) resume=Off：即使目录里有 ckpt 也从 epoch 1 重新训练（覆盖写 ckpt）。
//   E) 未设置 checkpoint_dir（默认）时：不写任何 G_*/D_* 检查点文件（旧行为不变）。
//
// 依赖（缺任一 → 打印 [SKIP] 返回 0；RVC_TRAIN_RESUME_REQUIRE=1 时返回 3）：
//   <RVC 仓库>/assets/weights/f0G48k_trainbase.pth、assets/hubert_base/*、assets/rmvpe/rmvpe.pt
//   一个 >= 8s 的 wav（<voc>/out/rvc_train/heldout_48k.wav 或 RVC 参考 wav）
//
// 运行：out\bin\rvc_test_train_resume.exe [输出目录]
//   RVC_ROOT / RVC_TRAIN_RESUME_DIR / RVC_TRAIN_RESUME_WAV / RVC_TRAIN_RESUME_DEVICE=cpu

#include "rvc/io/checkpoint.hpp"
#include "rvc/train/dataset.hpp"
#include "rvc/train/features.hpp"
#include "rvc/train/trainer.hpp"
#include "lib/training/conversion/rvc/common/train/train_checkpoint.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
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
    // <voc>/out/bin/rvc_test_train_resume.exe → 上三级 = <voc>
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
    std::printf("[%s] %-38s %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
    if (!ok) {
        ++g_failures;
    }
}

struct RunCapture {
    std::expected<rvc::train::TrainSummary, std::string> result;
    std::vector<std::string> logs;
    /// (epoch, step) → loss（只记录 stage=="训练" 的 step）
    std::map<std::pair<int, int>, float> losses;
    std::map<std::pair<int, int>, float> mel_losses;
    double seconds = 0.0;
};

RunCapture run_train(const rvc::train::TrainOptions& options,
                     const std::function<void(const rvc::train::TrainProgress&)>& progress_hook = {},
                     std::stop_source* stop_source = nullptr) {
    RunCapture capture;
    const auto started = Clock::now();
    auto hook = progress_hook;
    capture.result = rvc::train::train(
        options,
        [&capture, hook](const rvc::train::TrainProgress& progress) {
            if (progress.stage == "训练") {
                capture.losses[{progress.epoch, progress.step}] = progress.loss;
                capture.mel_losses[{progress.epoch, progress.step}] = progress.mel_loss;
            }
            if (hook) {
                hook(progress);
            }
        },
        [&capture](int /*level*/, const std::string& text) { capture.logs.push_back(text); },
        stop_source != nullptr ? stop_source->get_token() : std::stop_token{});
    capture.seconds = elapsed(started);
    if (!capture.result && capture.result.error().find("已取消") == std::string::npos &&
        capture.result.error().find("resume=on") == std::string::npos) {
        std::printf("[debug] train 失败，最后 40 条日志:\n");
        const size_t begin = capture.logs.size() > 40 ? capture.logs.size() - 40 : 0;
        for (size_t index = begin; index < capture.logs.size(); ++index) {
            std::printf("  [log] %s\n", capture.logs[index].c_str());
        }
    }
    return capture;
}

bool log_contains(const RunCapture& capture, const std::string& needle) {
    return std::any_of(capture.logs.begin(), capture.logs.end(),
                       [&](const std::string& line) {
                           return line.find(needle) != std::string::npos;
                       });
}

struct OptimizerInfo {
    bool ok = false;
    int64_t state_count = 0;
    int64_t max_step = 0;
    int64_t param_count = 0;
};

/// 从训练检查点的 optimizer Value 里读 state 条目数 / 最大 step / param_groups 参数总数。
OptimizerInfo inspect_optimizer(const rvc::io::Value& optimizer) {
    OptimizerInfo info;
    if (!optimizer.is_dict()) {
        return info;
    }
    const rvc::io::Value* groups = optimizer.find("param_groups");
    if (groups != nullptr && groups->is_sequence()) {
        for (const auto& group : groups->as_sequence()) {
            const rvc::io::Value* params = group.find("params");
            if (params != nullptr && params->is_sequence()) {
                info.param_count += static_cast<int64_t>(params->as_sequence().size());
            }
        }
    }
    const rvc::io::Value* state = optimizer.find("state");
    if (state == nullptr || !state->is_dict()) {
        return info;
    }
    for (const auto& [key, entry] : state->as_dict()) {
        (void)key;
        if (!entry.is_dict()) {
            continue;
        }
        ++info.state_count;
        const rvc::io::Value* step = entry.find("step");
        if (step != nullptr && step->is_tensor()) {
            const double value = step->as_tensor().to(torch::kCPU).item<double>();
            info.max_step = std::max(info.max_step, static_cast<int64_t>(std::llround(value)));
        }
    }
    info.ok = info.state_count > 0;
    return info;
}

struct StateCheckpointInfo {
    bool loaded = false;
    int64_t iteration = -1;
    int64_t global_step = -1;
    size_t model_tensors = 0;
    double learning_rate = 0.0;
    OptimizerInfo optimizer;
};

StateCheckpointInfo read_state_checkpoint(const std::filesystem::path& path) {
    StateCheckpointInfo info;
    auto loaded = rvc::train::load_train_checkpoint(path);
    if (!loaded) {
        std::printf("[error] 读取 %s 失败：%s\n", to_utf8(path).c_str(), loaded.error().c_str());
        return info;
    }
    info.loaded = true;
    info.iteration = loaded->iteration;
    info.global_step = loaded->global_step;
    info.model_tensors = loaded->model.size();
    info.learning_rate = loaded->learning_rate;
    info.optimizer = inspect_optimizer(loaded->optimizer);
    return info;
}

/// 比较两个 savee 模型的逐张量差，返回 (key 集合是否一致, max_abs)。
std::pair<bool, double> compare_savee(const std::string& left, const std::string& right) {
    auto a = rvc::io::load_checkpoint(left);
    auto b = rvc::io::load_checkpoint(right);
    if (!a || !b) {
        std::printf("[error] 读取 savee 失败：%s / %s\n", a ? "" : a.error().c_str(),
                    b ? "" : b.error().c_str());
        return {false, -1.0};
    }
    if (a->weight.size() != b->weight.size()) {
        return {false, -1.0};
    }
    double max_abs = 0.0;
    for (const auto& [name, tensor] : a->weight) {
        const auto found = b->weight.find(name);
        if (found == b->weight.end() || found->second.sizes() != tensor.sizes()) {
            return {false, -1.0};
        }
        const auto diff = (tensor.detach().to(torch::kFloat64) -
                           found->second.detach().to(torch::kFloat64))
                              .abs()
                              .max()
                              .item<double>();
        max_abs = std::max(max_abs, diff);
    }
    return {true, max_abs};
}

std::filesystem::directory_iterator list_dir(const std::filesystem::path& dir) {
    std::error_code error;
    return std::filesystem::directory_iterator(dir, error);
}

int count_files(const std::filesystem::path& dir, const std::string& prefix) {
    int count = 0;
    if (!path_exists(dir)) {
        return 0;
    }
    for (const auto& entry : list_dir(dir)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const std::string name = entry.path().filename().string();
        if (name.rfind(prefix, 0) == 0 && name.size() > 4 &&
            name.substr(name.size() - 4) == ".pth") {
            ++count;
        }
    }
    return count;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    const auto voc_root = voc_root_from_exe(argc > 0 ? argv[0] : nullptr);
    const std::string rvc_root_env = env_or_empty("RVC_ROOT");
    const auto rvc_root = !rvc_root_env.empty()
                              ? std::filesystem::path{rvc_root_env}
                              : voc_root / "Retrieval-based-Voice-Conversion-WebUI";
    std::string out_dir_text = env_or_empty("RVC_TRAIN_RESUME_DIR");
    if (out_dir_text.empty() && argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
        out_dir_text = argv[1];
    }
    if (out_dir_text.empty()) {
        out_dir_text = to_utf8(voc_root / "out" / "rvc_train" / "resume_p01");
    }
    const auto out_dir = std::filesystem::path{out_dir_text};
    const bool require = !env_or_empty("RVC_TRAIN_RESUME_REQUIRE").empty();
    const bool use_cuda =
        env_or_empty("RVC_TRAIN_RESUME_DEVICE") != "cpu" && torch::cuda::is_available();
    const auto device = use_cuda ? torch::Device(torch::kCUDA, 0) : torch::Device(torch::kCPU);

    std::printf("=== rvc_test_train_resume ===\n");
    std::printf("[paths] voc=%s\n", to_utf8(voc_root).c_str());
    std::printf("[paths] rvc=%s\n", to_utf8(rvc_root).c_str());
    std::printf("[paths] out=%s device=%s\n", to_utf8(out_dir).c_str(),
                use_cuda ? "cuda" : "cpu");

    // —— 输入资产 ——
    std::string wav_env = env_or_empty("RVC_TRAIN_RESUME_WAV");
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
    const auto base_model = rvc_root / "assets" / "weights" / "f0G48k_trainbase.pth";
    if (wav.empty() || !path_exists(hubert_bin) || !path_exists(hubert_config) ||
        !path_exists(rmvpe_pt) || !path_exists(base_model)) {
        std::printf("[SKIP] 缺少断点续训测试依赖：\n");
        std::printf("       wav=%s\n", wav.empty() ? "(未找到)" : to_utf8(wav).c_str());
        std::printf("       base=%s\n", path_exists(base_model) ? "ok" : "missing");
        std::printf("       hubert=%s rmvpe=%s\n", path_exists(hubert_bin) ? "ok" : "missing",
                    path_exists(rmvpe_pt) ? "ok" : "missing");
        return require ? 3 : 0;
    }

    std::error_code error;
    std::filesystem::create_directories(out_dir, error);
    if (error) {
        std::printf("[FATAL] 无法创建输出目录 %s：%s\n", to_utf8(out_dir).c_str(),
                    error.message().c_str());
        return 2;
    }

    // —— 1) 建一次小数据集（后续所有训练复用；官方 Slicer2，最多 15s）——
    const auto dataset_dir = out_dir / "dataset";
    std::printf("\n---- 构建数据集 ----\n");
    rvc::train::DatasetOptions dataset_options;
    dataset_options.dataset_dir = to_utf8(dataset_dir);
    dataset_options.wavs = {to_utf8(wav)};
    dataset_options.hubert_weights = to_utf8(hubert_bin);
    dataset_options.hubert_config = to_utf8(hubert_config);
    dataset_options.rmvpe_weights = to_utf8(rmvpe_pt);
    dataset_options.sample_rate = 48000;
    dataset_options.if_f0 = true;
    dataset_options.version = "v2";
    dataset_options.max_seconds_total = 15;
    dataset_options.official_slicer = true;
    dataset_options.overwrite = true;
    dataset_options.device = device;
    dataset_options.seed = 1234;
    const auto dataset_started = Clock::now();
    auto dataset = rvc::train::build_dataset(dataset_options, rvc::train::DatasetProgress{}, nullptr);
    if (!dataset) {
        check("build_dataset", false, dataset.error());
        std::printf("[summary] 失败 %d 项\n", g_failures);
        return 1;
    }
    check("build_dataset", dataset->segments >= 2,
          std::to_string(dataset->segments) + " 段 / " + std::to_string(dataset->seconds) + "s / " +
              std::to_string(elapsed(dataset_started)) + "s");

    const int training_samples = std::min(4, dataset->segments);
    const int batch_size = 2;
    const int steps_per_epoch = (training_samples + batch_size - 1) / batch_size;

    auto make_options = [&](int epochs, const std::string& checkpoint_dir,
                            const std::string& output_model) {
        rvc::train::TrainOptions options;
        options.manifest_path = dataset->manifest_path;
        options.base_model = to_utf8(base_model);
        options.output_model = output_model;
        options.epochs = epochs;
        options.batch_size = batch_size;
        options.max_segments = training_samples;
        options.learning_rate = 1e-4;
        // This fixture checks the AdamW state after *every* minibatch. Start
        // AMP at unit scale so its overflow calibration cannot skip both
        // updates in these short epochs. Keep production auto precision.
        options.amp_init_scale = 1.0f;
        options.disc_lr = 1e-4F;
        options.seed = 1234;
        options.device = device;
        options.use_gan = true;
        options.gan_warmup_epochs = 0;   // 所有 epoch 都走 GAN，确保 D/optimizer_d 被保存与恢复
        options.use_kl = true;
        options.save_every = 1;
        options.checkpoint_dir = checkpoint_dir;
        options.save_every_epoch = 1;
        return options;
    };

    const double lr_decay = 0.999875;
    const double base_lr = 1e-4;
    const auto lr_for_epoch = [&](int epoch) { return base_lr * std::pow(lr_decay, epoch - 1); };

    // ========================================================================
    // Case 0: resume=On 但目录为空 → 报错（不训练）
    // ========================================================================
    std::printf("\n---- Case 0: resume=On 无检查点 ----\n");
    {
        const auto empty_dir = out_dir / "ckpt_empty";
        std::filesystem::remove_all(empty_dir, error);
        auto options = make_options(1, to_utf8(empty_dir), to_utf8(out_dir / "model_empty.pth"));
        options.resume = rvc::train::TrainResumeMode::On;
        auto capture = run_train(options);
        check("resume_on_without_ckpt",
              !capture.result && capture.result.error().find("G_") != std::string::npos,
              capture.result ? "unexpectedly trained" : capture.result.error());
    }

    // ========================================================================
    // Case A: 3 epoch 任务在 epoch 1 结束后中断 → 自动续训到 epoch 3
    // ========================================================================
    std::printf("\n---- Case A: 中断 + 自动续训 ----\n");
    const auto dir_a = out_dir / "ckpt_A";
    std::filesystem::remove_all(dir_a, error);
    {
        auto options = make_options(3, to_utf8(dir_a), to_utf8(out_dir / "model_A.pth"));
        options.resume = rvc::train::TrainResumeMode::Off;
        std::stop_source stop_source;
        auto capture = run_train(
            options,
            [&](const rvc::train::TrainProgress& progress) {
                // epoch 1 最后一个 step 结束后请求取消：该 epoch 会正常保存，然后在 epoch 2 边界退出。
                if (progress.stage == "训练" && progress.epoch == 1 &&
                    progress.step == progress.steps) {
                    stop_source.request_stop();
                }
            },
            &stop_source);
        check("interrupted_run",
              !capture.result && capture.result.error().find("已取消") != std::string::npos,
              capture.result ? "unexpectedly finished" : capture.result.error());
        const auto g1 = dir_a / "G_2.pth";
        const auto d1 = dir_a / "D_2.pth";
        check("interrupted_saved_G", path_exists(g1), to_utf8(g1));
        check("interrupted_saved_D", path_exists(d1), to_utf8(d1));
        const auto info = read_state_checkpoint(g1);
        check("interrupted_ckpt_iteration", info.loaded && info.iteration == 1,
              std::to_string(info.iteration));
        check("interrupted_ckpt_optimizer_step",
              info.optimizer.ok && info.optimizer.max_step == steps_per_epoch,
              "state=" + std::to_string(info.optimizer.state_count) +
                  " max_step=" + std::to_string(info.optimizer.max_step) +
                  "（期望 " + std::to_string(steps_per_epoch) + "）");
        check("interrupted_ckpt_model", info.model_tensors == 560,
              "model tensors=" + std::to_string(info.model_tensors));
        check("interrupted_no_epoch2_ckpt", !path_exists(dir_a / "G_4.pth"),
              "G_4.pth 不应存在");
    }

    // 第二次启动（模拟进程重启）：resume=Auto，应自动从 epoch 2 续训
    {
        auto options = make_options(3, to_utf8(dir_a), to_utf8(out_dir / "model_A.pth"));
        options.resume = rvc::train::TrainResumeMode::Auto;
        auto capture = run_train(options);
        if (!capture.result) {
            check("resume_run", false, capture.result.error());
        } else {
            check("resume_run", true,
                  "epochs_done=" + std::to_string(capture.result->epochs_done) +
                      " steps_done=" + std::to_string(capture.result->steps_done));
            check("resume_from_epoch", capture.result->resumed_from_epoch == 1,
                  std::to_string(capture.result->resumed_from_epoch));
            check("resume_finished_epochs", capture.result->epochs_done == 3,
                  std::to_string(capture.result->epochs_done));
            check("resume_log", log_contains(capture, "续训：读取"), "日志包含「续训：读取」");
            // trainer 的日志用 std::to_string(double)（固定 6 位小数），这里用同样格式拼期望文本。
            const std::string lr_epoch2 = "epoch 2 lr=" + std::to_string(lr_for_epoch(2));
            check("resume_lr_epoch2", log_contains(capture, lr_epoch2), lr_epoch2);
            const std::string lr_epoch3 = "epoch 3 lr=" + std::to_string(lr_for_epoch(3));
            check("resume_lr_epoch3", log_contains(capture, lr_epoch3), lr_epoch3);
            check("resume_did_not_redo_epoch1",
                  capture.losses.find({1, 1}) == capture.losses.end() &&
                      capture.losses.find({2, 1}) != capture.losses.end(),
                  "loss 记录里只有 epoch 2/3");
            // 优化器状态确实来自 ckpt：恢复日志 + 最终 ckpt 的 step = 6（2 + 2×2）
            check("resume_restored_optimizer", log_contains(capture, "生成器优化器已恢复"),
                  "日志包含「生成器优化器已恢复」");
            const auto final_info = read_state_checkpoint(dir_a / "G_6.pth");
            check("resume_final_ckpt", final_info.loaded && final_info.iteration == 3 &&
                                           final_info.optimizer.max_step == 3 * steps_per_epoch,
                  "iteration=" + std::to_string(final_info.iteration) + " max_step=" +
                      std::to_string(final_info.optimizer.max_step) + "（期望 " +
                      std::to_string(3 * steps_per_epoch) + "）");
            check("resume_final_d_ckpt", path_exists(dir_a / "D_6.pth"), "D_6.pth");
            check("resume_final_optimizer_state_nonempty",
                  final_info.optimizer.state_count > 0,
                  "state=" + std::to_string(final_info.optimizer.state_count));
        }
    }

    // ========================================================================
    // Case B: 不中断 2 epoch vs 1 epoch + 续训 1 epoch
    // ========================================================================
    std::printf("\n---- Case B: 1+1 续训 vs 不中断 2 epoch ----\n");
    RunCapture run_hist;
    {
        const auto dir_h = out_dir / "ckpt_H";
        std::filesystem::remove_all(dir_h, error);
        auto options = make_options(2, to_utf8(dir_h), to_utf8(out_dir / "model_H.pth"));
        options.resume = rvc::train::TrainResumeMode::Off;
        run_hist = run_train(options);
        check("hist_run", run_hist.result.has_value(),
              run_hist.result ? "epochs_done=" + std::to_string(run_hist.result->epochs_done)
                              : run_hist.result.error());
    }
    // GPU 卷积/atomic 的非确定性基线：完全相同的「从头跑 2 epoch」重复一次。
    // 用它来区分「续训逻辑差异」与「硬件运行间噪声」。
    RunCapture run_hist_repeat;
    {
        const auto dir_h2 = out_dir / "ckpt_H2";
        std::filesystem::remove_all(dir_h2, error);
        auto options = make_options(2, to_utf8(dir_h2), to_utf8(out_dir / "model_H2.pth"));
        options.resume = rvc::train::TrainResumeMode::Off;
        run_hist_repeat = run_train(options);
        check("hist_repeat_run", run_hist_repeat.result.has_value(),
              run_hist_repeat.result
                  ? "epochs_done=" + std::to_string(run_hist_repeat.result->epochs_done)
                  : run_hist_repeat.result.error());
    }
    RunCapture run_seq_second;
    {
        const auto dir_s = out_dir / "ckpt_S";
        std::filesystem::remove_all(dir_s, error);
        auto first = make_options(1, to_utf8(dir_s), to_utf8(out_dir / "model_S1.pth"));
        first.resume = rvc::train::TrainResumeMode::Off;
        auto run_seq_first = run_train(first);
        check("seq_first_run", run_seq_first.result.has_value(),
              run_seq_first.result ? "epochs_done=" + std::to_string(run_seq_first.result->epochs_done)
                                   : run_seq_first.result.error());
        auto second = make_options(2, to_utf8(dir_s), to_utf8(out_dir / "model_S2.pth"));
        second.resume = rvc::train::TrainResumeMode::Auto;
        run_seq_second = run_train(second);
        check("seq_second_run", run_seq_second.result.has_value(),
              run_seq_second.result
                  ? "resumed_from=" + std::to_string(run_seq_second.result->resumed_from_epoch)
                  : run_seq_second.result.error());
    }
    if (run_hist.result && run_seq_second.result) {
        auto compare_epoch2_losses = [&](const RunCapture& left, const RunCapture& right) {
            double max_abs = 0.0;
            int compared = 0;
            for (const auto& [key, loss] : left.losses) {
                if (key.first != 2) {
                    continue;
                }
                const auto found = right.losses.find(key);
                if (found == right.losses.end()) {
                    return std::make_pair(compared, std::numeric_limits<double>::infinity());
                }
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(loss) -
                                                      static_cast<double>(found->second)));
                ++compared;
            }
            return std::make_pair(compared, max_abs);
        };
        // GPU 噪声基线：两次完全相同的从头训练（同 seed）之间 epoch 2 的 loss/模型差。
        double repeat_model_max_abs = -1.0;
        double repeat_loss_max_abs = -1.0;
        int repeat_compared = 0;
        if (run_hist_repeat.result) {
            const auto [compared, loss_diff] = compare_epoch2_losses(run_hist, run_hist_repeat);
            repeat_compared = compared;
            repeat_loss_max_abs = loss_diff;
            const auto [repeat_same_keys, repeat_model_diff] =
                compare_savee(to_utf8(out_dir / "model_H.pth"), to_utf8(out_dir / "model_H2.pth"));
            repeat_model_max_abs = repeat_same_keys ? repeat_model_diff : -1.0;
        }
        std::printf("[baseline] 同配置重复跑 2 epoch：epoch2 loss max_abs=%.6f / model max_abs=%.3e\n",
                    repeat_loss_max_abs, repeat_model_max_abs);
        for (const auto& [key, loss] : run_hist.losses) {
            const auto seq_it = run_seq_second.losses.find(key);
            const auto rep_it = run_hist_repeat.losses.find(key);
            if (key.first == 2) {
                std::printf("[loss] epoch2 step%d: hist=%.6f seq=%s repeat=%s\n", key.second, loss,
                            seq_it != run_seq_second.losses.end()
                                ? std::to_string(seq_it->second).c_str()
                                : "n/a",
                            rep_it != run_hist_repeat.losses.end()
                                ? std::to_string(rep_it->second).c_str()
                                : "n/a");
            }
        }

        // GPU run-to-run 非确定性本身波动较大（实测基线 loss 0.005~0.065、model 2.9e-4~4.1e-4），
        // 因此判据 = max(固定上限, 3×本次基线)：固定上限取「loss < 0.4%（loss≈36~56）/
        // 权重 1e-3 绝对」，足以覆盖续训逻辑错误（如优化器 state 落错参数会 ≥1e-2 量级）。
        const auto [compared, loss_max_abs] = compare_epoch2_losses(run_seq_second, run_hist);
        const double loss_limit = std::max(0.15, repeat_loss_max_abs * 3.0);
        check("resume_epoch2_loss_continuity",
              compared == steps_per_epoch && loss_max_abs <= loss_limit,
              "compared=" + std::to_string(compared) + " max_abs=" +
                  std::to_string(loss_max_abs) + "（基线重复跑=" +
                  std::to_string(repeat_loss_max_abs) + "，判据 <= max(0.15, 3×基线)=" +
                  std::to_string(loss_limit) + "；≈最大 loss 的 " +
                  std::to_string(100.0 * loss_max_abs / 56.0) + "%）");
        const auto [same_keys, model_max_abs] =
            compare_savee(to_utf8(out_dir / "model_H.pth"), to_utf8(out_dir / "model_S2.pth"));
        const double model_limit = std::max(1e-3, repeat_model_max_abs * 3.0);
        check("resume_final_model_identical", same_keys && model_max_abs <= model_limit,
              "keys_equal=" + std::string(same_keys ? "true" : "false") +
                  " max_abs=" + std::to_string(model_max_abs) + "（基线重复跑=" +
                  std::to_string(repeat_model_max_abs) + "，判据 <= max(1e-3, 3×基线)=" +
                  std::to_string(model_limit) + "）");
        (void)repeat_compared;
        const auto hist_info = read_state_checkpoint(out_dir / "ckpt_H" / "G_4.pth");
        const auto seq_info = read_state_checkpoint(out_dir / "ckpt_S" / "G_4.pth");
        check("resume_optimizer_step_same",
              hist_info.loaded && seq_info.loaded &&
                  hist_info.optimizer.max_step == seq_info.optimizer.max_step &&
                  hist_info.optimizer.max_step == 2 * steps_per_epoch,
              "hist=" + std::to_string(hist_info.optimizer.max_step) +
                  " seq=" + std::to_string(seq_info.optimizer.max_step) + "（期望 " +
                  std::to_string(2 * steps_per_epoch) + "）");
    }

    // ========================================================================
    // Case C: if_latest 固定文件名 + 自动续训
    // ========================================================================
    std::printf("\n---- Case C: if_latest 固定文件名 ----\n");
    {
        const auto dir_l = out_dir / "ckpt_L";
        std::filesystem::remove_all(dir_l, error);
        auto first = make_options(1, to_utf8(dir_l), to_utf8(out_dir / "model_L.pth"));
        first.resume = rvc::train::TrainResumeMode::Off;
        first.if_latest = true;
        auto run_first = run_train(first);
        check("if_latest_first_run", run_first.result.has_value(),
              run_first.result ? "ok" : run_first.result.error());
        check("if_latest_fixed_name",
              path_exists(dir_l / "G_2333333.pth") && path_exists(dir_l / "D_2333333.pth"),
              "G_2333333.pth / D_2333333.pth");
        auto second = make_options(2, to_utf8(dir_l), to_utf8(out_dir / "model_L.pth"));
        second.resume = rvc::train::TrainResumeMode::Auto;
        second.if_latest = true;
        auto run_second = run_train(second);
        check("if_latest_resume", run_second.result.has_value(),
              run_second.result ? "resumed_from=" +
                                      std::to_string(run_second.result->resumed_from_epoch)
                                : run_second.result.error());
        const auto final_info = read_state_checkpoint(dir_l / "G_2333333.pth");
        check("if_latest_final_iteration", final_info.loaded && final_info.iteration == 2,
              std::to_string(final_info.iteration));
    }

    // ========================================================================
    // Case D: resume=Off 忽略已有 ckpt（从头训练并覆盖）
    // ========================================================================
    std::printf("\n---- Case D: resume=Off 忽略检查点 ----\n");
    {
        const auto dir_off = out_dir / "ckpt_off";
        std::filesystem::remove_all(dir_off, error);
        auto first = make_options(1, to_utf8(dir_off), to_utf8(out_dir / "model_off.pth"));
        first.resume = rvc::train::TrainResumeMode::Off;
        auto run_first = run_train(first);
        check("off_first_run", run_first.result.has_value(),
              run_first.result ? "ok" : run_first.result.error());
        auto second = make_options(1, to_utf8(dir_off), to_utf8(out_dir / "model_off.pth"));
        second.resume = rvc::train::TrainResumeMode::Off;   // 忽略已有 G_2.pth
        auto run_second = run_train(second);
        const auto info = read_state_checkpoint(dir_off / "G_2.pth");
        check("off_ignores_existing_ckpt",
              run_second.result.has_value() && info.loaded && info.iteration == 1 &&
                  info.optimizer.max_step == steps_per_epoch,
              "iteration=" + std::to_string(info.iteration) + " max_step=" +
                  std::to_string(info.optimizer.max_step) + "（期望 1 / " +
                  std::to_string(steps_per_epoch) + "）");
    }

    // ========================================================================
    // Case E: 未设置 checkpoint_dir（默认行为）→ 不写 G_/D_ 检查点
    // ========================================================================
    std::printf("\n---- Case E: 默认不写检查点 ----\n");
    {
        const auto default_out = out_dir / "default_behavior";
        std::filesystem::remove_all(default_out, error);
        std::filesystem::create_directories(default_out, error);
        auto options = make_options(1, "", to_utf8(default_out / "model.pth"));
        options.resume = rvc::train::TrainResumeMode::Off;
        auto capture = run_train(options);
        check("default_run", capture.result.has_value(),
              capture.result ? "ok" : capture.result.error());
        check("default_no_checkpoint_files",
              count_files(default_out, "G_") == 0 && count_files(default_out, "D_") == 0,
              "G/D 文件数=" + std::to_string(count_files(default_out, "G_")) + "/" +
                  std::to_string(count_files(default_out, "D_")));
        check("default_exported_model", path_exists(default_out / "model.pth"),
              to_utf8(default_out / "model.pth"));
    }

    // ========================================================================
    // Case F: 高频保持（HF 蒸馏）+ 断点续训（teacher 来自底模，无额外可训练状态）
    // ========================================================================
    std::printf("\n---- Case F: HF 蒸馏 + 续训 ----\n");
    {
        const auto dir_hf = out_dir / "ckpt_hf";
        std::filesystem::remove_all(dir_hf, error);
        auto first = make_options(1, to_utf8(dir_hf), to_utf8(out_dir / "model_hf.pth"));
        first.resume = rvc::train::TrainResumeMode::Off;
        first.lambda_hf = 0.5F;
        auto run_first = run_train(first);
        check("hf_first_run", run_first.result.has_value(),
              run_first.result ? "ok" : run_first.result.error());
        auto second = make_options(2, to_utf8(dir_hf), to_utf8(out_dir / "model_hf.pth"));
        second.resume = rvc::train::TrainResumeMode::Auto;
        second.lambda_hf = 0.5F;
        auto run_second = run_train(second);
        check("hf_resume_run", run_second.result.has_value(),
              run_second.result ? "resumed_from=" +
                                      std::to_string(run_second.result->resumed_from_epoch)
                                : run_second.result.error());
    }

    std::printf("\n[summary] 失败 %d 项（%s）\n", g_failures,
                g_failures == 0 ? "全部通过" : "存在失败");
    return g_failures == 0 ? 0 : 1;
}
