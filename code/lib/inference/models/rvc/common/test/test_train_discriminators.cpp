// test_train_discriminators.cpp —— RVC 官方判别器 MPD/MSD + GAN 损失的 CPU 验收测试。
//
// 参考数据：rvc_cpp/out/ref/train_disc/（由 code/tools/ref/dump_train_disc_ref.py 生成）
//   Python 侧：有/无 spectral_norm 的 MultiPeriodDiscriminator、MultiScaleDiscriminator
//   （3×DiscriminatorS + AvgPool1d(4,2,2)）、weight/spectral norm 的 state_dict、
//   eval/train 前向 feats/logits、GAN 损失标量。
//
// 需要 CMake target：rvc_test_train_discriminators（link rvc_train）。
// 运行：rvc_test_train_discriminators.exe [ref_dir]（默认自动搜索 RVC 仓库的 rvc_cpp/out/ref/train_disc）。
//
// 覆盖：
//   a) C++ 判别器加载 Python state_dict 后前向 feats/logits 对齐（max_abs <= 1e-4）；
//      spectral_norm 训练模式（power iteration 更新 u/v）的输出与更新后的 u/v 也对齐；
//   b) audio.requires_grad → sum(logits).backward()：全部参数 grad 存在/有限，且部分非零；
//   c) loss 函数（feature/discriminator/generator）用 Python 参考张量计算，与 Python 硬编码
//      标量误差 <= 1e-6；
//   d) torch::manual_seed 固定后两次 create() 的 state_dict 完全一致；
//   另外校验 C++ create() 的 state_dict 键集合/形状与 Python 完全一致，并检查 strict
//   load_state_dict 的缺键/多键报错。

#include "rvc/io/checkpoint.hpp"
#include "rvc/io/reference_tensor.hpp"
#include "rvc/train/discriminators.hpp"

#include "test_util.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr double kForwardTolerance = 1e-4;   // C++ vs Python 前向（feats/logits）
constexpr double kStateTolerance = 1e-5;     // spectral_norm 更新后的 u/v
constexpr double kLossTolerance = 1e-6;      // loss 函数（喂 Python 参考张量）
constexpr double kLossEndToEndTolerance = 2e-3;  // loss 函数（喂 C++ 前向输出）

int failures = 0;

using RefMap = std::unordered_map<std::string, torch::Tensor>;

void print_check(const std::string& name, bool ok, const std::string& detail) {
    if (!ok) {
        ++failures;
    }
    std::printf("[%s] %-36s %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
}

std::string find_reference_dir(int argc, char** argv) {
    std::vector<std::filesystem::path> candidates;
    if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
        candidates.emplace_back(argv[1]);
    }
    if (const char* env = std::getenv("RVC_TRAIN_DISC_REF"); env != nullptr && env[0] != '\0') {
        candidates.emplace_back(env);
    }
    const std::filesystem::path relative = "rvc_cpp/out/ref/train_disc";
    std::error_code error;
    auto current = std::filesystem::current_path(error);
    if (!error) {
        for (int depth = 0; depth < 6 && !current.empty(); ++depth) {
            candidates.push_back(current / relative);
            candidates.push_back(current / "Retrieval-based-Voice-Conversion-WebUI" / relative);
            const auto parent = current.parent_path();
            if (parent == current) {
                break;
            }
            current = parent;
        }
    }
    for (const auto& candidate : candidates) {
        if (std::filesystem::exists(candidate / "manifest.json", error) && !error) {
            return std::filesystem::absolute(candidate).string();
        }
    }
    return {};
}

struct RefOutputs {
    std::vector<torch::Tensor> logits;
    std::vector<std::vector<torch::Tensor>> feats;
};

RefMap build_state(const RefMap& refs, const std::string& variant) {
    const std::string prefix = "state__" + variant + "__";
    RefMap state;
    for (const auto& [name, tensor] : refs) {
        if (name.rfind(prefix, 0) == 0) {
            state.emplace(name.substr(prefix.size()), tensor);
        }
    }
    return state;
}

RefOutputs load_outputs(const RefMap& refs, const std::string& prefix) {
    RefOutputs outputs;
    for (int64_t index = 0;; ++index) {
        const std::string logits_key = prefix + "__logits__" + std::to_string(index);
        const auto logits_it = refs.find(logits_key);
        if (logits_it == refs.end()) {
            break;
        }
        outputs.logits.push_back(logits_it->second);
        std::vector<torch::Tensor> fmap;
        for (int64_t layer = 0;; ++layer) {
            const std::string fmap_key = prefix + "__fmap__" + std::to_string(index) + "__" +
                                         std::to_string(layer);
            const auto fmap_it = refs.find(fmap_key);
            if (fmap_it == refs.end()) {
                break;
            }
            fmap.push_back(fmap_it->second);
        }
        outputs.feats.push_back(std::move(fmap));
    }
    return outputs;
}

rvc::train::DiscriminatorOutput to_output(const RefOutputs& outputs) {
    return rvc::train::DiscriminatorOutput{outputs.logits, outputs.feats};
}

void compare_outputs(const std::string& label,
                     const rvc::train::DiscriminatorOutput& actual,
                     const RefOutputs& expected,
                     double tolerance) {
    if (actual.logits.size() != expected.logits.size() ||
        actual.feats.size() != expected.feats.size()) {
        print_check(label, false,
                    "disc 数不匹配 C++=" + std::to_string(actual.logits.size()) + " Python=" +
                        std::to_string(expected.logits.size()));
        return;
    }
    double max_abs = 0.0;
    double mean_weighted = 0.0;
    int64_t elements = 0;
    std::string worst;
    auto compare_one = [&](const torch::Tensor& a, const torch::Tensor& e,
                           const std::string& name) {
        try {
            const auto stats = rvc::test::compare_tensors(a, e);
            mean_weighted += stats.mean_abs * static_cast<double>(stats.elements);
            elements += stats.elements;
            if (stats.max_abs > max_abs) {
                max_abs = stats.max_abs;
                worst = name;
            }
        } catch (const std::exception& error) {
            ++failures;
            std::printf("[FAIL] %s %s：%s\n", label.c_str(), name.c_str(), error.what());
        }
    };
    for (std::size_t index = 0; index < actual.logits.size(); ++index) {
        compare_one(actual.logits[index], expected.logits[index],
                    "logits." + std::to_string(index));
        for (std::size_t layer = 0; layer < actual.feats[index].size(); ++layer) {
            compare_one(actual.feats[index][layer], expected.feats[index][layer],
                        "fmap." + std::to_string(index) + "." + std::to_string(layer));
        }
    }
    const double mean_abs = elements > 0 ? mean_weighted / static_cast<double>(elements) : 0.0;
    const bool ok = max_abs <= tolerance;
    if (!ok) {
        ++failures;
    }
    std::printf("[%s] %-36s max_abs=%.6e mean_abs=%.6e (tol=%.1e, %" PRId64 " tensors)\n",
                ok ? "PASS" : "FAIL", label.c_str(), max_abs, mean_abs, tolerance,
                static_cast<int64_t>(actual.logits.size()));
    if (!ok) {
        std::printf("    最大误差来自 %s\n", worst.c_str());
    }
}

void compare_scalar(const std::string& label,
                    const torch::Tensor& actual,
                    const torch::Tensor& expected,
                    double tolerance) {
    try {
        // 标量参考可能被存成 0 维或 [1]，统一压平后比较数值。
        auto flat_actual = actual.detach().to(torch::kCPU).to(torch::kFloat64).reshape({-1});
        auto flat_expected = expected.detach().to(torch::kCPU).to(torch::kFloat64).reshape({-1});
        if (flat_actual.numel() != flat_expected.numel()) {
            ++failures;
            std::printf("[FAIL] %s：numel %" PRId64 " vs %" PRId64 "\n", label.c_str(),
                        flat_actual.numel(), flat_expected.numel());
            return;
        }
        const auto stats = rvc::test::compare_tensors(flat_actual, flat_expected);
        const bool ok = stats.max_abs <= tolerance;
        if (!ok) {
            ++failures;
        }
        std::printf("[%s] %-36s max_abs=%.6e (actual=%.8f expected=%.8f)\n",
                    ok ? "PASS" : "FAIL", label.c_str(), stats.max_abs,
                    actual.detach().to(torch::kCPU).to(torch::kFloat64).item<double>(),
                    expected.detach().to(torch::kCPU).to(torch::kFloat64).item<double>());
    } catch (const std::exception& error) {
        ++failures;
        std::printf("[FAIL] %s：%s\n", label.c_str(), error.what());
    }
}

torch::Tensor make_scalar(float value) {
    return torch::tensor(static_cast<double>(value), torch::kFloat32);
}

void check_state_schema(const std::string& label,
                        const RefMap& cpp_state,
                        const RefMap& python_state) {
    std::set<std::string> cpp_keys;
    for (const auto& [name, tensor] : cpp_state) {
        (void)tensor;
        cpp_keys.insert(name);
    }
    std::set<std::string> python_keys;
    for (const auto& [name, tensor] : python_state) {
        (void)tensor;
        python_keys.insert(name);
    }
    const bool same_keys = cpp_keys == python_keys;
    std::string detail =
        "cpp=" + std::to_string(cpp_keys.size()) + " python=" + std::to_string(python_keys.size());
    if (!same_keys) {
        for (const auto& key : cpp_keys) {
            if (python_keys.find(key) == python_keys.end()) {
                detail += " 多出:" + key;
                break;
            }
        }
        for (const auto& key : python_keys) {
            if (cpp_keys.find(key) == cpp_keys.end()) {
                detail += " 缺少:" + key;
                break;
            }
        }
    }
    print_check(label + " state keys", same_keys, detail);

    std::size_t shape_mismatch = 0;
    std::size_t dtype_mismatch = 0;
    std::size_t device_mismatch = 0;
    for (const auto& [name, expected] : python_state) {
        const auto it = cpp_state.find(name);
        if (it == cpp_state.end()) {
            continue;
        }
        const auto& actual = it->second;
        if (actual.sizes() != expected.sizes()) {
            ++shape_mismatch;
            continue;
        }
        if (actual.scalar_type() != torch::kFloat32) {
            ++dtype_mismatch;
        }
        if (!actual.device().is_cpu()) {
            ++device_mismatch;
        }
    }
    print_check(label + " state shapes", shape_mismatch == 0,
                "mismatch=" + std::to_string(shape_mismatch));
    print_check(label + " state dtype/device",
                dtype_mismatch == 0 && device_mismatch == 0,
                "dtype_mismatch=" + std::to_string(dtype_mismatch) +
                    " device_mismatch=" + std::to_string(device_mismatch));
}

void check_parameters(const std::string& label,
                      const std::vector<torch::Tensor>& parameters,
                      std::size_t expected_count) {
    std::size_t requires_grad = 0;
    std::size_t float32 = 0;
    std::size_t cpu = 0;
    for (const auto& parameter : parameters) {
        requires_grad += parameter.requires_grad() ? 1 : 0;
        float32 += parameter.scalar_type() == torch::kFloat32 ? 1 : 0;
        cpu += parameter.device().is_cpu() ? 1 : 0;
    }
    const bool ok = parameters.size() == expected_count && requires_grad == parameters.size() &&
                    float32 == parameters.size() && cpu == parameters.size();
    print_check(label + " parameters", ok,
                "count=" + std::to_string(parameters.size()) + "/" +
                    std::to_string(expected_count) + " requires_grad=" +
                    std::to_string(requires_grad) + " float32=" + std::to_string(float32) +
                    " cpu=" + std::to_string(cpu));
}

/// state_dict 数值逐位比较（确定性测试）。
void compare_states(const std::string& label, const RefMap& a, const RefMap& b) {
    if (a.size() != b.size()) {
        print_check(label + " state 一致", false,
                    "key 数 " + std::to_string(a.size()) + " vs " + std::to_string(b.size()));
        return;
    }
    double max_abs = 0.0;
    for (const auto& [name, tensor] : a) {
        const auto it = b.find(name);
        if (it == b.end()) {
            print_check(label + " state 一致", false, "缺少键：" + name);
            return;
        }
        try {
            max_abs = std::max(max_abs, rvc::test::compare_tensors(tensor, it->second).max_abs);
        } catch (const std::exception& error) {
            print_check(label + " state 一致", false, name + "：" + error.what());
            return;
        }
    }
    print_check(label + " state 一致（同 seed）", max_abs == 0.0,
                "max_abs=" + std::to_string(max_abs));
}

template <typename Discriminator>
void check_backward(const std::string& label,
                    Discriminator& discriminator,
                    const torch::Tensor& audio) {
    auto input = audio.detach().clone();
    input.set_requires_grad(true);
    auto output = discriminator.forward(input);
    torch::Tensor loss;
    for (auto& logits : output.logits) {
        auto term = logits.sum();
        loss = loss.defined() ? loss + term : term;
    }
    loss.backward();

    auto parameters = discriminator.parameters();
    std::size_t with_grad = 0;
    std::size_t finite = 0;
    std::size_t nonzero = 0;
    double max_grad = 0.0;
    for (auto& parameter : parameters) {
        if (!parameter.grad().defined()) {
            continue;
        }
        ++with_grad;
        const auto grad = parameter.grad().detach().to(torch::kCPU).to(torch::kFloat32);
        const bool is_finite = torch::isfinite(grad).all().item<bool>();
        if (is_finite) {
            ++finite;
        }
        const double abs_max = grad.abs().max().item<double>();
        max_grad = std::max(max_grad, abs_max);
        if (is_finite && abs_max > 0.0) {
            ++nonzero;
        }
    }
    const bool ok = with_grad == parameters.size() && finite == with_grad && nonzero > 0;
    print_check(label + " backward", ok,
                "params=" + std::to_string(parameters.size()) + " grad=" +
                    std::to_string(with_grad) + " finite=" + std::to_string(finite) +
                    " nonzero=" + std::to_string(nonzero) + " max_abs=" +
                    std::to_string(max_grad));
    print_check(label + " input grad", input.grad().defined(),
                input.grad().defined() ? "定义" : "未定义");
}

/// GAN 损失：用 Python 参考张量计算，与 Python 标量比较；再用 C++ 前向输出做端到端比较。
void check_losses(const std::string& label,
                  const RefMap& refs,
                  const RefOutputs& expected_real,
                  const RefOutputs& expected_fake,
                  const rvc::train::DiscriminatorOutput& actual_real,
                  const rvc::train::DiscriminatorOutput& actual_fake) {
    const auto reference_real = to_output(expected_real);
    const auto reference_fake = to_output(expected_fake);

    // (c) 用 Python 参考张量 → C++ loss 函数，与 Python 硬编码标量比较。
    compare_scalar(label + " feature_loss(ref)", rvc::train::feature_loss(reference_real.feats,
                                                                          reference_fake.feats),
                   refs.at("loss__" + label + "__feature"), kLossTolerance);
    const auto reference_disc = rvc::train::discriminator_loss(reference_real, reference_fake);
    compare_scalar(label + " disc_loss(ref)", reference_disc.loss,
                   refs.at("loss__" + label + "__disc"), kLossTolerance);
    const auto reference_gen = rvc::train::generator_loss(reference_fake);
    compare_scalar(label + " gen_loss(ref)", reference_gen.loss,
                   refs.at("loss__" + label + "__gen"), kLossTolerance);

    for (std::size_t index = 0; index < reference_disc.real.size(); ++index) {
        const auto real_key = "loss__" + label + "__disc_real__" + std::to_string(index);
        const auto fake_key = "loss__" + label + "__disc_fake__" + std::to_string(index);
        compare_scalar(label + " disc_real[" + std::to_string(index) + "]",
                       make_scalar(static_cast<float>(reference_disc.real[index])),
                       refs.at(real_key), kLossTolerance);
        compare_scalar(label + " disc_fake[" + std::to_string(index) + "]",
                       make_scalar(static_cast<float>(reference_disc.fake[index])),
                       refs.at(fake_key), kLossTolerance);
    }
    for (std::size_t index = 0; index < reference_gen.values.size(); ++index) {
        const auto key = "loss__" + label + "__gen_term__" + std::to_string(index);
        compare_scalar(label + " gen_term[" + std::to_string(index) + "]",
                       reference_gen.values[index], refs.at(key), kLossTolerance);
    }

    // 端到端：C++ 前向输出 → C++ loss，对比 Python 标量（诊断，容差放宽）。
    compare_scalar(label + " feature_loss(e2e)",
                   rvc::train::feature_loss(actual_real, actual_fake),
                   refs.at("loss__" + label + "__feature"), kLossEndToEndTolerance);
    compare_scalar(label + " disc_loss(e2e)",
                   rvc::train::discriminator_loss(actual_real, actual_fake).loss,
                   refs.at("loss__" + label + "__disc"), kLossEndToEndTolerance);
    compare_scalar(label + " gen_loss(e2e)", rvc::train::generator_loss(actual_fake).loss,
                   refs.at("loss__" + label + "__gen"), kLossEndToEndTolerance);
}

int run(int argc, char** argv) {
    const std::string reference_dir = find_reference_dir(argc, argv);
    if (reference_dir.empty()) {
        std::printf(
            "[FATAL] 找不到判别器参考数据；请先运行 code/tools/ref/dump_train_disc_ref.py，"
            "或用 argv[1] / RVC_TRAIN_DISC_REF 指定 rvc_cpp/out/ref/train_disc\n");
        return 2;
    }
    std::printf("[train-disc] 参考数据：%s\n", reference_dir.c_str());
    auto loaded = rvc::io::load_reference_set(reference_dir);
    if (!loaded) {
        std::printf("[FATAL] %s\n", loaded.error().c_str());
        return 2;
    }
    const RefMap& refs = loaded->tensors;
    const auto real = refs.at("input");
    const auto fake = refs.at("fake");
    std::printf("[train-disc] 输入 %s / fake %s；判别器在 CPU 上创建/对齐\n",
                rvc::io::format_shape(real).c_str(), rvc::io::format_shape(fake).c_str());

    // ========================================================================
    // 1) MPD（weight_norm）：state schema / 前向 / 损失
    // ========================================================================
    {
        const auto python_state = build_state(refs, "mpd_wn");
        auto mpd = rvc::train::MultiPeriodDiscriminator::create(torch::kCPU, false);
        check_state_schema("mpd_wn", mpd->state_dict(), python_state);
        check_parameters("mpd_wn", mpd->parameters(), 129);
        print_check("mpd_wn num_discriminators", mpd->num_discriminators() == 7,
                    std::to_string(mpd->num_discriminators()));
        mpd->load_state_dict(python_state);
        print_check("mpd_wn strict load", true, "129 keys");
        mpd->train_mode(false);
        print_check("mpd_wn eval flag", !mpd->training(), "eval");

        const auto expected_real = load_outputs(refs, "out__mpd_wn__eval");
        const auto expected_fake = load_outputs(refs, "out__mpd_wn__eval_fake");
        const auto actual_real = mpd->forward(real);
        const auto actual_fake = mpd->forward(fake);
        compare_outputs("mpd_wn forward real", actual_real, expected_real, kForwardTolerance);
        compare_outputs("mpd_wn forward fake", actual_fake, expected_fake, kForwardTolerance);
        check_losses("mpd_wn", refs, expected_real, expected_fake, actual_real, actual_fake);
        check_backward("mpd_wn", *mpd, real);
    }

    // ========================================================================
    // 2) MPD（spectral_norm）：eval 前向 + 训练模式 power iteration + 反传
    // ========================================================================
    {
        const auto python_state = build_state(refs, "mpd_sn");
        auto mpd = rvc::train::MultiPeriodDiscriminator::create(torch::kCPU, true);
        check_state_schema("mpd_sn", mpd->state_dict(), python_state);
        check_parameters("mpd_sn", mpd->parameters(), 86);
        mpd->load_state_dict(python_state);

        mpd->train_mode(false);
        const auto expected_real = load_outputs(refs, "out__mpd_sn__eval");
        const auto expected_fake = load_outputs(refs, "out__mpd_sn__eval_fake");
        const auto actual_real = mpd->forward(real);
        const auto actual_fake = mpd->forward(fake);
        compare_outputs("mpd_sn forward real", actual_real, expected_real, kForwardTolerance);
        compare_outputs("mpd_sn forward fake", actual_fake, expected_fake, kForwardTolerance);
        check_losses("mpd_sn", refs, expected_real, expected_fake, actual_real, actual_fake);

        // 训练模式：load 回 converged 的 u/v，一次前向（1 次 power iteration）与 Python 对齐
        mpd->load_state_dict(python_state);
        mpd->train_mode(true);
        print_check("mpd_sn train flag", mpd->training(), "train");
        const auto expected_train = load_outputs(refs, "out__mpd_sn__train");
        const auto actual_train = mpd->forward(real);
        compare_outputs("mpd_sn forward train", actual_train, expected_train, kForwardTolerance);

        // 前向之后 weight_u/weight_v 的更新值应与 Python 一致
        const auto after = mpd->state_dict();
        double max_uv = 0.0;
        std::size_t buffer_count = 0;
        std::string worst_key;
        for (const auto& [name, tensor] : refs) {
            const std::string prefix = "state__mpd_sn_post__";
            if (name.rfind(prefix, 0) != 0) {
                continue;
            }
            const std::string key = name.substr(prefix.size());
            const auto it = after.find(key);
            if (it == after.end()) {
                print_check("mpd_sn post u/v", false, "C++ state_dict 缺少 " + key);
                break;
            }
            ++buffer_count;
            const auto stats = rvc::test::compare_tensors(it->second, tensor);
            if (stats.max_abs > max_uv) {
                max_uv = stats.max_abs;
                worst_key = key;
            }
        }
        const bool uv_ok = buffer_count == 86 && max_uv <= kStateTolerance;
        if (!uv_ok) {
            ++failures;
        }
        std::printf("[%s] %-36s buffers=%zu max_abs=%.6e (tol=%.1e)\n", uv_ok ? "PASS" : "FAIL",
                    "mpd_sn post u/v", buffer_count, max_uv, kStateTolerance);
        if (!uv_ok) {
            std::printf("    最大误差来自 %s\n", worst_key.c_str());
        }
        check_backward("mpd_sn", *mpd, real);
    }

    // ========================================================================
    // 3) MSD（weight_norm）：state schema / 前向 / 损失
    // ========================================================================
    {
        const auto python_state = build_state(refs, "msd_wn");
        auto msd = rvc::train::MultiScaleDiscriminator::create(torch::kCPU, false);
        check_state_schema("msd_wn", msd->state_dict(), python_state);
        check_parameters("msd_wn", msd->parameters(), 63);
        print_check("msd_wn num_discriminators", msd->num_discriminators() == 3,
                    std::to_string(msd->num_discriminators()));
        msd->load_state_dict(python_state);
        msd->train_mode(false);
        const auto expected_real = load_outputs(refs, "out__msd_wn__eval");
        const auto expected_fake = load_outputs(refs, "out__msd_wn__eval_fake");
        const auto actual_real = msd->forward(real);
        const auto actual_fake = msd->forward(fake);
        compare_outputs("msd_wn forward real", actual_real, expected_real, kForwardTolerance);
        compare_outputs("msd_wn forward fake", actual_fake, expected_fake, kForwardTolerance);
        check_losses("msd_wn", refs, expected_real, expected_fake, actual_real, actual_fake);
        check_backward("msd_wn", *msd, real);
    }

    // ========================================================================
    // 3.5) MultiPeriodDiscriminatorV2（官方 RVC v2 训练结构）：
    //      1×DiscriminatorS + 8×DiscriminatorP（periods [2,3,5,7,11,17,23,37]）
    //      只校验结构参数数量 + 前向/反向（V1 已与 Python 逐层对齐）。
    // ========================================================================
    {
        auto v2 = rvc::train::MultiPeriodDiscriminatorV2::create(torch::kCPU, false);
        print_check("mpd_v2 num_discriminators", v2->num_discriminators() == 9,
                    std::to_string(v2->num_discriminators()));
        auto parameters = v2->parameters();
        // S: 7 conv × (weight_g, weight_v, bias) = 21
        // P: 8 × (5 conv + conv_post) × 3 = 144
        check_parameters("mpd_v2", parameters, 165);
        auto state = v2->state_dict();
        print_check("mpd_v2 state keys", state.size() == 165,
                    "keys=" + std::to_string(state.size()));

        v2->train_mode(false);
        const auto output = v2->forward(real);
        bool shapes_ok = output.logits.size() == 9 && output.feats.size() == 9;
        bool finite = true;
        for (std::size_t index = 0; index < output.logits.size(); ++index) {
            finite = finite && torch::isfinite(output.logits[index]).all().item<bool>();
            shapes_ok = shapes_ok && output.logits[index].dim() == 2 &&
                        output.logits[index].size(0) == 1;
            shapes_ok = shapes_ok && !output.feats[index].empty();
        }
        print_check("mpd_v2 forward", shapes_ok && finite,
                    "logits=" + std::to_string(output.logits.size()) +
                        " finite=" + (finite ? "yes" : "no"));
        check_backward("mpd_v2", *v2, real);
        // 固定 seed 两次构造一致
        torch::manual_seed(20261122);
        auto v2_a = rvc::train::MultiPeriodDiscriminatorV2::create(torch::kCPU, false);
        const auto v2_state_a = v2_a->state_dict();
        torch::manual_seed(20261122);
        auto v2_b = rvc::train::MultiPeriodDiscriminatorV2::create(torch::kCPU, false);
        compare_states("mpd_v2", v2_state_a, v2_b->state_dict());
    }

    // ========================================================================
    // 4) 固定 seed 两次 create() 参数一致
    // ========================================================================
    {
        torch::manual_seed(20261122);
        auto mpd_a = rvc::train::MultiPeriodDiscriminator::create(torch::kCPU, false);
        const auto state_a = mpd_a->state_dict();
        torch::manual_seed(20261122);
        auto mpd_b = rvc::train::MultiPeriodDiscriminator::create(torch::kCPU, false);
        compare_states("mpd_wn", state_a, mpd_b->state_dict());

        torch::manual_seed(20261122);
        auto mpd_sn_a = rvc::train::MultiPeriodDiscriminator::create(torch::kCPU, true);
        const auto state_sn_a = mpd_sn_a->state_dict();
        torch::manual_seed(20261122);
        auto mpd_sn_b = rvc::train::MultiPeriodDiscriminator::create(torch::kCPU, true);
        compare_states("mpd_sn", state_sn_a, mpd_sn_b->state_dict());

        torch::manual_seed(20261122);
        auto msd_a = rvc::train::MultiScaleDiscriminator::create(torch::kCPU, false);
        const auto state_msd_a = msd_a->state_dict();
        torch::manual_seed(20261122);
        auto msd_b = rvc::train::MultiScaleDiscriminator::create(torch::kCPU, false);
        compare_states("msd_wn", state_msd_a, msd_b->state_dict());
    }

    // ========================================================================
    // 5) strict load_state_dict：缺键 / 多键都必须报错
    // ========================================================================
    {
        auto mpd = rvc::train::MultiPeriodDiscriminator::create(torch::kCPU, false);
        auto python_state = build_state(refs, "mpd_wn");
        bool missing_threw = false;
        {
            auto broken = python_state;
            broken.erase(broken.begin());
            try {
                mpd->load_state_dict(broken);
            } catch (const std::exception&) {
                missing_threw = true;
            }
        }
        bool extra_threw = false;
        {
            auto extra = python_state;
            extra.emplace("unexpected.weight", torch::zeros({1}, torch::kFloat32));
            try {
                mpd->load_state_dict(extra);
            } catch (const std::exception&) {
                extra_threw = true;
            }
        }
        print_check("strict load 缺键报错", missing_threw, missing_threw ? "抛出异常" : "未报错");
        print_check("strict load 多键报错", extra_threw, extra_threw ? "抛出异常" : "未报错");
    }

    if (failures != 0) {
        std::printf("[train-disc] 失败 %d 项\n", failures);
        return 1;
    }
    std::printf("[train-disc] 全部通过\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::printf("[FAIL] uncaught exception: %s\n", error.what());
        return 1;
    }
}
