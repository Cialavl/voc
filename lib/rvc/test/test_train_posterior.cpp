// test_train_posterior.cpp —— RVC 训练链 PosteriorEncoder(enc_q) + KL 损失的验收测试。
//
// 参考数据：rvc_cpp/out/ref/train_posterior/（由 code/tools/ref/dump_train_posterior_ref.py 生成）
//   Python 侧从 assets/pretrained_v2/f0G48k.pth 的 enc_q.*（103 个 fp16 张量）构造
//   infer/module/models.py::PosteriorEncoder（1025→192/192，kernel 5，16 层 WN，gin 256），
//   输入是线性幅度谱 [1,1025,64]（不是 128-bin mel），固定噪声注入后前向。
//
// 需要 CMake target：rvc_test_train_posterior。
// 运行：rvc_test_train_posterior.exe [ref_dir]（默认自动搜索 RVC 仓库的 rvc_cpp/out/ref/train_posterior）
//
// 覆盖：
//   a) C++ PosteriorEncoder::load(含 enc_q.* 的 Checkpoint) → forward，z/m_q/logs_q/y_mask
//      与 Python 参考 max_abs <= 1e-5；
//   b) KL：C++ kl_loss 与 Python train/losses.py::kl_loss 参考值 max_abs <= 1e-6；
//   c) 反传：z.sum().backward() 后全部 103 个参数 grad 存在/有限，且部分非零；
//   d) state_dict 键/形状/dtype/数值与 Python enc_q.state_dict() 一致；
//   另外：从真实 pretrained_v2/f0G48k.pth（download 格式 {"model":...}）直接加载的路径、
//   缺 enc_q 的检查点报错、NetG::speaker_embedding 形状/数值断言。

#include "rvc/io/checkpoint.hpp"
#include "rvc/io/reference_tensor.hpp"
#include "rvc/train/netg_train.hpp"
#include "rvc/train/posterior_encoder.hpp"

#include "test_util.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr double kForwardTolerance = 1e-5;
constexpr double kLossTolerance = 1e-6;

int failures = 0;

using RefMap = std::unordered_map<std::string, torch::Tensor>;

void print_check(const std::string& name, bool ok, const std::string& detail) {
    if (!ok) {
        ++failures;
    }
    std::printf("[%s] %-40s %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
}

std::string find_path(const std::vector<std::string>& relative_candidates) {
    std::error_code error;
    auto current = std::filesystem::current_path(error);
    std::vector<std::filesystem::path> candidates;
    for (const auto& relative : relative_candidates) {
        if (!error) {
            candidates.push_back(std::filesystem::path{relative});
            auto probe = current;
            for (int depth = 0; depth < 6 && !probe.empty(); ++depth) {
                candidates.push_back(probe / relative);
                candidates.push_back(probe / "Retrieval-based-Voice-Conversion-WebUI" / relative);
                const auto parent = probe.parent_path();
                if (parent == probe) {
                    break;
                }
                probe = parent;
            }
        }
    }
    for (const auto& candidate : candidates) {
        if (std::filesystem::exists(candidate, error) && !error) {
            return std::filesystem::absolute(candidate).string();
        }
    }
    return {};
}

std::string find_reference_dir(int argc, char** argv) {
    if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
        std::error_code error;
        if (std::filesystem::exists(std::filesystem::path{argv[1]} / "manifest.json", error) &&
            !error) {
            return argv[1];
        }
    }
    if (const char* env = std::getenv("RVC_TRAIN_POSTERIOR_REF"); env != nullptr && env[0] != '\0') {
        std::error_code error;
        if (std::filesystem::exists(std::filesystem::path{env} / "manifest.json", error) &&
            !error) {
            return env;
        }
    }
    return find_path({"rvc_cpp/out/ref/train_posterior"});
}

void compare_tensor(const std::string& label,
                    const torch::Tensor& actual,
                    const torch::Tensor& expected,
                    double tolerance) {
    try {
        const auto stats = rvc::test::compare_tensors(actual, expected);
        const bool ok = stats.max_abs <= tolerance;
        if (!ok) {
            ++failures;
        }
        std::printf("[%s] %-40s max_abs=%.6e mean_abs=%.6e (tol=%.1e)\n", ok ? "PASS" : "FAIL",
                    label.c_str(), stats.max_abs, stats.mean_abs, tolerance);
    } catch (const std::exception& error) {
        ++failures;
        std::printf("[FAIL] %-40s %s\n", label.c_str(), error.what());
    }
}

/// 从参考集里抽取 state__enc_q__<key> → {key: tensor}
RefMap extract_ref_state(const RefMap& refs) {
    constexpr std::string_view kPrefix = "state__enc_q__";
    RefMap state;
    for (const auto& [name, tensor] : refs) {
        if (name.rfind(kPrefix, 0) == 0) {
            state.emplace(name.substr(kPrefix.size()), tensor);
        }
    }
    return state;
}

/// 用参考权重构造一个训练格式 Checkpoint（键 = "enc_q." + Python enc_q 键）。
rvc::io::Checkpoint make_checkpoint_from_ref_state(const RefMap& state) {
    rvc::io::Checkpoint checkpoint;
    checkpoint.weight.reserve(state.size());
    for (const auto& [name, tensor] : state) {
        checkpoint.weight.emplace("enc_q." + name, tensor);
    }
    return checkpoint;
}

void check_state_schema(const rvc::train::PosteriorEncoder& encoder, const RefMap& python_state) {
    const auto state = encoder.state_dict();
    std::set<std::string> cpp_keys;
    for (const auto& [name, tensor] : state) {
        (void)tensor;
        cpp_keys.insert(name);
    }
    std::set<std::string> python_keys;
    for (const auto& [name, tensor] : python_state) {
        (void)tensor;
        python_keys.insert(name);
    }
    const bool keys_ok = cpp_keys == python_keys;
    std::string detail =
        "cpp=" + std::to_string(cpp_keys.size()) + " python=" + std::to_string(python_keys.size());
    if (!keys_ok) {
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
    print_check("state_dict keys", keys_ok, detail);

    std::size_t shape_mismatch = 0;
    std::size_t dtype_mismatch = 0;
    std::size_t value_mismatch = 0;
    double max_value_diff = 0.0;
    for (const auto& [name, expected] : python_state) {
        const auto it = state.find(name);
        if (it == state.end()) {
            continue;
        }
        const auto& actual = it->second;
        if (actual.sizes() != expected.sizes()) {
            ++shape_mismatch;
            continue;
        }
        if (actual.scalar_type() != torch::kFloat32) {
            ++dtype_mismatch;
            continue;
        }
        const double diff = (actual.detach().to(torch::kCPU).to(torch::kFloat64) -
                             expected.detach().to(torch::kCPU).to(torch::kFloat64))
                                .abs()
                                .max()
                                .item<double>();
        max_value_diff = std::max(max_value_diff, diff);
        if (diff != 0.0) {
            ++value_mismatch;
        }
    }
    print_check("state_dict shapes", shape_mismatch == 0,
                "mismatch=" + std::to_string(shape_mismatch));
    print_check("state_dict dtype/values", dtype_mismatch == 0 && value_mismatch == 0,
                "dtype_mismatch=" + std::to_string(dtype_mismatch) +
                    " value_mismatch=" + std::to_string(value_mismatch) +
                    " max_abs=" + std::to_string(max_value_diff));
}

void check_parameters(const rvc::train::PosteriorEncoder& encoder, std::size_t expected_count) {
    const auto parameters = encoder.parameters();
    std::size_t requires_grad = 0;
    std::size_t float32 = 0;
    std::size_t finite = 0;
    for (const auto& parameter : parameters) {
        requires_grad += parameter.requires_grad() ? 1 : 0;
        float32 += parameter.scalar_type() == torch::kFloat32 ? 1 : 0;
        finite += torch::isfinite(parameter).all().item<bool>() ? 1 : 0;
    }
    const bool ok = parameters.size() == expected_count && requires_grad == parameters.size() &&
                    float32 == parameters.size() && finite == parameters.size();
    print_check("parameters", ok,
                "count=" + std::to_string(parameters.size()) + "/" +
                    std::to_string(expected_count) + " requires_grad=" +
                    std::to_string(requires_grad) + " float32=" + std::to_string(float32));
}

void check_backward(const rvc::train::PosteriorEncoder& encoder,
                    const torch::Tensor& spec,
                    const torch::Tensor& lengths,
                    const torch::Tensor& g,
                    const torch::Tensor& noise) {
    auto output = encoder.forward(spec, lengths, g, noise);
    output.z.sum().backward();
    auto parameters = encoder.parameters();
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
    print_check("backward", ok,
                "params=" + std::to_string(parameters.size()) + " grad=" +
                    std::to_string(with_grad) + " finite=" + std::to_string(finite) +
                    " nonzero=" + std::to_string(nonzero) + " max_abs=" +
                    std::to_string(max_grad));
}

void check_kl_loss(const RefMap& refs) {
    const auto& z_p = refs.at("kl__z_p");
    const auto& m_p = refs.at("kl__m_p");
    const auto& logs_p = refs.at("kl__logs_p");
    const auto& logs_q = refs.at("kl__logs_q");
    const auto& z_mask = refs.at("kl__z_mask");
    const auto& expected = refs.at("kl__value");
    const auto actual = rvc::train::kl_loss(z_p, logs_q, m_p, logs_p, z_mask);
    compare_tensor("kl_loss", actual, expected, kLossTolerance);
    print_check("kl_loss scalar", actual.numel() == 1,
                "numel=" + std::to_string(actual.numel()) +
                    " value=" + std::to_string(actual.item<double>()));
}

void check_speaker_embedding() {
    const std::string weights_path = find_path(
        {"assets/weights/f0G48k_infer.pth"});
    if (weights_path.empty()) {
        std::printf("[SKIP] NetG::speaker_embedding：找不到 f0G48k_infer.pth\n");
        return;
    }
    auto checkpoint = rvc::io::load_checkpoint(weights_path);
    if (!checkpoint) {
        ++failures;
        std::printf("[FAIL] NetG speaker_embedding：load_checkpoint %s\n", checkpoint.error().c_str());
        return;
    }
    auto netg = rvc::train::NetG::load(*checkpoint, torch::kCPU);
    if (!netg) {
        ++failures;
        std::printf("[FAIL] NetG speaker_embedding：NetG::load %s\n", netg.error().c_str());
        return;
    }
    const auto state = (*netg)->state_dict();
    const auto emb_g = state.at("emb_g.weight");
    const int64_t speakers = emb_g.size(0);
    const int64_t gin = emb_g.size(1);
    auto sid = torch::tensor({static_cast<int64_t>(0), std::min<int64_t>(3, speakers - 1),
                              speakers - 1},
                             torch::kLong);
    const auto embedding = (*netg)->speaker_embedding(sid);
    bool shape_ok = embedding.dim() == 3 && embedding.size(0) == 3 &&
                    embedding.size(1) == gin && embedding.size(2) == 1;
    print_check("NetG::speaker_embedding shape", shape_ok,
                "shape=[" + std::to_string(embedding.size(0)) + "," +
                    std::to_string(embedding.size(1)) + "," + std::to_string(embedding.size(2)) +
                    "] gin=" + std::to_string(gin));
    const auto expected = emb_g.index_select(0, sid).unsqueeze(-1);
    compare_tensor("NetG::speaker_embedding values", embedding.detach(), expected, 0.0);
    print_check("NetG::speaker_embedding requires_grad", embedding.requires_grad(),
                embedding.requires_grad() ? "true（emb_g 可训练）" : "false");
}

int run(int argc, char** argv) {
    const std::string reference_dir = find_reference_dir(argc, argv);
    if (reference_dir.empty()) {
        std::printf(
            "[FATAL] 找不到 enc_q 参考数据；请先运行 code/tools/ref/dump_train_posterior_ref.py，"
            "或用 argv[1] / RVC_TRAIN_POSTERIOR_REF 指定 rvc_cpp/out/ref/train_posterior\n");
        return 2;
    }
    std::printf("[train-posterior] 参考数据：%s\n", reference_dir.c_str());
    auto loaded = rvc::io::load_reference_set(reference_dir);
    if (!loaded) {
        std::printf("[FATAL] %s\n", loaded.error().c_str());
        return 2;
    }
    const RefMap& refs = loaded->tensors;
    const auto python_state = extract_ref_state(refs);
    print_check("参考 state 张量数", python_state.size() == 103,
                std::to_string(python_state.size()));

    // ========================================================================
    // a) 用（参考权重构造的）训练格式 Checkpoint 加载 + 前向对齐
    // ========================================================================
    const auto checkpoint = make_checkpoint_from_ref_state(python_state);
    auto loaded_encoder = rvc::train::PosteriorEncoder::load(checkpoint, torch::kCPU);
    if (!loaded_encoder) {
        ++failures;
        std::printf("[FAIL] PosteriorEncoder::load：%s\n", loaded_encoder.error().c_str());
        return 1;
    }
    auto& encoder = **loaded_encoder;
    print_check("load dims",
                encoder.in_channels() == 1025 && encoder.out_channels() == 192 &&
                    encoder.hidden_channels() == 192 && encoder.gin_channels() == 256 &&
                    encoder.num_layers() == 16 && encoder.kernel_size() == 5,
                "in=" + std::to_string(encoder.in_channels()) + " out=" +
                    std::to_string(encoder.out_channels()) + " hidden=" +
                    std::to_string(encoder.hidden_channels()) + " gin=" +
                    std::to_string(encoder.gin_channels()) + " layers=" +
                    std::to_string(encoder.num_layers()) + " kernel=" +
                    std::to_string(encoder.kernel_size()));
    print_check("device CPU", encoder.device().is_cpu(), encoder.device().str());
    check_state_schema(encoder, python_state);
    check_parameters(encoder, python_state.size());

    const auto spec = refs.at("input__spec");
    const auto g = refs.at("input__g");
    const auto lengths = refs.at("input__lengths");
    const auto noise = refs.at("input__noise");
    encoder.train_mode(false);
    print_check("eval flag", !encoder.training(), "eval");

    {
        const auto output = encoder.forward(spec, lengths, g, noise);
        compare_tensor("forward z", output.z, refs.at("out__enc_q__z"), kForwardTolerance);
        compare_tensor("forward m_q", output.m_q, refs.at("out__enc_q__m_q"), kForwardTolerance);
        compare_tensor("forward logs_q", output.logs_q, refs.at("out__enc_q__logs_q"),
                       kForwardTolerance);
        compare_tensor("forward y_mask", output.y_mask, refs.at("out__enc_q__y_mask"), 0.0);
        print_check("y_mask 有效帧", output.y_mask.sum().item<double>() == 48.0,
                    "sum=" + std::to_string(output.y_mask.sum().item<double>()));
        print_check("z shape", output.z.dim() == 3 && output.z.size(1) == 192 &&
                                   output.z.size(2) == 64,
                    "shape=[" + std::to_string(output.z.size(0)) + "," +
                        std::to_string(output.z.size(1)) + "," +
                        std::to_string(output.z.size(2)) + "]");
    }
    {
        // 不注入噪声（训练路径内部 randn_like）也应正常工作
        const auto output = encoder.forward(spec, lengths, g);
        const bool finite = torch::isfinite(output.z).all().item<bool>();
        const bool shape_ok = output.z.dim() == 3 && output.z.size(1) == 192 &&
                              output.z.size(2) == 64 && output.m_q.sizes() == output.z.sizes() &&
                              output.logs_q.sizes() == output.z.sizes();
        print_check("forward（内部噪声）", finite && shape_ok,
                    (finite ? "finite" : "非有限值") + std::string(" shape_ok=") +
                        (shape_ok ? "true" : "false"));
    }

    // ========================================================================
    // b) KL 损失
    // ========================================================================
    check_kl_loss(refs);

    // ========================================================================
    // c) 反传
    // ========================================================================
    check_backward(encoder, spec, lengths, g, noise);

    // ========================================================================
    // d) 真实 download 格式检查点（{"model": state_dict, fp16}）直接加载
    // ========================================================================
    {
        const std::string pretrained = find_path(
            {"assets/pretrained_v2/f0G48k.pth"});
        if (pretrained.empty()) {
            std::printf("[SKIP] download 格式加载：找不到 assets/pretrained_v2/f0G48k.pth\n");
        } else {
            auto pretrained_checkpoint = rvc::io::load_checkpoint(pretrained);
            if (!pretrained_checkpoint) {
                ++failures;
                std::printf("[FAIL] pretrained load_checkpoint：%s\n",
                            pretrained_checkpoint.error().c_str());
            } else {
                auto from_pretrained = rvc::train::PosteriorEncoder::load(
                    *pretrained_checkpoint, torch::kCPU);
                if (!from_pretrained) {
                    ++failures;
                    std::printf("[FAIL] pretrained PosteriorEncoder::load：%s\n",
                                from_pretrained.error().c_str());
                } else {
                    // fp16→fp32 是精确扩宽，权重应与参考 state 完全一致
                    const auto state = (*from_pretrained)->state_dict();
                    double max_diff = 0.0;
                    for (const auto& [name, expected] : python_state) {
                        const auto it = state.find(name);
                        if (it == state.end()) {
                            max_diff = std::numeric_limits<double>::infinity();
                            break;
                        }
                        max_diff = std::max(
                            max_diff,
                            rvc::test::compare_tensors(it->second, expected).max_abs);
                    }
                    print_check("pretrained(fp16) state == ref", max_diff == 0.0,
                                "max_abs=" + std::to_string(max_diff));
                    const auto output =
                        (*from_pretrained)->forward(spec, lengths, g, noise);
                    compare_tensor("pretrained forward z", output.z, refs.at("out__enc_q__z"),
                                   kForwardTolerance);
                    compare_tensor("pretrained forward m_q", output.m_q,
                                   refs.at("out__enc_q__m_q"), kForwardTolerance);
                }
            }
        }
    }

    // ========================================================================
    // e) 错误路径：没有 enc_q 的检查点必须报错
    // ========================================================================
    {
        rvc::io::Checkpoint inference_only;
        inference_only.weight.emplace("emb_g.weight", torch::zeros({109, 256}, torch::kFloat32));
        auto result = rvc::train::PosteriorEncoder::load(inference_only, torch::kCPU);
        print_check("无 enc_q 检查点报错", !result.has_value(),
                    result.has_value() ? "错误地加载成功" : "按预期失败");
        // 缺一个键也要报错
        auto broken = checkpoint;
        broken.weight.erase(broken.weight.begin());
        auto broken_result = rvc::train::PosteriorEncoder::load(broken, torch::kCPU);
        print_check("缺键检查点报错", !broken_result.has_value(),
                    broken_result.has_value() ? "错误地加载成功" : "按预期失败");
    }

    // ========================================================================
    // f) NetG::speaker_embedding（trainer KL 对齐用）
    // ========================================================================
    check_speaker_embedding();

    if (failures != 0) {
        std::printf("[train-posterior] 失败 %d 项\n", failures);
        return 1;
    }
    std::printf("[train-posterior] 全部通过\n");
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
