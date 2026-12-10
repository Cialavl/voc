// ============================================================================
// gsv_cpp —— src/train/s2_poc.cpp
//
// M5-a POC：验证「S2（SoVITS v5turbo）训练前向 = 可微 TorchScript 图」在 C++ 侧成立。
//
// 与 tools/py/export_s2_train.py 的产物配合（<models>/ = out/models/train）：
//   s2_train_fwd.pt    可微 TorchScript：forward(ssl, y, mel, ssl_lengths, y_lengths,
//                      text, text_lengths, mel_lengths, use_grad_ckpt: bool) -> loss
//                      参数名与 s2Gv5turbo.pth["weight"] 的 681 个 key 一一对应
//   s2_train_probe.pt  假 batch + eager/脚本图 loss、梯度和逐参数梯度 + 冻结标记 +
//                      3 步 SGD 参考（每步 loss / 梯度范数 / 抽样参数 delta / 结束后 loss）
//   s2_config.json     s2Gv5turbo.pth["config"] 原文（存回 ckpt 的 "config" 字段）
//
// 步骤：
//   1) jit::load -> 与 Python 参考核对 681 个参数名；按 frozen_flags 设置 requires_grad
//      （1=可训练；0=官方冻结 / 图上常量；2=构造了但 forward 不用）
//   2) 同种子 forward -> loss（与脚本图参考 rel<1e-5、与 eager 原实现 rel<1e-5）
//   3) backward -> 梯度覆盖 / 逐参数梯度范数（419 个有梯度的参数逐个对拍）
//   4) 3 步 SGD（lr 来自参考、只更新有梯度的参数）：每步 forward/backward/loss/梯度范数
//      + 抽样参数 delta，与 Python 参考对拍；step3 后用独立 final_seed 再前向一次
//   5) 存 ckpt：{"weight": 681 项, "config": s2_config.json 原文, "info": "gsv_cpp M5-a poc"}
//      -> Python torch.load + load_state_dict(strict=True) 回读校验（tools/py/export_s2_train.py
//         --verify-ckpt）
//   6) 写 s2_poc_result.json（C++ 侧的最终 loss 等，供 Python 回读校验对比）
//
// 重要：本图里有随机算子（prompt_len 的 torch.rand、CFM 的 torch.rand/torch.randn_like），
// 顺序与 Python 脚本图完全一致；C++ 用与 Python 相同的 seed（probe["seed"]）才能逐位复现。
// ============================================================================
#include "lib/training/synthesis/gsv/common/train/s2_poc.hpp"

#include "core/log.hpp"
#include "core/time.hpp"
#include "core/utf8.hpp"
#include "model/pt_archive.hpp"
#include "model/script_module.hpp"
#include "model/torch_env.hpp"

#include <ATen/core/ivalue.h>
#include <torch/csrc/jit/serialization/pickle.h>
#include <torch/script.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gsv::train {
namespace {

namespace fs = std::filesystem;
using gsv::model::PtArchive;
using torch::Tensor;

// ---------------------------------------------------------------- 对拍阈值
constexpr double kForwardLossRelativeTolerance = 1e-5;
constexpr double kGradNormRelativeTolerance = 1e-3;
constexpr double kPerParameterGradRelativeTolerance = 1e-2;
constexpr double kFirstStepLossRelativeTolerance = 1e-5;
constexpr double kLaterStepLossRelativeTolerance = 1e-4;
constexpr double kFirstStepGradNormRelativeTolerance = 1e-3;
constexpr double kLaterStepGradNormRelativeTolerance = 1e-2;
constexpr double kFirstStepDeltaRelativeTolerance = 1e-3;
constexpr double kLaterStepDeltaRelativeTolerance = 1e-2;
constexpr double kFinalLossRelativeTolerance = 1e-4;

// ---------------------------------------------------------------- 小工具
std::string shape_text(const Tensor& tensor) {
    std::string text = "[";
    for (std::int64_t index = 0; index < tensor.dim(); ++index) {
        if (index > 0) {
            text += ", ";
        }
        text += std::to_string(tensor.size(index));
    }
    return text + "]";
}

std::string megabytes_text(const fs::path& path) {
    std::error_code error;
    const std::uintmax_t bytes = fs::file_size(path, error);
    if (error) {
        return "? MB";
    }
    return std::format("{:.2f} MB", static_cast<double>(bytes) / (1024.0 * 1024.0));
}

double scalar_of(const Tensor& tensor) {
    return tensor.to(torch::kCPU).to(torch::kFloat64).item<double>();
}

double relative_error(double actual, double expected) {
    return std::abs(actual - expected) / std::max(1.0, std::abs(expected));
}

std::string relation_text(double actual, double expected) {
    return std::format("rel={:.3e}", relative_error(actual, expected));
}

std::string read_text_file(const fs::path& path) {
    std::ifstream stream;
    stream.open(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("无法打开文本文件: " + utf8::to_utf8(path));
    }
    return std::string((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

void write_binary_file(const fs::path& path, const std::vector<char>& bytes) {
    std::ofstream stream;
    stream.open(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        throw std::runtime_error("无法写入文件: " + utf8::to_utf8(path));
    }
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!stream) {
        throw std::runtime_error("写入文件失败: " + utf8::to_utf8(path));
    }
}

void write_text_file(const fs::path& path, const std::string& text) {
    std::ofstream stream;
    stream.open(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        throw std::runtime_error("无法写入文件: " + utf8::to_utf8(path));
    }
    stream << text;
}

struct CheckList {
    struct Item {
        std::string name;
        bool passed = false;
    };
    std::vector<Item> items;

    void add(std::string name, bool passed) { items.push_back(Item{std::move(name), passed}); }
};

// ---------------------------------------------------------------- 参数 / 前向
struct ParameterEntry {
    std::string name;
    Tensor tensor;
};

std::vector<ParameterEntry> collect_parameters(torch::jit::Module& module) {
    std::vector<ParameterEntry> entries;
    for (const auto& item : module.named_parameters()) {
        entries.push_back(ParameterEntry{item.name, item.value});
    }
    return entries;
}

// forward(8 个张量 + use_grad_ckpt=False) -> loss（0 维）
Tensor forward_loss(torch::jit::Module& module, const std::vector<Tensor>& tensors) {
    std::vector<torch::jit::IValue> inputs;
    inputs.reserve(tensors.size() + 1);
    for (const Tensor& tensor : tensors) {
        inputs.emplace_back(tensor);
    }
    inputs.emplace_back(torch::jit::IValue(false));  // use_grad_ckpt：导出图等价 False 路径
    const torch::jit::IValue output = module.forward(inputs);
    if (!output.isTensor()) {
        throw std::runtime_error("S2 模块 forward 返回的不是单个标量张量");
    }
    return output.toTensor();
}

struct GradStats {
    std::int64_t parameters_with_grad = 0;
    std::int64_t nonzero = 0;
    double total_norm = 0.0;
    std::unordered_map<std::string, double> norms;
};

GradStats collect_grads(const std::vector<ParameterEntry>& entries) {
    GradStats stats;
    double sum_square = 0.0;
    for (const ParameterEntry& entry : entries) {
        const Tensor gradient = entry.tensor.grad();
        if (!gradient.defined()) {
            continue;
        }
        const double norm = gradient.norm().item<double>();
        stats.norms.emplace(entry.name, norm);
        ++stats.parameters_with_grad;
        sum_square += norm * norm;
        if (norm > 0.0) {
            ++stats.nonzero;
        }
    }
    stats.total_norm = std::sqrt(sum_square);
    return stats;
}

// ---------------------------------------------------------------- 名称 blob
std::vector<std::string> decode_names(PtArchive& archive, std::string_view blob_key, std::string_view count_key) {
    const Tensor blob = archive.read_tensor(blob_key).to(torch::kCPU);
    const std::int64_t count = archive.read_int(count_key);
    std::string text;
    text.resize(static_cast<std::size_t>(blob.numel()));
    for (std::int64_t index = 0; index < blob.numel(); ++index) {
        text[static_cast<std::size_t>(index)] = static_cast<char>(blob[index].item<std::int64_t>());
    }
    std::vector<std::string> names;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t end = text.find('\n', start);
        if (end == std::string::npos) {
            if (start < text.size()) {
                names.push_back(text.substr(start));
            }
            break;
        }
        names.push_back(text.substr(start, end - start));
        start = end + 1;
    }
    if (static_cast<std::int64_t>(names.size()) != count) {
        throw std::runtime_error(std::format("{} 解码出 {} 个名字，但记录是 {} 个", blob_key, names.size(), count));
    }
    return names;
}

}  // namespace

// ============================================================================
// 入口
// ============================================================================
int run_s2_poc(const S2PocOptions& options) {
    gsv::model::initialize();
    gsv::log::section("train-poc-s2  (M5-a: S2 SoVITS v5 CFM 可微 TorchScript + C++ 训练链路)");

    const core::Stopwatch total_timer;
    const fs::path models_dir = options.models_dir;
    const fs::path module_path = models_dir / "s2_train_fwd.pt";
    const fs::path probe_path = models_dir / "s2_train_probe.pt";
    const fs::path config_path = models_dir / "s2_config.json";
    const fs::path checkpoint_path = models_dir / "s2_poc_step3.pt";
    const fs::path result_path = models_dir / "s2_poc_result.json";
    for (const fs::path* required : {&module_path, &probe_path, &config_path}) {
        std::error_code error;
        if (!fs::is_regular_file(*required, error)) {
            throw std::runtime_error("缺少文件: " + utf8::to_utf8(*required) +
                                     "（先跑 tools/py/export_s2_train.py）");
        }
    }
    gsv::log::info("模型目录 = {}", utf8::to_utf8(models_dir));
    gsv::log::info("torch    = {}", gsv::model::backend_summary());
    gsv::log::info("模块     = {}（{}）", utf8::to_utf8(module_path.filename()), megabytes_text(module_path));
    gsv::log::info("探针     = {}（{}）", utf8::to_utf8(probe_path.filename()), megabytes_text(probe_path));

    PtArchive probe = PtArchive::open(probe_path);
    const std::vector<Tensor> inputs = {
        probe.read_tensor("ssl"),      probe.read_tensor("y"),            probe.read_tensor("mel"),
        probe.read_tensor("ssl_lengths"), probe.read_tensor("y_lengths"), probe.read_tensor("text"),
        probe.read_tensor("text_lengths"), probe.read_tensor("mel_lengths"),
    };
    gsv::log::info("batch: ssl={} y={} mel={} text={}", shape_text(inputs[0]), shape_text(inputs[1]),
                   shape_text(inputs[2]), shape_text(inputs[5]));
    const std::int64_t seed = probe.read_int("seed");
    const std::int64_t final_seed = probe.read_int("final_seed");
    const std::int64_t steps = probe.read_int("sgd_steps");
    const double learning_rate = scalar_of(probe.read_tensor("sgd_lr"));
    const double reference_scripted_loss = scalar_of(probe.read_tensor("scripted_loss"));
    const double reference_eager_loss = scalar_of(probe.read_tensor("loss"));
    const double reference_scripted_grad_norm = scalar_of(probe.read_tensor("scripted_grad_norm_total"));
    const double reference_eager_grad_norm = scalar_of(probe.read_tensor("grad_norm_total"));
    const std::int64_t reference_param_count = probe.read_int("param_count");
    const std::int64_t reference_active_count = probe.read_int("active_count");
    gsv::log::info("参考: seed={} final_seed={} steps={} lr={:g}；脚本图 loss={:.8f} grad_norm={:.6f}；"
                   "eager loss={:.8f} grad_norm={:.6f}；参数 {} 个（有梯度 {} 个）",
                   seed, final_seed, steps, learning_rate, reference_scripted_loss,
                   reference_scripted_grad_norm, reference_eager_loss, reference_eager_grad_norm,
                   reference_param_count, reference_active_count);

    const std::vector<std::string> reference_names = decode_names(probe, "param_names_blob", "param_names_count");
    const std::vector<std::string> sample_names = decode_names(probe, "sample_names_blob", "sample_names_count");
    const Tensor frozen_flags = probe.read_tensor("frozen_flags").to(torch::kCPU).to(torch::kLong);

    CheckList checks;

    // ---------------------------------------------------------------- 1) 加载 + 打开梯度
    gsv::log::section("1) 加载 TorchScript 训练前向 + 参数/冻结标记核对");
    const core::Stopwatch load_timer;
    gsv::model::ScriptModule loaded = gsv::model::ScriptModule::load(module_path);
    torch::jit::Module& module = loaded.module();
    module.eval();
    std::vector<ParameterEntry> parameters = collect_parameters(module);
    gsv::log::info("加载耗时 {:.2f}s；参数 {} 个", load_timer.elapsed(), parameters.size());
    bool names_match = parameters.size() == reference_names.size() && frozen_flags.numel() == static_cast<std::int64_t>(parameters.size());
    if (names_match) {
        for (std::size_t index = 0; index < parameters.size(); ++index) {
            if (parameters[index].name != reference_names[index]) {
                names_match = false;
                gsv::log::warn("参数名单第 {} 项不一致: C++ '{}' vs Python '{}'", index, parameters[index].name,
                               reference_names[index]);
                break;
            }
        }
    }
    gsv::log::info("参数名单核对: {}（C++ {} / Python {}）", names_match ? "一致" : "不一致", parameters.size(),
                   reference_names.size());
    checks.add("参数名单与 Python 参考一致（681 个 key）", names_match);
    if (!names_match) {
        throw std::runtime_error("参数名单不一致，无法安全对拍冻结标记");
    }

    std::int64_t trainable_count = 0;
    std::int64_t frozen_count = 0;
    std::int64_t unused_count = 0;
    std::int64_t numel = 0;
    for (std::size_t index = 0; index < parameters.size(); ++index) {
        const std::int64_t flag = frozen_flags[static_cast<std::int64_t>(index)].item<std::int64_t>();
        parameters[index].tensor.set_requires_grad(flag == 1);
        if (flag == 1) {
            ++trainable_count;
        } else if (flag == 2) {
            ++unused_count;
        } else {
            ++frozen_count;
        }
        numel += parameters[index].tensor.numel();
    }
    gsv::log::info("冻结标记: 可训练 {} / 冻结 {} / 未用 {}；numel={}（参考 param_numel={}）", trainable_count,
                   frozen_count, unused_count, numel, probe.read_int("param_numel"));
    checks.add(std::format("冻结标记与参考一致（可训练 {} 个）", trainable_count),
               trainable_count == probe.read_int("trainable_count") && frozen_count == probe.read_int("frozen_count") &&
                   unused_count == probe.read_int("unused_count"));
    checks.add("参数 numel 与参考一致", numel == probe.read_int("param_numel"));

    // ---------------------------------------------------------------- 2) forward
    gsv::log::section("2) forward -> loss（与脚本图 / eager 参考对拍）");
    gsv::model::set_seed(seed);
    const core::Stopwatch forward_timer;
    Tensor loss = forward_loss(module, inputs);
    const double loss_value = scalar_of(loss);
    const double forward_seconds = forward_timer.elapsed();
    const bool loss_scripted_ok = relative_error(loss_value, reference_scripted_loss) <= kForwardLossRelativeTolerance;
    const bool loss_eager_ok = relative_error(loss_value, reference_eager_loss) <= kForwardLossRelativeTolerance;
    gsv::log::info("forward: loss={:.8f}（{:.2f}s）", loss_value, forward_seconds);
    gsv::log::info("对照   : 脚本图 {:.8f}（{}）/ eager {:.8f}（{}）", reference_scripted_loss,
                   relation_text(loss_value, reference_scripted_loss), reference_eager_loss,
                   relation_text(loss_value, reference_eager_loss));
    checks.add("forward loss vs 脚本图一致（rel<=1e-5）", loss_scripted_ok);
    checks.add("forward loss vs eager 原实现一致（rel<=1e-5）", loss_eager_ok);

    // ---------------------------------------------------------------- 3) backward
    gsv::log::section("3) backward -> 梯度覆盖 / 逐参数梯度");
    const core::Stopwatch backward_timer;
    loss.backward();
    const double backward_seconds = backward_timer.elapsed();
    const GradStats initial_grads = collect_grads(parameters);
    gsv::log::info("backward: {}/{} 个参数有梯度（非零 {}），总梯度范数 {:.6f}（{:.2f}s）",
                   initial_grads.parameters_with_grad, parameters.size(), initial_grads.nonzero,
                   initial_grads.total_norm, backward_seconds);
    gsv::log::info("对照    : 脚本图 {:.6f}（{}）/ eager {:.6f}（{}）", reference_scripted_grad_norm,
                   relation_text(initial_grads.total_norm, reference_scripted_grad_norm),
                   reference_eager_grad_norm, relation_text(initial_grads.total_norm, reference_eager_grad_norm));
    checks.add("总梯度范数 vs 脚本图一致（rel<=1e-3）",
               relative_error(initial_grads.total_norm, reference_scripted_grad_norm) <= kGradNormRelativeTolerance);

    // 有梯度的参数集合：参考里每个有梯度的参数都记了 scripted::grad::<name>；flag=1 但没记的
    // （ref_enc 18 个 / linear_mel 2 个）本来就没有梯度。
    std::unordered_set<std::string> expected_grad_names;
    for (const std::string& name : reference_names) {
        const std::string key = "scripted::grad::" + name;
        if (probe.has(key)) {
            expected_grad_names.insert(name);
        }
    }
    std::unordered_set<std::string> actual_grad_names;
    for (const auto& [name, _norm] : initial_grads.norms) {
        actual_grad_names.insert(name);
    }
    const bool grad_set_ok = actual_grad_names == expected_grad_names;
    gsv::log::info("梯度覆盖: 有梯度 {} 个（参考 {} 个），集合一致={}；可训练 {} 个中 {} 个无梯度（ref_enc 18 + linear_mel 2）",
                   actual_grad_names.size(), expected_grad_names.size(), grad_set_ok, trainable_count,
                   trainable_count - static_cast<std::int64_t>(actual_grad_names.size()));
    checks.add(std::format("梯度覆盖集合与参考一致（{}/{}；ref_enc 18 + linear_mel 2 预期无梯度）",
                           actual_grad_names.size(), reference_active_count),
               grad_set_ok && static_cast<std::int64_t>(actual_grad_names.size()) == reference_active_count);

    // 逐参数梯度范数（419 项）
    std::int64_t matched = 0;
    std::int64_t compared = 0;
    double worst = 0.0;
    std::string worst_name;
    for (const std::string& name : reference_names) {
        const auto iterator = initial_grads.norms.find(name);
        if (iterator == initial_grads.norms.end()) {
            continue;
        }
        const double expected = scalar_of(probe.read_tensor("scripted::grad::" + name));
        ++compared;
        const double relative = relative_error(iterator->second, expected);
        if (relative <= kPerParameterGradRelativeTolerance) {
            ++matched;
        }
        if (relative > worst) {
            worst = relative;
            worst_name = name;
        }
    }
    gsv::log::info("逐参数梯度: {}/{} 命中（rel<=1e-2），最差 {} rel={:.3e}", matched, compared, worst_name, worst);
    checks.add(std::format("逐参数梯度 {}/{} 命中（rel<=1e-2）", matched, compared), compared > 0 && matched == compared);

    // 抽样参数梯度范数（快速核对）
    std::int64_t sample_matched = 0;
    for (const std::string& name : sample_names) {
        const auto iterator = initial_grads.norms.find(name);
        if (iterator == initial_grads.norms.end()) {
            continue;
        }
        const double expected = scalar_of(probe.read_tensor("scripted::grad::" + name));
        if (relative_error(iterator->second, expected) <= kPerParameterGradRelativeTolerance) {
            ++sample_matched;
        }
    }
    gsv::log::info("抽样参数梯度: {}/{} 命中", sample_matched, sample_names.size());
    checks.add(std::format("抽样参数梯度 {}/{} 命中", sample_matched, sample_names.size()),
               sample_matched == static_cast<std::int64_t>(sample_names.size()));

    // ---------------------------------------------------------------- 4) 3 步 SGD
    gsv::log::section(std::format("4) {} 步 SGD（lr={:g}，只更新有梯度的参数）", steps, learning_rate));
    std::unordered_map<std::string, Tensor> previous;
    for (const ParameterEntry& entry : parameters) {
        if (actual_grad_names.count(entry.name) > 0) {
            previous.emplace(entry.name, entry.tensor.detach().clone());
        }
    }
    gsv::model::set_seed(seed);  // 与 Python 参考约定：SGD 阶段重新从 seed 开始
    std::vector<double> step_losses;
    std::vector<double> step_grad_norms;
    std::vector<double> step_update_norms;
    bool step_loss_ok = true;
    bool step_grad_ok = true;
    bool step_delta_ok = true;
    for (std::int64_t step = 1; step <= steps; ++step) {
        for (ParameterEntry& entry : parameters) {
            if (entry.tensor.grad().defined()) {
                entry.tensor.grad().zero_();
            }
        }
        Tensor step_loss = forward_loss(module, inputs);
        const double step_loss_value = scalar_of(step_loss);
        step_loss.backward();
        const GradStats step_grads = collect_grads(parameters);
        {
            const c10::NoGradGuard guard;
            for (ParameterEntry& entry : parameters) {
                const Tensor gradient = entry.tensor.grad();
                if (gradient.defined()) {
                    entry.tensor.add_(gradient, -learning_rate);
                }
            }
        }
        double update_square = 0.0;
        std::int64_t delta_matched = 0;
        for (const std::string& name : sample_names) {
            auto previous_iterator = previous.find(name);
            if (previous_iterator == previous.end()) {
                continue;
            }
            Tensor& parameter = [&parameters, &name]() -> Tensor& {
                for (ParameterEntry& entry : parameters) {
                    if (entry.name == name) {
                        return entry.tensor;
                    }
                }
                throw std::runtime_error("找不到抽样参数: " + name);
            }();
            const Tensor delta = parameter.detach() - previous_iterator->second;
            const double delta_norm = delta.norm().item<double>();
            const double expected = scalar_of(probe.read_tensor(std::format("step{}_delta_norm::{}", step, name)));
            const double tolerance = step == 1 ? kFirstStepDeltaRelativeTolerance : kLaterStepDeltaRelativeTolerance;
            if (relative_error(delta_norm, expected) <= tolerance) {
                ++delta_matched;
            } else {
                step_delta_ok = false;
            }
            update_square += delta_norm * delta_norm;
            previous_iterator->second.copy_(parameter.detach());
        }
        // 其余参数的更新量只用于报告
        for (ParameterEntry& entry : parameters) {
            const auto iterator = previous.find(entry.name);
            if (iterator != previous.end() && !probe.has(std::format("step{}_delta_norm::{}", step, entry.name))) {
                const Tensor delta = entry.tensor.detach() - iterator->second;
                update_square += delta.norm().item<double>() * delta.norm().item<double>();
                iterator->second.copy_(entry.tensor.detach());
            }
        }
        const double step_grad_norm = step_grads.total_norm;
        const double reference_loss = scalar_of(probe.read_tensor(std::format("step{}_loss", step)));
        const double reference_grad = scalar_of(probe.read_tensor(std::format("step{}_grad_norm", step)));
        const double loss_tolerance = step == 1 ? kFirstStepLossRelativeTolerance : kLaterStepLossRelativeTolerance;
        const double grad_tolerance = step == 1 ? kFirstStepGradNormRelativeTolerance : kLaterStepGradNormRelativeTolerance;
        const bool loss_step_ok = relative_error(step_loss_value, reference_loss) <= loss_tolerance;
        const bool grad_step_ok = relative_error(step_grad_norm, reference_grad) <= grad_tolerance;
        step_loss_ok = step_loss_ok && loss_step_ok;
        step_grad_ok = step_grad_ok && grad_step_ok;
        step_losses.push_back(step_loss_value);
        step_grad_norms.push_back(step_grad_norm);
        step_update_norms.push_back(std::sqrt(update_square));
        gsv::log::info("step {}: loss={:.8f}（参考 {:.8f}，{}） grad_norm={:.6f}（{}） update_norm={:.8f} 抽样 delta {}/{}",
                       step, step_loss_value, reference_loss, relation_text(step_loss_value, reference_loss),
                       step_grad_norm, relation_text(step_grad_norm, reference_grad), std::sqrt(update_square),
                       delta_matched, sample_names.size());
    }
    checks.add(std::format("{} 步 SGD loss（首步 1e-5，累计步 1e-4）", steps), step_loss_ok);
    checks.add(std::format("{} 步 SGD 梯度范数（首步 1e-3，累计步 1e-2）", steps), step_grad_ok);
    checks.add("每步抽样参数 delta 与参考一致（首步 1e-3，后续 1e-2）", step_delta_ok);

    // 结束后：用独立 final_seed 再前向一次（Python 侧同样处理）
    double final_loss_value = 0.0;
    {
        const c10::NoGradGuard guard;
        gsv::model::set_seed(final_seed);
        const Tensor final_loss = forward_loss(module, inputs);
        final_loss_value = scalar_of(final_loss);
    }
    const double reference_final_loss = scalar_of(probe.read_tensor("final_loss"));
    gsv::log::info("结束后（no_grad，final_seed）: loss={:.8f}（参考 {:.8f}，{}）", final_loss_value,
                   reference_final_loss, relation_text(final_loss_value, reference_final_loss));
    const bool final_loss_ok = relative_error(final_loss_value, reference_final_loss) <= kFinalLossRelativeTolerance;
    checks.add("结束后 loss 与参考一致（rel<=1e-4）", final_loss_ok);

    // ---------------------------------------------------------------- 5) 存 ckpt
    gsv::log::section("5) 保存 ckpt（s2_poc_step3.pt）");
    // 先释放梯度 / 中间 tensor，降低序列化峰值内存
    for (ParameterEntry& entry : parameters) {
        if (entry.tensor.grad().defined()) {
            entry.tensor.grad().zero_();
        }
    }
    loss = Tensor();
    previous.clear();
    const std::string config_text = read_text_file(config_path);
    c10::Dict<torch::jit::IValue, torch::jit::IValue> weights(c10::AnyType::get(), c10::AnyType::get());
    for (const ParameterEntry& entry : parameters) {
        weights.insert(torch::jit::IValue(entry.name), torch::jit::IValue(entry.tensor.detach().to(torch::kCPU)));
    }
    c10::Dict<torch::jit::IValue, torch::jit::IValue> root(c10::AnyType::get(), c10::AnyType::get());
    root.insert(torch::jit::IValue(std::string("weight")), torch::jit::IValue(weights));
    root.insert(torch::jit::IValue(std::string("config")), torch::jit::IValue(config_text));
    root.insert(torch::jit::IValue(std::string("info")), torch::jit::IValue(std::string("gsv_cpp M5-a poc")));
    const core::Stopwatch save_timer;
    const std::vector<char> bytes = torch::jit::pickle_save(torch::jit::IValue(root));
    write_binary_file(checkpoint_path, bytes);
    const double save_seconds = save_timer.elapsed();
    gsv::log::info("保存: {}（{:.2f} MB，{} 个 weight key）{:.2f}s", utf8::to_utf8(checkpoint_path),
                   static_cast<double>(bytes.size()) / (1024.0 * 1024.0), weights.size(), save_seconds);
    // 回读自检（只数条目 + 抽样张量，避免再复制一份 1.4 GB 的完整数据）
    bool round_trip_ok = false;
    std::int64_t reloaded_count = 0;
    {
        const torch::jit::IValue reloaded = torch::jit::pickle_load(bytes);
        if (reloaded.isGenericDict()) {
            const auto reloaded_root = reloaded.toGenericDict();
            const auto iterator = reloaded_root.find(torch::jit::IValue(std::string("weight")));
            if (iterator != reloaded_root.end() && iterator->value().isGenericDict()) {
                reloaded_count = static_cast<std::int64_t>(iterator->value().toGenericDict().size());
                round_trip_ok = reloaded_count == static_cast<std::int64_t>(parameters.size());
            }
        }
    }
    gsv::log::info("回读自检: pickle_load -> {} 个 weight 条目（期望 {}）-> {}", reloaded_count, parameters.size(),
                   round_trip_ok ? "OK" : "FAIL");
    checks.add("ckpt 保存 + pickle 回读条目数正确", round_trip_ok);

    // ---------------------------------------------------------------- 6) 结果 json
    std::string json = "{\n";
    json += std::format("  \"name\": \"gsv_cpp M5-a s2 poc\",\n");
    json += std::format("  \"torch\": \"{}\",\n", gsv::model::version_string());
    json += std::format("  \"ckpt\": \"{}\",\n", utf8::to_utf8(checkpoint_path.filename()));
    json += std::format("  \"param_count\": {},\n", parameters.size());
    json += std::format("  \"active_count\": {},\n", actual_grad_names.size());
    json += std::format("  \"seed\": {},\n", seed);
    json += std::format("  \"final_seed\": {},\n", final_seed);
    json += std::format("  \"sgd_steps\": {},\n", steps);
    json += std::format("  \"sgd_lr\": {:.17g},\n", learning_rate);
    json += std::format("  \"initial_loss\": {:.17g},\n", loss_value);
    json += std::format("  \"initial_grad_norm\": {:.17g},\n", initial_grads.total_norm);
    for (std::size_t index = 0; index < step_losses.size(); ++index) {
        json += std::format("  \"step{}_loss\": {:.17g},\n", index + 1, step_losses[index]);
        json += std::format("  \"step{}_grad_norm\": {:.17g},\n", index + 1, step_grad_norms[index]);
        json += std::format("  \"step{}_update_norm\": {:.17g},\n", index + 1, step_update_norms[index]);
    }
    json += std::format("  \"step{}_final_loss\": {:.17g},\n", steps, final_loss_value);
    json += std::format("  \"ckpt_bytes\": {},\n", bytes.size());
    json += std::format("  \"all_checks_ok\": {}\n", false);
    json += "}\n";
    write_text_file(result_path, json);
    gsv::log::info("结果 json: {}", utf8::to_utf8(result_path));

    // ---------------------------------------------------------------- 汇总
    gsv::log::section("汇总");
    bool all_ok = true;
    for (const auto& item : checks.items) {
        all_ok = all_ok && item.passed;
        if (item.passed) {
            gsv::log::ok("{}", item.name);
        } else {
            gsv::log::fail("{}", item.name);
        }
    }
    // 回填 all_checks_ok
    {
        std::string fixed = json;
        const std::string placeholder = "  \"all_checks_ok\": false\n";
        const std::string replaced = std::format("  \"all_checks_ok\": {}\n", all_ok ? "true" : "false");
        const std::size_t position = fixed.find(placeholder);
        if (position != std::string::npos) {
            fixed.replace(position, placeholder.size(), replaced);
        }
        write_text_file(result_path, fixed);
    }
    gsv::log::info("总耗时 {:.2f}s；ckpt = {}", total_timer.elapsed(), utf8::to_utf8(checkpoint_path));
    if (all_ok) {
        gsv::log::plain("=== train-poc-s2 通过：S2 训练前向可微图 + C++ forward/backward/3 步 SGD/存 ckpt 全部 OK ===");
        return 0;
    }
    gsv::log::plain("=== train-poc-s2 失败：见上方 [FAIL] 项 ===");
    return 1;
}

}  // namespace gsv::train
