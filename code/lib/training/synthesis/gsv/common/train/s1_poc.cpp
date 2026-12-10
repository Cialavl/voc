// ============================================================================
// gsv_cpp —— src/train/s1_poc.cpp
//
// M4-a POC：验证「S1（GPT/AR）训练前向 = 可微 TorchScript 图」这条 C++ 训练路线。
//
// 与 tools/py/export_s1_train.py 的三个产物配合（<models>/ = out/models/train）：
//   s1_train_fwd.pt  TorchScript 模块：forward(5 个张量) -> (loss, acc)，参数名与
//                    s1v3.ckpt["weight"] 的 key 完全一致（295 个 tensor）
//   train_probe.pt   随机 batch + eager / 脚本图参考值（loss / 逐参数梯度范数 / 3 步 SGD）
//   config.json      导出超参（本命令把它原文塞进存回 ckpt 的 "config" 字段）
//
// 步骤：
//   1) jit::load -> 遍历 named_parameters() 打开 requires_grad（统计覆盖率）
//   2) 从 train_probe.pt 取 batch -> forward -> 与 probe 的 loss 对照
//   3) loss.backward() -> 总梯度范数 + 逐参数梯度范数（与 probe 的脚本图 / eager 参考对照）
//   4) 3 步 SGD（lr 由 probe 给出）-> 打印 loss 曲线并逐项对照
//   5) 把 step3 之后的参数写成 ckpt：{"weight": {name: tensor}, "config": config.json 原文,
//      "info": "gsv_cpp M4-a poc"}，用 torch::jit::pickle_save 落盘（Python torch.load 直接可读）
//   6) 回读刚写完的字节，自检 weight 条目数与抽样张量数值
//
// probe 键（tools/py/export_s1_train.py::main）：
//   phoneme_ids / phoneme_ids_len / semantic_ids / semantic_ids_len / bert_feature
//   loss / acc / grad_norm_total                            <- eager（仓库 forward_old）
//   scripted_loss / scripted_acc / scripted_grad_norm_total  <- 脚本图（与 C++ 同一张图）
//   sgd_lr / step1_loss / step1_grad_norm / ... / final_loss / final_acc
//   grad::<param> / scripted::grad::<param>                  <- 逐参数梯度 L2 范数
// ============================================================================
#include "lib/training/synthesis/gsv/common/train/s1_poc.hpp"

#include "core/log.hpp"
#include "core/time.hpp"
#include "core/utf8.hpp"
#include "model/pt_archive.hpp"
#include "model/script_module.hpp"
#include "model/torch_env.hpp"

#include <ATen/core/ivalue.h>
#include <torch/csrc/jit/serialization/pickle.h>
#include <torch/optim/sgd.h>
#include <torch/script.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gsv::train {
namespace {

namespace fs = std::filesystem;
using gsv::model::PtArchive;
using torch::Tensor;
using torch::jit::IValue;

// ---- 校验阈值 --------------------------------------------------------------
// Python 侧是 torch 2.7.1，C++ 侧是 LibTorch 2.15.0：同一张 TorchScript 图，算子实现
// （SDPA / layernorm / cross_entropy 等）版本不同，允许小的浮点差异；数值都会打印。
constexpr double kLossRelativeTolerance = 1e-5;          // forward loss（同一份权重）
constexpr double kGradRelativeTolerance = 1e-3;          // 总梯度范数
constexpr double kFirstStepLossRelativeTolerance = 1e-5; // 第 1 步 loss（权重与 probe 完全相同）
constexpr double kAccumulatedLossRelativeTolerance = 1e-3;  // 优化 step 之后的 loss：
                                                            // 每次 backward 的跨版本差异会累加到权重里
                                                            // （实测 step3 后 ~2.7e-5，阈值留给不同 CPU/线程配置）
constexpr double kPerParamGradRelativeTolerance = 1e-2;  // 逐参数梯度范数（二阶量）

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

bool relative_close(double actual, double expected, double tolerance) {
    return relative_error(actual, expected) <= tolerance;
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
    std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    return text;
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

// ---------------------------------------------------------------- 参数 / 前向
struct ParameterEntry {
    std::string name;
    Tensor tensor;
};

// 注意：TorchScript 模块的参数是 module 属性槽里的 Tensor，取出来是同一个 TensorImpl；
// 就地 set_requires_grad / 优化器就地更新都会作用回模块本身。
std::vector<ParameterEntry> collect_parameters(torch::jit::Module& module) {
    std::vector<ParameterEntry> entries;
    for (const auto& item : module.named_parameters()) {
        entries.push_back(ParameterEntry{item.name, item.value});
    }
    return entries;
}

std::vector<Tensor> tensors_of(const std::vector<ParameterEntry>& entries) {
    std::vector<Tensor> tensors;
    tensors.reserve(entries.size());
    for (const ParameterEntry& entry : entries) {
        tensors.push_back(entry.tensor);
    }
    return tensors;
}

std::vector<IValue> to_inputs(const std::vector<Tensor>& tensors) {
    std::vector<IValue> inputs;
    inputs.reserve(tensors.size());
    for (const Tensor& tensor : tensors) {
        inputs.emplace_back(tensor);
    }
    return inputs;
}

struct ForwardResult {
    Tensor loss;
    Tensor acc;
    double loss_value = 0.0;
    double acc_value = 0.0;
    double seconds = 0.0;
};

ForwardResult forward_once(torch::jit::Module& module, const std::vector<Tensor>& tensors) {
    const core::Stopwatch timer;
    const IValue output = module.forward(to_inputs(tensors));
    ForwardResult result;
    if (!output.isTuple()) {
        throw std::runtime_error("模块 forward 返回的不是 tuple（期望 (loss, acc)）");
    }
    const std::vector<IValue>& elements = output.toTuple()->elements();
    if (elements.size() != 2 || !elements[0].isTensor() || !elements[1].isTensor()) {
        throw std::runtime_error("模块 forward 输出的 tuple 不是 (Tensor, Tensor)");
    }
    result.loss = elements[0].toTensor();
    result.acc = elements[1].toTensor();
    result.loss_value = scalar_of(result.loss);
    result.acc_value = scalar_of(result.acc);
    result.seconds = timer.elapsed();
    return result;
}

struct GradStats {
    std::int64_t parameters_with_grad = 0;
    std::int64_t nonzero = 0;
    double total_norm = 0.0;
    std::vector<double> norms;  // 与 collect_parameters() 的顺序对齐
};

GradStats collect_grads(const std::vector<ParameterEntry>& entries) {
    GradStats stats;
    stats.norms.assign(entries.size(), 0.0);
    double sum_square = 0.0;
    for (std::size_t index = 0; index < entries.size(); ++index) {
        const Tensor gradient = entries[index].tensor.grad();
        if (!gradient.defined()) {
            continue;
        }
        const double norm = gradient.norm().item<double>();
        stats.norms[index] = norm;
        ++stats.parameters_with_grad;
        sum_square += norm * norm;
        if (norm > 0.0) {
            ++stats.nonzero;
        }
    }
    stats.total_norm = std::sqrt(sum_square);
    return stats;
}

std::int64_t index_of(const std::vector<ParameterEntry>& entries, const std::string& name) {
    for (std::size_t index = 0; index < entries.size(); ++index) {
        if (entries[index].name == name) {
            return static_cast<std::int64_t>(index);
        }
    }
    return -1;
}

}  // namespace

// ============================================================================
// 入口
// ============================================================================
int run_s1_poc(const S1PocOptions& options) {
    gsv::model::initialize();
    gsv::log::section("train-poc  (M4-a: S1 训练前向 TorchScript + C++ autograd)");

    const core::Stopwatch total_timer;
    const fs::path models_dir = options.models_dir;
    const fs::path module_path = models_dir / "s1_train_fwd.pt";
    const fs::path probe_path = models_dir / "train_probe.pt";
    const fs::path config_path = models_dir / "config.json";
    const fs::path checkpoint_path = models_dir / "s1_poc_step3.pt";

    for (const fs::path* required : {&module_path, &probe_path, &config_path}) {
        std::error_code error;
        if (!fs::is_regular_file(*required, error)) {
            throw std::runtime_error("缺少文件: " + utf8::to_utf8(*required) +
                                     "（先跑 tools/py/export_s1_train.py 生成）");
        }
    }

    gsv::log::info("模型目录 = {}", utf8::to_utf8(models_dir));
    gsv::log::info("torch    = {}", gsv::model::backend_summary());
    gsv::log::info("模块     = {}（{}）", utf8::to_utf8(module_path.filename()), megabytes_text(module_path));
    gsv::log::info("探针     = {}（{}）", utf8::to_utf8(probe_path.filename()), megabytes_text(probe_path));

    // ---------------------------------------------------------------- 1) probe
    PtArchive probe = PtArchive::open(probe_path);
    const std::vector<Tensor> inputs = {
        probe.read_tensor("phoneme_ids"),   probe.read_tensor("phoneme_ids_len"),
        probe.read_tensor("semantic_ids"),  probe.read_tensor("semantic_ids_len"),
        probe.read_tensor("bert_feature"),
    };
    gsv::log::blank();
    gsv::log::info("batch: phoneme_ids={} phoneme_ids_len={} semantic_ids={} semantic_ids_len={} bert={}",
                   shape_text(inputs[0]), shape_text(inputs[1]), shape_text(inputs[2]), shape_text(inputs[3]),
                   shape_text(inputs[4]));

    const auto read_scalar = [&probe](std::string_view key) {
        return scalar_of(probe.read_tensor(key));
    };
    const double probe_eager_loss = read_scalar("loss");
    const double probe_eager_acc = read_scalar("acc");
    const double probe_eager_total = read_scalar("grad_norm_total");
    const double probe_scripted_loss = probe.has("scripted_loss") ? read_scalar("scripted_loss") : probe_eager_loss;
    const double probe_scripted_acc = probe.has("scripted_acc") ? read_scalar("scripted_acc") : probe_eager_acc;
    const double probe_scripted_total =
        probe.has("scripted_grad_norm_total") ? read_scalar("scripted_grad_norm_total") : probe_eager_total;
    const double probe_final_loss = probe.has("final_loss") ? read_scalar("final_loss") : 0.0;
    const double probe_final_acc = probe.has("final_acc") ? read_scalar("final_acc") : 0.0;
    const double sgd_lr = probe.has("sgd_lr") ? read_scalar("sgd_lr") : 1e-3;
    const std::int64_t probe_param_count = probe.has("param_count") ? probe.read_int("param_count") : 0;
    const std::int64_t probe_param_numel = probe.has("param_numel") ? probe.read_int("param_numel") : 0;

    std::vector<double> probe_step_losses;
    std::vector<double> probe_step_grad_norms;
    for (std::int64_t step = 1; step <= 32; ++step) {
        const std::string loss_key = std::format("step{}_loss", step);
        if (!probe.has(loss_key)) {
            break;
        }
        probe_step_losses.push_back(read_scalar(loss_key));
        probe_step_grad_norms.push_back(read_scalar(std::format("step{}_grad_norm", step)));
    }
    gsv::log::info("probe 参考: eager loss={:.8f} acc={:.6f} grad_norm={:.6f}；脚本图 loss={:.8f} acc={:.6f} "
                   "grad_norm={:.6f}；{} 步 SGD lr={:g}；final loss={:.8f} acc={:.6f}",
                   probe_eager_loss, probe_eager_acc, probe_eager_total, probe_scripted_loss, probe_scripted_acc,
                   probe_scripted_total, probe_step_losses.size(), sgd_lr, probe_final_loss, probe_final_acc);

    // ---------------------------------------------------------------- 2) 加载模块
    gsv::log::section("1) 加载 TorchScript 训练前向 + 打开 requires_grad");
    const core::Stopwatch load_timer;
    gsv::model::ScriptModule loaded = gsv::model::ScriptModule::load(module_path);
    torch::jit::Module& module = loaded.module();
    module.eval();
    std::vector<ParameterEntry> parameters = collect_parameters(module);
    const double load_seconds = load_timer.elapsed();

    std::int64_t originally_enabled = 0;
    std::int64_t enabled = 0;
    std::int64_t numel = 0;
    for (ParameterEntry& entry : parameters) {
        if (entry.tensor.requires_grad()) {
            ++originally_enabled;
        }
        entry.tensor.set_requires_grad(true);
        if (entry.tensor.requires_grad()) {
            ++enabled;
        }
        numel += entry.tensor.numel();
    }
    const std::int64_t parameter_count = static_cast<std::int64_t>(parameters.size());
    gsv::log::info("加载耗时 {:.2f}s，模块内参数 {} 个 tensor / {} numel（probe 记录 {} 个 / {} numel）", load_seconds,
                   parameter_count, numel, probe_param_count, probe_param_numel);
    gsv::log::info("requires_grad: 加载时已开启 {} 个；本次设置成功 {}/{}（覆盖率 {:.1f}%）", originally_enabled,
                   enabled, parameter_count,
                   parameter_count > 0 ? 100.0 * static_cast<double>(enabled) / static_cast<double>(parameter_count)
                                       : 0.0);
    const bool coverage_ok = parameter_count > 0 && enabled == parameter_count;
    const bool parameter_count_ok = probe_param_count == 0 || probe_param_count == parameter_count;

    // ---------------------------------------------------------------- 3) forward
    gsv::log::section("2) forward -> loss/acc（与 probe 对照）");
    ForwardResult forward = forward_once(module, inputs);
    gsv::log::info("forward: loss={:.8f}  acc={:.6f}  ({:.2f}s)", forward.loss_value, forward.acc_value,
                   forward.seconds);
    gsv::log::info("对照   : probe 脚本图 loss={:.8f}（{}）/ probe eager loss={:.8f}（{}）", probe_scripted_loss,
                   relation_text(forward.loss_value, probe_scripted_loss), probe_eager_loss,
                   relation_text(forward.loss_value, probe_eager_loss));
    const bool loss_ok = relative_close(forward.loss_value, probe_scripted_loss, kLossRelativeTolerance);
    const bool eager_loss_ok = relative_close(forward.loss_value, probe_eager_loss, kLossRelativeTolerance);
    gsv::log::info("判定   : loss vs 脚本图 {}；loss vs eager {}", loss_ok ? "OK" : "FAIL",
                   eager_loss_ok ? "OK" : "FAIL");

    // ---------------------------------------------------------------- 4) backward
    gsv::log::section("3) backward -> 梯度范数（总 / 逐参数 / 前 3 层抽样）");
    const core::Stopwatch backward_timer;
    forward.loss.backward();
    const double backward_seconds = backward_timer.elapsed();
    const GradStats grads = collect_grads(parameters);
    gsv::log::info("backward: {}/{} 个参数有梯度（非零 {} 个），总梯度范数 {:.6f}（{:.2f}s）", grads.parameters_with_grad,
                   parameter_count, grads.nonzero, grads.total_norm, backward_seconds);
    gsv::log::info("对照    : probe 脚本图 {:.6f}（{}）/ probe eager {:.6f}（{}）", probe_scripted_total,
                   relation_text(grads.total_norm, probe_scripted_total), probe_eager_total,
                   relation_text(grads.total_norm, probe_eager_total));
    const bool grad_ok = relative_close(grads.total_norm, probe_scripted_total, kGradRelativeTolerance) &&
                         grads.parameters_with_grad == parameter_count && grads.nonzero == parameter_count;

    // 逐参数梯度范数对照：probe 里每个参数都有 scripted::grad::<name> / grad::<name>
    struct Mismatch {
        double relative = 0.0;
        std::string name;
    };
    std::vector<Mismatch> worst_scripted;
    std::vector<Mismatch> worst_eager;
    std::size_t compared_scripted = 0;
    std::size_t matched_scripted = 0;
    std::size_t compared_eager = 0;
    std::size_t matched_eager = 0;
    for (std::size_t index = 0; index < parameters.size(); ++index) {
        const std::string& name = parameters[index].name;
        const double actual = grads.norms[index];
        if (const std::optional<Tensor> expected = probe.try_read_tensor("scripted::grad::" + name);
            expected.has_value()) {
            ++compared_scripted;
            const double expected_value = scalar_of(*expected);
            const double relative = relative_error(actual, expected_value);
            if (relative <= kPerParamGradRelativeTolerance) {
                ++matched_scripted;
            }
            worst_scripted.push_back(Mismatch{relative, name});
        }
        if (const std::optional<Tensor> expected = probe.try_read_tensor("grad::" + name); expected.has_value()) {
            ++compared_eager;
            const double expected_value = scalar_of(*expected);
            const double relative = relative_error(actual, expected_value);
            if (relative <= kPerParamGradRelativeTolerance) {
                ++matched_eager;
            }
            worst_eager.push_back(Mismatch{relative, name});
        }
    }
    const auto worst_three = [](std::vector<Mismatch>& mismatches) {
        std::sort(mismatches.begin(), mismatches.end(),
                  [](const Mismatch& left, const Mismatch& right) { return left.relative > right.relative; });
        std::string text;
        for (std::size_t index = 0; index < std::min<std::size_t>(3, mismatches.size()); ++index) {
            if (!text.empty()) {
                text += "；";
            }
            text += std::format("{} rel={:.3e}", mismatches[index].name, mismatches[index].relative);
        }
        return text.empty() ? std::string("无") : text;
    };
    gsv::log::info("逐参数梯度范数: vs 脚本图 {}/{} 命中（rel<={:g}），最差 3 个: {}", matched_scripted,
                   compared_scripted, kPerParamGradRelativeTolerance, worst_three(worst_scripted));
    gsv::log::info("                vs eager   {}/{} 命中（rel<={:g}），最差 3 个: {}", matched_eager, compared_eager,
                   kPerParamGradRelativeTolerance, worst_three(worst_eager));
    const bool per_parameter_ok =
        compared_scripted == parameters.size() && matched_scripted == compared_scripted;

    // 前 3 层抽样梯度范数（用 torch::norm = Tensor::norm()，见 collect_grads）
    gsv::log::info("前 3 层抽样梯度范数:");
    const std::vector<std::string> sample_names = {
        "model.bert_proj.weight",
        "model.ar_text_embedding.word_embeddings.weight",
        "model.ar_audio_embedding.word_embeddings.weight",
        "model.h.layers.0.self_attn.in_proj_weight",
        "model.h.layers.0.linear1.weight",
        "model.h.layers.1.self_attn.in_proj_weight",
        "model.h.layers.1.linear1.weight",
        "model.h.layers.2.self_attn.in_proj_weight",
        "model.h.layers.2.linear1.weight",
        "model.ar_predict_layer.weight",
    };
    for (const std::string& name : sample_names) {
        const std::int64_t index = index_of(parameters, name);
        if (index < 0) {
            gsv::log::info("  {:<52} <probe 中不存在该参数>", name);
            continue;
        }
        const double actual = grads.norms[static_cast<std::size_t>(index)];
        std::string expected_text = "eager/scripted 参考缺失";
        if (const std::optional<Tensor> expected = probe.try_read_tensor("scripted::grad::" + name);
            expected.has_value()) {
            expected_text = std::format("scripted {:.6f} / eager ", scalar_of(*expected));
            if (const std::optional<Tensor> eager_expected = probe.try_read_tensor("grad::" + name);
                eager_expected.has_value()) {
                expected_text += std::format("{:.6f}", scalar_of(*eager_expected));
            } else {
                expected_text += "缺失";
            }
        }
        gsv::log::info("  {:<52} {:>14.6f}   ({})", name, actual, expected_text);
    }

    // ---------------------------------------------------------------- 5) 3 步优化
    gsv::log::section("4) 3 步 SGD（lr 来自 probe）");
    std::vector<Tensor> trainable = tensors_of(parameters);
    torch::optim::SGD optimizer(trainable, torch::optim::SGDOptions(sgd_lr));
    std::vector<double> step_losses;
    std::vector<double> step_grad_norms;
    bool steps_ok = true;
    const std::size_t step_count = probe_step_losses.empty() ? 3 : probe_step_losses.size();
    for (std::size_t step = 1; step <= step_count; ++step) {
        optimizer.zero_grad();  // C++ 默认 set_to_none=true，与 Python zero_grad(set_to_none=True) 一致
        ForwardResult step_forward = forward_once(module, inputs);
        step_forward.loss.backward();
        const GradStats step_grads = collect_grads(parameters);
        optimizer.step();
        step_losses.push_back(step_forward.loss_value);
        step_grad_norms.push_back(step_grads.total_norm);
        // 第 1 步：权重与 probe 完全一致 -> 严口径；第 2 步起：权重已被跨版本 backward 差异
        // 轻微改动，用累计口径（阈值见文件头常量说明）
        const double loss_tolerance = step == 1 ? kFirstStepLossRelativeTolerance : kAccumulatedLossRelativeTolerance;
        const bool loss_matches =
            step > probe_step_losses.size() ||
            relative_close(step_forward.loss_value, probe_step_losses[step - 1], loss_tolerance);
        const bool grad_matches =
            step > probe_step_grad_norms.size() ||
            relative_close(step_grads.total_norm, probe_step_grad_norms[step - 1], kGradRelativeTolerance);
        steps_ok = steps_ok && loss_matches && grad_matches;
        std::string probe_text = "probe 参数缺失";
        if (step <= probe_step_losses.size()) {
            probe_text = std::format("probe loss={:.8f}（{}） grad_norm={:.6f}（{}）", probe_step_losses[step - 1],
                                     relation_text(step_forward.loss_value, probe_step_losses[step - 1]),
                                     probe_step_grad_norms[step - 1],
                                     relation_text(step_grads.total_norm, probe_step_grad_norms[step - 1]));
        }
        gsv::log::info("step {}: loss={:.8f}  grad_norm={:.6f}  | {}", step, step_forward.loss_value,
                       step_grads.total_norm, probe_text);
    }
    bool decreasing = step_losses.size() >= 2;
    for (std::size_t index = 1; index < step_losses.size(); ++index) {
        decreasing = decreasing && step_losses[index] < step_losses[index - 1];
    }
    gsv::log::info("loss 曲线: {}", [&step_losses]() {
        std::string text;
        for (std::size_t index = 0; index < step_losses.size(); ++index) {
            text += std::format("{}step{}={:.4f}", index == 0 ? "" : " -> ", index + 1, step_losses[index]);
        }
        return text;
    }());

    // step3 之后的参数再前向一次（no_grad）：Python 回读 ckpt 时应能复现这个 loss。
    // 注意：这里只能用 NoGradGuard，不能用 c10::InferenceMode（script_module.cpp 的推理
    // 路径用的那个）：TorchScript 解释器 + InferenceMode 会报
    // "Inference tensors cannot be saved for backward"（torch 2.7 / LibTorch 2.15 均复现）。
    ForwardResult final_forward;
    {
        const c10::NoGradGuard guard;
        final_forward = forward_once(module, inputs);
    }
    gsv::log::info("step{} 后（no_grad）: loss={:.8f} acc={:.6f}（probe final loss={:.8f}，{}）", step_count,
                   final_forward.loss_value, final_forward.acc_value, probe_final_loss,
                   relation_text(final_forward.loss_value, probe_final_loss));
    const bool final_ok =
        relative_close(final_forward.loss_value, probe_final_loss, kAccumulatedLossRelativeTolerance);

    // ---------------------------------------------------------------- 6) 存 ckpt
    gsv::log::section("5) 保存 ckpt（s1_poc_step3.pt）");
    optimizer.zero_grad();  // 释放梯度张量（~310 MB），降低序列化峰值内存
    forward.loss = Tensor();
    forward.acc = Tensor();
    final_forward.loss = Tensor();
    final_forward.acc = Tensor();

    const std::string config_text = read_text_file(config_path);
    c10::Dict<IValue, IValue> weights(c10::AnyType::get(), c10::AnyType::get());
    for (const ParameterEntry& entry : parameters) {
        weights.insert(IValue(entry.name), IValue(entry.tensor.detach().to(torch::kCPU)));
    }
    c10::Dict<IValue, IValue> root(c10::AnyType::get(), c10::AnyType::get());
    root.insert(IValue(std::string("weight")), IValue(weights));
    root.insert(IValue(std::string("config")), IValue(config_text));
    root.insert(IValue(std::string("info")), IValue(std::string("gsv_cpp M4-a poc")));

    const core::Stopwatch save_timer;
    const std::vector<char> bytes = torch::jit::pickle_save(IValue(root));
    write_binary_file(checkpoint_path, bytes);
    const double save_seconds = save_timer.elapsed();
    gsv::log::info("保存: {}（{:.2f} MB，{} 个 weight key）{:.2f}s", utf8::to_utf8(checkpoint_path),
                   static_cast<double>(bytes.size()) / (1024.0 * 1024.0), weights.size(), save_seconds);

    // 回读自检：pickle_save 的字节必须能被 pickle_load 还原成同样的 dict / 张量
    bool round_trip_ok = false;
    std::int64_t reloaded_count = 0;
    double sample_delta = 0.0;
    {
        const IValue reloaded = torch::jit::pickle_load(bytes);
        if (reloaded.isGenericDict()) {
            const c10::Dict<IValue, IValue> reloaded_root = reloaded.toGenericDict();
            const auto weight_iterator = reloaded_root.find(IValue(std::string("weight")));
            if (weight_iterator != reloaded_root.end() && weight_iterator->value().isGenericDict()) {
                const c10::Dict<IValue, IValue> reloaded_weights = weight_iterator->value().toGenericDict();
                reloaded_count = static_cast<std::int64_t>(reloaded_weights.size());
                round_trip_ok = reloaded_count == parameter_count;
                const std::vector<std::string> sample_keys = {
                    "model.bert_proj.weight",
                    "model.h.layers.0.linear1.weight",
                    "model.h.layers.23.norm2.bias",
                    "model.ar_predict_layer.weight",
                };
                for (const std::string& name : sample_keys) {
                    const std::int64_t index = index_of(parameters, name);
                    const auto iterator = reloaded_weights.find(IValue(name));
                    if (index < 0 || iterator == reloaded_weights.end()) {
                        round_trip_ok = false;
                        continue;
                    }
                    const Tensor reloaded_tensor = iterator->value().toTensor().to(torch::kCPU);
                    const Tensor difference =
                        (reloaded_tensor.to(parameters[static_cast<std::size_t>(index)].tensor.dtype()) -
                         parameters[static_cast<std::size_t>(index)].tensor)
                            .abs();
                    sample_delta = std::max(sample_delta, difference.max().item<double>());
                }
            }
        }
    }
    gsv::log::info("回读自检: pickle_load -> {} 个 weight 条目（期望 {}），抽样 4 个张量最大绝对差 {:.3e} -> {}",
                   reloaded_count, parameter_count, sample_delta, round_trip_ok ? "OK" : "FAIL");

    // ---------------------------------------------------------------- 7) 汇总
    gsv::log::section("汇总");
    const std::vector<std::pair<std::string, bool>> checks = {
        {"参数个数与 probe 一致", parameter_count_ok},
        {std::format("requires_grad 覆盖 {}/{}", enabled, parameter_count), coverage_ok},
        {"forward loss 与 probe 脚本图一致", loss_ok},
        {"forward loss 与 probe eager 一致", eager_loss_ok},
        {std::format("backward 梯度覆盖 {}/{} 且非零", grads.nonzero, parameter_count), grad_ok},
        {std::format("逐参数梯度范数 {}/{} 在 {:g} 内", matched_scripted, compared_scripted,
                     kPerParamGradRelativeTolerance),
         per_parameter_ok},
        {std::format("{} 步 SGD loss 与 probe 参考一致（首步 1e-5，累计步 {:g}）", step_count,
                     kAccumulatedLossRelativeTolerance),
         steps_ok},
        {"loss 单调下降", decreasing},
        {std::format("step 后 loss 与 probe final 一致（{:g}）", kAccumulatedLossRelativeTolerance), final_ok},
        {"ckpt 保存 + pickle 回读自检", round_trip_ok},
    };
    bool all_ok = true;
    for (const auto& [name, passed] : checks) {
        all_ok = all_ok && passed;
        if (passed) {
            gsv::log::ok("{}", name);
        } else {
            gsv::log::fail("{}", name);
        }
    }
    gsv::log::info("总耗时 {:.2f}s；ckpt = {}", total_timer.elapsed(), utf8::to_utf8(checkpoint_path));
    if (all_ok) {
        gsv::log::plain("=== train-poc 通过：C++ autograd 训练链路成立（forward/backward/SGD/存 ckpt 全部 OK）===");
        return 0;
    }
    gsv::log::plain("=== train-poc 失败：见上方 [FAIL] 项 ===");
    return 1;
}

}  // namespace gsv::train