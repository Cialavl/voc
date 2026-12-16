module;
// ============================================================================
// gsv_cpp —— src/train/s1_finetune.cpp
//
// S1（GPT/AR）训练循环。与官方 GPT-SoVITS 训练口径的对应关系逐项写在实现注释里，
// 关键参考：
//   GPT-SoVITS/GPT_SoVITS/AR/models/t2s_lightning_module.py:42-57  （梯度累积/手动优化）
//                                        :120-146                  （ScaledAdam + 调度配置）
//   GPT-SoVITS/GPT_SoVITS/AR/modules/optim.py                     （ScaledAdam）
//   GPT-SoVITS/GPT_SoVITS/AR/modules/lr_schedulers.py:44-62       （warmup+cosine 与 0.002 锁定 quirk）
//   GPT-SoVITS/GPT_SoVITS/s1_train.py:29-82, s2 无关            （半精度推理 ckpt 的格式）
//   GPT-SoVITS/GPT_SoVITS/process_ckpt.py:32-62                   （{"weight","config","info"} 约定）
//
// 本轮改动（相对旧版 C++ 训练循环）：
//   * 优化器 AdamW -> ScaledAdam（lr 0.01 / betas .9,.95 / clipping 2.0 / period 1000）；
//   * 学习率：默认复刻官方仓库 lr_schedulers.py:58 的 quirk（step 后恒为 0.002），
//     并提供公式 warmup+cosine 档；
//   * 梯度累积：官方 batch_idx > 0 && batch_idx % 4 == 0 时 step（首窗口 5 个 batch，之后每 4 个）；
//   * train()/eval() 切换 + 数值验证 + 日志；
//   * 全量续训 ckpt（model + optimizer + epoch/调度/RNG）与半精度推理 ckpt（{weight,config,info}）。
// ============================================================================

#include <torch/script.h>

#include <ATen/core/ivalue.h>
#include <torch/csrc/jit/serialization/pickle.h>
#include <torch/csrc/jit/passes/dead_code_elimination.h>
#include <torch/csrc/jit/passes/inliner.h>
#include <torch/csrc/jit/runtime/graph_executor.h>
#include <torch/optim.h>
#include <torch/torch.h>

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>

#include <c10/core/DeviceGuard.h>
#include <ATen/Context.h>

#include <ATen/autocast_mode.h>
#include <ATen/ops/_amp_foreach_non_finite_check_and_unscale.h>

#include "optimizer.h"
#include "../runtime/runtime.h"
#include "../export/weights.h"
#include "backend/inference/backends/torch/training/parallel.h"

module gsv.training.gpt;
import std;
import voc.compute.training;
import gsv.core;
import gsv.model.api;
import gsv.training.api;
import voc.compute.gsv.manifest;
import gsv.training.prefetch;
import rvc.training.tensorboard_events;
import gsv.paths;
import gsv.time;
import gsv.utf8.paths;
import gsv.torch_environment;

extern "C++" {
namespace gsv::train {
namespace {

namespace fs = std::filesystem;
using c10::IValue;
using IDict = c10::Dict<c10::IValue, c10::IValue>;
using IList = c10::List<c10::IValue>;
using Tensor = torch::Tensor;

constexpr std::int64_t kSemanticPad = 1024;  // s1v3 config data.pad_val = EOS = 1024
constexpr std::int64_t kBertDim = 1024;

// ============================================================================
// 一、IValue / pickle 小工具
//
// 训练产物必须能被 Python torch.load 直接读（半精度推理 ckpt 要能被官方 TTS 加载，
// 全量 ckpt 便于人工核查），因此统一用 torch::jit::pickle_save 写「纯 pickle」——
// 它和 Python torch.save 的格式一致（见 libtorch pickle.h 注释）。
// ============================================================================
IDict make_dict() {
    return IDict(c10::AnyType::get(), c10::AnyType::get());
}

IList make_list() {
    return IList(c10::AnyType::get());
}

void put(IDict& dict, std::string_view key, IValue value) {
    dict.insert(IValue(std::string(key)), std::move(value));
}

const IValue* find_key(const IDict& dict, std::string_view key) {
    const auto iterator = dict.find(IValue(std::string(key)));
    return iterator == dict.end() ? nullptr : &iterator->value();
}

std::vector<char> read_all_bytes(const fs::path& path) {
    std::ifstream stream;
    stream.open(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("无法打开文件: " + gsv::utf8::to_utf8(path));
    }
    const std::streamoff size = stream.tellg();
    if (size < 0) {
        throw std::runtime_error("无法获取文件大小: " + gsv::utf8::to_utf8(path));
    }
    stream.seekg(0, std::ios::beg);
    std::vector<char> bytes(static_cast<std::size_t>(size));
    if (!bytes.empty()) {
        stream.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (!stream) {
            throw std::runtime_error("读取文件失败: " + gsv::utf8::to_utf8(path));
        }
    }
    return bytes;
}

IValue load_pickle_file(const fs::path& path) {
    const std::vector<char> bytes = read_all_bytes(path);
    try {
        return torch::jit::pickle_load(bytes);
    } catch (const std::exception& error) {
        throw std::runtime_error("反序列化失败 " + gsv::utf8::to_utf8(path) + ": " + error.what());
    }
}

IDict read_dict(const IValue& value, std::string_view what) {
    if (!value.isGenericDict()) {
        throw std::runtime_error(std::string(what) + " 不是 dict");
    }
    return value.toGenericDict();
}

IValue require_value(const IDict& dict, std::string_view key, std::string_view what) {
    const IValue* value = find_key(dict, key);
    if (value == nullptr) {
        throw std::runtime_error(std::string(what) + " 缺少键 '" + std::string(key) + "'");
    }
    return *value;
}

std::int64_t read_int(const IDict& dict, std::string_view key, std::string_view what) {
    const IValue value = require_value(dict, key, what);
    if (!value.isInt()) {
        throw std::runtime_error(std::string(what) + " 的 '" + std::string(key) + "' 不是整数");
    }
    return value.toInt();
}

double read_double(const IDict& dict, std::string_view key, std::string_view what) {
    const IValue value = require_value(dict, key, what);
    if (value.isDouble()) {
        return value.toDouble();
    }
    if (value.isInt()) {
        return static_cast<double>(value.toInt());
    }
    throw std::runtime_error(std::string(what) + " 的 '" + std::string(key) + "' 不是浮点数");
}

std::string read_string(const IDict& dict, std::string_view key, std::string_view what) {
    const IValue value = require_value(dict, key, what);
    if (!value.isString()) {
        throw std::runtime_error(std::string(what) + " 的 '" + std::string(key) + "' 不是字符串");
    }
    return std::string(value.toStringRef());
}

bool read_bool(const IDict& dict, std::string_view key, std::string_view what) {
    const IValue value = require_value(dict, key, what);
    if (!value.isBool()) {
        throw std::runtime_error(std::string(what) + " 的 '" + std::string(key) + "' 不是 bool");
    }
    return value.toBool();
}

Tensor read_optional_tensor(const IDict& dict, std::string_view key, std::string_view what) {
    const IValue* value = find_key(dict, key);
    if (value == nullptr || value->isNone()) {
        return Tensor();
    }
    if (!value->isTensor()) {
        throw std::runtime_error(std::string(what) + " 的 '" + std::string(key) + "' 不是张量");
    }
    return value->toTensor();
}

std::string megabytes_text(const fs::path& path) {
    std::error_code ec;
    const std::uintmax_t bytes = fs::file_size(path, ec);
    if (ec) {
        return "? MB";
    }
    return std::format("{:.1f} MB", static_cast<double>(bytes) / (1024.0 * 1024.0));
}

// ============================================================================
// 二、模型 / batch / 前向
// ============================================================================
struct Sample {
    Tensor phones;    // int64 [Lx]
    Tensor bert;      // fp32 [1024, Lx]
    Tensor semantic;  // int64 [Ly]
    std::string name;
    bool validation = false;
};

struct Batch {
    Tensor phones;
    Tensor phones_len;
    Tensor semantic;
    Tensor semantic_len;
    Tensor bert;
    std::int64_t tokens = 0;  // 本 batch 的有效语义 token 数（loss 归一化用）
};

struct NamedTensor {
    std::string name;
    Tensor tensor;
};

std::vector<Sample> load_samples(const fs::path& features_dir) {
    std::vector<Tensor> flat;
    std::ifstream archive(features_dir / "features.pt",std::ios::binary);
    if (!archive) throw std::runtime_error("缺少 S1 features.pt");
    torch::load(flat,archive);
    if (flat.size() % 3 != 0) {
        throw std::runtime_error("features.pt 张量数不是 3 的倍数");
    }
    std::ifstream index(features_dir / "index.tsv", std::ios::binary);
    if (!index) {
        throw std::runtime_error("缺少 index.tsv");
    }
    std::vector<Sample> samples;
    std::string line;
    std::size_t row = 0;
    while (std::getline(index, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::vector<std::string> parts;
        std::size_t start = 0;
        while (start <= line.size()) {
            const std::size_t tab = line.find('\t', start);
            if (tab == std::string::npos) {
                parts.push_back(line.substr(start));
                break;
            }
            parts.push_back(line.substr(start, tab - start));
            start = tab + 1;
        }
        if (parts.size() < 2) continue;
        if (row >= flat.size() / 3) break;
        Sample sample;
        sample.phones = flat[row * 3 + 0];
        sample.bert = flat[row * 3 + 1];
        sample.semantic = flat[row * 3 + 2];
        sample.name = parts[0];
        sample.validation = parts[1] == "1";
        samples.push_back(std::move(sample));
        ++row;
    }
    return samples;
}

Batch make_batch(const std::vector<Sample>& samples, const std::vector<std::size_t>& indices,
                 const torch::Device& device, int64_t semantic_pad) {
    std::int64_t max_lx = 1;
    std::int64_t max_ly = 1;
    for (const std::size_t index : indices) {
        max_lx = std::max(max_lx, samples[index].phones.numel());
        max_ly = std::max(max_ly, samples[index].semantic.numel());
    }
    const std::int64_t batch = static_cast<std::int64_t>(indices.size());
    Batch out;
    out.phones = torch::zeros({batch, max_lx}, torch::dtype(torch::kLong).device(device));
    out.phones_len = torch::zeros({batch}, torch::dtype(torch::kLong).device(device));
    out.semantic = torch::full({batch, max_ly}, semantic_pad, torch::dtype(torch::kLong).device(device));
    out.semantic_len = torch::zeros({batch}, torch::dtype(torch::kLong).device(device));
    out.bert = torch::zeros({batch, kBertDim, max_lx}, torch::dtype(torch::kFloat32).device(device));
    for (std::int64_t row = 0; row < batch; ++row) {
        const Sample& sample = samples[indices[static_cast<std::size_t>(row)]];
        const std::int64_t lx = sample.phones.numel();
        const std::int64_t ly = sample.semantic.numel();
        out.phones.slice(0, row, row + 1).slice(1, 0, lx).copy_(sample.phones);
        out.semantic.slice(0, row, row + 1).slice(1, 0, ly).copy_(sample.semantic);
        out.bert.slice(0, row, row + 1).slice(2, 0, lx).copy_(sample.bert);
        out.phones_len[row] = lx;
        out.semantic_len[row] = ly;
        out.tokens += ly;
    }
    return out;
}

// 数据并行加载路径：worker 线程在 CPU 上组好 batch，主线程搬到设备（数值与直接在设备上建 batch 完全相同）
Batch move_batch_to(Batch batch, const torch::Device& device) {
    if (!device.is_cuda()) return batch;
    batch.phones = batch.phones.to(device);
    batch.phones_len = batch.phones_len.to(device);
    batch.semantic = batch.semantic.to(device);
    batch.semantic_len = batch.semantic_len.to(device);
    batch.bert = batch.bert.to(device);
    return batch;
}

// 注意：不能走 model::ScriptModule::forward_multi —— 它内部加了 c10::InferenceMode，
// 会关闭 autograd（表现就是 loss 没有 grad_fn）。训练必须直接调 jit::Module::forward。
std::vector<Tensor> forward_once(torch::jit::Module& module, const Batch& batch) {
    std::vector<torch::jit::IValue> inputs;
    inputs.reserve(5);
    inputs.emplace_back(batch.phones);
    inputs.emplace_back(batch.phones_len);
    inputs.emplace_back(batch.semantic);
    inputs.emplace_back(batch.semantic_len);
    inputs.emplace_back(batch.bert);
    torch::jit::IValue output = module.forward(std::move(inputs));
    std::vector<Tensor> tensors;
    if (output.isTuple()) {
        for (const torch::jit::IValue& element : output.toTuple()->elements()) {
            if (!element.isTensor()) {
                throw std::runtime_error("s1_train_fwd 输出 tuple 含非张量");
            }
            tensors.push_back(element.toTensor());
        }
    } else if (output.isTensor()) {
        tensors.push_back(output.toTensor());
    } else {
        throw std::runtime_error("s1_train_fwd 输出类型不支持");
    }
    if (tensors.size() != 2) {
        throw std::runtime_error("s1_train_fwd 期望 2 个输出 (loss, acc)，实际 " + std::to_string(tensors.size()));
    }
    return tensors;
}

// Both preference forwards share the original trainable V5 parameters.
class PreferenceForward {
public:
    explicit PreferenceForward(torch::jit::Module& module) : core_(module.attr("model").toModule()) {
        auto graph = core_.get_method("forward").graph()->copy();
        auto* result = graph->outputs().at(0)->node();
        if (result->kind() != torch::jit::prim::TupleConstruct || result->inputs().size() != 2)
            throw std::runtime_error("DPO 需要返回交叉熵与准确率的 S1 训练图");
        auto* ce = result->input(0)->node();
        const bool call = ce->kind() == torch::jit::prim::CallFunction &&
            ce->input(0)->node()->hasAttribute(torch::jit::attr::name) &&
            ce->input(0)->node()->s(torch::jit::attr::name) == "cross_entropy";
        if (!call && ce->kind() != c10::Symbol::fromQualString("aten::cross_entropy_loss"))
            throw std::runtime_error("无法定位 S1 训练图的交叉熵输入");
        const auto offset = call ? 1 : 0;
        auto* outputs = graph->insertNode(graph->createTuple({ce->input(offset), ce->input(offset + 1)}));
        graph->return_node()->replaceInput(0, outputs->output());
        torch::jit::Inline(*graph);
        torch::jit::EliminateDeadCode(graph);
        // Dispatcher autograd records the real autocast dtypes. The profiling
        // executor can otherwise specialize a linear backward for FP32 weights.
        logits_ = torch::jit::GraphExecutor(graph, "s1_dpo_logits", torch::jit::SIMPLE);
        eos_ = core_.attr("EOS").toInt();
    }

    std::vector<Tensor> operator()(const Batch& batch, std::mt19937& rng) {
        // Upstream samples spans from padded rows and measures each edited row
        // before zero-padding the rejected batch. rng is saved at each checkpoint.
        std::uniform_int_distribution<int64_t> position(0, batch.semantic.size(1) - 1);
        std::uniform_int_distribution<int> operation(0, 1);
        std::vector<Tensor> rejected;
        std::vector<int64_t> lengths;
        for (const auto& row : batch.semantic.unbind(0)) {
            const bool repeat = operation(rng) == 0;
            auto begin = position(rng);
            auto end = position(rng);
            if (begin > end) std::swap(begin, end);
            const auto prefix = row.slice(0, 0, begin);
            const auto suffix = row.slice(0, end);
            const auto span = row.slice(0, begin, end);
            auto edited = repeat ? torch::cat({prefix, span, span, suffix}) : torch::cat({prefix, suffix});
            lengths.push_back(edited.numel());
            rejected.push_back(std::move(edited));
        }
        const auto maximum = *std::max_element(lengths.begin(), lengths.end());
        for (auto& row : rejected) row = torch::constant_pad_nd(row, {0, maximum - row.numel()}, 0);
        auto [chosen, targets] = predict(batch, batch.semantic, batch.semantic_len);
        auto [other, labels] = predict(batch, torch::stack(rejected),
            torch::tensor(lengths, torch::kLong).to(batch.semantic.device()));
        const auto logps = [](const Tensor& logits, const Tensor& ids) {
            return logits.log_softmax(1).gather(1, ids.unsqueeze(1)).squeeze(1).sum(1);
        };
        const auto preference = -torch::log_sigmoid(0.2 * (logps(chosen, targets) - logps(other, labels))).mean();
        const auto ce = torch::nn::functional::cross_entropy(chosen, targets,
            torch::nn::functional::CrossEntropyFuncOptions().reduction(torch::kSum));
        const auto valid = targets.ne(eos_);
        const auto top = std::get<1>(chosen.detach().topk(3, 1));
        const auto accuracy = (top.eq(targets.unsqueeze(1)).any(1) & valid).sum().to(torch::kFloat) / valid.sum();
        return {ce + preference, accuracy, ce.detach(), preference.detach()};
    }

private:
    std::pair<Tensor, Tensor> predict(const Batch& batch, const Tensor& tokens, const Tensor& lengths) {
        torch::jit::Stack stack{core_._ivalue(), batch.phones, batch.phones_len, tokens, lengths, batch.bert};
        logits_.run(stack);
        const auto& values = stack.at(0).toTupleRef().elements();
        return {values[0].toTensor().to(torch::kFloat), values[1].toTensor()};
    }
    torch::jit::Module core_;
    torch::jit::GraphExecutor logits_;
    int64_t eos_ = 0;
};

std::pair<double, double> forward_no_grad(torch::jit::Module& module, const Batch& batch) {
    const torch::NoGradGuard guard;
    const std::vector<Tensor> outputs = forward_once(module, batch);
    return {outputs[0].item<double>(), outputs[1].item<double>()};
}

std::vector<NamedTensor> named_parameters(torch::jit::Module& module) {
    std::vector<NamedTensor> parameters;
    for (const auto& named : module.named_parameters()) {
        parameters.push_back(NamedTensor{named.name, named.value});
    }
    return parameters;
}

double total_grad_norm(const std::vector<Tensor>& parameters) {
    double sum_square = 0.0;
    for (const Tensor& parameter : parameters) {
        const Tensor gradient = parameter.grad();
        if (!gradient.defined()) {
            continue;
        }
        const double norm = gradient.norm().item<double>();
        sum_square += norm * norm;
    }
    return std::sqrt(sum_square);
}

// ============================================================================
// 三、train()/eval() 切换（带日志，便于日志里直接验证）
// ============================================================================
void switch_mode(torch::jit::Module& module, bool training, const std::string& reason) {
    if (training) {
        module.train();
    } else {
        module.eval();
    }
    gsv::log::info("[mode] module.{}() -> {}（is_training()={}）；{}", training ? "train" : "eval",
                   training ? "train 模式（dropout 生效）" : "eval 模式（dropout 关闭）",
                   module.is_training() ? "true" : "false", reason);
}

struct DropoutProbe {
    int total = 0;           // Dropout 子模块总数
    int positive = 0;        // p > 0 的个数
    double max_p = 0.0;
    int probed = 0;          // 做了数值探测的个数
    int switch_ok_count = 0; // 数值探测通过的个数
    double worst_eval_input_diff = 0.0;   // eval 输出与输入的最大差（应恒为 0）
    double min_train_changed_fraction = 1.0;  // p>0 子模块里 train 输出被置零比例的最小值（应 >0）
    bool switch_ok = false;
    std::string detail;
};

// 直接在 dropout 子模块上做固定输入探测：eval 输出必须等于输入；train 输出在 p>0 时必须被随机置零。
// s1v3 的 config model.dropout=0，因此 S1 期望「有 Dropout 子模块但 p=0，train/eval 数值等价」——
// 这与官方导出的图一致，如实记录而不是伪造 dropout 生效。
DropoutProbe probe_dropout_modules(torch::jit::Module& root) {
    DropoutProbe result;
    for (auto named : root.named_modules()) {
        std::string class_name;
        try {
            class_name = named.value.type()->str();
        } catch (const std::exception&) {
            continue;
        }
        if (class_name.find("Dropout") == std::string::npos) {
            continue;
        }
        ++result.total;
        double p = 0.0;
        try {
            if (named.value.hasattr("p")) {
                p = named.value.attr("p").toDouble();
            }
        } catch (const std::exception&) {
            p = 0.0;
        }
        if (p > 0.0) {
            ++result.positive;
        }
        result.max_p = std::max(result.max_p, p);
        try {
            const torch::NoGradGuard guard;
            const Tensor probe = torch::arange(0, 32, torch::dtype(torch::kFloat32)).reshape({2, 16});
            const bool parent_training = named.value.is_training();
            named.value.eval();
            const Tensor eval_out = named.value.forward({probe}).toTensor();
            named.value.train();
            const Tensor train_out = named.value.forward({probe}).toTensor();
            named.value.train(parent_training);  // 还原，交给外层 switch_mode 统一设置
            const double eval_diff = (eval_out - probe).abs().max().item<double>();
            const double changed =
                (train_out != probe).to(torch::kFloat32).mean().item<double>();
            ++result.probed;
            result.worst_eval_input_diff = std::max(result.worst_eval_input_diff, eval_diff);
            if (p > 0.0) {
                result.min_train_changed_fraction = std::min(result.min_train_changed_fraction, changed);
            }
            const bool ok = eval_diff == 0.0 && (p > 0.0 ? changed > 0.0 : changed == 0.0);
            if (ok) {
                ++result.switch_ok_count;
            }
        } catch (const std::exception& error) {
            result.detail = std::string("子模块 forward 探测失败: ") + error.what();
        }
    }
    result.switch_ok = result.probed > 0 && result.switch_ok_count == result.probed;
    if (result.probed > 0 && result.detail.empty()) {
        result.detail = std::format("数值探测 {}/{} 通过（eval |out-in| 最大 {:.3e}；p>0 的 train 置零比例最小 {:.4f}）",
                                    result.switch_ok_count, result.probed, result.worst_eval_input_diff,
                                    result.min_train_changed_fraction);
    }
    return result;
}

// ============================================================================
// 四、ScaledAdam API 自测（lead 要求的最小自测，随 S1 训练一起跑，毫秒级）
//   验证：①set_lr 生效且更新量与 lr 成正比；②state()/load_state() 往返一致
//   （含裁剪阈值等组级状态）——里程碑验收的 optimizer 续训基础。
// ============================================================================
bool run_scaled_adam_selftest() {
    using gsv::log::fail;
    using gsv::log::ok;
    const auto make_tensors = []() {
        std::vector<Tensor> tensors;
        tensors.push_back(torch::randn({4, 3}).set_requires_grad(true));
        tensors.push_back(torch::randn({5}).set_requires_grad(true));
        tensors.push_back(torch::randn({}).set_requires_grad(true));  // numel==1 走 _step_scalar
        return tensors;
    };
    const auto make_optimizer = [](const std::vector<Tensor>& tensors) {
        std::vector<TrainableParameter> parameters;
        parameters.reserve(tensors.size());
        for (std::size_t index = 0; index < tensors.size(); ++index) {
            parameters.push_back(TrainableParameter{std::format("selftest.{}", index), tensors[index]});
        }
        ScaledAdamConfig options;
        options.lr = 0.01;
        options.beta1 = 0.9;
        options.beta2 = 0.95;
        options.clipping_scale = 2.0;
        options.clipping_update_period = 2;  // 2 步就覆盖裁剪阈值分支
        return ScaledAdam(std::move(parameters), options);  // prvalue 返回，C++17 保证省略拷贝
    };
    // 一步的梯度集（同一份张量可灌给两个优化器，保证「同输入」对比）
    const auto make_grads = [](const std::vector<Tensor>& tensors, std::int64_t step) {
        std::vector<Tensor> grads;
        grads.reserve(tensors.size());
        for (std::size_t index = 0; index < tensors.size(); ++index) {
            const double scale = 0.01 * static_cast<double>(step + 1) * (1.0 + 0.1 * static_cast<double>(index));
            grads.push_back(torch::randn(tensors[index].sizes(), tensors[index].options()) * scale);
        }
        return grads;
    };
    const auto fill_grads = [](const std::vector<Tensor>& tensors, const std::vector<Tensor>& grads) {
        for (std::size_t index = 0; index < tensors.size(); ++index) {
            tensors[index].mutable_grad() = grads[index].clone();
        }
    };
    bool all_ok = true;

    // ---- ① set_lr 生效 / 线性 ----
    {
        std::vector<Tensor> first = make_tensors();
        std::vector<Tensor> second;
        second.reserve(first.size());
        for (const Tensor& tensor : first) {
            second.push_back(tensor.detach().clone());  // 与 A 完全相同的初始参数
        }
        ScaledAdam optimizer_a = make_optimizer(first);
        ScaledAdam optimizer_b = make_optimizer(second);
        const std::vector<Tensor> grads0 = make_grads(first, 0);
        fill_grads(first, grads0);
        fill_grads(second, grads0);
        optimizer_a.step();
        optimizer_b.step();
        std::vector<Tensor> delta_a;
        std::vector<Tensor> delta_b;
        for (std::size_t index = 0; index < first.size(); ++index) {
            delta_a.push_back(optimizer_a.state().parameters[index].delta.detach().clone());
            delta_b.push_back(optimizer_b.state().parameters[index].delta.detach().clone());
        }
        // 第二次 step：B 的 lr 减半，其余状态（含 delta）与 A 相同 -> 增量应恰好减半
        optimizer_b.set_lr(0.005);
        const std::vector<Tensor> grads1 = make_grads(first, 1);
        fill_grads(first, grads1);
        fill_grads(second, grads1);
        optimizer_a.step();
        optimizer_b.step();
        double worst = 0.0;
        for (std::size_t index = 0; index < first.size(); ++index) {
            const Tensor update_a =
                optimizer_a.state().parameters[index].delta.detach() - delta_a[index] * 0.9;
            const Tensor update_b =
                optimizer_b.state().parameters[index].delta.detach() - delta_b[index] * 0.9;
            const double scale = std::max(update_a.abs().max().item<double>(), 1e-6);
            worst = std::max(worst, (update_b - update_a * 0.5).abs().max().item<double>() / scale);
        }
        const bool lr_ok = optimizer_b.options().lr == 0.005;
        const bool linear_ok = worst <= 1e-5;
        all_ok = all_ok && lr_ok && linear_ok;
        if (lr_ok && linear_ok) {
            ok("[selftest] ScaledAdam set_lr 生效（0.005）且更新量与 lr 成正比（最差 rel={:.2e}）", worst);
        } else {
            fail("[selftest] ScaledAdam set_lr 失败：lr 写入={} 线性最差 rel={:.2e}",
                 optimizer_b.options().lr, worst);
        }
    }

    // ---- ② state()/load_state() 往返一致 ----
    {
        std::vector<Tensor> first = make_tensors();
        ScaledAdam optimizer_a = make_optimizer(first);
        for (std::int64_t step = 0; step < 3; ++step) {  // 3 步：覆盖 size/clipping 两个周期
            fill_grads(first, make_grads(first, step));
            optimizer_a.step();
        }
        const ScaledAdamState saved = optimizer_a.state();
        // 复制一份「保存时刻的同一批参数值」，用新优化器加载状态后继续走同样的梯度：
        // 参数应逐元素一致（证明 optimizer 状态被完整恢复）。
        std::vector<Tensor> second;
        second.reserve(first.size());
        for (const Tensor& tensor : first) {
            second.push_back(tensor.detach().clone());
        }
        ScaledAdam duplicated = make_optimizer(second);
        duplicated.load_state(saved);
        const ScaledAdamState loaded = duplicated.state();
        bool roundtrip_ok = saved.group_step == loaded.group_step &&
                            std::abs(saved.last_clipping_scale - loaded.last_clipping_scale) < 1e-12 &&
                            saved.model_norm_threshold.has_value() == loaded.model_norm_threshold.has_value() &&
                            (!saved.model_norm_threshold.has_value() ||
                             std::abs(*saved.model_norm_threshold - *loaded.model_norm_threshold) < 1e-12) &&
                            saved.num_clipped == loaded.num_clipped &&
                            saved.parameters.size() == loaded.parameters.size();
        if (roundtrip_ok) {
            for (std::size_t index = 0; index < saved.parameters.size(); ++index) {
                const auto& left = saved.parameters[index];
                const auto& right = loaded.parameters[index];
                const auto same_tensor = [](const Tensor& a, const Tensor& b) {
                    if (a.defined() != b.defined()) {
                        return false;
                    }
                    if (!a.defined()) {
                        return true;
                    }
                    return a.sizes() == b.sizes() && torch::equal(a.to(torch::kCPU), b.to(torch::kCPU));
                };
                roundtrip_ok = roundtrip_ok && left.step == right.step && left.initialized == right.initialized &&
                               same_tensor(left.delta, right.delta) &&
                               same_tensor(left.exp_avg_sq, right.exp_avg_sq) &&
                               same_tensor(left.param_rms, right.param_rms) &&
                               same_tensor(left.scale_exp_avg_sq, right.scale_exp_avg_sq) &&
                               same_tensor(left.scale_grads, right.scale_grads);
            }
        }
        // 恢复后继续走同样的 2 步，参数应与原优化器逐元素一致
        for (std::int64_t step = 3; step < 5; ++step) {
            const std::vector<Tensor> grads = make_grads(first, step);
            fill_grads(first, grads);
            fill_grads(second, grads);
            optimizer_a.step();
            duplicated.step();
        }
        bool continue_ok = roundtrip_ok;
        double worst_continue = 0.0;
        for (std::size_t index = 0; index < first.size(); ++index) {
            const double scale = std::max(first[index].detach().abs().max().item<double>(), 1e-6);
            worst_continue = std::max(
                worst_continue,
                (first[index].detach() - second[index].detach()).abs().max().item<double>() / scale);
        }
        continue_ok = continue_ok && worst_continue <= 1e-6;
        all_ok = all_ok && continue_ok;
        if (continue_ok) {
            ok("[selftest] ScaledAdam state()/load_state() 往返一致，续走 2 步参数最大 rel={:.2e}", worst_continue);
        } else {
            fail("[selftest] ScaledAdam state()/load_state() 失败：roundtrip={} 续走最大 rel={:.2e}",
                 roundtrip_ok, worst_continue);
        }
    }
    return all_ok;
}

// ============================================================================
// 五、checkpoint：全量（model + optimizer + epoch/调度/RNG）与半精度推理 ckpt
// ============================================================================
std::string lr_mode_text(S1LrScheduleMode mode) {
    return mode == S1LrScheduleMode::kOfficialQuirk ? "official_quirk" : "formula";
}

IDict build_model_dict(const std::vector<NamedTensor>& parameters) {
    IDict dict = make_dict();
    const torch::NoGradGuard guard;
    for (const NamedTensor& parameter : parameters) {
        Tensor value = parameter.tensor.detach().to(torch::kCPU);
        put(dict, parameter.name, IValue(value));
    }
    return dict;
}

void load_model_dict(torch::jit::Module& module, const IDict& dict, std::string_view what) {
    const torch::NoGradGuard guard;
    std::int64_t loaded = 0;
    for (const auto& named : module.named_parameters()) {
        const IValue* value = find_key(dict, named.name);
        if (value == nullptr) {
            throw std::runtime_error(std::string(what) + " 缺少参数 '" + named.name + "'");
        }
        if (!value->isTensor()) {
            throw std::runtime_error(std::string(what) + " 的参数 '" + named.name + "' 不是张量");
        }
        const Tensor source = value->toTensor();
        const Tensor target = named.value;
        if (source.sizes() != target.sizes()) {
            throw std::runtime_error(std::string(what) + " 的参数 '" + named.name + "' 形状不一致");
        }
        target.copy_(source.to(target.options()));
        ++loaded;
    }
    if (loaded != static_cast<std::int64_t>(dict.size())) {
        throw std::runtime_error(std::string(what) + " 有 " + std::to_string(dict.size() - loaded) +
                                 " 个多余的参数键（参数名与当前模块不匹配）");
    }
}

IValue serialize_optimizer_state(const ScaledAdamState& state) {
    IDict dict = make_dict();
    put(dict, "group_step", IValue(state.group_step));
    put(dict, "last_clipping_scale", IValue(state.last_clipping_scale));
    put(dict, "model_norms", state.model_norms.defined() ? IValue(state.model_norms.detach().to(torch::kCPU))
                                                         : IValue());
    put(dict, "model_norm_threshold", state.model_norm_threshold.has_value() ? IValue(*state.model_norm_threshold)
                                                                             : IValue());
    put(dict, "num_clipped", IValue(state.num_clipped));
    IList parameters = make_list();
    for (const ScaledAdamParameterState& parameter : state.parameters) {
        IDict entry = make_dict();
        put(entry, "step", IValue(parameter.step));
        put(entry, "initialized", IValue(parameter.initialized));
        const auto put_tensor = [&entry](const char* key, const Tensor& tensor) {
            put(entry, key, tensor.defined() ? IValue(tensor.detach().to(torch::kCPU)) : IValue());
        };
        put_tensor("delta", parameter.delta);
        put_tensor("exp_avg_sq", parameter.exp_avg_sq);
        put_tensor("param_rms", parameter.param_rms);
        put_tensor("scale_exp_avg_sq", parameter.scale_exp_avg_sq);
        put_tensor("scale_grads", parameter.scale_grads);
        parameters.push_back(IValue(entry));
    }
    put(dict, "parameters", IValue(parameters));
    return IValue(dict);
}

ScaledAdamState deserialize_optimizer_state(const IValue& value, std::string_view what) {
    const IDict dict = read_dict(value, what);
    ScaledAdamState state;
    state.group_step = read_int(dict, "group_step", what);
    state.last_clipping_scale = read_double(dict, "last_clipping_scale", what);
    state.model_norms = read_optional_tensor(dict, "model_norms", what);
    const IValue threshold = require_value(dict, "model_norm_threshold", what);
    if (!threshold.isNone()) {
        state.model_norm_threshold = threshold.toDouble();
    }
    state.num_clipped = read_int(dict, "num_clipped", what);
    const IValue parameters = require_value(dict, "parameters", what);
    if (!parameters.isList()) {
        throw std::runtime_error(std::string(what) + " 的 parameters 不是 list");
    }
    const IList list = parameters.toList();
    state.parameters.reserve(list.size());
    for (std::size_t index = 0; index < list.size(); ++index) {
        const IDict entry = read_dict(list.get(index), what);
        ScaledAdamParameterState parameter;
        parameter.step = read_int(entry, "step", what);
        parameter.initialized = read_bool(entry, "initialized", what);
        parameter.delta = read_optional_tensor(entry, "delta", what);
        parameter.exp_avg_sq = read_optional_tensor(entry, "exp_avg_sq", what);
        parameter.param_rms = read_optional_tensor(entry, "param_rms", what);
        parameter.scale_exp_avg_sq = read_optional_tensor(entry, "scale_exp_avg_sq", what);
        parameter.scale_grads = read_optional_tensor(entry, "scale_grads", what);
        state.parameters.push_back(std::move(parameter));
    }
    return state;
}

struct S1Checkpoint {
    std::int64_t epoch_done = 0;       // 已完成的 epoch 数
    std::int64_t global_step = 0;      // 已处理的 batch 数
    std::int64_t optimizer_steps = 0;  // optimizer.step() 次数
    std::int64_t scheduler_steps = 0;  // scheduler.step() 次数（公式档续训用）
    std::string lr_mode;
    double lr = 0.0;  // 保存时 optimizer 的 lr
    int accumulation_steps = 0;
    int seed = 0;
    std::string rng_state;
    Tensor cpu_rng_state;
    Tensor cuda_rng_state;
    std::vector<std::string> parameter_names;
    IDict model = make_dict();
    ScaledAdamState optimizer;
    std::int64_t window_batches = 0;
    double window_loss = 0.0;
    double window_tokens = 0.0;
    double grad_scale = 1.0;
    std::int64_t growth_tracker = 0;
    bool scaled = false;
    IDict gradients = make_dict();
};

void save_s1_checkpoint(const fs::path& path, torch::jit::Module& module, ScaledAdam& optimizer,
                        const S1Checkpoint& checkpoint) {
    const core::Stopwatch timer;
    const std::vector<NamedTensor> parameters = named_parameters(module);
    IDict root = make_dict();
    put(root, "format", IValue(std::string("gsv_cpp_s1_ckpt_v1")));
    put(root, "epoch_done", IValue(checkpoint.epoch_done));
    put(root, "global_step", IValue(checkpoint.global_step));
    put(root, "optimizer_steps", IValue(checkpoint.optimizer_steps));
    put(root, "scheduler_steps", IValue(checkpoint.scheduler_steps));
    put(root, "lr_mode", IValue(checkpoint.lr_mode));
    put(root, "lr", IValue(checkpoint.lr));
    put(root, "accumulation_steps", IValue(static_cast<std::int64_t>(checkpoint.accumulation_steps)));
    put(root, "seed", IValue(static_cast<std::int64_t>(checkpoint.seed)));
    put(root, "rng_state", IValue(checkpoint.rng_state));
    if (checkpoint.cpu_rng_state.defined()) put(root, "cpu_rng_state", checkpoint.cpu_rng_state);
    if (checkpoint.cuda_rng_state.defined()) put(root, "cuda_rng_state", checkpoint.cuda_rng_state);
    IList names = make_list();
    for (const NamedTensor& parameter : parameters) {
        names.push_back(IValue(parameter.name));
    }
    put(root, "parameter_names", IValue(names));
    put(root, "model", IValue(build_model_dict(parameters)));
    put(root, "optimizer", serialize_optimizer_state(optimizer.state()));
    put(root, "window_batches", IValue(checkpoint.window_batches));
    put(root, "window_loss", IValue(checkpoint.window_loss));
    put(root, "window_tokens", IValue(checkpoint.window_tokens));
    put(root, "grad_scale", IValue(checkpoint.grad_scale));
    put(root, "growth_tracker", IValue(checkpoint.growth_tracker));
    put(root, "scaled", IValue(checkpoint.scaled));
    IDict gradients = make_dict();
    if (checkpoint.window_batches > 0) {
        for (const auto& parameter : parameters) {
            const auto grad = parameter.tensor.grad();
            if (grad.defined()) put(gradients, parameter.name, IValue(grad.detach().cpu()));
        }
    }
    put(root, "gradients", IValue(gradients));
    write_training_pickle(path, IValue(root));
    gsv::log::info("已保存全量 ckpt {}（{}，{:.2f}s）", gsv::utf8::to_utf8(path.filename()),
                   megabytes_text(path), timer.elapsed());
}

S1Checkpoint load_s1_checkpoint(const fs::path& path) {
    const IValue root_value = load_pickle_file(path);
    const IDict root = read_dict(root_value, "ckpt");
    const std::string format = read_string(root, "format", "ckpt");
    if (format != "gsv_cpp_s1_ckpt_v1") {
        throw std::runtime_error("不认识的 ckpt format: " + format + "（期望 gsv_cpp_s1_ckpt_v1）");
    }
    S1Checkpoint checkpoint;
    checkpoint.epoch_done = read_int(root, "epoch_done", "ckpt");
    checkpoint.global_step = read_int(root, "global_step", "ckpt");
    checkpoint.optimizer_steps = read_int(root, "optimizer_steps", "ckpt");
    checkpoint.scheduler_steps = read_int(root, "scheduler_steps", "ckpt");
    checkpoint.lr_mode = read_string(root, "lr_mode", "ckpt");
    checkpoint.lr = read_double(root, "lr", "ckpt");
    checkpoint.accumulation_steps = static_cast<int>(read_int(root, "accumulation_steps", "ckpt"));
    checkpoint.seed = static_cast<int>(read_int(root, "seed", "ckpt"));
    checkpoint.rng_state = read_string(root, "rng_state", "ckpt");
    if (const auto* state = find_key(root, "cpu_rng_state")) checkpoint.cpu_rng_state = state->toTensor();
    if (const auto* state = find_key(root, "cuda_rng_state")) checkpoint.cuda_rng_state = state->toTensor();
    const IValue names = require_value(root, "parameter_names", "ckpt");
    if (!names.isList()) {
        throw std::runtime_error("ckpt 的 parameter_names 不是 list");
    }
    for (const IValue& name : names.toList()) {
        checkpoint.parameter_names.push_back(std::string(name.toStringRef()));
    }
    checkpoint.model = read_dict(require_value(root, "model", "ckpt"), "ckpt.model");
    checkpoint.optimizer = deserialize_optimizer_state(require_value(root, "optimizer", "ckpt"), "ckpt.optimizer");
    if (find_key(root, "window_batches")) {
        checkpoint.window_batches = read_int(root, "window_batches", "ckpt");
        checkpoint.window_loss = read_double(root, "window_loss", "ckpt");
        checkpoint.window_tokens = read_double(root, "window_tokens", "ckpt");
        checkpoint.grad_scale = read_double(root, "grad_scale", "ckpt");
        checkpoint.growth_tracker = read_int(root, "growth_tracker", "ckpt");
        checkpoint.scaled = require_value(root,"scaled","ckpt").toBool();
        checkpoint.gradients = read_dict(require_value(root,"gradients","ckpt"), "ckpt.gradients");
        if (checkpoint.window_batches < 0 || !(checkpoint.grad_scale >= 1.0) || !std::isfinite(checkpoint.grad_scale))
            throw std::runtime_error("S1 检查点的累积窗口或梯度缩放无效");
    }
    return checkpoint;
}

std::string rng_to_string(const std::mt19937& rng) {
    std::ostringstream stream;
    stream << rng;
    return stream.str();
}

bool rng_from_string(std::mt19937& rng, const std::string& text) {
    if (text.empty()) {
        return false;
    }
    std::istringstream stream(text);
    stream >> rng;
    return !stream.fail();
}

// ============================================================================
// 半精度推理 ckpt 的 config（官方 {"weight","config","info"} 的 config 字段）
//
// 为什么不直接复制 s1v3.ckpt["config"]：该 ckpt 是 Python torch.save 的 OrderedDict，
// libtorch 的 jit::pickle_load 不能反序列化 collections.OrderedDict（实测报
// "Expected GenericDict but got None"），C++ 侧读不了它的 config。因此按官方格式自己组装：
//   * 架构字段（model/data 关键项）从 <train_models>/config.json 读（export_s1_train.py 的产物，
//     其值取自 s1v3.ckpt 的 config），缺失时用 s1v3 的已知常数兜底；
//   * train/optimizer 字段写本次训练实际使用的超参（官方 s1_train.py 保存的正是训练 config）。
// 这样写出的 {"weight","config","info"} 可被官方 TTS.init_t2s_weights() 直接加载。
// ============================================================================
struct S1Architecture {
    std::int64_t vocab_size = 1025;
    std::int64_t phoneme_vocab_size = 732;
    std::int64_t embedding_dim = 512;
    std::int64_t hidden_dim = 512;
    std::int64_t head = 16;
    std::int64_t linear_units = 2048;  // config.json 未导出该字段，s1v3 架构固定 2048
    std::int64_t n_layer = 24;
    double dropout = 0.0;
    std::int64_t eos = 1024;
    std::int64_t random_bert = 0;
    std::int64_t max_sec = 57;
    std::int64_t pad_val = 1024;
};

std::string read_text_file(const fs::path& path) {
    const std::vector<char> bytes = read_all_bytes(path);
    return std::string(bytes.begin(), bytes.end());
}

// 极简 flat JSON 数字读取：在 config.json 文本里找第一个 "key": <number>（不引入 JSON 依赖）
bool json_lookup_number(const std::string& text, std::string_view key, double& out) {
    const char quote = static_cast<char>(34);
    const std::string quoted = std::string(1, quote) + std::string(key) + std::string(1, quote);
    const std::size_t key_pos = text.find(quoted);
    if (key_pos == std::string::npos) {
        return false;
    }
    std::size_t pos = text.find(':', key_pos + quoted.size());
    if (pos == std::string::npos) {
        return false;
    }
    ++pos;
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])) != 0) {
        ++pos;
    }
    if (pos >= text.size()) {
        return false;
    }
    const char* begin = text.c_str() + pos;
    char* end = nullptr;
    const double value = std::strtod(begin, &end);
    if (end == begin) {
        return false;
    }
    out = value;
    return true;
}

S1Architecture load_s1_architecture(const S1FinetuneOptions& options, std::string& source_text) {
    S1Architecture arch;
    const fs::path config_path =
        options.config_json.empty() ? (options.train_models / "config.json") : options.config_json;
    std::error_code ec;
    if (!fs::is_regular_file(config_path, ec)) {
        source_text = "内置 s1v3 常数（找不到 " + gsv::utf8::to_utf8(config_path) + "）";
        return arch;
    }
    const std::string text = read_text_file(config_path);
    const auto apply = [&text](std::string_view key, std::int64_t& target) {
        double value = 0.0;
        if (json_lookup_number(text, key, value)) {
            target = static_cast<std::int64_t>(value);
        }
    };
    const auto apply_double = [&text](std::string_view key, double& target) {
        double value = 0.0;
        if (json_lookup_number(text, key, value)) {
            target = value;
        }
    };
    apply("vocab_size", arch.vocab_size);
    apply("phoneme_vocab_size", arch.phoneme_vocab_size);
    apply("embedding_dim", arch.embedding_dim);
    apply("hidden_dim", arch.hidden_dim);
    apply("num_head", arch.head);
    apply("n_layer", arch.n_layer);
    apply_double("dropout", arch.dropout);
    apply("EOS", arch.eos);
    apply("max_sec", arch.max_sec);
    apply("pad_val", arch.pad_val);
    source_text = gsv::utf8::to_utf8(config_path);
    return arch;
}

void set_embedding_dropout(torch::jit::Module embedding,double probability) {
    auto graph=embedding.get_method("forward").graph();
    for (auto* node : graph->nodes()) {
        const bool existing=node->kind()==torch::jit::aten::dropout;
        if (!existing && (node->kind()!=torch::jit::prim::CallMethod || node->inputs().size()!=2 ||
            node->input(0)->node()->kind()!=torch::jit::prim::GetAttr ||
            node->input(0)->node()->s(torch::jit::attr::name)!="dropout")) continue;
        torch::jit::WithInsertPoint before(node);
        auto* p=graph->insertConstant(probability);
        if (existing) node->replaceInput(1,p);
        else {
            auto* training=graph->insertGetAttr(graph->inputs()[0],"training");
            auto* result=graph->insert(torch::jit::aten::dropout,{node->input(1),p,training});
            node->output()->replaceAllUsesWith(result);
            node->destroy();
        }
        return;
    }
    throw std::invalid_argument("S1 training graph has no configurable token embedding dropout");
}

void apply_s1_model_config(torch::jit::Module& training,const S1YamlConfig& yaml) {
    if (!yaml.heads && !yaml.embedding_dropout && !yaml.vocab && !yaml.phone_vocab &&
        !yaml.embedding_dim && !yaml.hidden_dim && !yaml.layers && !yaml.eos) return;
    auto core=training.attr("model").toModule();
    const auto text=core.attr("ar_text_embedding").toModule();
    const auto audio=core.attr("ar_audio_embedding").toModule();
    const auto embedding=text.attr("word_embeddings").toModule().attr("weight").toTensor();
    const auto output=core.attr("ar_predict_layer").toModule().attr("weight").toTensor();
    const auto layers=core.attr("h").toModule().attr("layers").toModule();
    const auto check=[](const char* key,const std::optional<int>& value,int64_t actual) {
        if (value && *value!=actual)
            throw std::invalid_argument(std::format("S1 model.{}={} does not match the training graph ({})",key,*value,actual));
    };
    check("vocab_size",yaml.vocab,output.size(0)); check("phoneme_vocab_size",yaml.phone_vocab,embedding.size(0));
    check("embedding_dim",yaml.embedding_dim,embedding.size(1)); check("hidden_dim",yaml.hidden_dim,output.size(1));
    check("n_layer",yaml.layers,layers.children().size()); check("EOS",yaml.eos,core.attr("EOS").toInt());
    if (yaml.heads) {
        const int heads=*yaml.heads;
        if (heads<1 || output.size(1)%heads) throw std::invalid_argument("S1 model.head must divide hidden_dim");
        core.setattr("num_head",int64_t(heads));
        for (auto block : layers.children()) {
            auto attention=block.attr("self_attn").toModule();
            attention.setattr("num_heads",int64_t(heads));
            attention.setattr("head_dim",output.size(1)/heads);
        }
    }
    if (yaml.embedding_dropout) {
        const double p=*yaml.embedding_dropout;
        if (!(p>=0 && p<=1)) throw std::invalid_argument("S1 model.dropout must be between 0 and 1");
        set_embedding_dropout(text,p);
        set_embedding_dropout(audio,p);
    }
}

IValue build_s1_config(const S1FinetuneOptions& options, const S1Architecture& arch) {
    IDict config = make_dict();
    {
        IDict train = make_dict();
        put(train, "seed", IValue(static_cast<std::int64_t>(options.seed)));
        put(train, "epochs", IValue(static_cast<std::int64_t>(options.epochs)));
        put(train, "batch_size", IValue(static_cast<std::int64_t>(options.batch)));
        put(train, "if_dpo", IValue(options.dpo));
        put(train, "save_every_n_epoch", IValue(static_cast<std::int64_t>(options.full_ckpt_every_epochs)));
        put(train, "precision", IValue(std::string(resolve_train_amp(options.amp,options.cuda).enabled ? "16-mixed" : "32")));
        put(train, "gradient_clip", IValue(options.yaml.gradient_clip.value_or(1.0)));
        put(config, "train", IValue(train));
    }
    {
        IDict optimizer = make_dict();
        put(optimizer, "lr", IValue(options.lr));
        put(optimizer, "lr_init", IValue(options.lr_init));
        put(optimizer, "lr_end", IValue(options.lr_end));
        put(optimizer, "warmup_steps", IValue(options.warmup_steps));
        put(optimizer, "decay_steps", IValue(options.decay_steps));
        put(config, "optimizer", IValue(optimizer));
    }
    {
        IDict data = make_dict();
        put(data, "max_eval_sample", IValue(static_cast<std::int64_t>(options.yaml.max_eval_samples.value_or(8))));
        put(data, "max_sec", IValue(options.max_sec ? static_cast<std::int64_t>(*options.max_sec) : arch.max_sec));
        put(data, "num_workers", IValue(static_cast<std::int64_t>(options.data_workers)));
        put(data, "pad_val", IValue(options.yaml.pad_value ? int64_t(*options.yaml.pad_value) : arch.pad_val));
        put(config, "data", IValue(data));
    }
    {
        IDict model = make_dict();
        put(model, "vocab_size", IValue(arch.vocab_size));
        put(model, "phoneme_vocab_size", IValue(arch.phoneme_vocab_size));
        put(model, "embedding_dim", IValue(arch.embedding_dim));
        put(model, "hidden_dim", IValue(arch.hidden_dim));
        put(model, "head", IValue(options.yaml.heads ? int64_t(*options.yaml.heads) : arch.head));
        put(model, "linear_units", IValue(options.yaml.linear_units ? int64_t(*options.yaml.linear_units) : arch.linear_units));
        put(model, "n_layer", IValue(arch.n_layer));
        put(model, "dropout", IValue(options.yaml.embedding_dropout.value_or(arch.dropout)));
        put(model, "EOS", IValue(arch.eos));
        put(model, "random_bert", IValue(options.yaml.random_bert ? int64_t(*options.yaml.random_bert) : arch.random_bert));
        put(config, "model", IValue(model));
    }
    {
        IDict inference = make_dict();
        put(inference, "top_k", IValue(static_cast<std::int64_t>(options.yaml.inference_top_k.value_or(15))));
        put(config, "inference", IValue(inference));
    }
    return IValue(config);
}

}  // namespace

// ============================================================================
// 六、训练入口
// ============================================================================
// 业务层 ScaledAdamOptions -> 后端私有 ScaledAdamConfig（字段一一对应）。
ScaledAdamConfig backend_scaled_adam_config(const ScaledAdamOptions& options) {
    ScaledAdamConfig config;
    config.lr = options.lr;
    config.beta1 = options.beta1;
    config.beta2 = options.beta2;
    config.clipping_scale = options.clipping_scale;
    config.scalar_lr_scale = options.scalar_lr_scale;
    config.eps = options.eps;
    config.param_min_rms = options.param_min_rms;
    config.param_max_rms = options.param_max_rms;
    config.scalar_max = options.scalar_max;
    config.size_update_period = options.size_update_period;
    config.clipping_update_period = options.clipping_update_period;
    return config;
}

static int run_rank(const S1FinetuneOptions& options, const TrainingControl& control, const TrainingRank& rank,
                    const PublicationHooks& hooks) {
    // Profiling can switch the dropout execution plan after warm-up. Keep the
    // same random draws when the next epoch starts in a fresh training process.
    torch::jit::GraphOptimizerEnabledGuard graph_optimizer(false);
    if (control.stop.stop_requested()) return kTrainingCancelled;
    control.notify({.stage = TrainingStage::Loading, .epochs = options.epochs});
    gsv::model::initialize();
    const torch::Device device = rank.device;
    if (options.cuda && !torch::cuda::is_available()) {
        gsv::log::error("请求 CUDA，但当前驱动/显卡不可用");
        return 1;
    }
    if (options.accumulation_steps <= 0) {
        gsv::log::error("accumulation_steps 必须为正（当前 {}）", options.accumulation_steps);
        return 1;
    }

    // ---- 0) ScaledAdam API 自测（每次训练毫秒级，失败直接中止）----
    gsv::log::section("S1 训练：ScaledAdam API 自测");
    if (!run_scaled_adam_selftest()) {
        gsv::log::error("ScaledAdam set_lr / state / load_state 自测失败，中止训练");
        return 1;
    }
    torch::manual_seed(static_cast<std::uint64_t>(options.seed));
    // 官方 s1_train.py:94 seed_everything 在 Python 里种所有设备；LibTorch manual_seed 只种 CPU。
    if (options.cuda && torch::cuda::is_available()) {
        torch::cuda::manual_seed_all(static_cast<std::uint64_t>(options.seed));
    }
    std::mt19937 rng(static_cast<std::uint32_t>(options.seed));

    std::vector<Sample> samples = load_samples(options.features_dir);
    if (control.stop.stop_requested()) return kTrainingCancelled;
    if (samples.empty()) {
        gsv::log::error("训练样本为空");
        return 1;
    }
    std::vector<std::size_t> train_indices;
    std::vector<std::size_t> val_indices;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        (samples[i].validation ? val_indices : train_indices).push_back(i);
    }
    gsv::log::plain("== S1 微调：样本 {}（train {} / val {}）device={} ==", samples.size(), train_indices.size(),
                    val_indices.size(), options.cuda ? "cuda" : "cpu");
    fs::create_directories(options.out_dir);

    // ---- AMP（官方 s1_train.py:123 Trainer(precision="16-mixed")）----
    // S1 优化器是本工程手写的 ScaledAdam（不是 torch::optim::Optimizer），
    // GradScaler 的 unscale / skip-step 由训练循环显式处理（见 should_step 分支）。
    // 决策必须在加载训练图之前：CUDA+AMP 时要优先加载 half-safe 图（Wave2）。
    const AmpResolution amp = resolve_train_amp(options.amp, options.cuda);
    if (!amp.enabled && options.amp == AmpMode::On) {
        gsv::log::warn("AMP: {}", amp.reason);
    } else {
        gsv::log::plain("AMP: {}（{}）", amp.enabled ? "on" : "off", amp.reason);
    }
    GradScaler scaler(amp.enabled);

    // ---- 训练图选择（Wave2）：CUDA+AMP 优先 s1_train_fwd_half.pt（half-safe），缺失回退 fp32 图 ----
    const TrainGraphResolution graph = resolve_train_graph(options.train_models, "s1_train_fwd", amp.enabled);
    if (graph.half_safe) {
        gsv::log::plain("[graph] AMP 使用 half-safe 训练图：{}（fp32 数值与原图逐位一致，"
                        "掩码常量改为 fp16 可表示值、SDPA 掩码 dtype 跟随 q）",
                        gsv::utf8::to_utf8(graph.path));
    } else if (graph.missing) {
        gsv::log::warn("[graph] 未找到 CUDA+AMP 的 half-safe 训练图 {}，回退 fp32 图 {} 并在首次 autocast "
                       "前向失败时自动回退 fp32（Wave1 行为）",
                       gsv::utf8::to_utf8(options.train_models / "s1_train_fwd_half.pt"),
                       gsv::utf8::to_utf8(graph.path));
    } else {
        gsv::log::plain("[graph] 使用 fp32 训练图：{}", gsv::utf8::to_utf8(graph.path));
    }
    gsv::model::ScriptModule module = gsv::model::ScriptModule::load(graph.path);
    if (options.yaml.from_yaml) {
        const auto core = module.module().attr("model").toModule();
        const auto differs = [&](const std::optional<int>& value, const char* attribute) {
            return value && *value != core.attr(attribute).toInt();
        };
        if (options.pretrained.empty() || differs(options.yaml.hidden_dim, "model_dim") ||
            differs(options.yaml.embedding_dim, "model_dim") || differs(options.yaml.layers, "num_layers") ||
            differs(options.yaml.vocab, "vocab_size") || differs(options.yaml.phone_vocab, "phoneme_vocab_size") ||
            differs(options.yaml.eos, "EOS")) {
            S1ArchitectureConfig architecture;
            architecture.heads = options.yaml.heads;
            architecture.vocab = options.yaml.vocab;
            architecture.phone_vocab = options.yaml.phone_vocab;
            architecture.embedding_dim = options.yaml.embedding_dim;
            architecture.hidden_dim = options.yaml.hidden_dim;
            architecture.layers = options.yaml.layers;
            architecture.eos = options.yaml.eos;
            initialize_s1_architecture(module.module(), architecture);
        }
    }
    const auto semantic_pad=options.yaml.pad_value.value_or(kSemanticPad);
    apply_s1_model_config(module.module(),options.yaml);
    if (!options.pretrained.empty()) gsv::model::GptCheckpoint(options.pretrained).apply_training_weights(module);
    module.module().to(device);
    std::optional<PreferenceForward> preference;
    for (const auto& parameter : module.module().parameters()) {
        control.notify({.stage = TrainingStage::Loading, .device = parameter.device().str()});
        break;
    }
    int train_batch = options.batch;
    if (options.dpo) {
        preference.emplace(module.module());
        train_batch = std::max(1, std::min(options.batch / 2, static_cast<int>(train_indices.size() / 4)));
        gsv::log::plain("S1 DPO beta=0.2，配置批量 {}，实际训练批量 {}", options.batch, train_batch);
    }
    if (control.stop.stop_requested()) return kTrainingCancelled;
    std::vector<Tensor> parameters;
    std::vector<NamedTensor> frozen_parameters;
    std::int64_t frozen_numel = 0;
    for (auto named : module.module().named_parameters()) {
        bool trainable = true;
        if (options.freeze_layers > 0) {
            // 参数名形如 model.h.layers.<i>.xxx；冻结前 freeze_layers 层
            const std::string& name = named.name;
            const std::string key = "model.h.layers.";
            const std::size_t pos = name.find(key);
            if (pos != std::string::npos) {
                const std::size_t start = pos + key.size();
                std::size_t end = start;
                while (end < name.size() && name[end] >= '0' && name[end] <= '9') ++end;
                if (end > start) {
                    const int layer = std::atoi(name.substr(start, end - start).c_str());
                    trainable = layer >= options.freeze_layers;
                }
            }
        }
        named.value.set_requires_grad(trainable);
        if (trainable) {
            parameters.push_back(named.value);
        } else {
            frozen_parameters.push_back(NamedTensor{named.name, named.value});
            frozen_numel += named.value.numel();
        }
    }
    const std::int64_t numel =
        std::accumulate(parameters.begin(), parameters.end(), std::int64_t{0},
                        [](std::int64_t sum, const Tensor& tensor) { return sum + tensor.numel(); });
    gsv::log::plain("参数：{} 个张量可训练 / {:.2f} M 参数（冻结 {} 个 / {:.2f} M）；batch={} epochs={} "
                    "accumulation_steps={} freeze_layers={}",
                    parameters.size(), static_cast<double>(numel) / 1e6, frozen_parameters.size(),
                    static_cast<double>(frozen_numel) / 1e6, options.batch, options.epochs,
                    options.accumulation_steps, options.freeze_layers);

    // ---- 优化器（官方 configure_optimizers：ScaledAdam，lr .01，betas .9/.95，clipping 2.0，period 1000）----
    std::vector<TrainableParameter> trainables;
    trainables.reserve(parameters.size());
    {
        for (auto named : module.module().named_parameters()) {
            if (named.value.requires_grad()) {
                trainables.push_back(TrainableParameter{named.name, named.value});
            }
        }
    }
    // AMP 非有限梯度诊断用（参数名 + 张量，只在 found_inf 时打日志，不参与训练）
    std::vector<std::pair<std::string, Tensor>> diagnostic_parameters;
    diagnostic_parameters.reserve(trainables.size());
    for (const TrainableParameter& trainable : trainables) {
        diagnostic_parameters.emplace_back(trainable.name, trainable.tensor);
    }
    ScaledAdam optimizer(std::move(trainables), backend_scaled_adam_config(scaled_adam_options(options)));

    auto schedule = make_lr_schedule(options);
    if (schedule) {
        gsv::log::plain("学习率：公式档 warmup+cosine（init={:g} peak={:g} end={:g} warmup={} total={}）；"
                        "首个 optimizer step 仍用构造 lr={:g}（官方语义）",
                        options.lr_init, options.lr, options.lr_end, options.warmup_steps, options.decay_steps,
                        options.lr);
    } else {
        gsv::log::plain("学习率：官方仓库 quirk 档（lr_schedulers.py:58 锁定，首个 optimizer step 用 {:g}，"
                        "之后恒为 {:g}）",
                        options.lr, options.lr_quirk);
    }

    std::ofstream report;
    if (rank.index == 0) report.open(options.out_dir / "train_report.txt", std::ios::binary);
    std::optional<rvc::train::TensorBoardEvents> tensorboard;
    if (rank.index == 0) tensorboard.emplace(options.out_dir);
    report << "samples=" << samples.size() << " train=" << train_indices.size()
           << " val=" << val_indices.size() << "\n";
    report << "amp=" << (scaler.enabled() ? "on" : "off") << " amp_mode=" << amp_mode_name(options.amp)
           << " data_workers=" << options.data_workers << "\n";
    report << "graph=" << gsv::utf8::to_utf8(graph.path) << " half_safe=" << (graph.half_safe ? 1 : 0)
           << " graph_fallback_fp32=" << (graph.missing ? 1 : 0) << "\n";
    report << "optimizer=ScaledAdam lr=" << options.lr << " betas=(" << options.beta1 << "," << options.beta2
           << ") clipping_scale=" << (options.clipping_scale.has_value() ? *options.clipping_scale : -1.0)
           << " clipping_update_period=" << options.clipping_update_period
           << " size_update_period=" << options.size_update_period
           << " accumulation_steps=" << options.accumulation_steps << " lr_mode=" << lr_mode_text(options.lr_mode)
           << "\n";
    report << "params_tensors=" << parameters.size() << " numel=" << numel << " batch=" << options.batch
           << " epochs=" << options.epochs << "\n";

    // ---- 续训 ----
    int start_epoch = 0;
    Tensor resumed_cpu_rng, resumed_cuda_rng;
    std::int64_t global_step = 0;
    std::int64_t optimizer_steps = 0;
    std::int64_t scheduler_steps = 0;
    double current_lr = options.lr;
    std::int64_t window_batches = 0;
    double window_loss = 0.0;
    double window_tokens = 0.0;
    optimizer.zero_grad();
    const ResumePlan resume = plan_resume(TrainingKind::S1, options.out_dir, options.resume_from, options.resume);
    if (resume.state == ResumePlan::State::Load) {
            const core::Stopwatch timer;
            gsv::log::plain("续训：加载 {} ...", gsv::utf8::to_utf8(resume.path));
            S1Checkpoint checkpoint;
            if (resume.format == ResumeFormat::LightningS1) {
                auto source = read_lightning_s1(resume.path,module.module(),optimizer.parameters());
                checkpoint.epoch_done = source.epochs;
                checkpoint.global_step = source.batches;
                checkpoint.optimizer_steps = source.updates;
                checkpoint.scheduler_steps = source.scheduler_steps;
                checkpoint.lr = source.lr;
                checkpoint.lr_mode = lr_mode_text(options.lr_mode);
                checkpoint.accumulation_steps = options.accumulation_steps;
                checkpoint.optimizer = std::move(source.optimizer);
                checkpoint.grad_scale = source.grad_scale;
                checkpoint.growth_tracker = source.growth_tracker;
                checkpoint.scaled = source.scaled;
                for (const auto& p : module.module().named_parameters()) {
                    checkpoint.parameter_names.push_back(p.name);
                    put(checkpoint.model,p.name,source.model.at(p.name));
                }
                gsv::log::info("已读取 Lightning S1 训练断点 {}",gsv::utf8::to_utf8(resume.path));
            } else checkpoint = load_s1_checkpoint(resume.path);
            const std::vector<NamedTensor> current_parameters = named_parameters(module.module());
            if (checkpoint.parameter_names.size() != current_parameters.size()) {
                throw std::runtime_error("ckpt 参数个数（" + std::to_string(checkpoint.parameter_names.size()) +
                                         "）与当前模块（" + std::to_string(current_parameters.size()) + "）不一致");
            }
            for (std::size_t index = 0; index < current_parameters.size(); ++index) {
                if (checkpoint.parameter_names[index] != current_parameters[index].name) {
                    throw std::runtime_error("ckpt 参数名第 " + std::to_string(index) + " 项不一致: ckpt '" +
                                             checkpoint.parameter_names[index] + "' vs 当前 '" +
                                             current_parameters[index].name + "'");
                }
            }
            if (checkpoint.lr_mode != lr_mode_text(options.lr_mode)) {
                gsv::log::warn("ckpt 的 lr_mode={} 与当前 lr_mode={} 不一致（继续，按当前模式）", checkpoint.lr_mode,
                               lr_mode_text(options.lr_mode));
            }
            if (checkpoint.accumulation_steps != options.accumulation_steps) {
                gsv::log::warn("ckpt 的 accumulation_steps={} 与当前 {} 不一致", checkpoint.accumulation_steps,
                               options.accumulation_steps);
            }
            load_model_dict(module.module(), checkpoint.model, "ckpt.model");
            optimizer.load_state(checkpoint.optimizer);
            resumed_cpu_rng = checkpoint.cpu_rng_state;
            resumed_cuda_rng = checkpoint.cuda_rng_state;
            window_batches = checkpoint.window_batches;
            window_loss = checkpoint.window_loss;
            window_tokens = checkpoint.window_tokens;
            if (checkpoint.scaled && scaler.enabled())
                scaler.restore_scale(static_cast<float>(checkpoint.grad_scale), checkpoint.growth_tracker);
            const double restored_scale = scaler.enabled() ? scaler.scale_value() : 1.0;
            for (const auto& parameter : current_parameters) {
                if (const auto* value = find_key(checkpoint.gradients, parameter.name)) {
                    auto grad = value->toTensor();
                    if (grad.sizes() != parameter.tensor.sizes())
                        throw std::runtime_error("S1 续训梯度形状不一致: " + parameter.name);
                    if (parameter.tensor.requires_grad()) {
                        if (restored_scale != checkpoint.grad_scale)
                            grad = grad.to(torch::kFloat32) * (restored_scale / checkpoint.grad_scale);
                        parameter.tensor.mutable_grad() = grad.to(parameter.tensor.options());
                    }
                }
            }
            start_epoch = static_cast<int>(checkpoint.epoch_done);
            global_step = checkpoint.global_step;
            optimizer_steps = checkpoint.optimizer_steps;
            scheduler_steps = checkpoint.scheduler_steps;
            current_lr = checkpoint.lr;
            optimizer.set_lr(current_lr);
            if (!rng_from_string(rng, checkpoint.rng_state)) {
                gsv::log::warn("ckpt 里没有可用的 RNG 状态，继续用 seed={} 重新初始化", options.seed);
            }
            report << "resume_from=" << gsv::utf8::to_utf8(resume.path) << " epoch_done=" << start_epoch
                   << " global_step=" << global_step << " optimizer_steps=" << optimizer_steps
                   << " scheduler_steps=" << scheduler_steps << " lr=" << current_lr << "\n";
            gsv::log::plain("续训：epoch_done={} global_step={} optimizer_steps={} scheduler_steps={} lr={:g}（{:.2f}s）",
                            start_epoch, global_step, optimizer_steps, scheduler_steps, current_lr, timer.elapsed());
    } else if (resume.state == ResumePlan::State::NotFound) {
        gsv::log::plain("续训：{} 下没有 s1_ckpt_e*.pt，从头开始", gsv::utf8::to_utf8(options.out_dir));
    }
    // 公式档：按已发生的 scheduler.step() 次数重放，恢复 _current_step（幂等，40k 步也只是几十万次浮点）
    if (schedule.has_value()) {
        for (std::int64_t step = 0; step < scheduler_steps; ++step) {
            schedule->step();
        }
        gsv::log::info("公式档调度重放 {} 步，current_step={}", scheduler_steps, schedule->current_step());
    }

    const auto eval_split = [&](const char* tag) {
        if (val_indices.empty()) {
            return std::pair<double, double>{0.0, 0.0};
        }
        switch_mode(module.module(), false, "验证集前切 eval()");
        const torch::NoGradGuard no_grad;
        double loss_sum = 0.0;
        double tokens = 0.0;
        double acc_sum = 0.0;
        int batches = 0;
        for (std::size_t start = 0; start < val_indices.size(); start += static_cast<std::size_t>(options.batch)) {
            if (control.stop.stop_requested()) break;
            const std::size_t stop = std::min(val_indices.size(), start + static_cast<std::size_t>(options.batch));
            std::vector<std::size_t> indices(val_indices.begin() + static_cast<std::ptrdiff_t>(start),
                                             val_indices.begin() + static_cast<std::ptrdiff_t>(stop));
            Batch batch = make_batch(samples, indices, device,semantic_pad);
            // 验证与训练同精度口径（官方无独立 val；自加 val 用 autocast 保持与 train loss 可比）
            const ScopedAmpAutocast autocast(scaler.enabled());
            const std::vector<Tensor> outputs = forward_once(module.module(), batch);
            loss_sum += outputs[0].item<double>();
            acc_sum += outputs[1].item<double>();
            tokens += static_cast<double>(batch.tokens);
            ++batches;
        }
        const double loss_per_token = loss_sum / std::max(1.0, tokens);
        const double acc = acc_sum / std::max(1, batches);
        gsv::log::plain("[val {}] loss/token={:.6f} acc={:.4f}", tag, loss_per_token, acc);
        report << "val " << tag << ": loss_per_token=" << loss_per_token << " acc=" << acc << "\n";
        return std::pair<double, double>{loss_per_token, acc};
    };

    // ---- train()/eval() 数值验证（官方 S2 有 DiT dropout 0.1；S1 图取决于 s1v3 config dropout）----
    if (options.verify_train_mode && !train_indices.empty()) {
        switch_mode(module.module(), true, "训练前 mode 验证：先切 train()");
        const DropoutProbe dropout_probe = probe_dropout_modules(module.module());
        switch_mode(module.module(), true, "训练前 mode 验证：恢复 train()");
        gsv::log::plain("[mode] dropout 子模块 {} 个（p>0 的 {} 个，max p={:g}）；{} -> {}", dropout_probe.total,
                        dropout_probe.positive, dropout_probe.max_p, dropout_probe.detail,
                        dropout_probe.switch_ok ? "train/eval 切换生效" : "切换异常/未执行");
        report << "mode_verify_dropout: total=" << dropout_probe.total << " positive=" << dropout_probe.positive
               << " max_p=" << dropout_probe.max_p << " probed=" << dropout_probe.probed
               << " switch_ok_count=" << dropout_probe.switch_ok_count
               << " switch_ok=" << (dropout_probe.switch_ok ? 1 : 0)
               << " worst_eval_input_diff=" << dropout_probe.worst_eval_input_diff
               << " min_train_changed_fraction=" << dropout_probe.min_train_changed_fraction << "\n";
        const std::size_t probe_index = train_indices.front();
        Batch probe = make_batch(samples, {probe_index}, device,semantic_pad);
        switch_mode(module.module(), false, "训练前 mode 验证（eval 侧）");
        const auto eval_result = forward_no_grad(module.module(), probe);
        switch_mode(module.module(), true, "训练前 mode 验证（train 侧）");
        const auto train_result = forward_no_grad(module.module(), probe);
        const double tokens = static_cast<double>(std::max<std::int64_t>(1, probe.tokens));
        const double delta = std::abs(train_result.first - eval_result.first) / tokens;
        gsv::log::plain("[mode] 验证 batch（{}，{} token）：eval loss/token={:.6f} / train loss/token={:.6f}，"
                        "|delta|={:.3e} -> {}",
                        samples[probe_index].name, probe.tokens, eval_result.first / tokens,
                        train_result.first / tokens, delta,
                        delta > 0.0 ? "train/eval 有数值差异（dropout 生效）"
                                    : "train/eval 数值一致（该图 dropout p=0，符合 s1v3 config；切换本身由 is_training 生效）");
        report << "mode_verify: eval_loss_per_token=" << (eval_result.first / tokens)
               << " train_loss_per_token=" << (train_result.first / tokens) << " delta=" << delta << "\n";
        switch_mode(module.module(), true, "训练开始前确认 train 模式");
    }

    core::Stopwatch timer;
    BestTracker best_tracker;
    std::optional<IValue> half_config;
    const S1PublicationPolicy publication_policy{
        .out_dir = options.out_dir,
        .experiment_name = options.experiment_name,
        .version = options.version,
        .save_full_ckpt = options.save_full_ckpt,
        .save_half_ckpt = options.save_half_ckpt,
        .save_snapshots = options.save_snapshots,
        .keep_latest_ckpt = options.keep_latest_ckpt,
        .full_ckpt_every_epochs = options.full_ckpt_every_epochs,
        .freeze_layers = options.freeze_layers,
    };
    // Upstream S1 trains all layers. Native-only frozen-layer runs retain their
    // reduced optimizer checkpoint because the upstream optimizer expects all parameters.
    const bool save_lightning = s1_lightning_enabled(publication_policy.save_full_ckpt, publication_policy.freeze_layers);
    if (options.save_half_ckpt || save_lightning) {
        std::string config_source;
        auto architecture = load_s1_architecture(options, config_source);
        const auto core = module.module().attr("model").toModule();
        architecture.vocab_size = core.attr("vocab_size").toInt();
        architecture.phoneme_vocab_size = core.attr("phoneme_vocab_size").toInt();
        architecture.hidden_dim = core.attr("model_dim").toInt();
        architecture.embedding_dim = core.attr("ar_text_embedding").toModule().attr("word_embeddings")
            .toModule().attr("weight").toTensor().size(1);
        architecture.n_layer = core.attr("num_layers").toInt();
        architecture.head = core.attr("num_head").toInt();
        architecture.eos = core.attr("EOS").toInt();
        half_config = build_s1_config(options, architecture);
        gsv::log::info("半精度推理 ckpt 的 config：架构字段来源 = {}；train/optimizer = 本次训练超参", config_source);
    }

    rank.initialize(parameters);
    // The optional mode probes can draw random numbers. Resume from the generator
    // positions recorded after the last epoch, immediately before drawing training samples.
    if (!rank.group) {
        auto cpu_generator = at::globalContext().defaultGenerator(at::kCPU);
        if (resumed_cpu_rng.defined()) cpu_generator.set_state(resumed_cpu_rng);
        if (device.is_cuda() && resumed_cuda_rng.defined()) {
            auto cuda_generator = at::globalContext().defaultGenerator(device);
            cuda_generator.set_state(resumed_cuda_rng);
        }
    }
    double previous_lr = scheduler_steps == 0 ? options.lr_init : scheduler_steps == 1 ? options.lr : current_lr;
    // R07：本次运行的有效更新数 = 结束时 optimizer_steps - 续训恢复的 optimizer_steps（续训只
    // 比较本次新增更新）；被 AMP GradScaler 跳过的更新单独计数；window_batches 是已累积但尚未
    // step 的 batch 数（含续训恢复的待累积梯度）。
    const std::int64_t resumed_optimizer_steps = optimizer_steps;
    const std::int64_t resumed_global_batches = global_step;
    std::int64_t run_skipped_updates = 0;
    bool update_preflight_logged = false;
    const auto run_effective_updates = [&] { return optimizer_steps - resumed_optimizer_steps; };
    for (int epoch = start_epoch; epoch < options.epochs; ++epoch) {
        const auto initial_scheduler_steps = scheduler_steps;
        if (control.stop.stop_requested()) return kTrainingCancelled;
        std::vector<std::int64_t> semantic_lengths;
        if (rank.group) {
            rank.seed_device(static_cast<std::uint64_t>(options.seed) + epoch);
            rng.seed(static_cast<std::uint32_t>(options.seed) + epoch + static_cast<std::uint32_t>(rank.index));
            semantic_lengths.reserve(samples.size());
            for (const auto& sample : samples) semantic_lengths.push_back(sample.semantic.numel());
        }
        const auto epoch_plan = s1_batches(train_indices, semantic_lengths, train_batch, epoch,
            {rank.index, rank.group ? rank.group->size() : 1}, rng);
        if (!update_preflight_logged) {
            update_preflight_logged = true;
            // R07 预检：按本轮 batch 数、累积步数与剩余步数上限估算本次更新次数；预计为 0 时提前告警。
            const S1UpdateOutcome forecast = plan_s1_updates(S1UpdatePlan{
                .epochs_remaining = static_cast<std::int64_t>(options.epochs - epoch),
                .batches_per_epoch = static_cast<std::int64_t>(epoch_plan.size()),
                .accumulation_steps = options.accumulation_steps,
                .max_steps = options.max_steps,
                .batches_before = global_step});
            if (forecast.effective_updates == 0) {
                gsv::log::warn("预检：按每轮 {} 个 batch、accumulation_steps={}、max_steps={}，本次训练预计不会产生任何有效参数更新（可处理 {} 个 batch，结束时待累积 {} 个）；结束时不会发布可交付推理权重/最终模型",
                               epoch_plan.size(), options.accumulation_steps, options.max_steps,
                               forecast.batches_processed, forecast.pending_gradients);
            }
        }
        switch_mode(module.module(), true, "epoch " + std::to_string(epoch + 1) + " 训练");
        const bool parallel_load = options.data_workers > 0 && epoch_plan.size() > 1;
        BatchPrefetcher<Batch> prefetcher;
        if (parallel_load) {
            prefetcher.start(epoch_plan.size(), options.data_workers, [&](std::size_t index) {
                return make_batch(samples, epoch_plan[index], torch::Device(torch::kCPU),semantic_pad);
            });
        }
        double epoch_loss = 0.0;
        double epoch_acc = 0.0;
        double epoch_tokens = 0.0;
        int batches = 0;
        int epoch_batches = 0;  // 官方 batch_idx（epoch 内 0 基）
        double first_window_loss_per_token = 0.0;
        double last_window_loss_per_token = 0.0;
        const auto submit = [&](voc::compute::Batch request) -> voc::compute::Metrics {
            const auto batch_index = request.index;
            Batch batch = parallel_load ? move_batch_to(prefetcher.get(batch_index), device)
                                        : make_batch(samples, epoch_plan[batch_index], device,semantic_pad);
            std::vector<Tensor> outputs;
            const auto run_forward = [&](bool autocast) {
                const ScopedAmpAutocast scope(autocast);
                return preference ? (*preference)(batch, rng) : forward_once(module.module(), batch);
            };
            // 官方 precision="16-mixed"：autocast 只包 forward，backward 在 autocast 外。
            // 与 S2 相同：训练图不兼容 autocast（图内 fp32 常量溢出）时自动回退 fp32 并 warn。
            if (scaler.enabled()) {
                bool failed = false;
                try {
                    outputs = run_forward(true);
                } catch (const std::exception& error) {
                    gsv::log::warn("AMP: autocast 前向失败（训练图不兼容），自动回退 fp32 继续训练：{}", error.what());
                    failed = true;
                }
                if (rank.any(failed)) {
                    if (window_batches > 0 && rank.any(scaler.unscale(parameters))) {
                        optimizer.zero_grad();
                        window_loss = window_tokens = 0;
                        window_batches = 0;
                    }
                    scaler.disable();
                    outputs = run_forward(false);
                }
            } else {
                outputs = run_forward(false);
            }
            const Tensor loss = outputs[0];
            const double loss_value = loss.item<double>();
            const double acc_value = outputs[1].item<double>();
            if (preference) {
                report << "dpo batch=" << batch.semantic.size(0) << " ce=" << outputs[2].item<double>()
                       << " preference_loss=" << outputs[3].item<double>() << "\n";
            }
            // 官方 GradScaler.scale(loss).backward()
            scaler.scale(loss).backward();
            ++global_step;
            ++batches;
            ++epoch_batches;
            epoch_loss += loss_value;
            epoch_acc += acc_value;
            epoch_tokens += static_cast<double>(batch.tokens);
            window_loss += loss_value;
            window_tokens += static_cast<double>(batch.tokens);
            ++window_batches;
            const double batch_loss_per_token = loss_value / static_cast<double>(std::max<std::int64_t>(1, batch.tokens));
            report << "step " << global_step << " loss_sum=" << loss_value
                   << " loss_per_token=" << batch_loss_per_token << " acc=" << acc_value << "\n";
            if (tensorboard) tensorboard->write(global_step, std::array{
                rvc::train::TrainingScalar{"total_loss_step", loss_value},
                rvc::train::TrainingScalar{"top_3_acc_step", acc_value},
            });
            if (std::max(1, options.log_every) > 0 && global_step % std::max(1, options.log_every) == 0) {
                gsv::log::plain("[batch {}] epoch_batch_idx={} loss/token={:.6f} acc={:.4f} lr={:g} ({:.1f}s)",
                                global_step, epoch_batches - 1, batch_loss_per_token, acc_value, current_lr,
                                timer.elapsed());
            }
            // 官方 t2s_lightning_module.py:54：if batch_idx > 0 and batch_idx % 4 == 0: step
            const bool should_step = request.update != voc::compute::Update::Accumulate;
            if (should_step) {
                const double window_loss_per_token =
                    window_loss / std::max(1.0, window_tokens);
                // AMP：先反缩放并检查 inf/nan（发现则跳过本次 ScaledAdam step）
                rank.gradients(parameters);
                const bool found_inf = scaler.unscale(parameters);
                const double grad_norm =
                    found_inf ? std::numeric_limits<double>::quiet_NaN() : total_grad_norm(parameters);
                if (optimizer_steps == 0) {
                    first_window_loss_per_token = window_loss_per_token;
                }
                last_window_loss_per_token = window_loss_per_token;
                const double lr_before = current_lr;
                if (found_inf) {
                    const std::vector<std::string> bad =
                        find_non_finite_gradients(diagnostic_parameters);
                    std::string bad_names;
                    for (const std::string& name : bad) {
                        if (!bad_names.empty()) bad_names += ", ";
                        bad_names += name;
                    }
                    gsv::log::warn("[optstep 跳过] AMP GradScaler 检测到非有限梯度（scale 将减半）；"
                                   "首个非有限梯度参数：{}（共记 {} 个）",
                                   bad_names.empty() ? "(未定位)" : bad_names, bad.size());
                    ++run_skipped_updates;
                } else {
                    optimizer.step();
                    ++optimizer_steps;
                }
                scaler.update();
                optimizer.zero_grad();
                const double lr_after = next_learning_rate(options, schedule);
                ++scheduler_steps;
                previous_lr = current_lr;
                optimizer.set_lr(lr_after);
                current_lr = lr_after;
                gsv::log::plain("[optstep {}] epoch {} epoch_batch_idx {} window={} batch：loss/token={:.6f} "
                                "grad_norm={:.6f} lr {:.6g} -> {:.6g} clip_scale={:g} ({:.1f}s)",
                                optimizer_steps, epoch + 1, epoch_batches - 1, window_batches,
                                window_loss_per_token, grad_norm, lr_before, lr_after,
                                optimizer.last_clipping_scale(), timer.elapsed());
                report << "optstep " << optimizer_steps << " epoch=" << (epoch + 1)
                       << " epoch_batch_idx=" << (epoch_batches - 1) << " window_batches=" << window_batches
                       << " loss_per_token=" << window_loss_per_token << " grad_norm=" << grad_norm
                       << " lr_before=" << lr_before << " lr_after=" << lr_after
                       << " clip_scale=" << optimizer.last_clipping_scale() << "\n";
                window_loss = 0.0;
                window_tokens = 0.0;
                window_batches = 0;
            }
            return {.loss = batch_loss_per_token};
        };
        const auto progress = [&](std::size_t batch_index, const voc::compute::Metrics& metrics) {
            control.notify({.stage = TrainingStage::Batch, .epoch = epoch + 1, .epochs = options.epochs,
                            .batch = batch_index + 1, .batches = epoch_plan.size(),
                            .global_step = global_step, .loss = metrics.loss,
                            .effective_updates = run_effective_updates(),
                            .skipped_updates = run_skipped_updates,
                            .pending_gradients = window_batches});
        };
        const auto result = voc::compute::run_epoch(
            {epoch_plan.size(), global_step, options.max_steps, options.accumulation_steps}, control.stop, submit, progress);
        if (result == voc::compute::EpochEnd::Cancelled) return kTrainingCancelled;
        if (result == voc::compute::EpochEnd::Failed) return 1;
        const bool stop = result == voc::compute::EpochEnd::Limit;
        // Lightning resets batch_idx each epoch but zeroes gradients only after a step.
        // Keep a common pending gradient on every rank so a leader checkpoint can resume it.
        if (window_batches > 0) rank.gradients(parameters);
        if (control.stop.stop_requested()) return kTrainingCancelled;
        auto val = rank.index == 0 ? eval_split(("epoch" + std::to_string(epoch + 1)).c_str())
                                   : std::pair<double,double>{0.0,0.0};
        val.first = rank.leader_value(val.first);
        val.second = rank.leader_value(val.second);
        if (control.stop.stop_requested()) return kTrainingCancelled;
        TrainingProgress publication{.stage = TrainingStage::Saving, .epoch = epoch + 1, .epochs = options.epochs,
                                     .global_step = global_step,
                                     .effective_updates = run_effective_updates(),
                                     .skipped_updates = run_skipped_updates,
                                     .pending_gradients = window_batches};
        control.notify(publication);
        const double train_loss_per_token = epoch_loss / std::max(1.0, epoch_tokens);
        const double train_acc = epoch_acc / std::max(1, batches);
        if (tensorboard) tensorboard->write(global_step, std::array{
            rvc::train::TrainingScalar{"total_loss_epoch", epoch_loss / std::max(1, batches)},
            rvc::train::TrainingScalar{"top_3_acc_epoch", train_acc},
            rvc::train::TrainingScalar{"lr", current_lr},
        });
        gsv::log::plain("[epoch {}] train loss/token={:.6f} acc={:.4f} | val loss/token={:.6f} acc={:.4f} "
                        "| optsteps={} lr={:g} ({:.1f}s)",
                        epoch + 1, train_loss_per_token, train_acc, val.first, val.second, optimizer_steps,
                        current_lr, timer.elapsed());
        report << "epoch " << (epoch + 1) << ": train_loss_per_token=" << train_loss_per_token
               << " train_acc=" << train_acc << " val_loss_per_token=" << val.first << " val_acc=" << val.second
               << " optstep_count=" << optimizer_steps << " lr=" << current_lr << "\n";
        if (optimizer_steps > 0) {
            report << "loss_window: first=" << first_window_loss_per_token
                   << " last=" << last_window_loss_per_token << "\n";
        }
        const std::int64_t epoch_done = static_cast<std::int64_t>(epoch) + 1;
        const bool improved = best_tracker.observe(!val_indices.empty(), val.first);
        const S1EpochPlan artifact_plan = plan_s1_epoch(publication_policy, S1EpochFacts{
            .epoch_done = epoch_done,
            .global_step = global_step,
            .scheduler_steps = scheduler_steps,
            .leader = rank.index == 0,
            .has_validation = !val_indices.empty(),
            .validation_improved = improved,
        });
        // R07：只有本次运行已发生至少一次有效参数更新，才发布可交付推理权重（TorchScript 快照、
        // best、半精度推理 ckpt/共享权重）；全量训练断点仍保存，但零更新时只作诊断断点。
        const bool deliverable_update = run_effective_updates() > 0;
        if (artifact_plan.snapshot && deliverable_update) {
            switch_mode(module.module(), false, "保存 TorchScript 快照前切 eval()");
            const fs::path& snapshot = *artifact_plan.snapshot;
            publish_training_file(snapshot, [&](std::ostream& stream) { module.module().save(stream); });
            gsv::log::info("已保存 {}", gsv::utf8::to_utf8(snapshot));
        }
        if (improved && deliverable_update) {
            switch_mode(module.module(), false, "保存 s1_best.pt 前切 eval()");
            if (artifact_plan.best) {
                publish_training_file(*artifact_plan.best, [&](std::ostream& stream) { module.module().save(stream); });
            }
        }
        // ---- 全量 ckpt（含 optimizer，可续训）；门控/命名由 plan_s1_epoch 决定 ----
        if (artifact_plan.full_checkpoint) {
            switch_mode(module.module(), false, "保存 ckpt 前切 eval()");
            S1Checkpoint checkpoint;
            checkpoint.epoch_done = epoch_done;
            checkpoint.global_step = global_step;
            checkpoint.optimizer_steps = optimizer_steps;
            checkpoint.scheduler_steps = scheduler_steps;
            checkpoint.lr_mode = lr_mode_text(options.lr_mode);
            checkpoint.lr = current_lr;
            checkpoint.accumulation_steps = options.accumulation_steps;
            checkpoint.seed = options.seed;
            checkpoint.rng_state = rng_to_string(rng);
            if (!rank.group) {
                checkpoint.cpu_rng_state = at::globalContext().defaultGenerator(at::kCPU).get_state();
                if (device.is_cuda()) checkpoint.cuda_rng_state = at::globalContext().defaultGenerator(device).get_state();
            }
            checkpoint.window_batches = window_batches;
            checkpoint.window_loss = window_loss;
            checkpoint.window_tokens = window_tokens;
            checkpoint.scaled = scaler.enabled();
            checkpoint.grad_scale = scaler.enabled() ? scaler.scale_value() : 1.0;
            checkpoint.growth_tracker = scaler.growth_tracker();
            for (const NamedTensor& parameter : named_parameters(module.module())) {
                checkpoint.parameter_names.push_back(parameter.name);
            }
            const auto& path = *artifact_plan.full_checkpoint;
            save_s1_checkpoint(path, module.module(), optimizer, checkpoint);
            if (!deliverable_update) {
                // 零有效更新时该断点仅用于诊断/续训排查，不构成可交付产物。
                report << "diagnostic_only=1 reason=no_effective_updates\n";
                gsv::log::warn("本次尚无有效参数更新：{} 仅作诊断断点保存，不发布可交付推理权重",
                               gsv::utf8::to_utf8(path));
            }
            if (artifact_plan.lightning_target) {
                const LightningPublishOptions lightning_options{
                    .out_dir = options.out_dir,
                    .lr = options.lr,
                    .lr_init = options.lr_init,
                    .lr_quirk = options.lr_quirk,
                    .lr_end = options.lr_end,
                    .warmup_steps = options.warmup_steps,
                    .decay_steps = options.decay_steps,
                    .official_quirk = options.lr_mode == S1LrScheduleMode::kOfficialQuirk,
                };
                publish_lightning_s1(lightning_options,module.module(),optimizer,*half_config,
                    {epoch_done,global_step,epoch_batches,scheduler_steps,scheduler_steps-initial_scheduler_steps,
                     current_lr,previous_lr,scaler.enabled(),checkpoint.grad_scale,checkpoint.growth_tracker});
                const LightningCheckpointEvent lightning_event{
                    .target = *artifact_plan.lightning_target,
                    .alias = artifact_plan.lightning_target->parent_path() / "last.ckpt",
                    .prune_old = artifact_plan.prune_lightning_after,
                };
                if (hooks.lightning_checkpoint_saved) {
                    hooks.lightning_checkpoint_saved(lightning_event);
                } else {
                    publish_checkpoint_alias(lightning_event.target, lightning_event.alias);
                    if (lightning_event.prune_old) prune_lightning_s1_checkpoints(lightning_event.target);
                }
            }
            publication.checkpoint = path;
            publication.stage = TrainingStage::Published;
            control.notify(publication);
            const SavedCheckpointEvent checkpoint_event{
                .kind = TrainingKind::S1,
                .checkpoint = path,
                .prefix = "s1_ckpt_e",
                .suffix = ".pt",
                .prune_old = artifact_plan.prune_native_after,
            };
            if (hooks.checkpoint_saved) {
                hooks.checkpoint_saved(checkpoint_event);
            } else if (checkpoint_event.prune_old) {
                prune_training_checkpoints(path, "s1_ckpt_e", ".pt");
            }
        }
        if (deliverable_update && artifact_plan.half_checkpoint && artifact_plan.shared_weights && half_config) {
            const auto& weights = *artifact_plan.half_checkpoint;
            const auto& shared_plan = *artifact_plan.shared_weights;
            export_gpt_weights(weights,module.module(),*half_config,"GPT-e"+std::to_string(epoch_done));
            publication.weights=weights;
            publication.stage=TrainingStage::Published;
            const InferenceWeightEvent weight_event{
                .kind = TrainingKind::S1,
                .format = InferenceWeightEvent::Format::GptHalf,
                .local_path = weights,
                .save_weight_dir = options.save_weight_dir,
                .family = shared_plan.family,
                .version = shared_plan.version,
                .filename = shared_plan.filename,
            };
            const auto shared = hooks.publish_weights
                ? hooks.publish_weights(weight_event)
                : publish_inference_weight(weights,options.save_weight_dir,shared_plan.family,shared_plan.version,
                                          shared_plan.filename);
            report << "shared_weights=" << gsv::utf8::to_utf8(shared) << "\n";
            control.notify(publication);
        }
        if (stop) {
            gsv::log::plain("达到 --max-steps {}（已处理 {} 个 batch），提前结束", options.max_steps, global_step);
            break;
        }
        if (best_tracker.should_early_stop(options.early_stop_patience, !val_indices.empty())) {
            gsv::log::plain("早停：val 连续 {} 个 epoch 未改善", best_tracker.epochs_without_improvement());
            break;
        }
    }
    if (control.stop.stop_requested()) return kTrainingCancelled;
    // R07：汇总本次运行的更新统计（续训只比较本次新增的 optimizer.step() 次数），并写入报告供
    // 外层/界面核对“训练完成并交付权重”与“零有效更新仅诊断”的区别。
    const S1UpdateOutcome update_outcome = summarize_s1_updates(
        global_step - resumed_global_batches, run_effective_updates(), run_skipped_updates, window_batches);
    report << "effective_updates=" << update_outcome.effective_updates
           << " skipped_updates=" << update_outcome.skipped_updates
           << " pending_gradients=" << update_outcome.pending_gradients
           << " planned_updates=" << update_outcome.planned_updates
           << " batches_processed=" << update_outcome.batches_processed << "\n";
    const TrainingProgress final_progress{.stage = TrainingStage::Saving, .epochs = options.epochs,
                                          .global_step = global_step,
                                          .effective_updates = update_outcome.effective_updates,
                                          .skipped_updates = update_outcome.skipped_updates,
                                          .pending_gradients = update_outcome.pending_gradients};
    if (!s1_deliverable_weights_allowed(update_outcome)) {
        // 零次有效参数更新：不发布可交付推理权重/最终模型 s1_finetuned.pt；此前各轮已写出的半精度
        // 推理权重/快照在当轮已跳过，全量训练断点只作诊断用途。返回专门的非零状态并写清原因。
        gsv::log::error("S1 训练结束但本次没有任何有效参数更新（有效更新 0，AMP 跳过 {} 次，待累积 batch {}，处理 batch {}）："
                        "不发布可交付推理权重与最终模型 s1_finetuned.pt，全量训练断点仅作诊断；"
                        "请增加每轮 batch 数/epochs/max_steps，或检查 AMP 初始 scale",
                        update_outcome.skipped_updates, update_outcome.pending_gradients,
                        update_outcome.batches_processed);
        report << "result=no_effective_update\n";
        control.notify(final_progress);
        return kTrainingNoEffectiveUpdate;
    }
    control.notify(final_progress);
    switch_mode(module.module(), false, "保存最终 TorchScript 模块前切 eval()");
    const FinalArtifactPlan final_plan = plan_final_artifacts(TrainingKind::S1, options.out_dir, rank.index == 0,
                                                               control.stop.stop_requested(), update_outcome.effective_updates);
    if (final_plan.finetuned) publish_training_file(*final_plan.finetuned, [&](std::ostream& stream) { module.module().save(stream); });
    report << "final: saved s1_finetuned.pt\n";
    gsv::log::plain("== 完成：{} 个 batch / {} 次 optimizer step（本次有效更新 {}，跳过 {}，待累积 {}），耗时 {:.1f}s，输出 {} ==",
                    global_step, optimizer_steps, update_outcome.effective_updates, update_outcome.skipped_updates,
                    update_outcome.pending_gradients, timer.elapsed(), gsv::utf8::to_utf8(options.out_dir));
    return 0;
}

namespace {
// 业务模块（AmpMode/TrainingControl/kTrainingCancelled/日志）与通用 rank 驱动之间的桥。
struct S1RankHooks {
    bool amp_forced_on(AmpMode mode) const { return mode == AmpMode::On; }
    void disable_amp(S1FinetuneOptions& options) const { options.amp = AmpMode::Off; }
    void log_rank(std::size_t index, std::size_t count, const torch::Device& device) const {
        gsv::log::plain("DDP rank {} / {} · {}", index, count, device.str());
    }
    int cancelled_status() const { return kTrainingCancelled; }
};
}  // namespace

int run_s1_finetune(const S1FinetuneOptions& options, const TrainingControl& control, const PublicationHooks& hooks) {
    if (options.save_half_ckpt) validate_experiment_name(options.experiment_name);
    return run_training_ranks(options,control,[&hooks](const S1FinetuneOptions& local, const TrainingControl& rank_control,
                                                       const TrainingRank& rank) {
        return run_rank(local, rank_control, rank, hooks);
    }, S1RankHooks{});
}

}  // namespace gsv::train
} // extern "C++"
