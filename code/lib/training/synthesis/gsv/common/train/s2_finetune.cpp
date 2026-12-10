// ============================================================================
// gsv_cpp —— src/train/s2_finetune.cpp
//
// S2（SoVITS v5turbo / SynthesizerTrnV3）训练循环。与官方对齐的逐项说明见 hpp 头部；
// 关键参考：
//   GPT-SoVITS/GPT_SoVITS/s2_train_v3.py:170-175  （AdamW lr/betas/eps）
//                                    :240-245、:280  （ExponentialLR(lr_decay) 每 epoch step）
//                                    :307、:333-334   （net_g.train()、grad norm）
//                                    :411-470         （utils.save_checkpoint -> G_*.pth）
//   GPT-SoVITS/GPT_SoVITS/utils.py:23-90            （load_checkpoint / save_checkpoint 的键）
//   GPT-SoVITS/GPT_SoVITS/configs/s2.json           （lr=1e-4 / betas .8,.99 / eps 1e-9 / lr_decay=.999875）
//   预训练 ckpt 的 config: model.p_dropout=0.1（DiT/ref_enc/WN 的 dropout）
// ============================================================================
#include "lib/training/synthesis/gsv/common/train/s2_finetune.hpp"
#include "lib/training/synthesis/gsv/common/train/s2_checkpoint.hpp"

#include <ATen/core/ivalue.h>
#include <c10/util/ScopeExit.h>
#include <torch/csrc/jit/runtime/graph_executor.h>
#include <torch/csrc/jit/serialization/pickle.h>
#include <torch/optim.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/log.hpp"
#include "core/time.hpp"
#include "core/utf8.hpp"
#include "tensorboard_events.hpp"
#include "lib/training/synthesis/gsv/common/train/training_rank.hpp"
#include "model/script_module.hpp"
#include "lib/training/synthesis/gsv/common/train/amp.hpp"
#include "lib/training/synthesis/gsv/common/train/amp_ops.hpp"
#include "lib/training/synthesis/gsv/common/train/batch_prefetch.hpp"
#include "lib/training/synthesis/gsv/common/train/bucket_sampler.hpp"
#include "lib/training/synthesis/gsv/common/train/s2_batch.hpp"
#include "lib/training/synthesis/gsv/common/train/official_data.hpp"
#include "model/sovits_checkpoint.hpp"
#include "model/torch_env.hpp"
#include "rvc/io/value.hpp"

namespace gsv::train {
namespace {

namespace fs = std::filesystem;
using c10::IValue;
using IDict = c10::Dict<c10::IValue, c10::IValue>;
using IList = c10::List<c10::IValue>;
using Tensor = torch::Tensor;

// ============================================================================
// 一、IValue / pickle 小工具（与 s1_finetune.cpp 同一套最小实现；
//     训练产物用 torch::jit::pickle_save 写纯 pickle，Python torch.load / 官方
//     utils.load_checkpoint 可直接读。）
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

void put_any(IDict& dict, const IValue& key, IValue value) {
    dict.insert(key, std::move(value));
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

void save_pickle_file(const fs::path& path, const IValue& value, std::string_view zip_marker = {}) {
    std::vector<char> bytes = torch::jit::pickle_save(value);
    if (!zip_marker.empty()) {
        if (zip_marker.size() != 2 || bytes.size() < 2 || bytes[0] != 'P' || bytes[1] != 'K') {
            throw std::runtime_error("无法写入 S2 LoRA 版本头");
        }
        std::copy(zip_marker.begin(), zip_marker.end(), bytes.begin());
    }
    publish_training_file(path, [&](std::ostream& stream) {
        stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    });
}

IValue config_to_ivalue(const rvc::io::Value& value) {
    switch (value.kind()) {
        case rvc::io::Value::Kind::Null: return {};
        case rvc::io::Value::Kind::Bool: return value.as_bool();
        case rvc::io::Value::Kind::Int: return value.as_int();
        case rvc::io::Value::Kind::Double: return value.as_double();
        case rvc::io::Value::Kind::String: return value.as_string();
        case rvc::io::Value::Kind::List:
        case rvc::io::Value::Kind::Tuple: {
            auto list = make_list();
            for (const auto& item : value.as_sequence()) list.push_back(config_to_ivalue(item));
            return IValue(list);
        }
        case rvc::io::Value::Kind::Dict: {
            auto dict = make_dict();
            for (const auto& [key, item] : value.as_dict()) put(dict, key.as_string(), config_to_ivalue(item));
            return IValue(dict);
        }
        default: throw std::runtime_error("S2 底模 config 含有不支持的值");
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
    if (value.isInt()) {
        return value.toInt();
    }
    if (value.isTensor() && value.toTensor().numel() == 1) {
        return value.toTensor().to(torch::kCPU).to(torch::kLong).item<std::int64_t>();
    }
    throw std::runtime_error(std::string(what) + " 的 '" + std::string(key) + "' 不是整数");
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
using Sample = S2Sample;
using Batch = S2Batch;

struct NamedTensor {
    std::string name;
    Tensor tensor;
};

struct S2LoraProjection {
    torch::jit::Module linear;
    Tensor base_weight;
    Tensor a;
    Tensor b;
};

bool is_lora_projection(std::string_view name) {
    return name.starts_with("cfm.") && (name.ends_with(".to_q") || name.ends_with(".to_k") ||
           name.ends_with(".to_v") || name.ends_with(".to_out.0"));
}

std::vector<S2LoraProjection> initialize_lora(torch::jit::Module& module, int rank,
                                            std::vector<NamedTensor>& parameters) {
    std::vector<S2LoraProjection> projections;
    const torch::NoGradGuard guard;
    for (const auto& named : module.named_modules()) {
        if (!is_lora_projection(named.name)) continue;
        auto weight = named.value.attr("weight").toTensor();
        if (weight.dim() != 2 || rank > std::min(weight.size(0), weight.size(1))) {
            throw std::runtime_error("S2 LoRA 训练图投影与 rank 不兼容: " + named.name);
        }
        const auto bound = 1.0 / std::sqrt(static_cast<double>(weight.size(1)));
        auto a = torch::empty({rank, weight.size(1)}, weight.options()).uniform_(-bound, bound);
        auto b = torch::zeros({weight.size(0), rank}, weight.options());
        a.requires_grad_(true);
        b.requires_grad_(true);
        const auto prefix = "cfm.base_model.model." + named.name.substr(std::string_view("cfm.").size());
        parameters.push_back({prefix + ".lora_A.default.weight", a});
        parameters.push_back({prefix + ".lora_B.default.weight", b});
        projections.push_back({named.value, std::move(weight), std::move(a), std::move(b)});
    }
    if (projections.empty()) throw std::runtime_error("S2 训练图缺少 CFM 注意力投影");
    return projections;
}

class ScopedLoraWeights {
public:
    explicit ScopedLoraWeights(std::vector<S2LoraProjection>& projections) : projections_(projections) {}
    ~ScopedLoraWeights() {
        for (std::size_t i = 0; i < installed_; ++i) {
            auto& p = projections_[i];
            p.linear.setattr("weight", p.base_weight);
        }
    }
    ScopedLoraWeights(const ScopedLoraWeights&) = delete;
    ScopedLoraWeights& operator=(const ScopedLoraWeights&) = delete;

    void install() {
        // PEFT uses alpha/rank = 1 and dropout=0. Materialize the effective linear weight
        // for the scripted forward; autograd keeps the dependency on A and B.
        for (auto& p : projections_) {
            p.linear.setattr("weight", p.base_weight + torch::mm(p.b, p.a));
            ++installed_;
        }
    }

private:
    std::vector<S2LoraProjection>& projections_;
    std::size_t installed_ = 0;
};

std::vector<Sample> load_samples(const fs::path& dir) {
    std::vector<Tensor> flat;
    std::ifstream features(dir / "features.pt",std::ios::binary);
    if (!features) throw std::runtime_error("缺少 S2 features.pt");
    torch::load(flat,features);
    if (flat.size() % 4 != 0) throw std::runtime_error("S2 features.pt 张量数不是 4 的倍数");
    std::ifstream index(dir / "index.tsv", std::ios::binary);
    if (!index) throw std::runtime_error("缺少 index.tsv");
    std::vector<Sample> samples;
    std::string line;
    std::size_t row = 0;
    std::size_t repeat = 1;
    while (std::getline(index, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (row >= flat.size() / 4) throw std::runtime_error("S2 index.tsv 行数与 features.pt 不符");
        const auto fields = split_tabs(line);
        if (fields.size() < 2 || (fields[1] != "1" && fields[1] != "0"))
            throw std::runtime_error("S2 index.tsv 缺少有效的验证集标志");
        Sample s;
        s.ssl = flat[row * 4 + 0];
        s.y = flat[row * 4 + 1];
        s.mel = flat[row * 4 + 2];
        s.text = flat[row * 4 + 3];
        s.validation = fields[1] == "1";
        const auto factor = fields.size() >= 7 ? std::stoul(fields[5]) : 1u;
        if (factor < 1 || factor > 100 || (row && factor != repeat))
            throw std::runtime_error("S2 index.tsv 样本复制次数无效");
        repeat = factor;
        if (fields.size() >= 7) s.bucket_length = std::stoll(fields[6]);
        samples.push_back(std::move(s));
        ++row;
    }
    if (row != flat.size() / 4) throw std::runtime_error("S2 index.tsv 行数与 features.pt 不符");
    samples.reserve(row * repeat);
    for (std::size_t copy = 1; copy < repeat; ++copy)
        for (std::size_t i = 0; i < row; ++i) samples.push_back(samples[i]);
    return samples;
}

}  // namespace

S2Batch collate_s2_samples(const std::vector<S2Sample>& samples, const std::vector<std::size_t>& indices,
                           const torch::Device& device) {
    if (indices.empty()) throw std::invalid_argument("S2 训练批次为空");
    std::vector<std::int64_t> spec_lengths;
    std::int64_t max_ssl = 0;
    std::int64_t max_text = 0;
    for (const auto index : indices) {
        const auto& sample = samples.at(index);
        spec_lengths.push_back(sample.y.size(2));
        max_ssl = std::max(max_ssl, sample.ssl.size(2));
        max_text = std::max(max_text, sample.text.numel());
    }
    // Use the upstream CPU torch sort, including its ordering of tied lengths.
    const auto order = torch::argsort(torch::tensor(spec_lengths), 0, true).contiguous();
    const auto* rows = order.data_ptr<std::int64_t>();
    const auto max_spec = 2 * (spec_lengths[rows[0]] / 2 + 1);
    max_ssl = 2 * (max_ssl / 2 + 1);
    const auto max_mel = 2 * max_spec;
    const std::int64_t b = static_cast<std::int64_t>(indices.size());
    Batch out;
    out.ssl = torch::zeros({b, 768, max_ssl}, torch::dtype(torch::kFloat32).device(device));
    out.y = torch::zeros({b, 1025, max_spec}, torch::dtype(torch::kFloat32).device(device));
    out.mel = torch::zeros({b, 100, max_mel}, torch::dtype(torch::kFloat32).device(device));
    out.text = torch::zeros({b, max_text}, torch::dtype(torch::kLong).device(device));
    out.ssl_lengths = torch::zeros({b}, torch::dtype(torch::kLong).device(device));
    out.y_lengths = torch::zeros({b}, torch::dtype(torch::kLong).device(device));
    out.text_lengths = torch::zeros({b}, torch::dtype(torch::kLong).device(device));
    out.mel_lengths = torch::zeros({b}, torch::dtype(torch::kLong).device(device));
    for (std::int64_t r = 0; r < b; ++r) {
        const Sample& s = samples[indices[static_cast<std::size_t>(rows[r])]];
        const std::int64_t t = s.ssl.size(2);
        const auto spec_len = s.y.size(2);
        const std::int64_t tm = s.mel.size(2);
        const std::int64_t tl = s.text.numel();
        out.ssl.select(0, r).slice(1, 0, t).copy_(s.ssl.select(0, 0));
        out.y.select(0, r).slice(1, 0, spec_len).copy_(s.y.select(0, 0));
        out.mel.select(0, r).slice(1, 0, tm).copy_(s.mel.select(0, 0));
        out.text.select(0, r).slice(0, 0, tl).copy_(s.text);
        out.ssl_lengths[r] = t;
        out.y_lengths[r] = spec_len;
        out.text_lengths[r] = tl;
        out.mel_lengths[r] = tm;
    }
    return out;
}

namespace {

// 数据并行加载路径：worker 线程在 CPU 上组好 batch，主线程搬到设备（数值与直接在设备上建 batch 完全相同）
Batch move_batch_to(Batch batch, const torch::Device& device) {
    if (!device.is_cuda()) return batch;
    batch.ssl = batch.ssl.to(device);
    batch.y = batch.y.to(device);
    batch.mel = batch.mel.to(device);
    batch.text = batch.text.to(device);
    batch.ssl_lengths = batch.ssl_lengths.to(device);
    batch.y_lengths = batch.y_lengths.to(device);
    batch.text_lengths = batch.text_lengths.to(device);
    batch.mel_lengths = batch.mel_lengths.to(device);
    return batch;
}

std::vector<Tensor> forward_once(torch::jit::Module& module, const Batch& batch, bool use_grad_ckpt) {
    std::vector<torch::jit::IValue> inputs;
    inputs.emplace_back(batch.ssl);
    inputs.emplace_back(batch.y);
    inputs.emplace_back(batch.mel);
    inputs.emplace_back(batch.ssl_lengths);
    inputs.emplace_back(batch.y_lengths);
    inputs.emplace_back(batch.text);
    inputs.emplace_back(batch.text_lengths);
    inputs.emplace_back(batch.mel_lengths);
    inputs.emplace_back(torch::jit::IValue(use_grad_ckpt));
    torch::jit::IValue output = module.forward(std::move(inputs));
    std::vector<Tensor> tensors;
    if (output.isTuple()) {
        for (const auto& element : output.toTuple()->elements()) tensors.push_back(element.toTensor());
    } else if (output.isTensor()) {
        tensors.push_back(output.toTensor());
    } else {
        throw std::runtime_error("s2_train_fwd 输出类型不支持");
    }
    return tensors;
}

double forward_loss_no_grad(torch::jit::Module& module, const Batch& batch, bool use_grad_ckpt,
                            std::vector<S2LoraProjection>& projections) {
    const torch::NoGradGuard guard;
    ScopedLoraWeights lora(projections);
    lora.install();
    const std::vector<Tensor> outputs = forward_once(module, batch, use_grad_ckpt);
    return outputs[0].item<double>();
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
// 三、train()/eval() 切换 + dropout 子模块数值探测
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
    double worst_eval_input_diff = 0.0;       // eval 输出与输入的最大差（必须 0）
    double min_train_changed_fraction = 1.0;  // p>0 子模块里 train 输出被置零比例的最小值（应 >0）
    bool switch_ok = false;
    std::string detail;
};

// 直接在 dropout 子模块上做固定输入探测：eval 输出必须等于输入；train 输出在 p>0 时必须被随机置零。
// 这是「parent.train()/eval() 确实切换了 dropout」的数值证据，且与 CFM 的随机采样无关。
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
            if (eval_diff == 0.0 && (p > 0.0 ? changed > 0.0 : changed == 0.0)) {
                ++result.switch_ok_count;
            }
        } catch (const std::exception& error) {
            // 某些子模块可能没有可单独调用的 forward（被 inline 掉）：如实记录，不据此判定失败。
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
// 四、G_*.pth（官方 {"model","iteration","optimizer","learning_rate"} 结构）
// ============================================================================
torch::optim::AdamWParamState* find_adam_state(torch::optim::AdamW& optimizer, const Tensor& parameter) {
    auto& states = optimizer.state();
    const auto iterator = states.find(parameter.unsafeGetTensorImpl());
    if (iterator == states.end()) {
        return nullptr;
    }
    return dynamic_cast<torch::optim::AdamWParamState*>(iterator->second.get());
}

void save_g_checkpoint(const fs::path& path, torch::jit::Module& module, torch::optim::AdamW& optimizer,
                       const std::vector<NamedTensor>& optimizer_parameters, const S2FinetuneOptions& options,
                       std::int64_t epoch_done, std::int64_t global_step, double current_lr,
                       const TrainingRank& rank, const GradScaler& scaler) {
    const core::Stopwatch timer;
    const auto parameters = options.lora_rank > 0 ? optimizer_parameters : named_parameters(module);
    IDict root = make_dict();
    put(root, "format", IValue(std::string("gsv_cpp_s2_ckpt_v1")));
    if (options.lora_rank > 0) {
        put(root, "lora_rank", static_cast<std::int64_t>(options.lora_rank));
        put(root, "lora_version", options.lora_version);
    }
    // 官方 utils.save_checkpoint 的四个键（model / iteration / optimizer / learning_rate）
    {
        IDict model = make_dict();
        const torch::NoGradGuard guard;
        for (const NamedTensor& parameter : parameters) {
            put(model, parameter.name, IValue(parameter.tensor.detach().to(torch::kCPU)));
        }
        put(root, "model", IValue(model));
    }
    put(root, "iteration", IValue(epoch_done));  // 官方语义：已完成的 epoch 数
    put(root, "learning_rate", IValue(options.lr));  // 官方存 hps.train.learning_rate（基准 lr）
    put(root, "lr", IValue(current_lr));             // 当前调度 lr（便于核对）
    put(root, "global_step", IValue(global_step));
    if (scaler.enabled()) {
        put(root, "amp_scale", static_cast<double>(scaler.scale_value()));
        put(root, "amp_growth_tracker", scaler.growth_tracker());
    }
    if (!rank.group) {
        put(root, "cpu_rng_state", at::globalContext().defaultGenerator(at::kCPU).get_state());
        if (rank.device.is_cuda())
            put(root, "cuda_rng_state", at::globalContext().defaultGenerator(rank.device).get_state());
    }
    {
        IDict state_dict = make_dict();
        for (std::size_t index = 0; index < optimizer_parameters.size(); ++index) {
            torch::optim::AdamWParamState* state = find_adam_state(optimizer, optimizer_parameters[index].tensor);
            if (state == nullptr) {
                continue;
            }
            IDict entry = make_dict();
            put(entry, "step", IValue(torch::full({}, static_cast<std::int64_t>(state->step()),
                                                   torch::dtype(torch::kLong))));
            put(entry, "exp_avg", IValue(state->exp_avg().detach().to(torch::kCPU)));
            put(entry, "exp_avg_sq", IValue(state->exp_avg_sq().detach().to(torch::kCPU)));
            const Tensor max_exp_avg_sq = state->max_exp_avg_sq();
            put(entry, "max_exp_avg_sq",
                max_exp_avg_sq.defined() ? IValue(max_exp_avg_sq.detach().to(torch::kCPU)) : IValue());
            put_any(state_dict, IValue(static_cast<std::int64_t>(index)), IValue(entry));
        }
        IDict group = make_dict();
        {
            IList indices = make_list();
            IList names = make_list();
            for (std::size_t index = 0; index < optimizer_parameters.size(); ++index) {
                indices.push_back(IValue(static_cast<std::int64_t>(index)));
                names.push_back(IValue(optimizer_parameters[index].name));
            }
            put(group, "params", IValue(indices));
            put(group, "param_names", IValue(names));
        }
        put(group, "lr", IValue(current_lr));
        {
            IList betas = make_list();
            betas.push_back(IValue(options.beta1));
            betas.push_back(IValue(options.beta2));
            put(group, "betas", IValue(betas));
        }
        put(group, "eps", IValue(options.eps));
        put(group, "weight_decay", IValue(options.weight_decay));
        put(group, "amsgrad", IValue(false));
        IDict optimizer_dict = make_dict();
        put(optimizer_dict, "state", IValue(state_dict));
        IList groups = make_list();
        groups.push_back(IValue(group));
        put(optimizer_dict, "param_groups", IValue(groups));
        put(root, "optimizer", IValue(optimizer_dict));
    }
    save_pickle_file(path, IValue(root));
    gsv::log::info("已保存 G ckpt {}（{}，epoch={} global_step={} lr={:g}，{:.2f}s）",
                   gsv::utf8::to_utf8(path.filename()), megabytes_text(path), epoch_done, global_step,
                   current_lr, timer.elapsed());
}

struct S2Checkpoint {
    Tensor cpu_rng, cuda_rng;
    std::optional<double> amp_scale;
    std::int64_t amp_growth_tracker = 0;
    std::int64_t epoch_done = 0;
    std::int64_t global_step = 0;
    double lr = 0.0;
    std::int64_t lora_rank = 0;
    std::string lora_version;
    IDict model = make_dict();
    IValue optimizer;
};

S2Checkpoint load_g_checkpoint(const fs::path& path) {
    const IValue root_value = load_pickle_file(path);
    const IDict root = read_dict(root_value, "G ckpt");
    S2Checkpoint checkpoint;
    if (const auto* scale = find_key(root, "amp_scale")) {
        checkpoint.amp_scale = scale->toDouble();
        checkpoint.amp_growth_tracker = read_int(root, "amp_growth_tracker", "G ckpt");
    }
    if (const auto* state = find_key(root, "cpu_rng_state")) checkpoint.cpu_rng = state->toTensor();
    if (const auto* state = find_key(root, "cuda_rng_state")) checkpoint.cuda_rng = state->toTensor();
    // 官方键名；本实现的 G ckpt 带 format，官方 ckpt 没有 -> 兼容地读 iteration
    checkpoint.epoch_done = read_int(root, "iteration", "G ckpt");
    if (const auto* rank = find_key(root, "lora_rank")) {
        checkpoint.lora_rank = rank->toInt();
        checkpoint.lora_version = require_value(root, "lora_version", "G ckpt").toStringRef();
    }
    if (const IValue* step = find_key(root, "global_step"); step != nullptr && step->isInt()) {
        checkpoint.global_step = step->toInt();
    }
    if (const IValue* lr = find_key(root, "lr"); lr != nullptr && (lr->isDouble() || lr->isInt())) {
        checkpoint.lr = lr->isDouble() ? lr->toDouble() : static_cast<double>(lr->toInt());
    } else if (const IValue* base = find_key(root, "learning_rate");
               base != nullptr && (base->isDouble() || base->isInt())) {
        checkpoint.lr = base->isDouble() ? base->toDouble() : static_cast<double>(base->toInt());
    }
    checkpoint.model = read_dict(require_value(root, "model", "G ckpt"), "G ckpt.model");
    checkpoint.optimizer = require_value(root, "optimizer", "G ckpt");
    return checkpoint;
}

void load_optimizer_state(torch::optim::AdamW& optimizer, const std::vector<NamedTensor>& optimizer_parameters,
                          const IValue& optimizer_value) {
    const IDict optimizer_dict = read_dict(optimizer_value, "G ckpt.optimizer");
    const IValue groups_value = require_value(optimizer_dict, "param_groups", "G ckpt.optimizer");
    if (!groups_value.isList() || groups_value.toList().empty()) {
        throw std::runtime_error("G ckpt.optimizer.param_groups 为空");
    }
    const IDict group = read_dict(groups_value.toList().get(0), "G ckpt.optimizer.param_groups[0]");
    std::vector<std::string> saved_names;
    if (const IValue* names = find_key(group, "param_names"); names != nullptr && names->isList()) {
        for (const IValue& name : names->toList()) {
            saved_names.push_back(std::string(name.toStringRef()));
        }
    }
    if (saved_names.empty()) {
        for (const NamedTensor& parameter : optimizer_parameters) {
            saved_names.push_back(parameter.name);
        }
    }
    if (saved_names.size() != optimizer_parameters.size()) {
        throw std::runtime_error("G ckpt 的 optimizer 参数个数（" + std::to_string(saved_names.size()) +
                                 "）与当前（" + std::to_string(optimizer_parameters.size()) + "）不一致");
    }
    std::unordered_map<std::string, std::size_t> name_index;
    for (std::size_t index = 0; index < optimizer_parameters.size(); ++index) {
        if (saved_names[index] != optimizer_parameters[index].name) {
            throw std::runtime_error("G ckpt 的 optimizer 参数名第 " + std::to_string(index) + " 项不一致: '" +
                                     saved_names[index] + "' vs '" + optimizer_parameters[index].name + "'");
        }
        name_index.emplace(optimizer_parameters[index].name, index);
    }
    const IDict state_dict = read_dict(require_value(optimizer_dict, "state", "G ckpt.optimizer"),
                                       "G ckpt.optimizer.state");
    std::int64_t restored = 0;
    for (const auto& item : state_dict) {
        if (!item.key().isInt()) {
            continue;
        }
        const std::int64_t saved_index = item.key().toInt();
        if (saved_index < 0 || saved_index >= static_cast<std::int64_t>(saved_names.size())) {
            throw std::runtime_error("G ckpt 的 optimizer state 索引越界: " + std::to_string(saved_index));
        }
        const auto found = name_index.find(saved_names[static_cast<std::size_t>(saved_index)]);
        if (found == name_index.end()) {
            continue;
        }
        const std::size_t index = found->second;
        const IDict entry = read_dict(item.value(), "G ckpt.optimizer.state entry");
        auto state = std::make_unique<torch::optim::AdamWParamState>();
        state->step(read_int(entry, "step", "G ckpt.optimizer.state entry"));
        const Tensor parameter = optimizer_parameters[index].tensor;
        const auto adopt = [&parameter, &entry](const char* key) {
            Tensor tensor = read_optional_tensor(entry, key, "G ckpt.optimizer.state entry");
            if (!tensor.defined()) {
                return Tensor();
            }
            if (tensor.sizes() != parameter.sizes()) {
                throw std::runtime_error(std::string("G ckpt optimizer state '") + key + "' 形状与参数不一致: '" +
                                         std::string(key) + "'");
            }
            return tensor.to(parameter.options()).clone();
        };
        state->exp_avg() = adopt("exp_avg");
        state->exp_avg_sq() = adopt("exp_avg_sq");
        state->max_exp_avg_sq() = adopt("max_exp_avg_sq");
        if (!state->exp_avg().defined() || !state->exp_avg_sq().defined()) {
            throw std::runtime_error("G ckpt optimizer state 缺少 exp_avg / exp_avg_sq");
        }
        optimizer.state()[parameter.unsafeGetTensorImpl()] = std::move(state);
        ++restored;
    }
    gsv::log::info("已恢复 AdamW 状态：{} 个参数（step/exp_avg/exp_avg_sq）", restored);
}

constexpr std::string_view kLatestCheckpointId = "233333333333";

std::optional<fs::path> find_latest_g_checkpoint(const fs::path& out_dir, std::string_view prefix) {
    std::error_code ec;
    if (!fs::is_directory(out_dir, ec)) {
        return std::nullopt;
    }
    std::optional<fs::path> latest;
    std::optional<fs::path> fixed;
    std::int64_t best_step = -1;
    for (const fs::directory_entry& entry : fs::directory_iterator(out_dir, ec)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const auto name = gsv::utf8::to_utf8(entry.path().filename());
        constexpr std::string_view suffix = ".pth";
        if (name.size() <= prefix.size() + suffix.size() || name.rfind(prefix, 0) != 0 ||
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
            continue;
        }
        const std::string digits = name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
        if (digits == kLatestCheckpointId) {
            fixed = entry.path();
            continue;
        }
        std::int64_t step;
        const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), step);
        if (parsed.ec != std::errc{} || parsed.ptr != digits.data() + digits.size() || step < 0) continue;
        if (step > best_step) {
            best_step = step;
            latest = entry.path();
        }
    }
    if (!fixed) return latest;
    if (!latest) return fixed;
    // A later numbered save can follow a run that used the fixed filename.
    const auto fixed_time = fs::last_write_time(*fixed, ec);
    if (ec) return latest;
    const auto numbered_time = fs::last_write_time(*latest, ec);
    return ec || fixed_time >= numbered_time ? fixed : latest;
}

void save_lora_adapter(const fs::path& path, const std::vector<NamedTensor>& parameters,
                       const IValue& config, const S2FinetuneOptions& options, int epoch,
                       std::int64_t step) {
    const torch::NoGradGuard guard;
    auto weights = make_dict();
    for (const auto& parameter : parameters) {
        put(weights, parameter.name, parameter.tensor.detach().to(torch::kCPU, torch::kFloat16));
    }
    auto root = make_dict();
    put(root, "weight", IValue(weights));
    put(root, "config", config);
    put(root, "info", std::to_string(epoch) + "epoch_" + std::to_string(step) + "iteration");
    put(root, "lora_rank", static_cast<std::int64_t>(options.lora_rank));
    save_pickle_file(path, IValue(root), options.lora_version == "v5dev" ? "07" : "08");
    gsv::log::plain("已导出 V5 S2 LoRA：{}（rank={}，{}）",
                    gsv::utf8::to_utf8(path), options.lora_rank, megabytes_text(path));
}

void save_training_module(const fs::path& path, torch::jit::Module& module, bool gradient_checkpointing) {
    publish_training_file(path, [&](std::ostream& stream) {
        if (gradient_checkpointing) {
            auto portable = module.clone(/*inplace=*/true);
            disable_s2_checkpointing(portable);
            portable.save(stream);
        } else {
            module.save(stream);
        }
    });
}

void save_full_weights(const fs::path& path, torch::jit::Module& module, const IValue& config,
                       int epoch, std::int64_t step) {
    const torch::NoGradGuard guard;
    auto weights = make_dict();
    for (const auto& parameter : module.named_parameters()) {
        put(weights, parameter.name, parameter.value.detach().to(torch::kCPU, torch::kFloat16));
    }
    for (const auto& buffer : module.named_buffers()) {
        auto value = buffer.value.detach().cpu();
        if (value.is_floating_point()) value = value.to(torch::kFloat16);
        put(weights, buffer.name, std::move(value));
    }
    auto root = make_dict();
    put(root, "weight", IValue(weights));
    put(root, "config", config);
    put(root, "info", std::to_string(epoch) + "epoch_" + std::to_string(step) + "iteration");
    save_pickle_file(path, IValue(root));
}

}  // namespace

// ============================================================================
// 五、训练入口
// ============================================================================
static int run_rank(const S2FinetuneOptions& options, const TrainingControl& control, const TrainingRank& rank) {
    if (control.stop.stop_requested()) return kTrainingCancelled;
    control.notify({.stage = TrainingStage::Loading, .epochs = options.epochs});
    const bool lora_enabled = options.lora_rank > 0;
    if (lora_enabled && (options.lora_base.empty() ||
                         (options.lora_version != "v5dev" && options.lora_version != "v5turbo"))) {
        throw std::invalid_argument("V5 S2 LoRA 需要同版本的 --sovits-base 和 --lora-version");
    }
    // Profiling uses a different dropout execution plan after warm-up. Keep the
    // same plan in uninterrupted training and in a fresh process on resume.
    std::optional<torch::jit::GraphOptimizerEnabledGuard> graph_optimizer;
    if (lora_enabled || options.use_grad_ckpt) graph_optimizer.emplace(false);
    gsv::model::initialize();
    const torch::Device device = rank.device;
    if (options.cuda && !torch::cuda::is_available()) {
        gsv::log::error("请求 CUDA，但当前驱动/显卡不可用");
        return 1;
    }
    std::mt19937 rng(static_cast<std::uint32_t>(options.seed));

    std::vector<Sample> samples = load_samples(options.features_dir);
    if (control.stop.stop_requested()) return kTrainingCancelled;
    if (samples.empty()) {
        gsv::log::error("S2 训练样本为空");
        return 1;
    }
    std::vector<std::size_t> train_indices;
    std::vector<std::size_t> val_indices;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        (samples[i].validation ? val_indices : train_indices).push_back(i);
    }
    gsv::log::plain("== S2 微调：样本 {}（train {} / val {}）device={} ==", samples.size(), train_indices.size(),
                    val_indices.size(), options.cuda ? "cuda" : "cpu");
    fs::create_directories(options.out_dir);

    // ---- AMP（官方 configs/s2.json:14 fp16_run=true + autocast/GradScaler）----
    const AmpResolution amp = resolve_train_amp(options.amp, options.cuda);
    if (!amp.enabled && options.amp == AmpMode::On) {
        gsv::log::warn("AMP: {}", amp.reason);
    } else {
        gsv::log::plain("AMP: {}（{}）", amp.enabled ? "on" : "off", amp.reason);
    }
    GradScaler scaler(amp.enabled);

    // ---- 训练图选择（Wave2）：CUDA+AMP 优先 s2_train_fwd_half.pt（half-safe），缺失回退 fp32 图 ----
    // 背景：原 v5 S2 训练图在 ref_enc 的 MelStyleAttention 里有 masked_fill(-1e30)，CUDA autocast
    // 下 attn 是 half，-1e30 超出 fp16 可表示范围 -> 图内抛 "value cannot be converted to c10::Half
    // without overflow"。half 图把该常量改成 fp16 最小有限值（-65504），fp32 下 softmax 数值与原图
    // 逐位一致（出口见 tools/py/verify_half_graph_parity.py），因此 CPU/fp32 训练不受影响。
    const TrainGraphResolution graph = resolve_train_graph(options.train_models, "s2_train_fwd", amp.enabled);
    if (graph.half_safe) {
        gsv::log::plain("[graph] AMP 使用 half-safe 训练图：{}（ref_enc 掩码常量 -65504、fp32 数值与原图逐位一致）",
                        gsv::utf8::to_utf8(graph.path));
    } else if (graph.missing) {
        gsv::log::warn("[graph] 未找到 CUDA+AMP 的 half-safe 训练图 {}，回退 fp32 图 {} 并在首次 autocast "
                       "前向失败时自动回退 fp32（Wave1 行为）",
                       gsv::utf8::to_utf8(options.train_models / "s2_train_fwd_half.pt"),
                       gsv::utf8::to_utf8(graph.path));
    } else {
        gsv::log::plain("[graph] 使用 fp32 训练图：{}", gsv::utf8::to_utf8(graph.path));
    }

    gsv::model::ScriptModule module = gsv::model::ScriptModule::load(graph.path);
    if (control.stop.stop_requested()) return kTrainingCancelled;
    IValue weights_config;
    const auto& base_path = lora_enabled ? options.lora_base : options.full_base;
    if (!base_path.empty()) {
        const gsv::model::SovitsCheckpoint base(base_path, {}, options.lora_version);
        base.apply(module.module());
        const auto config = base.config();
        if (!config.is_dict() || !config.find("data") || !config.find("train") || !config.find("model")) {
            throw std::runtime_error("V5 S2 训练需要带 data/train/model 配置的全量底模");
        }
        weights_config = config_to_ivalue(config);
    }
    if (control.stop.stop_requested()) return kTrainingCancelled;
    module.module().to(device);
    if (options.use_grad_ckpt) {
        const auto blocks = enable_s2_checkpointing(module.module());
        gsv::log::plain("S2 原生梯度检查点：{} 个 DiT 块", blocks);
    }
    std::vector<NamedTensor> optimizer_parameters;
    for (auto named : module.module().named_parameters()) {
        // 导出图里已用 requires_grad 标好冻结（ssl_proj/quantizer/enc_p 等）；保持原样
        if (lora_enabled && named.name.starts_with("cfm.")) {
            named.value.requires_grad_(false);
        }
        if (named.value.requires_grad()) {
            optimizer_parameters.push_back(NamedTensor{named.name, named.value});
        }
    }
    auto projections = lora_enabled ? initialize_lora(module.module(), options.lora_rank, optimizer_parameters)
                                    : std::vector<S2LoraProjection>{};
    const std::string checkpoint_prefix = lora_enabled ? "LORA_G_" : "G_";
    std::vector<Tensor> parameters;
    parameters.reserve(optimizer_parameters.size());
    for (const NamedTensor& parameter : optimizer_parameters) {
        parameters.push_back(parameter.tensor);
    }
    // AMP 非有限梯度诊断用（参数名 + 张量，只在 found_inf 时打日志，不参与训练）
    std::vector<std::pair<std::string, Tensor>> diagnostic_parameters;
    diagnostic_parameters.reserve(optimizer_parameters.size());
    for (const NamedTensor& parameter : optimizer_parameters) {
        diagnostic_parameters.emplace_back(parameter.name, parameter.tensor);
    }
    const std::int64_t numel =
        std::accumulate(parameters.begin(), parameters.end(), std::int64_t{0},
                        [](std::int64_t sum, const Tensor& tensor) { return sum + tensor.numel(); });
    gsv::log::plain("可训练参数：{} 个张量 / {:.1f} M；lr={:g} betas=({:g},{:g}) eps={:g} weight_decay={:g} "
                    "lr_gamma={:g} batch={} epochs={}",
                    parameters.size(), static_cast<double>(numel) / 1e6, options.lr, options.beta1,
                    options.beta2, options.eps, options.weight_decay, options.lr_gamma, options.batch,
                    options.epochs);

    // ---- AdamW（官方 s2_train_v3.py:170-175：lr=1e-4、betas=(0.8,0.99)、eps=1e-9，默认 wd=0.01）----
    torch::optim::AdamWOptions optimizer_options(options.lr);
    optimizer_options.betas(std::make_tuple(options.beta1, options.beta2));
    optimizer_options.eps(options.eps);
    optimizer_options.weight_decay(options.weight_decay);
    torch::optim::AdamW optimizer(parameters, optimizer_options);

    const auto set_learning_rate = [&optimizer, &optimizer_options](double lr) {
        optimizer.defaults().set_lr(lr);
        for (auto& group : optimizer.param_groups()) {
            if (!group.has_options()) {
                group.set_options(std::make_unique<torch::optim::AdamWOptions>(optimizer_options));
            }
            group.options().set_lr(lr);
        }
    };

    std::ofstream report;
    if (rank.index == 0) report.open(options.out_dir / "train_report.txt", std::ios::binary);
    std::ofstream train_log;
    if (rank.index == 0) train_log.open(options.out_dir / "train.log", std::ios::binary | std::ios::app);
    if (rank.index == 0 && !train_log) throw std::runtime_error("无法创建 S2 train.log");
    std::optional<rvc::train::TensorBoardEvents> tensorboard;
    if (rank.index == 0) tensorboard.emplace(options.out_dir);
    report << "samples=" << samples.size() << " train=" << train_indices.size()
           << " val=" << val_indices.size() << "\n";
    report << "optimizer=AdamW lr=" << options.lr << " betas=(" << options.beta1 << "," << options.beta2
           << ") eps=" << options.eps << " weight_decay=" << options.weight_decay
           << " lr_decay_gamma=" << options.lr_gamma << " grad_ckpt=" << (options.use_grad_ckpt ? 1 : 0)
           << "\n";
    report << "params_tensors=" << parameters.size() << " numel=" << numel << " batch=" << options.batch
           << " epochs=" << options.epochs << "\n";
    report << "amp=" << (scaler.enabled() ? "on" : "off") << " amp_mode=" << amp_mode_name(options.amp)
           << " data_workers=" << options.data_workers << " bucket_sampler=" << (options.bucket_sampler ? 1 : 0)
           << " shuffle=" << (options.shuffle ? 1 : 0) << "\n";
    report << "graph=" << gsv::utf8::to_utf8(graph.path) << " half_safe=" << (graph.half_safe ? 1 : 0)
           << " graph_fallback_fp32=" << (graph.missing ? 1 : 0) << "\n";
    if (lora_enabled) {
        report << "lora_rank=" << options.lora_rank << " lora_version=" << options.lora_version
               << " projections=" << projections.size() << "\n";
    }

    // ---- 续训（官方 s2_train_v3.py:189-204：自动读最新 G_*.pth）----
    int start_epoch = 0;
    std::int64_t global_step = 0;
    double current_lr = options.lr;
    Tensor resumed_cpu_rng, resumed_cuda_rng;
    if (options.resume || !options.resume_from.empty()) {
        std::optional<fs::path> resume_path;
        if (!options.resume_from.empty()) {
            resume_path = options.resume_from;
        } else {
            resume_path = find_latest_g_checkpoint(options.out_dir, checkpoint_prefix);
        }
        if (resume_path.has_value()) {
            const core::Stopwatch timer;
            gsv::log::plain("续训：加载 {} ...", gsv::utf8::to_utf8(*resume_path));
            const S2Checkpoint checkpoint = load_g_checkpoint(*resume_path);
            resumed_cpu_rng = checkpoint.cpu_rng;
            resumed_cuda_rng = checkpoint.cuda_rng;
            if (scaler.enabled() && checkpoint.amp_scale)
                scaler.restore_scale(static_cast<float>(*checkpoint.amp_scale), checkpoint.amp_growth_tracker);
            if (checkpoint.lora_rank != options.lora_rank || checkpoint.lora_version != options.lora_version) {
                throw std::runtime_error("S2 训练断点的 LoRA 模式、rank 或版本与本次参数不一致");
            }
            // model：按参数名写入（TorchScript 模块参数名 == 官方 state_dict key，见 export_s2_finetuned.py）
            const torch::NoGradGuard guard;
            std::int64_t loaded = 0;
            const auto resume_parameters = lora_enabled ? optimizer_parameters : named_parameters(module.module());
            for (const auto& named : resume_parameters) {
                const IValue* value = find_key(checkpoint.model, named.name);
                if (value == nullptr || !value->isTensor()) {
                    throw std::runtime_error("G ckpt.model 缺少参数 '" + named.name + "'");
                }
                const Tensor source = value->toTensor();
                if (source.sizes() != named.tensor.sizes()) {
                    throw std::runtime_error("G ckpt.model 参数形状不一致: '" + named.name + "'");
                }
                named.tensor.copy_(source.to(named.tensor.options()));
                ++loaded;
            }
            load_optimizer_state(optimizer, optimizer_parameters, checkpoint.optimizer);
            start_epoch = static_cast<int>(checkpoint.epoch_done);
            global_step = checkpoint.global_step;
            report << "resume_from=" << gsv::utf8::to_utf8(*resume_path) << " iteration=" << checkpoint.epoch_done
                   << " global_step=" << global_step << "\n";
            gsv::log::plain("续训：iteration={} global_step={}（{:.2f}s）", start_epoch, global_step, timer.elapsed());
        } else {
            gsv::log::plain("续训：{} 下没有 {}*.pth，从头开始", gsv::utf8::to_utf8(options.out_dir), checkpoint_prefix);
        }
    }

    // ---- train()/eval() 切换验证（S2 的 DiT/ref_enc/WN dropout=0.1，应能看到数值差异）----
    DropoutProbe dropout_probe;
    dropout_probe.total = 0;
    auto cpu_generator = at::globalContext().defaultGenerator(at::kCPU);
    auto device_generator = at::globalContext().defaultGenerator(device);
    if (!rank.group && options.verify_train_mode) {
        if (!resumed_cpu_rng.defined()) resumed_cpu_rng = cpu_generator.get_state();
        if (device.is_cuda() && !resumed_cuda_rng.defined()) resumed_cuda_rng = device_generator.get_state();
    }
    if (options.verify_train_mode) {
        switch_mode(module.module(), true, "训练前 mode 验证：先切 train()");
        dropout_probe = probe_dropout_modules(module.module());
        switch_mode(module.module(), true, "训练前 mode 验证：恢复 train()");
        gsv::log::plain("[mode] dropout 子模块 {} 个（p>0 的 {} 个，max p={:g}）；{} -> {}", dropout_probe.total,
                        dropout_probe.positive, dropout_probe.max_p, dropout_probe.detail,
                        dropout_probe.switch_ok ? "train/eval 切换生效" : "切换异常/未执行");
        if (dropout_probe.probed > 0 && !dropout_probe.switch_ok) {
            gsv::log::warn("dropout 子模块探测未通过：eval 输出应等于输入、train(p>0) 输出应被置零");
        }
        report << "mode_verify_dropout: total=" << dropout_probe.total << " positive=" << dropout_probe.positive
               << " max_p=" << dropout_probe.max_p << " probed=" << dropout_probe.probed
               << " switch_ok_count=" << dropout_probe.switch_ok_count
               << " switch_ok=" << (dropout_probe.switch_ok ? 1 : 0)
               << " worst_eval_input_diff=" << dropout_probe.worst_eval_input_diff
               << " min_train_changed_fraction=" << dropout_probe.min_train_changed_fraction << "\n";
    }

    const auto eval_split = [&](const char* tag) {
        if (val_indices.empty()) return std::pair<double, double>{0.0, 0.0};
        switch_mode(module.module(), false, "验证集前切 eval()");
        double loss_sum = 0.0;
        int batches = 0;
        for (std::size_t start = 0; start < val_indices.size(); start += static_cast<std::size_t>(options.batch)) {
            if (control.stop.stop_requested()) break;
            const std::size_t stop = std::min(val_indices.size(), start + static_cast<std::size_t>(options.batch));
            std::vector<std::size_t> indices(val_indices.begin() + static_cast<std::ptrdiff_t>(start),
                                             val_indices.begin() + static_cast<std::ptrdiff_t>(stop));
            Batch batch = collate_s2_samples(samples, indices, device);
            // 验证与训练同精度口径（官方无 eval loader，这是自加 val；用 autocast 保持与 train loss 可比）
            const ScopedAmpAutocast autocast(scaler.enabled());
            loss_sum += forward_loss_no_grad(module.module(), batch, options.use_grad_ckpt, projections);
            ++batches;
        }
        const double loss = loss_sum / std::max(1, batches);
        gsv::log::plain("[val {}] loss={:.6f}", tag, loss);
        report << "val " << tag << ": loss=" << loss << "\n";
        return std::pair<double, double>{loss, 0.0};
    };

    core::Stopwatch timer;
    double best_val = 1e30;
    rank.initialize(parameters);
    if (!rank.group) {
        if (resumed_cpu_rng.defined()) cpu_generator.set_state(resumed_cpu_rng);
        if (device.is_cuda() && resumed_cuda_rng.defined()) device_generator.set_state(resumed_cuda_rng);
    }
    for (int epoch = start_epoch; epoch < options.epochs; ++epoch) {
        if (control.stop.stop_requested()) return kTrainingCancelled;
        if (lora_enabled && options.max_steps > 0 && global_step >= options.max_steps) break;
        // 官方 ExponentialLR（每 epoch 一次 step）等价口径：第 e 个 epoch（1 基）lr = base * gamma^e
        const double epoch_lr =
            options.lr * std::pow(options.lr_gamma, static_cast<double>(epoch + 1));
        set_learning_rate(epoch_lr);
        current_lr = epoch_lr;
        gsv::log::plain("== epoch {}/{}：lr={:.9g}（ExponentialLR 等价 lr=base*gamma^{}）==", epoch + 1, options.epochs,
                        epoch_lr, epoch + 1);
        if (lora_enabled || rank.group) {
            const auto epoch_seed = static_cast<std::uint32_t>(options.seed) + static_cast<std::uint32_t>(epoch);
            std::sort(train_indices.begin(), train_indices.end());
            rng.seed(epoch_seed);
            if (rank.group && device.is_cpu()) rank.seed_device(epoch_seed);
        }
        // ---- 本 epoch 的 batch 计划（官方 DistributedBucketSampler 口径，见 train/bucket_sampler.hpp）----
        std::vector<std::vector<std::size_t>> epoch_batches;
        if (options.bucket_sampler) {
            std::vector<std::int64_t> lengths;
            lengths.reserve(train_indices.size());
            for (const std::size_t index : train_indices) {
                const auto& sample = samples[index];
                lengths.push_back(sample.bucket_length > 0 ? sample.bucket_length : sample.ssl.size(2));
            }
            BucketSamplerOptions sampler_options;
            sampler_options.batch_size = options.batch;
            sampler_options.shuffle = options.shuffle;
            // The upstream S2 training loop passes the one-based epoch to set_epoch.
            sampler_options.epoch = epoch + 1;
            sampler_options.num_replicas = rank.group ? static_cast<int>(rank.group->size()) : 1;
            sampler_options.rank = static_cast<int>(rank.index);
            const BucketSamplerResult sampled = build_bucket_batches(lengths, sampler_options);
            epoch_batches.reserve(sampled.batches.size());
            for (const std::vector<std::size_t>& local : sampled.batches) {
                std::vector<std::size_t> mapped;
                mapped.reserve(local.size());
                for (const std::size_t index : local) mapped.push_back(train_indices[index]);
                epoch_batches.push_back(std::move(mapped));
            }
            if (epoch == start_epoch) {
                std::string bucket_sizes;
                for (const std::int64_t size : sampled.bucket_sizes) {
                    if (!bucket_sizes.empty()) bucket_sizes += ",";
                    bucket_sizes += std::to_string(size);
                }
                gsv::log::plain("[sampler] DistributedBucketSampler 等价：有效样本 {} / {}，桶 [{}]，丢弃 {}（官方 "
                                "length<=32 或 >1000 直接丢弃），batch={}，shuffle={}",
                                train_indices.size() - sampled.dropped.size(), train_indices.size(), bucket_sizes,
                                sampled.dropped.size(), options.batch, options.shuffle ? "on" : "off");
            }
        } else {
            // 自加兼容档（--no-bucket-sampler）：旧的顺序/随机取样，用于与官方 sampler 做单步 loss A/B
            if (options.shuffle) {
                std::shuffle(train_indices.begin(), train_indices.end(), rng);
            } else {
                std::sort(train_indices.begin(), train_indices.end());
            }
            const auto local_indices = rank.shard(train_indices);
            for (std::size_t start = 0; start < local_indices.size(); start += static_cast<std::size_t>(options.batch)) {
                const std::size_t stop_index =
                    std::min(local_indices.size(), start + static_cast<std::size_t>(options.batch));
                epoch_batches.emplace_back(local_indices.begin() + static_cast<std::ptrdiff_t>(start),
                                           local_indices.begin() + static_cast<std::ptrdiff_t>(stop_index));
            }
        }
        if (epoch_batches.empty()) {
            throw std::runtime_error("S2 没有可用于训练的批次，请检查样本时长");
        }
        switch_mode(module.module(), true, "epoch " + std::to_string(epoch + 1) + " 训练");
        // ---- 数据加载并行（官方 DataLoader num_workers=4 / prefetch_factor=2）----
        // workers>0 时后台线程在 CPU 上组 batch（pad/copy），主线程搬到设备后再前向，保证 batch 内容不变。
        const bool parallel_load = options.data_workers > 0 && epoch_batches.size() > 1;
        BatchPrefetcher<Batch> prefetcher;
        if (parallel_load) {
            prefetcher.start(epoch_batches.size(), options.data_workers, [&](std::size_t index) {
                return collate_s2_samples(samples, epoch_batches[index], torch::Device(torch::kCPU));
            });
        }
        double epoch_loss = 0.0;
        int batches = 0;
        bool stop = false;
        for (std::size_t batch_index = 0; batch_index < epoch_batches.size(); ++batch_index) {
            if (control.stop.stop_requested()) return kTrainingCancelled;
            if (options.max_steps > 0 && global_step >= options.max_steps) {
                stop = true;
                break;
            }
            Batch batch = parallel_load ? move_batch_to(prefetcher.get(batch_index), device)
                                        : collate_s2_samples(samples, epoch_batches[batch_index], device);
            optimizer.zero_grad();
            // Checkpoint recomputation reads the same effective weights during backward.
            ScopedLoraWeights lora(projections);
            lora.install();
            std::vector<Tensor> outputs;
            const auto run_forward = [&](bool autocast) {
                const ScopedAmpAutocast scope(autocast);
                return forward_once(module.module(), batch, options.use_grad_ckpt);
            };
            // 官方 s2_train_v3_lora.py:316-317：autocast 只包 forward+loss，backward 在 autocast 外。
            // 兼容性兜底：TorchScript 训练图里若存在「autocast 下转 half 会溢出的 fp32 常量」
            // （实测 v5 S2 图 ref_enc 的 masked_fill(-1e30) mask），首次前向会抛异常；此时自动
            // 回退 fp32 并 warn，不中断训练（其余模块/后续 epoch 继续用 fp32）。
            if (scaler.enabled()) {
                bool failed = false;
                try {
                    outputs = run_forward(true);
                } catch (const std::exception& error) {
                    gsv::log::warn("AMP: autocast 前向失败（训练图不兼容），自动回退 fp32 继续训练：{}", error.what());
                    failed = true;
                }
                if (rank.any(failed)) {
                    scaler.disable();
                    outputs = run_forward(false);
                }
            } else {
                outputs = run_forward(false);
            }
            if (outputs.empty()) {
                throw std::runtime_error("s2_train_fwd 没有输出 loss");
            }
            const double loss_value = outputs[0].item<double>();
            if (!std::isfinite(loss_value)) {
                gsv::log::error("epoch {} batch {} 的 loss 不是有限值: {}", epoch + 1, batches + 1, loss_value);
                return 1;
            }
            scaler.scale(outputs[0]).backward();
            if (lora_enabled && global_step == 0 &&
                std::any_of(projections.begin(), projections.end(), [](const auto& p) {
                    return !p.a.grad().defined() || !p.b.grad().defined();
                })) {
                throw std::runtime_error("S2 训练图未向所有 LoRA 投影传播梯度");
            }
            rank.gradients(parameters);
            const bool found_inf = scaler.unscale(parameters);
            const double grad_norm = found_inf ? std::numeric_limits<double>::quiet_NaN() : total_grad_norm(parameters);
            if (found_inf) {
                const std::vector<std::string> bad = find_non_finite_gradients(diagnostic_parameters);
                std::string bad_names;
                for (const std::string& name : bad) {
                    if (!bad_names.empty()) bad_names += ", ";
                    bad_names += name;
                }
                gsv::log::warn("[batch {}] AMP GradScaler 检测到非有限梯度：跳过本次 optimizer.step；"
                               "首个非有限梯度参数：{}（共记 {} 个）",
                               global_step + 1, bad_names.empty() ? "(未定位)" : bad_names, bad.size());
            } else {
                optimizer.step();
            }
            scaler.update();
            epoch_loss += loss_value;
            ++batches;
            ++global_step;
            report << "step " << global_step << " loss=" << loss_value << " lr=" << current_lr
                   << " grad_norm=" << grad_norm << " amp_scale=" << scaler.scale_value() << "\n";
            if (global_step % std::max(1, options.log_every) == 0) {
                train_log << "epoch=" << (epoch + 1) << " step=" << global_step
                          << " loss=" << loss_value << " learning_rate=" << current_lr
                          << " grad_norm_g=" << grad_norm << '\n';
                train_log.flush();
                if (tensorboard) tensorboard->write(global_step, std::array{
                    rvc::train::TrainingScalar{"loss/g/total", loss_value},
                    rvc::train::TrainingScalar{"learning_rate", current_lr},
                    rvc::train::TrainingScalar{"grad_norm_g", grad_norm},
                });
                gsv::log::plain("[batch {}] epoch={} loss={:.6f} lr={:.9g} grad_norm={:.6f} amp_scale={:.0f} ({:.1f}s)",
                                global_step, epoch + 1, loss_value, current_lr, grad_norm, scaler.scale_value(),
                                timer.elapsed());
            }
            control.notify({.stage = TrainingStage::Batch, .epoch = epoch + 1, .epochs = options.epochs,
                            .batch = batch_index + 1, .batches = epoch_batches.size(),
                            .global_step = global_step, .loss = loss_value});
            if (options.max_steps > 0 && global_step >= options.max_steps) {
                stop = true;
                break;
            }
        }
        if (control.stop.stop_requested()) return kTrainingCancelled;
        auto val = rank.index == 0 ? eval_split(("epoch" + std::to_string(epoch + 1)).c_str())
                                   : std::pair<double,double>{0.0,0.0};
        val.first = rank.leader_value(val.first);
        val.second = rank.leader_value(val.second);
        if (control.stop.stop_requested()) return kTrainingCancelled;
        TrainingProgress publication{.stage = TrainingStage::Saving, .epoch = epoch + 1, .epochs = options.epochs,
                                     .global_step = global_step};
        control.notify(publication);
        const double train_loss = epoch_loss / std::max(1, batches);
        gsv::log::plain("[epoch {}] train loss={:.6f} | val loss={:.6f} | lr={:.9g} | {} batches ({:.1f}s)", epoch + 1,
                        train_loss, val.first, current_lr, batches, timer.elapsed());
        report << "epoch " << (epoch + 1) << ": train_loss=" << train_loss << " val_loss=" << val.first
               << " lr=" << current_lr << " batches=" << batches << "\n";
        if (rank.index == 0 && !lora_enabled && !val_indices.empty() && val.first < best_val) {
            best_val = val.first;
            switch_mode(module.module(), false, "保存 s2_best.pt 前切 eval()");
            save_training_module(options.out_dir / "s2_best.pt", module.module(), options.use_grad_ckpt);
        }
        const std::int64_t epoch_done = static_cast<std::int64_t>(epoch) + 1;
        const bool save_ckpt = rank.index == 0 && options.save_full_ckpt && (options.full_ckpt_every_epochs <= 1 ||
                                                          epoch_done % options.full_ckpt_every_epochs == 0);
        if (save_ckpt) {
            switch_mode(module.module(), false, "保存 G ckpt 前切 eval()");
            const auto suffix = options.keep_latest_ckpt ? std::string(kLatestCheckpointId) : std::to_string(global_step);
            const auto path = options.out_dir / (checkpoint_prefix + suffix + ".pth");
            save_g_checkpoint(path, module.module(),
                              optimizer, optimizer_parameters, options, epoch_done, global_step, current_lr, rank, scaler);
            publication.checkpoint = path;
            publication.stage = TrainingStage::Published;
            control.notify(publication);
            if (options.keep_latest_ckpt) prune_training_checkpoints(path, checkpoint_prefix, ".pth");
        }
        if (rank.index == 0 && lora_enabled && batches > 0 && options.save_inference_weights &&
            (save_ckpt || !options.lora_weights_at_checkpoint)) {
            const auto filename = std::format("{}_e{}_s{}_l{}.pth", options.experiment_name,
                epoch_done, global_step, options.lora_rank);
            publication.weights = options.out_dir / gsv::utf8::to_path(filename);
            save_lora_adapter(publication.weights, optimizer_parameters, weights_config, options,
                              static_cast<int>(epoch_done), global_step);
            const auto shared = publish_inference_weight(publication.weights, options.save_weight_dir,
                "SoVITS", options.lora_version, filename);
            report << "shared_weights=" << gsv::utf8::to_utf8(shared) << "\n";
            publication.stage = TrainingStage::Published;
            control.notify(publication);
            report << "adapter=" << filename << "\n";
        } else if (!lora_enabled && save_ckpt && batches > 0 && !weights_config.isNone() && options.save_inference_weights) {
            const auto filename = "s2_full_e" + std::to_string(epoch_done) + "_s" + std::to_string(global_step) + ".pth";
            publication.weights = options.out_dir / filename;
            save_full_weights(publication.weights, module.module(), weights_config, static_cast<int>(epoch_done), global_step);
            const auto shared = publish_inference_weight(publication.weights, options.save_weight_dir,
                "SoVITS", options.lora_version.empty() ? "v5turbo" : options.lora_version,
                std::format("{}_e{}_s{}.pth", options.experiment_name, epoch_done, global_step));
            report << "shared_weights=" << gsv::utf8::to_utf8(shared) << "\n";
            publication.stage = TrainingStage::Published;
            control.notify(publication);
            report << "weights=" << filename << "\n";
        }
        if (stop) {
            gsv::log::plain("达到 --max-steps {}（已处理 {} 个 batch），提前结束", options.max_steps, global_step);
            break;
        }
    }
    if (control.stop.stop_requested()) return kTrainingCancelled;
    if (rank.index == 0 && !lora_enabled) {
        control.notify({.stage = TrainingStage::Saving, .epochs = options.epochs, .global_step = global_step});
        switch_mode(module.module(), false, "保存最终 TorchScript 模块前切 eval()");
        save_training_module(options.out_dir / "s2_finetuned.pt", module.module(), options.use_grad_ckpt);
        report << "final: saved s2_finetuned.pt\n";
    }
    gsv::log::plain("== S2 完成：{} 个 batch / {} 个 epoch，{:.1f}s，输出 {} ==", global_step,
                    std::max(0, options.epochs - start_epoch), timer.elapsed(), gsv::utf8::to_utf8(options.out_dir));
    return 0;
}

int run_s2_finetune(const S2FinetuneOptions& options, const TrainingControl& control) {
    validate_experiment_name(options.experiment_name);
    // LibTorch seeds the CPU generator and every accelerator ordinal. Native
    // ranks share a process, so seed once before any rank initializes weights.
    torch::manual_seed(static_cast<std::uint64_t>(options.seed));
    const bool uses_cuda = options.devices.empty() ? options.cuda :
        std::ranges::any_of(rvc::train::parse_training_devices(options.devices), [](auto d) { return d.is_cuda(); });
    if (uses_cuda) {
        auto& ctx = at::globalContext();
        const auto previous_precision = ctx.float32MatmulPrecision();
        const auto previous_cuda = ctx.float32Precision(at::Float32Backend::CUDA, at::Float32Op::MATMUL);
        const auto previous_cpu = ctx.float32Precision(at::Float32Backend::MKLDNN, at::Float32Op::MATMUL);
        const bool dnn = ctx.allowTF32CuDNN();
        const bool benchmark = ctx.benchmarkCuDNN(), deterministic = ctx.deterministicCuDNN();
        const auto restore = c10::make_scope_exit([&] {
            const char* precision = previous_precision == at::Float32MatmulPrecision::MEDIUM ? "medium" :
                                    previous_precision == at::Float32MatmulPrecision::HIGH ? "high" : "highest";
            ctx.setFloat32MatmulPrecision(precision);
            ctx.setFloat32Precision(at::Float32Backend::CUDA, at::Float32Op::MATMUL, previous_cuda);
            ctx.setFloat32Precision(at::Float32Backend::MKLDNN, at::Float32Op::MATMUL, previous_cpu);
            ctx.setAllowTF32CuDNN(dnn);
            ctx.setBenchmarkCuDNN(benchmark);
            ctx.setDeterministicCuDNN(deterministic);
        });
        ctx.setFloat32MatmulPrecision("medium");
        // The pinned source sets CUDA matmul precision. Newer LibTorch also
        // changes oneDNN's CPU policy through this setter.
        ctx.setFloat32Precision(at::Float32Backend::MKLDNN, at::Float32Op::MATMUL, previous_cpu);
        ctx.setAllowTF32CuDNN(true);
        ctx.setBenchmarkCuDNN(false);
        ctx.setDeterministicCuDNN(false);
        return run_training_ranks(options,control,run_rank);
    }
    return run_training_ranks(options,control,run_rank);
}

}  // namespace gsv::train
