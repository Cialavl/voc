module;
#include <torch/torch.h>
#include <windows.h>

#include <cmath>

module rvc.training.checkpoint;
import std;
import rvc.io;
import rvc.training.api;
import rvc.training.amp_state;

extern "C++" {
namespace rvc::train {
namespace {

using rvc::io::Value;

Value make_dict(std::vector<std::pair<std::string, Value>> items) {
    std::vector<std::pair<Value, Value>> entries;
    entries.reserve(items.size());
    for (auto& [key, value] : items) {
        entries.emplace_back(Value::string(std::move(key)), std::move(value));
    }
    return Value::dict(std::move(entries));
}

const Value& require_field(const Value& object, std::string_view key, const char* what) {
    if (!object.is_dict()) {
        throw std::runtime_error(std::string{what} + " 不是 dict");
    }
    const Value* found = object.find(key);
    if (found == nullptr) {
        throw std::runtime_error(std::string{what} + " 缺少字段：" + std::string{key});
    }
    return *found;
}

const Value* optional_field(const Value& object, std::string_view key) {
    return object.is_dict() ? object.find(key) : nullptr;
}

std::unordered_map<std::string, torch::Tensor> read_training_model(const Value& root) {
    const auto& model = require_field(root, "model", "训练检查点");
    if (!model.is_dict()) throw std::runtime_error("训练检查点 'model' 不是 dict");
    std::unordered_map<std::string, torch::Tensor> weights;
    for (const auto& [name, tensor] : model.as_dict()) {
        if (!name.is_string() || !tensor.is_tensor())
            throw std::runtime_error("训练检查点 'model' 里有非 str→Tensor 条目");
        weights.emplace(name.as_string(), tensor.as_tensor());
    }
    return weights;
}

int64_t as_int64(const Value& value, const char* what) {
    if (!value.is_int()) {
        throw std::runtime_error(std::string{what} + " 不是整数");
    }
    return value.as_int();
}

double as_double(const Value& value, const char* what) {
    if (value.is_double()) {
        return value.as_double();
    }
    if (value.is_int()) {
        return static_cast<double>(value.as_int());
    }
    throw std::runtime_error(std::string{what} + " 不是数值");
}

double as_scalar_tensor(const Value& value, const char* what) {
    if (!value.is_tensor()) {
        throw std::runtime_error(std::string{what} + " 不是张量");
    }
    return value.as_tensor().detach().to(torch::kCPU).to(torch::kFloat64).item<double>();
}

torch::optim::AdamWOptions& require_adamw_options(torch::optim::OptimizerParamGroup& group,
                                                  int64_t index) {
    auto* options = dynamic_cast<torch::optim::AdamWOptions*>(&group.options());
    if (options == nullptr) {
        throw std::runtime_error(std::format("param_group[{}] 的优化器不是 AdamW", index));
    }
    return *options;
}

const torch::optim::AdamWParamState& require_adamw_state(const torch::optim::OptimizerParamState& state) {
    const auto* adamw_state = dynamic_cast<const torch::optim::AdamWParamState*>(&state);
    if (adamw_state == nullptr) {
        throw std::runtime_error("optimizer state 不是 AdamWParamState");
    }
    return *adamw_state;
}

/// 把 Python state_dict 的 param_groups 条目写进 json 风格 Value（字段与 torch 2.7.1 一致）。
Value param_group_value(const torch::optim::OptimizerParamGroup& group,
                        int64_t group_index,
                        const std::vector<int64_t>& param_indices) {
    const auto* options =
        dynamic_cast<const torch::optim::AdamWOptions*>(&group.options());
    if (options == nullptr) {
        throw std::runtime_error(std::format("param_group[{}] 的优化器不是 AdamW", group_index));
    }
    const auto [beta1, beta2] = options->betas();
    std::vector<Value> params;
    params.reserve(param_indices.size());
    for (const int64_t index : param_indices) {
        params.push_back(Value::integer(index));
    }
    return make_dict({
        {"params", Value::list(std::move(params))},
        {"lr", Value::real(options->lr())},
        {"betas", Value::tuple({Value::real(beta1), Value::real(beta2)})},
        {"eps", Value::real(options->eps())},
        {"weight_decay", Value::real(options->weight_decay())},
        {"amsgrad", Value::boolean(options->amsgrad())},
        {"maximize", Value::boolean(false)},
        {"foreach", Value::null()},
        {"capturable", Value::boolean(false)},
        {"differentiable", Value::boolean(false)},
        {"fused", Value::null()},
        {"decoupled_weight_decay", Value::boolean(true)},
    });
}

Value param_state_value(const torch::optim::AdamWParamState& state, int64_t param_index) {
    if (state.step() == 0 && !state.exp_avg().defined()) {
        throw std::runtime_error(std::format("参数 {} 的 AdamW state 为空", param_index));
    }
    Value entry = Value::dict();
    entry.set(Value::string("step"),
              Value::tensor(torch::scalar_tensor(static_cast<double>(state.step()),
                                                 torch::TensorOptions().dtype(torch::kFloat32))));
    if (state.exp_avg().defined()) {
        entry.set(Value::string("exp_avg"), Value::tensor(state.exp_avg().detach()));
    }
    if (state.exp_avg_sq().defined()) {
        entry.set(Value::string("exp_avg_sq"), Value::tensor(state.exp_avg_sq().detach()));
    }
    if (state.max_exp_avg_sq().defined()) {
        entry.set(Value::string("max_exp_avg_sq"), Value::tensor(state.max_exp_avg_sq().detach()));
    }
    return entry;
}

}  // namespace

rvc::io::Value optimizer_state_value(torch::optim::Optimizer& optimizer) {
    auto& groups = optimizer.param_groups();
    Value state = Value::dict();
    std::vector<Value> group_values;
    group_values.reserve(groups.size());
    int64_t next_param_index = 0;
    for (size_t group_index = 0; group_index < groups.size(); ++group_index) {
        auto& group = groups[group_index];
        const int64_t group_param_count = static_cast<int64_t>(group.params().size());
        std::vector<int64_t> indices;
        indices.reserve(static_cast<size_t>(group_param_count));
        for (int64_t local = 0; local < group_param_count; ++local) {
            const int64_t param_index = next_param_index++;
            indices.push_back(param_index);
            const auto& param = group.params()[static_cast<size_t>(local)];
            const auto found = optimizer.state().find(param.unsafeGetTensorImpl());
            if (found == optimizer.state().end() || found->second == nullptr) {
                continue;   // 与 Python 一致：没有 state 的参数不出现在 state_dict
            }
            state.set(Value::integer(param_index),
                      param_state_value(require_adamw_state(*found->second), param_index));
        }
        group_values.push_back(
            param_group_value(group, static_cast<int64_t>(group_index), indices));
    }
    return make_dict({
        {"state", std::move(state)},
        {"param_groups", Value::list(std::move(group_values))},
    });
}

std::expected<void, std::string> restore_optimizer_state(torch::optim::Optimizer& optimizer,
                                                         const rvc::io::Value& value) {
    try {
        const Value& groups_value = require_field(value, "param_groups", "optimizer");
        const Value& state_value = require_field(value, "state", "optimizer");
        if (!groups_value.is_sequence()) {
            return std::unexpected("optimizer.param_groups 不是 list");
        }
        if (!state_value.is_dict()) {
            return std::unexpected("optimizer.state 不是 dict");
        }
        auto& groups = optimizer.param_groups();
        const auto& saved_groups = groups_value.as_sequence();
        if (saved_groups.size() != groups.size()) {
            return std::unexpected(std::format(
                "optimizer.param_groups 数量不一致（检查点 {} vs 当前 {}）",
                saved_groups.size(), groups.size()));
        }

        // ---- param_groups：恢复 lr / betas / eps / weight_decay / amsgrad ----
        for (size_t index = 0; index < saved_groups.size(); ++index) {
            const Value& group_value = saved_groups[index];
            if (!group_value.is_dict()) {
                return std::unexpected(std::format("optimizer.param_groups[{}] 不是 dict", index));
            }
            auto& options = require_adamw_options(groups[index], static_cast<int64_t>(index));
            if (const Value* lr = optional_field(group_value, "lr"); lr != nullptr) {
                options.lr(as_double(*lr, "optimizer.param_groups[lr]"));
            }
            if (const Value* eps = optional_field(group_value, "eps"); eps != nullptr) {
                options.eps(as_double(*eps, "optimizer.param_groups[eps]"));
            }
            if (const Value* weight_decay = optional_field(group_value, "weight_decay");
                weight_decay != nullptr) {
                options.weight_decay(as_double(*weight_decay, "optimizer.param_groups[weight_decay]"));
            }
            if (const Value* amsgrad = optional_field(group_value, "amsgrad"); amsgrad != nullptr) {
                if (!amsgrad->is_bool()) {
                    return std::unexpected("optimizer.param_groups[amsgrad] 不是 bool");
                }
                options.amsgrad(amsgrad->as_bool());
            }
            if (const Value* betas = optional_field(group_value, "betas"); betas != nullptr) {
                if (!betas->is_sequence() || betas->as_sequence().size() != 2) {
                    return std::unexpected("optimizer.param_groups[betas] 不是长度为 2 的序列");
                }
                options.betas(std::make_tuple(
                    as_double(betas->as_sequence()[0], "betas[0]"),
                    as_double(betas->as_sequence()[1], "betas[1]")));
            }
        }

        // ---- 参数全局顺序（与保存时一致：param_group 顺序 × 组内顺序）----
        std::vector<torch::Tensor> params;
        for (auto& group : groups) {
            for (auto& param : group.params()) {
                params.push_back(param);
            }
        }

        // ---- state：整数键 = 参数全局序号 ----
        optimizer.state().clear();
        int64_t restored = 0;
        for (const auto& [key, entry] : state_value.as_dict()) {
            if (!key.is_int()) {
                return std::unexpected("optimizer.state 的键不是整数");
            }
            const int64_t param_index = key.as_int();
            if (param_index < 0 || static_cast<size_t>(param_index) >= params.size()) {
                return std::unexpected(std::format(
                    "optimizer.state 参数序号越界：{}（共 {} 个参数）", param_index, params.size()));
            }
            if (!entry.is_dict()) {
                return std::unexpected(std::format("optimizer.state[{}] 不是 dict", param_index));
            }
            const torch::Tensor& param = params[static_cast<size_t>(param_index)];
            auto state = std::make_unique<torch::optim::AdamWParamState>();
            const Value& step = require_field(entry, "step", "optimizer.state");
            state->step(static_cast<int64_t>(std::llround(as_scalar_tensor(step, "state.step"))));
            if (const Value* exp_avg = optional_field(entry, "exp_avg"); exp_avg != nullptr) {
                if (!exp_avg->is_tensor()) {
                    return std::unexpected("optimizer.state.exp_avg 不是张量");
                }
                state->exp_avg(exp_avg->as_tensor().to(param.options()));
            }
            if (const Value* exp_avg_sq = optional_field(entry, "exp_avg_sq");
                exp_avg_sq != nullptr) {
                if (!exp_avg_sq->is_tensor()) {
                    return std::unexpected("optimizer.state.exp_avg_sq 不是张量");
                }
                state->exp_avg_sq(exp_avg_sq->as_tensor().to(param.options()));
            }
            if (const Value* max_exp_avg_sq = optional_field(entry, "max_exp_avg_sq");
                max_exp_avg_sq != nullptr) {
                if (!max_exp_avg_sq->is_tensor()) {
                    return std::unexpected("optimizer.state.max_exp_avg_sq 不是张量");
                }
                state->max_exp_avg_sq(max_exp_avg_sq->as_tensor().to(param.options()));
            }
            optimizer.state()[param.unsafeGetTensorImpl()] = std::move(state);
            ++restored;
        }
        // 官方/PyTorch 语义：state 为空是合法的（例如首个 save 点还没执行过 optimizer.step，
        // 或 GAN warmup 阶段判别器尚未开始训练）；此时恢复 = 保持全新优化器状态，不报错。
        // 调用方可据 optimizer_state_count() 决定是否打 warning。
        (void)restored;
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"恢复优化器状态失败："} + error.what());
    }
}

int64_t optimizer_state_count(const torch::optim::Optimizer& optimizer) {
    return static_cast<int64_t>(optimizer.state().size());
}

int64_t optimizer_max_step(const torch::optim::Optimizer& optimizer) {
    int64_t max_step = 0;
    for (const auto& [_, state] : optimizer.state()) {
        if (state == nullptr) {
            continue;
        }
        const auto* adamw_state = dynamic_cast<const torch::optim::AdamWParamState*>(state.get());
        if (adamw_state != nullptr) {
            max_step = std::max(max_step, adamw_state->step());
        }
    }
    return max_step;
}

std::expected<void, std::string> save_train_checkpoint(const std::filesystem::path& path,
                                                       const TrainCheckpoint& checkpoint,
                                                       const TrainCheckpointMeta& meta) {
    try {
        std::vector<std::string> names;
        names.reserve(checkpoint.model.size());
        for (const auto& [name, _] : checkpoint.model) {
            names.push_back(name);
        }
        std::sort(names.begin(), names.end());
        std::vector<std::pair<Value, Value>> model_items;
        model_items.reserve(names.size());
        for (const std::string& name : names) {
            model_items.emplace_back(Value::string(name),
                                     Value::tensor(checkpoint.model.at(name)));
        }
        // cpp_meta 是 C++ 扩展（Python torch.load 直接读取为普通 dict 并可忽略）。
        std::vector<std::pair<std::string, Value>> cpp_meta_items = {
            {"format", Value::string("rvc-cpp-train-ckpt")},
            {"kind", Value::string(meta.kind)},
            {"global_step", Value::integer(meta.global_step)},
            {"epochs", Value::integer(meta.epochs)},
            {"save_every_epoch", Value::integer(meta.save_every_epoch)},
            {"if_latest", Value::boolean(meta.if_latest)},
        };
        if (checkpoint.amp_state.has_value()) {
            // D/G 共用一个 scaler，但只随 G 检查点持久化；AMP 关闭时调用方不会填该字段。
            if (meta.kind != "G") {
                return std::unexpected("写训练检查点失败：只有 G 检查点可以携带 AMP GradScaler 状态");
            }
            const TrainAmpScalerState& amp = *checkpoint.amp_state;
            // 与恢复路径、单测共用同一个纯校验函数；保存端同样要求 growth_interval == 2000，
            // 因此通过保存校验的状态必然能通过同一实现窗口的恢复校验。
            if (!rvc::train::validate_amp_scaler_state(amp)) {
                return std::unexpected("写训练检查点失败：AMP GradScaler 状态不合法");
            }
            std::vector<std::pair<std::string, Value>> amp_items;
            for (const auto& field : rvc::train::amp_scaler_state_fields(amp)) {
                amp_items.emplace_back(
                    std::string(field.name),
                    field.kind == AmpScalerFieldKind::Real ? Value::real(field.real_value)
                                                           : Value::integer(field.integer_value));
            }
            cpp_meta_items.emplace_back("amp_state", make_dict(std::move(amp_items)));
        }
        // R06：同次保存标识与“保存时是否启用 GAN”，供成对恢复规则校验 G/D 是否同一次保存。
        if (!meta.save_id.empty()) {
            cpp_meta_items.emplace_back("save_id", Value::string(meta.save_id));
        }
        cpp_meta_items.emplace_back("gan_enabled", Value::boolean(meta.gan_enabled));
        Value cpp_meta = make_dict(std::move(cpp_meta_items));
        const Value root = make_dict({
            {"model", Value::dict(std::move(model_items))},
            {"iteration", Value::integer(checkpoint.iteration)},
            {"optimizer", checkpoint.optimizer},
            {"learning_rate", Value::real(checkpoint.learning_rate)},
            {"cpp_meta", std::move(cpp_meta)},
        });
        // R06：先写同目录临时文件，关闭并确认落盘成功后再原子替换正式文件。崩溃/断电只会
        // 留下不匹配检查点命名的 *.tmp-* 临时文件，不会留下半截 G_/D_ 被当成有效检查点。
        static std::atomic<std::uint64_t> temporary_counter{0};
        const std::filesystem::path temporary =
            path.parent_path() /
            (path.filename().wstring() + L".tmp-" + std::to_wstring(GetCurrentProcessId()) + L"-" +
             std::to_wstring(++temporary_counter));
        auto saved = rvc::io::save_value_checkpoint(temporary, root);
        if (!saved) {
            std::error_code ignored;
            std::filesystem::remove(temporary, ignored);
            return saved;
        }
        if (!MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            const DWORD replace_error = GetLastError();
            std::error_code ignored;
            std::filesystem::remove(temporary, ignored);
            const std::u8string utf8_name = path.u8string();
            return std::unexpected(std::format("写训练检查点失败：无法原子替换 {}（Win32 错误 {}）",
                                               std::string(utf8_name.begin(), utf8_name.end()), replace_error));
        }
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"写训练检查点失败："} + error.what());
    }
}

std::expected<TrainCheckpoint, std::string> load_train_checkpoint(
    const std::filesystem::path& path) {
    try {
        auto root = rvc::io::load_checkpoint_value(path);
        if (!root) {
            return std::unexpected(root.error());
        }
        if (!root->is_dict()) {
            const auto utf8_path = path.u8string();
            return std::unexpected("训练检查点根节点不是 dict：" + std::string(utf8_path.begin(), utf8_path.end()));
        }
        TrainCheckpoint checkpoint;
        checkpoint.model = read_training_model(*root);
        checkpoint.iteration = as_int64(require_field(*root, "iteration", "训练检查点"), "iteration");
        checkpoint.learning_rate =
            as_double(require_field(*root, "learning_rate", "训练检查点"), "learning_rate");
        const Value& optimizer = require_field(*root, "optimizer", "训练检查点");
        if (!optimizer.is_dict()) {
            return std::unexpected("训练检查点 'optimizer' 不是 dict");
        }
        checkpoint.optimizer = optimizer;
        if (const Value* cpp_meta = optional_field(*root, "cpp_meta"); cpp_meta != nullptr) {
            if (const Value* global_step = optional_field(*cpp_meta, "global_step");
                global_step != nullptr && global_step->is_int()) {
                checkpoint.global_step = global_step->as_int();
            }
            // R06 可选扩展：旧检查点没有 save_id/gan_enabled → 保持空/nullopt。
            if (const Value* save_id = optional_field(*cpp_meta, "save_id");
                save_id != nullptr && save_id->is_string()) {
                checkpoint.save_id = save_id->as_string();
            }
            if (const Value* gan_enabled = optional_field(*cpp_meta, "gan_enabled");
                gan_enabled != nullptr && gan_enabled->is_bool()) {
                checkpoint.gan_enabled = gan_enabled->as_bool();
            }
            // 可选扩展：旧检查点/未启用 AMP/D 检查点没有 amp_state → 保持 nullopt。
            // 键存在但结构或类型损坏时按读取失败上报，不静默丢弃（否则会悄悄退回 init_scale）。
            if (const Value* amp_state = optional_field(*cpp_meta, "amp_state"); amp_state != nullptr) {
                auto parsed = rvc::train::decode_amp_scaler_state(*amp_state);
                if (!parsed) {
                    throw std::runtime_error(parsed.error());
                }
                checkpoint.amp_state = std::move(*parsed);
            }
        }
        return checkpoint;
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"读训练检查点失败："} + error.what());
    }
}

std::expected<std::unordered_map<std::string, torch::Tensor>, std::string>
load_pretrained_training_model(const std::filesystem::path& path) {
    try {
        auto root = rvc::io::load_checkpoint_value(path);
        if (!root) return std::unexpected(root.error());
        return read_training_model(*root);
    } catch (const std::exception& error) {
        return std::unexpected(error.what());
    }
}

}  // namespace rvc::train
} // extern "C++"
