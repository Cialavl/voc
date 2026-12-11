module;
// ============================================================================
// gsv_cpp —— src/train/scaled_adam.cpp
//
// ScaledAdam / WarmupCosineSchedule 的逐字移植。与
// GPT_SoVITS/AR/modules/optim.py、AR/modules/lr_schedulers.py 逐行对应，
// 关键对应关系写在每个函数头部注释里（官方行号以仓库当前版本为准）。
//
// 官方实现把「同 dtype + 同 shape」的参数 stack 成一个 batched 张量再更新，本实现逐参数
// 更新；两者数学等价（唯一跨参数的量是 compute_clipping_scale 的全局系数）。
// 官方 state 里 model_norms / model_norm_threshold 存在第一个 batch 的 state 里，
// 本实现放在优化器对象上（同一组参数共享），数学等价。
// ============================================================================
#include <torch/torch.h>

#include <cmath>

module gsv.training.gpt.optimizer;
import std;
import gsv.training.api_types;

extern "C++" {
namespace gsv::train {
namespace {

double tensor_scalar(const torch::Tensor& tensor) {
    return tensor.to(torch::kCPU).to(torch::kFloat64).item<double>();
}

}  // namespace

// ============================================================================
// ScaledAdam
// ============================================================================
ScaledAdam::ScaledAdam(std::vector<TrainableParameter> parameters, ScaledAdamOptions options)
    : parameters_(std::move(parameters)), states_(parameters_.size()), options_(std::move(options)) {
    if (!(options_.beta1 > 0.0 && options_.beta1 <= options_.beta2 && options_.beta2 < 1.0)) {
        throw std::runtime_error("ScaledAdam: betas 需要满足 0 < beta1 <= beta2 < 1");
    }
    if (options_.size_update_period <= 0 || options_.clipping_update_period <= 0) {
        throw std::runtime_error("ScaledAdam: size_update_period / clipping_update_period 必须为正");
    }
    if (options_.lr < 0.0) {
        throw std::runtime_error("ScaledAdam: lr 不能为负");
    }
}

torch::Tensor ScaledAdam::gradient_or_zeros(const torch::Tensor& tensor) {
    const torch::Tensor gradient = tensor.grad();
    if (gradient.defined()) {
        return gradient;
    }
    // 官方 batched_params(): torch.stack([torch.zeros_like(p) if p.grad is None else p.grad ...])
    return torch::zeros_like(tensor);
}

void ScaledAdam::zero_grad() {
    const torch::NoGradGuard guard;
    for (const TrainableParameter& parameter : parameters_) {
        const torch::Tensor gradient = parameter.tensor.grad();
        if (gradient.defined()) {
            gradient.zero_();
        }
    }
}

void ScaledAdam::init_state(const torch::Tensor& tensor, ParameterState& state) const {
    // 对应官方 _init_state（注意官方在 batch 语境下把 numel 算成整个 stack 的 numel：
    //   numel = p.numel() // batch_size; numel = p.numel()
    // 对逐参数实现，非标量批（同形状若干参数）与单参数批都等价于「该参数 numel > 1」；
    // 唯一的差异是「多个标量参数堆成一批」时官方会多分配 param_rms/scale_* 但标量分支
    // 不使用它们 —— 数学上无影响，因此这里标量参数不分配（见 apply_scalar_step）。
    state.step = 0;
    state.delta = torch::zeros_like(tensor);
    state.exp_avg_sq = torch::zeros_like(tensor);
    if (tensor.numel() > 1) {
        state.param_rms = tensor.pow(2).mean().sqrt();  // 0 维（官方 keepdim 后只剩 batch 维）
        state.scale_exp_avg_sq = torch::zeros_like(state.param_rms);
        state.scale_grads = torch::zeros({options_.size_update_period}, tensor.options());
    }
    state.initialized = true;
}

double ScaledAdam::compute_clipping_scale() {
    // 对应官方 _get_clipping_scale + step() 里的
    //   if len(batches[0][1]) == 0: clipping_scale = 1   # state 还没初始化（第 1 步）
    //   else: clipping_scale = self._get_clipping_scale(group, batches)
    if (!options_.clipping_scale.has_value() || group_step_ == 0) {
        return 1.0;
    }
    const std::int64_t period = options_.clipping_update_period;
    if (parameters_.empty()) {
        return 1.0;
    }

    // 设备：中间量与参数同设备。CUDA 训练时若把 total_sumsq / model_norms 建成 CPU 张量，
    // 第二次 optimizer.step() 起会在加法和 index_put_ 处报
    // "Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!"。
    const torch::TensorOptions tensor_options = parameters_.front().tensor.options();
    torch::Tensor total_sumsq = torch::zeros({}, tensor_options.dtype(torch::kFloat32));
    for (std::size_t index = 0; index < parameters_.size(); ++index) {
        const torch::Tensor& tensor = parameters_[index].tensor;
        const torch::Tensor gradient = gradient_or_zeros(tensor);
        if (tensor.numel() == 1) {
            // 官方：if p.numel() == p.shape[0]:  # a batch of scalars
            //           tot_sumsq += (grad**2).sum()
            total_sumsq += (gradient * gradient).sum();
        } else {
            // 官方：tot_sumsq += ((grad * state["param_rms"]) ** 2).sum()
            const torch::Tensor scaled = gradient * states_[index].param_rms;
            total_sumsq += (scaled * scaled).sum();
        }
    }
    const torch::Tensor total_norm = total_sumsq.sqrt();

    if (!model_norms_.defined()) {
        // 官方：first_state["model_norms"] = torch.zeros(clipping_update_period)
        model_norms_ = torch::zeros({period}, tensor_options.dtype(torch::kFloat32));
    } else if (model_norms_.device() != parameters_.front().tensor.device()) {
        // 续训：ckpt 里的 model_norms 是 CPU 张量（load_state 统一存 CPU），CUDA 续训时搬到参数设备。
        model_norms_ = model_norms_.to(parameters_.front().tensor.device());
    }
    const std::int64_t slot = group_step_ % period;
    model_norms_.index_put_({slot}, total_norm);

    if (slot == 0) {
        // 官方：sorted_norms = first_state["model_norms"].sort()[0].to("cpu")
        //       quartiles[n] = sorted_norms[min(period-1, (period//4)*n)]
        //       threshold = clipping_scale * quartiles[2]
        const torch::Tensor sorted_norms = std::get<0>(model_norms_.sort());
        double quartiles[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        for (int index = 0; index < 5; ++index) {
            const std::int64_t position = std::min<std::int64_t>(period - 1, (period / 4) * index);
            quartiles[index] = sorted_norms[position].item<double>();
        }
        model_norm_threshold_ = *options_.clipping_scale * quartiles[2];
        num_clipped_ = 0;
    }

    if (group_step_ < period) {
        return 1.0;  // 官方：We have not yet estimated a norm to clip to.
    }
    if (!model_norm_threshold_.has_value()) {
        return 1.0;
    }
    // 官方：ans = min(1.0, (model_norm_threshold / (tot_norm + 1.0e-20)).item())
    const double ans = std::min(1.0, *model_norm_threshold_ / (tensor_scalar(total_norm) + 1.0e-20));
    if (ans < 1.0) {
        ++num_clipped_;
    }
    return ans;
}

void ScaledAdam::apply_size_update(const torch::Tensor& tensor, ParameterState& state) const {
    // 对应官方 _size_update
    const double beta2 = options_.beta2;
    const std::int64_t period = options_.size_update_period;
    const double size_lr = options_.lr * options_.scalar_lr_scale;
    const double beta2_corr = std::pow(beta2, static_cast<double>(period));

    state.scale_exp_avg_sq.mul_(beta2_corr).add_((state.scale_grads * state.scale_grads).mean(), 1.0 - beta2_corr);

    // 官方：size_step = (step + 1) // size_update_period
    const std::int64_t size_step = (state.step + 1) / period;
    const double bias_correction2 = 1.0 - std::pow(beta2_corr, static_cast<double>(size_step));

    const torch::Tensor denom = state.scale_exp_avg_sq.sqrt().add(options_.eps);
    torch::Tensor scale_step =
        state.scale_grads.sum() * (-size_lr * std::sqrt(bias_correction2)) / denom;

    const torch::Tensor is_too_small = state.param_rms < options_.param_min_rms;
    const torch::Tensor is_too_large = state.param_rms > options_.param_max_rms;
    // 官方：scale_step.masked_fill_(is_too_small, 0.0)
    //       scale_step.masked_fill_(is_too_large, -size_lr * size_update_period)
    scale_step.masked_fill_(is_too_small, 0.0);
    scale_step.masked_fill_(is_too_large, -size_lr * static_cast<double>(period));

    state.delta.add_(tensor * scale_step, 1.0 - options_.beta1);
}

void ScaledAdam::apply_step(const torch::Tensor& tensor, ParameterState& state) const {
    // 对应官方 _step（注意：官方 _step 里重新取 p.grad，不使用 _step_one_batch 里
    // 乘过 clipping_scale 的局部变量 —— 所以裁剪系数不影响主 delta，只影响 _size_update
    // 的 scale_grads。这里严格复刻这一点。
    const double beta2 = options_.beta2;
    torch::Tensor gradient = gradient_or_zeros(tensor);

    state.exp_avg_sq.mul_(beta2).addcmul_(gradient, gradient, 1.0 - beta2);

    // 官方：this_step = state["step"] - (state["zero_step"] if "zero_step" in state else 0)
    //       zero_step 在仓库代码里从未设置 -> this_step == state["step"]
    const double bias_correction2 = 1.0 - std::pow(beta2, static_cast<double>(state.step + 1));
    torch::Tensor exp_avg_sq = state.exp_avg_sq;
    if (bias_correction2 < 0.99) {
        exp_avg_sq = state.exp_avg_sq * (1.0 / bias_correction2);  // 官方：非原地
    }
    torch::Tensor denom = exp_avg_sq.sqrt();
    denom.add_(options_.eps);
    gradient = gradient / denom;

    // 官方：alpha = -lr * (1 - beta1) * state["param_rms"].clamp(min=param_min_rms)
    const double factor = -options_.lr * (1.0 - options_.beta1);
    const torch::Tensor alpha = state.param_rms.clamp_min(options_.param_min_rms) * factor;
    state.delta.add_(gradient * alpha);
    tensor.add_(state.delta);
}

void ScaledAdam::apply_scalar_step(const torch::Tensor& tensor, ParameterState& state) const {
    // 对应官方 _step_scalar（numel == 1 的参数：普通 Adam + scalar_max 截断）
    const double beta2 = options_.beta2;
    const double lr = options_.lr * options_.scalar_lr_scale;
    torch::Tensor gradient = gradient_or_zeros(tensor);

    state.exp_avg_sq.mul_(beta2).addcmul_(gradient, gradient, 1.0 - beta2);
    const double bias_correction2 = 1.0 - std::pow(beta2, static_cast<double>(state.step + 1));
    torch::Tensor denom = (state.exp_avg_sq / bias_correction2).sqrt().add(options_.eps);
    state.delta.add_(gradient / denom, -lr * (1.0 - options_.beta1));

    // 官方：p.clamp_(min=-scalar_max, max=scalar_max); p.add_(delta)
    //       （先 clamp 旧值再累加 delta，可能越过 scalar_max —— 逐字复刻，不"修正"）
    tensor.clamp_(std::optional<at::Scalar>(at::Scalar(-options_.scalar_max)),
                  std::optional<at::Scalar>(at::Scalar(options_.scalar_max)));
    tensor.add_(state.delta);
}

void ScaledAdam::apply_one(const torch::Tensor& tensor, ParameterState& state, double clipping_scale) const {
    // 对应官方 _step_one_batch
    torch::Tensor gradient = gradient_or_zeros(tensor);
    if (clipping_scale != 1.0) {
        // 官方：grad = grad * clipping_scale（只在这个局部变量里；见 apply_step 的注释）
        gradient = gradient * clipping_scale;
    }
    state.delta.mul_(options_.beta1);

    if (tensor.numel() > 1) {
        // 官方：scale_grads[step % period] = (p * grad).sum(dim=range(1, p.ndim), keepdim=True)
        // 逐参数：对全部元素求和（0 维）
        const std::int64_t period = options_.size_update_period;
        const std::int64_t slot = state.step % period;
        state.scale_grads.index_put_({slot}, (tensor * gradient).sum());
        if (state.step % period == period - 1) {
            // 官方：param_rms.copy_((p**2).mean(...).sqrt()) 然后（step > 0 时）_size_update
            state.param_rms.copy_(tensor.pow(2).mean().sqrt());
            if (state.step > 0) {
                apply_size_update(tensor, state);
            }
        }
    }

    if (tensor.numel() == 1) {
        apply_scalar_step(tensor, state);
    } else {
        apply_step(tensor, state);
    }
    state.step += 1;
}

void ScaledAdam::step() {
    // 对应官方 @torch.no_grad() def step(self, closure=None)
    const torch::NoGradGuard guard;
    const double clipping_scale = compute_clipping_scale();
    for (std::size_t index = 0; index < parameters_.size(); ++index) {
        ParameterState& state = states_[index];
        if (!state.initialized) {
            init_state(parameters_[index].tensor, state);
        }
        apply_one(parameters_[index].tensor, state, clipping_scale);
    }
    last_clipping_scale_ = clipping_scale;
    ++group_step_;
}

// ============================================================================
// WarmupCosineSchedule
// ============================================================================
double WarmupCosineSchedule::lr_at(std::int64_t step) const {
    // 逐字对应仓库 step() 里被 "锁定 0.002" 覆盖之前的计算部分
    if (step < options_.warmup_steps) {
        return options_.init_lr +
               (options_.peak_lr - options_.init_lr) / static_cast<double>(options_.warmup_steps) *
                   static_cast<double>(step);
    }
    if (step > options_.total_steps) {
        return options_.end_lr;
    }
    const double decay_ratio =
        static_cast<double>(step - options_.warmup_steps) / static_cast<double>(options_.total_steps - options_.warmup_steps);
    if (decay_ratio < 0.0 || decay_ratio > 1.0) {
        throw std::runtime_error("WarmupCosineSchedule: decay_ratio 超出 [0,1]，请检查 warmup/total 设置");
    }
    const double coeff = 0.5 * (1.0 + std::cos(std::numbers::pi * decay_ratio));
    return options_.end_lr + coeff * (options_.peak_lr - options_.end_lr);
}

double WarmupCosineSchedule::step() {
    const double lr = lr_at(current_step_);
    ++current_step_;
    return lr;
}

// ============================================================================
// 运行期 lr / 状态序列化（本轮为训练循环续训追加；不改动上面任何既有逻辑）
// ============================================================================
void ScaledAdam::set_lr(double lr) {
    if (lr < 0.0) {
        throw std::runtime_error("ScaledAdam: lr 不能为负");
    }
    options_.lr = lr;
}

ScaledAdamState ScaledAdam::state() const {
    ScaledAdamState result;
    result.parameters.reserve(states_.size());
    for (const ParameterState& state : states_) {
        ScaledAdamParameterState entry;
        entry.step = state.step;
        entry.initialized = state.initialized;
        // 只复制张量句柄（共享底层存储），序列化时由调用方 pickle；这里不复制数据。
        entry.delta = state.delta;
        entry.exp_avg_sq = state.exp_avg_sq;
        entry.param_rms = state.param_rms;
        entry.scale_exp_avg_sq = state.scale_exp_avg_sq;
        entry.scale_grads = state.scale_grads;
        result.parameters.push_back(std::move(entry));
    }
    result.group_step = group_step_;
    result.last_clipping_scale = last_clipping_scale_;
    result.model_norms = model_norms_;
    result.model_norm_threshold = model_norm_threshold_;
    result.num_clipped = num_clipped_;
    return result;
}

void ScaledAdam::load_state(const ScaledAdamState& state) {
    if (state.parameters.size() != states_.size()) {
        throw std::runtime_error("ScaledAdam::load_state: 参数状态个数不一致（ckpt " +
                                 std::to_string(state.parameters.size()) + " / 当前 " +
                                 std::to_string(states_.size()) + "）");
    }
    const auto copy_tensor = [](torch::Tensor& target, const torch::Tensor& source, const char* what,
                                std::size_t index) {
        if (!target.defined()) {
            if (source.defined()) {
                throw std::runtime_error(std::string("ScaledAdam::load_state: ") + what + " 当前未定义但 ckpt 有值（参数 #" +
                                         std::to_string(index) + "）");
            }
            return;
        }
        if (!source.defined()) {
            throw std::runtime_error(std::string("ScaledAdam::load_state: ") + what + " 在 ckpt 里缺失（参数 #" +
                                     std::to_string(index) + "）");
        }
        if (target.sizes() != source.sizes()) {
            throw std::runtime_error(std::string("ScaledAdam::load_state: ") + what + " 形状不一致（参数 #" +
                                     std::to_string(index) + "）");
        }
        const torch::NoGradGuard guard;
        target.copy_(source.to(target.options()));
    };
    // 注意：只有 delta / exp_avg_sq 与参数同 shape；param_rms / scale_exp_avg_sq 是 0 维，
    // scale_grads 是 [size_update_period]，不能一律按参数 shape 校验，否则会误报。
    const auto clone_tensor = [this](const torch::Tensor& source, std::size_t index,
                                     bool check_param_shape) {
        if (!source.defined()) {
            return torch::Tensor();
        }
        if (check_param_shape && source.sizes() != parameters_[index].tensor.sizes()) {
            throw std::runtime_error("ScaledAdam::load_state: delta/exp_avg_sq 形状与参数不一致（参数 #" +
                                     std::to_string(index) + "）");
        }
        return source.to(parameters_[index].tensor.options()).clone();
    };
    for (std::size_t index = 0; index < states_.size(); ++index) {
        const ScaledAdamParameterState& source = state.parameters[index];
        ParameterState& target = states_[index];
        if (!source.initialized) {
            // ckpt 里该参数还没初始化（例如保存前一次 step 都没发生）：恢复成未初始化，
            // 下一次 step 会按官方 _init_state 重新建立（与从头开始的语义一致）。
            target = ParameterState{};
            continue;
        }
        if (!target.initialized) {
            // 目标优化器还没执行过 step（新构造）：直接按 ckpt 张量建立状态（设备/形状对齐参数）。
            target = ParameterState{};
            target.step = source.step;
            target.delta = clone_tensor(source.delta, index, true);
            target.exp_avg_sq = clone_tensor(source.exp_avg_sq, index, true);
            target.param_rms = clone_tensor(source.param_rms, index, false);
            target.scale_exp_avg_sq = clone_tensor(source.scale_exp_avg_sq, index, false);
            target.scale_grads = clone_tensor(source.scale_grads, index, false);
            target.initialized = true;
            continue;
        }
        target.step = source.step;
        copy_tensor(target.delta, source.delta, "delta", index);
        copy_tensor(target.exp_avg_sq, source.exp_avg_sq, "exp_avg_sq", index);
        copy_tensor(target.param_rms, source.param_rms, "param_rms", index);
        copy_tensor(target.scale_exp_avg_sq, source.scale_exp_avg_sq, "scale_exp_avg_sq", index);
        copy_tensor(target.scale_grads, source.scale_grads, "scale_grads", index);
    }
    group_step_ = state.group_step;
    last_clipping_scale_ = state.last_clipping_scale;
    model_norms_ = state.model_norms.defined() ? state.model_norms.to(torch::kCPU) : torch::Tensor();
    model_norm_threshold_ = state.model_norm_threshold;
    num_clipped_ = state.num_clipped;
}

}  // namespace gsv::train
} // extern "C++"
