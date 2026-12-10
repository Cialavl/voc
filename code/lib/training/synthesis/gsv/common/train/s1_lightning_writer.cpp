#include "lib/training/synthesis/gsv/common/train/s1_lightning.hpp"
#include "lib/training/synthesis/gsv/common/train/s1_finetune.hpp"
#include "lib/training/synthesis/gsv/common/train/training_control.hpp"
#include "rvc/io/checkpoint_writer.hpp"
#include "core/utf8.hpp"

#include <algorithm>
#include <map>

namespace gsv::train {
namespace {
using rvc::io::Value;
using Fields = std::initializer_list<std::pair<std::string_view, Value>>;
Value object(Fields fields) {
    auto value = Value::dict();
    for (const auto& [key, item] : fields) value.set(Value::string(std::string(key)),item);
    return value;
}
Value config_value(const c10::IValue& input) {
    if (input.isBool()) return Value::boolean(input.toBool());
    if (input.isInt()) return Value::integer(input.toInt());
    if (input.isDouble()) return Value::real(input.toDouble());
    if (input.isString()) return Value::string(input.toStringRef());
    auto result = Value::dict();
    for (const auto& item : input.toGenericDict())
        result.set(Value::string(item.key().toStringRef()),config_value(item.value()));
    return result;
}

// Lightning's trackers have different sets of counters. Epoch-end callbacks
// run after "processed" but before "completed" for the current epoch.
Value counter(int64_t count, bool started, bool processed, int64_t completed) {
    auto result = object({{"ready",Value::integer(count)},{"completed",Value::integer(completed)}});
    if (started) result.set(Value::string("started"),Value::integer(count));
    if (processed) result.set(Value::string("processed"),Value::integer(count));
    return result;
}
Value tracker(int64_t total, int64_t current, bool started=false, bool processed=false) {
    return object({{"total",counter(total,started,processed,total)},{"current",counter(current,started,processed,current)}});
}
Value batch_tracker(int64_t total, int64_t current, bool last) {
    auto v = tracker(total,current,true,true);
    v.set(Value::string("is_last_batch"),Value::boolean(last));
    return v;
}
Value make_loops(const LightningProgress& p) {
    const auto idle = Value::dict();
    const auto epochs = counter(p.epoch,true,true,p.epoch-1);
    const auto eval = batch_tracker(0,0,false);
    const auto fit = object({
        {"state_dict",idle}, {"epoch_loop.state_dict",object({{"_batches_that_stepped",Value::integer(p.batches)}})},
        {"epoch_loop.batch_progress",batch_tracker(p.batches,p.epoch_batches,true)},
        {"epoch_loop.scheduler_progress",tracker(0,0)}, {"epoch_loop.automatic_optimization.state_dict",idle},
        {"epoch_loop.automatic_optimization.optim_progress",object({{"optimizer",object({
            {"step",tracker(0,0)},{"zero_grad",tracker(0,0,true)}})}})},
        {"epoch_loop.manual_optimization.state_dict",idle},
        {"epoch_loop.manual_optimization.optim_step_progress",tracker(p.attempted_updates,p.epoch_updates)},
        {"epoch_loop.val_loop.state_dict",idle},{"epoch_loop.val_loop.batch_progress",eval},
        {"epoch_progress",object({{"total",epochs},{"current",epochs}})}});
    const auto evaluation = object({{"state_dict",idle},{"batch_progress",eval}});
    return object({{"fit_loop",fit},{"validate_loop",evaluation},{"test_loop",evaluation},
        {"predict_loop",object({{"state_dict",idle},{"batch_progress",tracker(0,0,true,true)}})}});
}

Value make_optimizer(const ScaledAdam& optimizer) {
    const auto& parameters = optimizer.parameters();
    const auto st = optimizer.state();
    const auto& o = optimizer.options();
    using Shape = std::pair<at::ScalarType,std::vector<int64_t>>;
    std::map<Shape,std::vector<size_t>> groups;
    auto ids = Value::list({});
    for (size_t i=0; i<parameters.size(); ++i) {
        const auto& tensor = parameters[i].tensor;
        ids.append(Value::integer(i));
        groups[{tensor.scalar_type(),tensor.sizes().vec()}].push_back(i);
    }
    auto states = Value::dict();
    for (const auto& [shape, members] : groups) {
        const auto first = members.front();
        if (!st.parameters[first].initialized) continue;
        std::vector<at::Tensor> delta, variance, rms, scale_variance, gradients;
        for (const auto i : members) {
            const auto& s = st.parameters[i];
            delta.push_back(s.delta.cpu());
            variance.push_back(s.exp_avg_sq.cpu());
            if (s.param_rms.defined()) {
                rms.push_back(s.param_rms.cpu().reshape({}));
                scale_variance.push_back(s.scale_exp_avg_sq.cpu().reshape({}));
                gradients.push_back(s.scale_grads.cpu().reshape({-1}));
            }
        }
        auto group = object({{"step",Value::integer(st.parameters[first].step)},
            {"delta",Value::tensor(at::stack(delta))},{"exp_avg_sq",Value::tensor(at::stack(variance))}});
        // Upstream initializes these buffers for a whole stacked group, even
        // when each individual parameter is a scalar.
        if (rms.empty() && members.size()>1 && parameters[first].tensor.numel()==1) {
            for (const auto i : members) {
                rms.push_back(parameters[i].tensor.detach().cpu().reshape({}).abs());
                scale_variance.push_back(at::zeros_like(rms.back()));
                gradients.push_back(at::zeros({o.size_update_period},rms.back().options()));
            }
        }
        if (!rms.empty()) {
            std::vector<int64_t> dims(1+shape.second.size(),1);
            dims[0]=static_cast<int64_t>(members.size());
            group.set(Value::string("param_rms"),Value::tensor(at::stack(rms).reshape(dims)));
            group.set(Value::string("scale_exp_avg_sq"),Value::tensor(at::stack(scale_variance).reshape(dims)));
            dims.insert(dims.begin(),o.size_update_period);
            group.set(Value::string("scale_grads"),Value::tensor(at::stack(gradients,1).reshape(dims)));
        }
        if (first==groups.begin()->second.front() && st.model_norms.defined()) {
            group.set(Value::string("model_norms"),Value::tensor(st.model_norms.cpu()));
            if (st.model_norm_threshold) group.set(Value::string("model_norm_threshold"),Value::real(*st.model_norm_threshold));
            group.set(Value::string("num_clipped"),Value::integer(st.num_clipped));
        }
        states.set(Value::integer(first),std::move(group));
    }
    const auto group = object({{"params",ids},{"lr",Value::real(o.lr)},{"betas",Value::tuple({Value::real(o.beta1),Value::real(o.beta2)})},
        {"clipping_scale",o.clipping_scale ? Value::real(*o.clipping_scale) : Value::null()},
        {"scalar_lr_scale",Value::real(o.scalar_lr_scale)},{"eps",Value::real(o.eps)},{"param_min_rms",Value::real(o.param_min_rms)},
        {"param_max_rms",Value::real(o.param_max_rms)},{"scalar_max",Value::real(o.scalar_max)},
        {"size_update_period",Value::integer(o.size_update_period)},{"clipping_update_period",Value::integer(o.clipping_update_period)}});
    return object({{"state",states},{"param_groups",Value::list({group})}});
}
}

void publish_lightning_s1(const S1FinetuneOptions& o, const torch::jit::Module& graph,
    const ScaledAdam& optimizer, const c10::IValue& config, const LightningProgress& p) {
    namespace fs = std::filesystem;
    const auto dir = o.out_dir/"ckpt";
    fs::create_directories(dir);
    const auto target = dir/("epoch="+std::to_string(p.epoch-1)+"-step="+std::to_string(p.attempted_updates)+".ckpt");
    auto model = Value::dict();
    for (const auto& param : graph.named_parameters()) model.set(Value::string(param.name),Value::tensor(param.value.detach().cpu()));
    const auto scheduler = object({{"init_lr",Value::real(o.lr_init)},{"peak_lr",Value::real(o.lr)},
        {"end_lr",Value::real(p.attempted_updates && o.lr_mode==S1LrScheduleMode::kOfficialQuirk ? o.lr_quirk : o.lr_end)},
        {"_warmup_rate",Value::real((o.lr-o.lr_init)/std::max<int64_t>(1,o.warmup_steps))},
        {"_decay_rate",Value::real((o.lr_end-o.lr)/std::max<int64_t>(1,o.decay_steps-o.warmup_steps))},
        {"_current_step",Value::integer(p.attempted_updates)},{"lr",Value::real(p.attempted_updates ? p.lr : o.lr_init)},
        {"warmup_steps",Value::integer(o.warmup_steps)},{"total_steps",Value::integer(o.decay_steps)},
        {"_last_lr",Value::list({Value::real(p.previous_lr)})}});
    auto root = object({{"epoch",Value::integer(p.epoch-1)},{"global_step",Value::integer(p.attempted_updates)},
        {"pytorch-lightning_version",Value::string("2.6.6")},{"state_dict",model},{"loops",make_loops(p)},
        {"callbacks",Value::dict()},{"optimizer_states",Value::list({make_optimizer(optimizer)})},
        {"lr_schedulers",Value::list({scheduler})},{"hparams_name",Value::string("kwargs")},
        {"hyper_parameters",object({{"config",config_value(config)},{"output_dir",Value::path(utf8::to_utf8(fs::absolute(o.out_dir)))},{"is_train",Value::boolean(true)}})}});
    if (p.mixed_precision) root.set(Value::string("MixedPrecision"),object({{"scale",Value::real(p.scale)},
        {"growth_factor",Value::real(2.)},{"backoff_factor",Value::real(.5)},{"growth_interval",Value::integer(2000)},
        {"_growth_tracker",Value::integer(p.growth_tracker)}}));
    publish_training_file(target,[&](std::ostream& stream){ rvc::io::write_value_checkpoint(stream,root); });
    publish_checkpoint_alias(target,dir/"last.ckpt");
    if (o.keep_latest_ckpt) {
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (entry.path()==target || !entry.is_regular_file() || entry.is_symlink()) continue;
            const auto name=entry.path().filename().string();
            const auto step=name.find("-step=");
            if (!name.starts_with("epoch=") || !name.ends_with(".ckpt") || step==std::string::npos) continue;
            const auto digits=[](std::string_view s) {return !s.empty() && s.find_first_not_of("0123456789")==s.npos;};
            const std::string_view s(name);
            if (digits(s.substr(6,step-6)) && digits(s.substr(step+6,s.size()-step-11))) fs::remove(entry.path());
        }
    }
}
}
